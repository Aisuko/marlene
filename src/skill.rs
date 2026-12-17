// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Skills: everything an agent does. A skill is Rust code that orchestrates
//! tools and other skills, and reaches them only through a [`SkillCtx`].
//!
//! An agent is a name plus one root skill. Calling a model, calling another
//! agent and running a task are all skills; the core knows no model beyond the
//! provider interface ([`crate::Model`]). Inside [`Skill::run`], every call goes
//! through the context: [`SkillCtx::call`] (the skill's own tools),
//! [`SkillCtx::call_skill`] (its sub-skills), [`SkillCtx::join`] (several at
//! once) and [`SkillCtx::converse`] (a model skill). The skill's allowlist, the [`Policy`], the limits and the events apply
//! to each. Each call has its own id (`<parent id>.<n>`, the root is `1`) and its
//! `tool_call` event names the parent call.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::future::Future;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::Poll;
use std::time::Instant;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::error::{Error, Result};
use crate::limits::{Limits, Timer, within};
use crate::log::{Emitter, EventKind};
use crate::message::{ToolResult, ToolUse};
use crate::model::{ModelRequest, ModelResponse, Usage};
use crate::policy::{CallContext, CallKind, Decision, Policy};
use crate::schema::{schema_for, validate};
use crate::tool::{Tool, ToolError, parse_input, to_output};

/// A skill: one action. Downstream projects implement it; override
/// [`Skill::run`] to orchestrate tools and sub-skills.
#[async_trait]
pub trait Skill: Send + Sync {
    /// Skill name: what a caller (or the model) uses. Unique among its siblings.
    fn name(&self) -> &str;
    /// What the skill does, for the model.
    fn description(&self) -> &str;
    /// JSON Schema of the skill's input (default: any object).
    fn input_schema(&self) -> Value {
        json!({"type": "object"})
    }
    /// JSON Schema of the skill's output (default: none, not checked). When
    /// set, the runtime checks each successful result against it: an output
    /// that does not fit is logged as `output_invalid` and the call fails.
    fn output_schema(&self) -> Option<Value> {
        None
    }
    /// The sub-skills this skill may call (its allowlist); names are unique.
    fn skills(&self) -> Vec<&dyn Skill> {
        Vec::new()
    }
    /// If this skill is the root of another agent, that agent's name (see
    /// [`AgentSkill`](crate::AgentSkill)): its calls run in that agent and its
    /// call is logged between `agent_start` and `agent_end`. Default: none.
    fn agent(&self) -> Option<&str> {
        None
    }
    /// The tools this skill may call (its allowlist); names are unique within the skill.
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        Vec::new()
    }
    /// Run the skill. The default calls each tool of [`Skill::tools`] one by one,
    /// in order, with the skill's input (no output piping), and returns all
    /// results together, in tool order: `[{"tool", "is_error", "output"}, …]`.
    /// A denied or failed tool does not stop the others; its error text is its
    /// `output`.
    async fn run(&self, input: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        let mut results = Vec::new();
        for tool in self.tools() {
            let name = tool.spec().name;
            let (is_error, output) = match ctx.call(&name, input.clone()).await {
                Ok(value) => (false, value),
                Err(e) => (true, Value::String(e.to_string())),
            };
            results.push(json!({"tool": name, "is_error": is_error, "output": output}));
        }
        Ok(Value::Array(results))
    }
}

/// State shared by every call of one run: policy, events, limits and the
/// counters that the limits are checked against.
pub(crate) struct RunState<'a> {
    policy: &'a dyn Policy,
    out: &'a Emitter<'a>,
    limits: &'a Limits,
    timer: Option<Timer>,
    steps: AtomicUsize,
    usage: Mutex<Usage>,
    fatal: Mutex<Option<Error>>,
    /// Replay: the log was cut at a call that has no result, so calls end
    /// without one, as in the original run.
    cut: AtomicBool,
    check: Check,
    /// Every call id issued so far: what a skill may cite.
    calls: Mutex<HashSet<String>>,
    /// The models that answered, in order of first reply.
    models: Mutex<Vec<String>>,
}

/// How skill outputs are checked.
#[derive(Default)]
pub(crate) enum Check {
    /// Against each skill's [`Skill::output_schema`].
    #[default]
    Schema,
    /// Replay: the calls whose output was logged as invalid, with the errors.
    Logged(HashMap<String, Vec<String>>),
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl<'a> RunState<'a> {
    pub(crate) fn new(
        policy: &'a dyn Policy,
        out: &'a Emitter<'a>,
        limits: &'a Limits,
        timer: Option<Timer>,
    ) -> Self {
        Self {
            policy,
            out,
            limits,
            timer,
            steps: AtomicUsize::new(0),
            usage: Mutex::new(Usage::default()),
            fatal: Mutex::new(None),
            cut: AtomicBool::new(false),
            check: Check::Schema,
            calls: Mutex::default(),
            models: Mutex::default(),
        }
    }

    /// The models that answered, in order of first reply.
    pub(crate) fn models(&self) -> Vec<String> {
        lock(&self.models).clone()
    }

    /// Check skill outputs as `check` says (replay repeats the logged checks).
    pub(crate) fn with_check(mut self, check: Check) -> Self {
        self.check = check;
        self
    }

    /// Model calls made so far.
    pub(crate) fn steps(&self) -> usize {
        self.steps.load(Ordering::Relaxed)
    }

    pub(crate) fn usage(&self) -> Usage {
        *lock(&self.usage)
    }

    /// End the run with `e`: later calls do not start and the run fails once
    /// the root skill returns. Only the first error is kept.
    fn fail(&self, e: Error) -> ToolError {
        let text = e.to_string();
        lock(&self.fatal).get_or_insert(e);
        ToolError::Failed(text)
    }

    pub(crate) fn take_fatal(&self) -> Option<Error> {
        lock(&self.fatal).take()
    }
}

/// One call of a [`SkillCtx::join`]: a tool or a sub-skill of the skill.
#[derive(Debug, Clone, PartialEq)]
pub enum Call {
    /// A tool, as [`SkillCtx::call`].
    Tool {
        /// Tool name.
        name: String,
        /// Its input.
        input: Value,
    },
    /// A sub-skill, as [`SkillCtx::call_skill`].
    Skill {
        /// Skill name.
        name: String,
        /// Its input.
        input: Value,
    },
}

impl Call {
    /// A call to the tool `name`.
    pub fn tool(name: impl Into<String>, input: Value) -> Self {
        Self::Tool {
            name: name.into(),
            input,
        }
    }

    /// A call to the sub-skill `name`.
    pub fn skill(name: impl Into<String>, input: Value) -> Self {
        Self::Skill {
            name: name.into(),
            input,
        }
    }
}

/// A call's result with the call's id, so a skill can cite it
/// ([`SkillCtx::cite`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Sourced {
    /// The id of the call (`<parent id>.<n>`).
    pub id: String,
    /// Its result.
    pub result: Result<Value, ToolError>,
}

/// The only way a skill reaches its tools, sub-skills and models: allowlist,
/// policy, limits and events all apply.
pub struct SkillCtx<'a> {
    run: &'a RunState<'a>,
    tools: BTreeMap<String, Box<dyn Tool>>,
    skills: BTreeMap<String, &'a dyn Skill>,
    id: String,
    /// The name of the skill this context runs.
    skill: String,
    /// The agent the skill belongs to.
    agent: String,
    next: AtomicUsize,
    /// A citation of an unknown call: the call fails with this.
    miscited: Mutex<Option<String>>,
}

impl<'a> SkillCtx<'a> {
    /// The context of call `id` to `skill` in `agent`: its tools and sub-skills
    /// are the allowlist.
    pub(crate) fn new(
        run: &'a RunState<'a>,
        skill: &'a dyn Skill,
        id: String,
        agent: String,
    ) -> Result<Self> {
        let (tools, skills) = allowlist(skill)?;
        Ok(Self {
            run,
            tools,
            skills,
            id,
            skill: skill.name().to_string(),
            agent,
            next: AtomicUsize::new(0),
            miscited: Mutex::default(),
        })
    }

    /// The id of the call that runs this skill; its own calls are `<id>.<n>`.
    pub fn call_id(&self) -> &str {
        &self.id
    }

    /// The agent this skill runs in: the run's agent, or a sub-agent.
    pub fn agent(&self) -> &str {
        &self.agent
    }

    /// The id of this skill's next call.
    fn next_id(&self) -> String {
        let n = self.next.fetch_add(1, Ordering::Relaxed) + 1;
        format!("{}.{n}", self.id)
    }

    /// Call one of the skill's tools. A tool the skill does not own or a policy
    /// denial gives an error and the tool does not run. If a log sink fails the
    /// run ends: later calls do not start and the run fails once the skill returns.
    pub async fn call(&self, tool: &str, input: Value) -> Result<Value, ToolError> {
        self.call_sourced(tool, input).await.result
    }

    /// [`SkillCtx::call`], with the call's id.
    pub async fn call_sourced(&self, tool: &str, input: Value) -> Sourced {
        let id = self.next_id();
        let result = self.tool_as(id.clone(), tool, input).await;
        Sourced { id, result }
    }

    /// Call one of the skill's sub-skills, with the same governance as a tool
    /// call. The sub-skill gets its own context (id `<this id>.<n>`).
    pub async fn call_skill(&self, name: &str, input: Value) -> Result<Value, ToolError> {
        self.call_skill_sourced(name, input).await.result
    }

    /// [`SkillCtx::call_skill`], with the call's id.
    pub async fn call_skill_sourced(&self, name: &str, input: Value) -> Sourced {
        let id = self.next_id();
        let result = self
            .skill_as(id.clone(), CallKind::Skill, name, input)
            .await;
        Sourced { id, result }
    }

    /// Cite the calls this skill's result rests on, by id (from [`Sourced`],
    /// or a log). Each must be a call made in this run; the citation is logged
    /// as `cited {id, sources}`. An unknown id is an error and fails this call,
    /// even if the skill goes on.
    pub fn cite<S: AsRef<str>>(
        &self,
        sources: impl IntoIterator<Item = S>,
    ) -> Result<(), ToolError> {
        let sources: Vec<String> = sources
            .into_iter()
            .map(|s| s.as_ref().to_string())
            .collect();
        let unknown: Vec<&str> = {
            let calls = lock(&self.run.calls);
            sources
                .iter()
                .filter(|s| !calls.contains(s.as_str()))
                .map(String::as_str)
                .collect()
        };
        if !unknown.is_empty() {
            let text = format!("cited call(s) not in this run: {}", unknown.join(", "));
            lock(&self.miscited).get_or_insert_with(|| text.clone());
            return Err(ToolError::Failed(text));
        }
        let cited = EventKind::Cited {
            id: self.id.clone(),
            sources,
        };
        self.run
            .out
            .emit(self.run.steps(), cited)
            .map_err(|e| self.run.fail(e))
    }

    /// Run several tool and sub-skill calls at once; the results come back in
    /// the order of `calls`. Ids are given in that order too (`<id>.<n>`,
    /// `<id>.<n+1>`, ...) and each call is governed and logged as if made
    /// alone: a denied or failed call does not stop the others. With
    /// [`Limits::max_parallel`] set, at most that many run at once; the rest
    /// start, in order, as running ones finish. The time limit cuts off every
    /// call still running.
    pub async fn join(&self, calls: Vec<Call>) -> Vec<Result<Value, ToolError>> {
        let joined = self.join_sourced(calls).await;
        joined.into_iter().map(|s| s.result).collect()
    }

    /// [`SkillCtx::join`], with each call's id.
    pub async fn join_sourced(&self, calls: Vec<Call>) -> Vec<Sourced> {
        let calls: Vec<_> = calls
            .into_iter()
            .map(|call| {
                let id = self.next_id();
                async move {
                    let result = match call {
                        Call::Tool { name, input } => self.tool_as(id.clone(), &name, input).await,
                        Call::Skill { name, input } => {
                            self.skill_as(id.clone(), CallKind::Skill, &name, input)
                                .await
                        }
                    };
                    Sourced { id, result }
                }
            })
            .collect();
        let most = self.run.limits.max_parallel.unwrap_or(usize::MAX);
        join_bounded(calls, most).await
    }

    /// The governed call `id` to the tool `tool`.
    async fn tool_as(&self, id: String, tool: &str, input: Value) -> Result<Value, ToolError> {
        let tools = &self.tools;
        let declared = tools.contains_key(tool);
        self.issue(
            id,
            tool,
            input,
            declared,
            CallKind::Tool,
            |_, input| async move {
                match tools.get(tool) {
                    Some(t) => t.call(input).await,
                    None => Err(ToolError::Failed("tool not found".into())),
                }
            },
        )
        .await
    }

    /// The governed call `id` (of `kind`) to the sub-skill `name`.
    pub(crate) async fn skill_as(
        &self,
        id: String,
        kind: CallKind,
        name: &str,
        input: Value,
    ) -> Result<Value, ToolError> {
        let found = self.skills.get(name).copied();
        let (run, agent) = (self.run, self.agent.as_str());
        self.issue(
            id,
            name,
            input,
            found.is_some(),
            kind,
            |id, input| async move {
                let Some(skill) = found else {
                    return Err(ToolError::Failed("skill not found".into()));
                };
                run_skill(run, skill, id, input, agent).await
            },
        )
        .await
    }

    /// Replay: re-issue a logged call of `kind` (not a model call) to the
    /// replayed sub-skill `name`.
    pub(crate) async fn replay_call(
        &self,
        kind: CallKind,
        name: &str,
        input: Value,
    ) -> Result<Value, ToolError> {
        self.skill_as(self.next_id(), kind, name, input).await
    }

    /// Ask the model skill `skill` (one of the sub-skills) for one turn. The
    /// request and reply are logged as `model_request` and `model_reply`, the
    /// call to the skill is governed like any other, a step is counted and the
    /// token and time limits are enforced. A reply that asks for tools when the
    /// token limit is passed ends the run.
    pub async fn converse(
        &self,
        skill: &str,
        request: ModelRequest,
    ) -> Result<ModelResponse, ToolError> {
        let run = self.run;
        if lock(&run.fatal).is_some() {
            return Err(ToolError::Failed(ENDING.into()));
        }
        let step = run.steps() + 1;
        if step > run.limits.max_steps {
            return Err(run.fail(Error::StepLimit(run.limits.max_steps)));
        }
        run.steps.store(step, Ordering::Relaxed);
        let input = serde_json::to_value(&request).map_err(|e| ToolError::Failed(e.to_string()))?;
        run.out
            .emit(step, EventKind::ModelRequest { request })
            .map_err(|e| run.fail(e))?;
        let began = Instant::now();
        let value = self
            .skill_as(self.next_id(), CallKind::Model, skill, input)
            .await?;
        let response: ModelResponse = serde_json::from_value(value)
            .map_err(|e| ToolError::Failed(format!("invalid model response: {e}")))?;
        run.out
            .emit(
                step,
                EventKind::ModelReply {
                    response: response.clone(),
                    duration_ms: began.elapsed().as_millis() as u64,
                },
            )
            .map_err(|e| run.fail(e))?;
        // The model that answered: as it says, else the model skill's name.
        let model = response.model.as_deref().unwrap_or(skill);
        let mut models = lock(&run.models);
        if !models.iter().any(|m| m == model) {
            models.push(model.to_string());
        }
        drop(models);
        let used = {
            let mut usage = lock(&run.usage);
            *usage += response.usage;
            usage.total_tokens()
        };
        // Over the token limit: no tool and no model call may start.
        if let Some(limit) = run.limits.max_total_tokens
            && used > limit
            && !response.message.tool_uses().is_empty()
        {
            return Err(run.fail(Error::TokenLimit { used, limit }));
        }
        Ok(response)
    }

    /// Replay: the log ends inside this call. End the run with the error the log
    /// ends with, and let this call and the calls above it end with no result.
    pub(crate) fn cut_replayed(&self, message: &str) {
        self.fail_replayed(message);
        if lock(&self.run.fatal).is_none() {
            self.run.fail(Error::Skill(message.into()));
        }
        self.run.cut.store(true, Ordering::Relaxed);
    }

    /// Replay: if `message` is the text of a limit error this run would raise,
    /// end the run with that typed error (the log holds only the message).
    pub(crate) fn fail_replayed(&self, message: &str) {
        let limits = self.run.limits;
        let used = self.run.usage().total_tokens();
        let typed = [Error::StepLimit(limits.max_steps)]
            .into_iter()
            .chain(
                limits
                    .max_total_tokens
                    .map(|limit| Error::TokenLimit { used, limit }),
            )
            .chain(limits.max_time.map(Error::TimeLimit))
            .find(|e| e.to_string() == message);
        if let Some(e) = typed {
            self.run.fail(e);
        }
    }

    /// One governed call, `id`, to a tool or sub-skill of this skill.
    async fn issue<F, Fut>(
        &self,
        id: String,
        name: &str,
        input: Value,
        declared: bool,
        kind: CallKind,
        run: F,
    ) -> Result<Value, ToolError>
    where
        F: FnOnce(String, Value) -> Fut,
        Fut: Future<Output = Result<Value, ToolError>>,
    {
        // After a failure that ends the run, nothing more may start.
        if lock(&self.run.fatal).is_some() {
            return Err(ToolError::Failed(ENDING.into()));
        }
        lock(&self.run.calls).insert(id.clone());
        let call = ToolUse {
            id: id.clone(),
            name: name.into(),
            input,
        };
        let cx = CallContext {
            call: &call,
            kind,
            caller: Some(&self.skill),
            parent: Some(&self.id),
            depth: id.matches('.').count(),
            agent: &self.agent,
        };
        let result = govern(self.run, declared, &cx, |input| run(id, input)).await;
        match result {
            Ok(r) if r.is_error => Err(ToolError::Failed(
                r.content
                    .as_str()
                    .map_or_else(|| r.content.to_string(), String::from),
            )),
            Ok(r) => Ok(r.content),
            Err(e) => Err(self.run.fail(e)),
        }
    }
}

/// Poll `futures` together, at most `most` at once (the next starts, in order,
/// when one finishes); their outputs in the order given. Needs no async runtime.
async fn join_bounded<F: Future>(futures: Vec<F>, most: usize) -> Vec<F::Output> {
    let mut futures: Vec<Option<Pin<Box<F>>>> =
        futures.into_iter().map(|f| Some(Box::pin(f))).collect();
    let mut outputs: Vec<Option<F::Output>> = futures.iter().map(|_| None).collect();
    let (mut started, mut running) = (0, Vec::new());
    std::future::poll_fn(|cx| {
        loop {
            while running.len() < most.max(1) && started < futures.len() {
                running.push(started);
                started += 1;
            }
            let before = running.len();
            running.retain(|&i| {
                let Some(future) = futures[i].as_mut() else {
                    return false;
                };
                match future.as_mut().poll(cx) {
                    Poll::Ready(output) => {
                        outputs[i] = Some(output);
                        futures[i] = None;
                        false
                    }
                    Poll::Pending => true,
                }
            });
            if running.is_empty() && started == futures.len() {
                return Poll::Ready(());
            }
            // Nothing finished: wait to be woken. Else start the next ones.
            if running.len() == before {
                return Poll::Pending;
            }
        }
    })
    .await;
    outputs.into_iter().flatten().collect()
}

/// Run `skill` as call `id` in its own context, then check its output.
/// A skill that is another agent's root ([`Skill::agent`]) runs as that agent:
/// `agent_start` and `agent_end` events surround it.
pub(crate) async fn run_skill<'a>(
    run: &'a RunState<'a>,
    skill: &'a dyn Skill,
    id: String,
    input: Value,
    agent: &str,
) -> Result<Value, ToolError> {
    let sub = skill.agent();
    let agent = sub.unwrap_or(agent).to_string();
    let ctx = SkillCtx::new(run, skill, id, agent).map_err(|e| run.fail(e))?;
    if let Some(agent) = sub {
        let start = EventKind::AgentStart {
            id: ctx.id.clone(),
            agent: agent.into(),
        };
        run.out.emit(run.steps(), start).map_err(|e| run.fail(e))?;
    }
    let value = skill
        .run(input, &ctx)
        .await
        .and_then(|value| match lock(&ctx.miscited).take() {
            Some(text) => Err(ToolError::Failed(text)),
            None => Ok(value),
        });
    if sub.is_some() && !run.cut.load(Ordering::Relaxed) {
        let end = EventKind::AgentEnd { id: ctx.id.clone() };
        run.out.emit(run.steps(), end).map_err(|e| run.fail(e))?;
    }
    let value = value?;
    let errors = match &run.check {
        Check::Schema => skill
            .output_schema()
            .map(|schema| validate(&schema, &value))
            .unwrap_or_default(),
        Check::Logged(invalid) => invalid.get(&ctx.id).cloned().unwrap_or_default(),
    };
    if errors.is_empty() {
        return Ok(value);
    }
    let text = format!("invalid output: {}", errors.join("; "));
    run.out
        .emit(
            run.steps(),
            EventKind::OutputInvalid {
                id: ctx.id.clone(),
                errors,
            },
        )
        .map_err(|e| run.fail(e))?;
    Err(ToolError::Failed(text))
}

type Allowlist<'a> = (
    BTreeMap<String, Box<dyn Tool>>,
    BTreeMap<String, &'a dyn Skill>,
);

/// A skill's tools and sub-skills by name; names must be unique.
fn allowlist(skill: &dyn Skill) -> Result<Allowlist<'_>> {
    let mut tools = BTreeMap::new();
    for tool in skill.tools() {
        let name = tool.spec().name;
        if tools.insert(name.clone(), tool).is_some() {
            return Err(Error::DuplicateTool(format!("{}/{name}", skill.name())));
        }
    }
    let mut skills = BTreeMap::new();
    for sub in skill.skills() {
        if skills.insert(sub.name().to_string(), sub).is_some() {
            return Err(Error::DuplicateTool(format!(
                "{}/{}",
                skill.name(),
                sub.name()
            )));
        }
    }
    Ok((tools, skills))
}

/// Check the names in a whole skill tree before the run starts.
pub(crate) fn check_tree(skill: &dyn Skill) -> Result<()> {
    let (_, skills) = allowlist(skill)?;
    skills.values().try_for_each(|s| check_tree(*s))
}

const ENDING: &str = "the run is ending";

/// One governed call, for the root skill, sub-skills and tools alike: log the
/// call, check the allowlist (`declared`; the policy is not asked about
/// anything else) and the policy (an error is a denial), then run it.
/// A denied call does not run and the caller gets an error result
/// `denied: <reason>`. If `tool_started` cannot be recorded the call does not
/// run. The deadline cuts off the policy check and the call.
pub(crate) async fn govern<Fut>(
    state: &RunState<'_>,
    declared: bool,
    cx: &CallContext<'_>,
    run: impl FnOnce(Value) -> Fut,
) -> Result<ToolResult>
where
    Fut: Future<Output = Result<Value, ToolError>>,
{
    let call = cx.call;
    let scope = if cx.parent.is_some() {
        "skill"
    } else {
        "agent"
    };
    let out = state.out;
    let timer = state.timer.as_ref();
    let step = || state.steps();
    out.emit(
        step(),
        EventKind::ToolCall {
            id: call.id.clone(),
            name: call.name.clone(),
            input: call.input.clone(),
            parent: cx.parent.map(String::from),
            kind: cx.kind,
        },
    )?;
    let decision = within(timer, async {
        if !declared {
            return Decision::Deny(format!("`{}` is not declared by the {scope}", call.name));
        }
        state
            .policy
            .check(cx)
            .await
            .unwrap_or_else(|e| Decision::Deny(format!("policy error: {e}")))
    })
    .await?;
    match decision {
        Decision::Deny(reason) => {
            out.emit(
                step(),
                EventKind::Denied {
                    id: call.id.clone(),
                    reason: reason.clone(),
                },
            )?;
            Ok(ToolResult::error(&call.id, format!("denied: {reason}")))
        }
        Decision::Allow => {
            out.emit(
                step(),
                EventKind::Allowed {
                    id: call.id.clone(),
                },
            )?;
            // If this cannot be recorded, the call must not run.
            out.emit(
                step(),
                EventKind::ToolStarted {
                    id: call.id.clone(),
                },
            )?;
            let began = Instant::now();
            let outcome = within(timer, run(call.input.clone())).await?;
            if state.cut.load(Ordering::Relaxed) {
                // Replay of a log that was cut here: no result, as then.
                return Err(lock(&state.fatal)
                    .take()
                    .unwrap_or_else(|| Error::Replay("the log is cut here".into())));
            }
            let result = match outcome {
                Ok(value) => ToolResult::success(&call.id, value),
                Err(e) => ToolResult::error(&call.id, e.to_string()),
            };
            out.emit(
                step(),
                EventKind::ToolResult {
                    id: call.id.clone(),
                    output: result.content.clone(),
                    is_error: result.is_error,
                    duration_ms: began.elapsed().as_millis() as u64,
                },
            )?;
            Ok(result)
        }
    }
}

/// A boxed, sendable future: what a [`skill_fn`] closure returns.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// A [`Skill`] made from an async closure of typed arguments: see [`skill_fn`].
pub struct FnSkill<A, O, F> {
    name: String,
    description: String,
    f: F,
    tools: Vec<Arc<dyn Tool>>,
    skills: Vec<Box<dyn Skill>>,
    types: PhantomData<fn(A) -> O>,
}

/// A typed skill without the macro: `f` gets the skill's context and its
/// arguments as one deserializable struct `A` (its JSON Schema is the input
/// schema) and returns a future (`Box::pin(async move { .. })`) of a
/// serializable `O` (its JSON Schema is the output schema, checked by the
/// runtime). Add what it may call with [`FnSkill::tool`] and [`FnSkill::skill`].
///
/// ```
/// use marlene::{Skill, ToolError, skill_fn, tool_fn};
/// use schemars::JsonSchema;
/// use serde::Deserialize;
/// use serde_json::json;
///
/// #[derive(Deserialize, JsonSchema)]
/// struct Topic { topic: String }
///
/// let echo = tool_fn("echo", "Echo", |t: Topic| async move { Ok::<_, ToolError>(t.topic) });
/// let research = skill_fn("research", "Research a topic", |ctx, t: Topic| {
///     Box::pin(async move { ctx.call("echo", json!({"topic": t.topic})).await })
/// })
/// .tool(echo);
/// assert_eq!(research.tools().len(), 1);
/// ```
pub fn skill_fn<A, O, F>(
    name: impl Into<String>,
    description: impl Into<String>,
    f: F,
) -> FnSkill<A, O, F>
where
    A: DeserializeOwned + JsonSchema + Send,
    O: Serialize + JsonSchema,
    F: for<'c, 'd> Fn(&'c SkillCtx<'d>, A) -> BoxFuture<'c, Result<O, ToolError>> + Send + Sync,
{
    FnSkill {
        name: name.into(),
        description: description.into(),
        f,
        tools: Vec::new(),
        skills: Vec::new(),
        types: PhantomData,
    }
}

impl<A, O, F> FnSkill<A, O, F> {
    /// Add a tool the skill may call.
    pub fn tool(mut self, tool: impl Tool + 'static) -> Self {
        self.tools.push(Arc::new(tool));
        self
    }

    /// Add a sub-skill the skill may call.
    pub fn skill(mut self, skill: impl Skill + 'static) -> Self {
        self.skills.push(Box::new(skill));
        self
    }
}

#[async_trait]
impl<A, O, F> Skill for FnSkill<A, O, F>
where
    A: DeserializeOwned + JsonSchema + Send,
    O: Serialize + JsonSchema,
    F: for<'c, 'd> Fn(&'c SkillCtx<'d>, A) -> BoxFuture<'c, Result<O, ToolError>> + Send + Sync,
{
    fn name(&self) -> &str {
        &self.name
    }
    fn description(&self) -> &str {
        &self.description
    }
    fn input_schema(&self) -> Value {
        schema_for::<A>()
    }
    fn output_schema(&self) -> Option<Value> {
        Some(schema_for::<O>())
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        self.tools
            .iter()
            .map(|t| Box::new(t.clone()) as Box<dyn Tool>)
            .collect()
    }
    fn skills(&self) -> Vec<&dyn Skill> {
        self.skills.iter().map(|s| s.as_ref()).collect()
    }
    async fn run(&self, input: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        let args = parse_input(input)?;
        to_output((self.f)(ctx, args).await?)
    }
}

// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Skills: everything an agent does. A skill is Rust code that orchestrates
//! tools and other skills, and reaches them only through a [`SkillCtx`].
//!
//! An agent is a name plus one root skill. Calling a model, calling another
//! agent and running a task are all skills; the core knows no model beyond the
//! provider interface ([`crate::Model`]). Inside [`Skill::run`], every call goes
//! through the context: [`SkillCtx::call`] (the skill's own tools),
//! [`SkillCtx::call_skill`] (its sub-skills) and [`SkillCtx::converse`] (a model
//! skill). The skill's allowlist, the [`Policy`], the limits and the events apply
//! to each. Each call has its own id (`<parent id>.<n>`, the root is `1`) and its
//! `tool_call` event names the parent call.

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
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
use crate::policy::{Decision, Policy};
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
        }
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

/// The only way a skill reaches its tools, sub-skills and models: allowlist,
/// policy, limits and events all apply.
pub struct SkillCtx<'a> {
    run: &'a RunState<'a>,
    tools: BTreeMap<String, Box<dyn Tool>>,
    skills: BTreeMap<String, &'a dyn Skill>,
    id: String,
    next: AtomicUsize,
}

impl<'a> SkillCtx<'a> {
    /// The context of call `id` to `skill`: its tools and sub-skills are the allowlist.
    pub(crate) fn new(run: &'a RunState<'a>, skill: &'a dyn Skill, id: String) -> Result<Self> {
        let (tools, skills) = allowlist(skill)?;
        Ok(Self {
            run,
            tools,
            skills,
            id,
            next: AtomicUsize::new(0),
        })
    }

    /// The id of the call that runs this skill; its own calls are `<id>.<n>`.
    pub fn call_id(&self) -> &str {
        &self.id
    }

    /// Call one of the skill's tools. A tool the skill does not own or a policy
    /// denial gives an error and the tool does not run. If a log sink fails the
    /// run ends: later calls do not start and the run fails once the skill returns.
    pub async fn call(&self, tool: &str, input: Value) -> Result<Value, ToolError> {
        let tools = &self.tools;
        self.issue(
            tool,
            input,
            tools.contains_key(tool),
            "skill",
            |_, input| async move {
                match tools.get(tool) {
                    Some(t) => t.call(input).await,
                    None => Err(ToolError::Failed("tool not found".into())),
                }
            },
        )
        .await
    }

    /// Call one of the skill's sub-skills, with the same governance as a tool
    /// call. The sub-skill gets its own context (id `<this id>.<n>`).
    pub async fn call_skill(&self, name: &str, input: Value) -> Result<Value, ToolError> {
        let found = self.skills.get(name).copied();
        let run = self.run;
        self.issue(
            name,
            input,
            found.is_some(),
            "skill",
            |id, input| async move {
                let Some(skill) = found else {
                    return Err(ToolError::Failed("skill not found".into()));
                };
                run_skill(run, skill, id, input).await
            },
        )
        .await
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
        let value = self.call_skill(skill, input).await?;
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

    /// One governed call to a tool or sub-skill of this skill.
    async fn issue<F, Fut>(
        &self,
        name: &str,
        input: Value,
        declared: bool,
        scope: &str,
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
        let n = self.next.fetch_add(1, Ordering::Relaxed) + 1;
        let id = format!("{}.{n}", self.id);
        let call = ToolUse {
            id: id.clone(),
            name: name.into(),
            input,
        };
        let result = govern(self.run, declared, scope, Some(&self.id), &call, |input| {
            run(id, input)
        })
        .await;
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

/// Run `skill` as call `id` in its own context, then check its output.
pub(crate) async fn run_skill<'a>(
    run: &'a RunState<'a>,
    skill: &'a dyn Skill,
    id: String,
    input: Value,
) -> Result<Value, ToolError> {
    let ctx = SkillCtx::new(run, skill, id).map_err(|e| run.fail(e))?;
    let value = skill.run(input, &ctx).await?;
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
    scope: &str,
    parent: Option<&str>,
    call: &ToolUse,
    run: impl FnOnce(Value) -> Fut,
) -> Result<ToolResult>
where
    Fut: Future<Output = Result<Value, ToolError>>,
{
    let out = state.out;
    let timer = state.timer.as_ref();
    let step = || state.steps();
    out.emit(
        step(),
        EventKind::ToolCall {
            id: call.id.clone(),
            name: call.name.clone(),
            input: call.input.clone(),
            parent: parent.map(String::from),
        },
    )?;
    let decision = within(timer, async {
        if !declared {
            return Decision::Deny(format!("`{}` is not declared by the {scope}", call.name));
        }
        state
            .policy
            .check(call)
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

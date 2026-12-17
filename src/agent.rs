// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! The [`Agent`] trait and the run loop.

use async_trait::async_trait;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::disclosure::Disclosure;
use crate::error::{Error, Result};
use crate::limits::{Limits, Timer};
use crate::log::{Emitter, EventKind, LogSink};
use crate::manifest::Manifest;
use crate::message::ToolUse;
use crate::model::Usage;
use crate::policy::{CallContext, CallKind, Policy};
use crate::skill::{Check, RunState, Skill, SkillCtx, check_tree, govern, run_skill};
use crate::tool::{Tool, ToolError};

/// An agent: a name and one root skill. Everything it does, calling a model,
/// calling another agent, running a task, is a skill below the root.
/// Downstream projects implement it.
pub trait Agent: Send + Sync {
    /// Agent name.
    fn name(&self) -> &str;
    /// The root skill. [`run`] calls it with `{"input": <text>}`. To use this
    /// agent inside another, give the other [`Agent::as_skill`].
    fn skill(&self) -> Box<dyn Skill>;

    /// This agent as a sub-skill of another agent: see [`AgentSkill`].
    fn as_skill(&self) -> AgentSkill
    where
        Self: Sized,
    {
        AgentSkill::new(self)
    }
}

/// Another agent as a sub-skill: one agent calls another like any skill, with
/// the agent's name. It is the agent's root skill (same description, schemas,
/// tools and sub-skills), and runs as that agent: its call is logged between
/// `agent_start` and `agent_end`, and the [`Policy`] sees the sub-agent's name
/// ([`CallContext::agent`]) for every call inside it. Limits stay those of the
/// whole run.
pub struct AgentSkill {
    name: String,
    root: Box<dyn Skill>,
}

impl AgentSkill {
    /// `agent` as a skill named after it.
    pub fn new(agent: &dyn Agent) -> Self {
        Self {
            name: agent.name().to_string(),
            root: agent.skill(),
        }
    }
}

#[async_trait]
impl Skill for AgentSkill {
    fn name(&self) -> &str {
        &self.name
    }
    fn description(&self) -> &str {
        self.root.description()
    }
    fn input_schema(&self) -> Value {
        self.root.input_schema()
    }
    fn output_schema(&self) -> Option<Value> {
        self.root.output_schema()
    }
    fn agent(&self) -> Option<&str> {
        Some(&self.name)
    }
    fn skills(&self) -> Vec<&dyn Skill> {
        self.root.skills()
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        self.root.tools()
    }
    async fn run(&self, input: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        self.root.run(input, ctx).await
    }
}

/// The outcome of a finished run.
#[derive(Debug, Clone, PartialEq)]
pub struct RunResult {
    /// The root skill's result, as it returned it.
    pub output: Value,
    /// Model calls made.
    pub steps: usize,
    /// Token usage summed over all steps.
    pub usage: Usage,
    /// How the output was made: run, agent, models, log hash.
    pub disclosure: Disclosure,
}

impl RunResult {
    /// The output as text: a string as it is, any other value as JSON.
    pub fn text(&self) -> String {
        match &self.output {
            Value::String(text) => text.clone(),
            other => other.to_string(),
        }
    }

    /// A copy without what differs between a run and its replay: the run id
    /// and the log hash (which covers the run id).
    pub fn normalized(&self) -> Self {
        let mut r = self.clone();
        r.disclosure.run_id.clear();
        r.disclosure.log_hash.clear();
        r
    }

    /// The output as a `T`; [`Error::Output`] if it does not fit.
    pub fn parse<T: DeserializeOwned>(&self) -> Result<T> {
        T::deserialize(&self.output).map_err(|e| {
            Error::Output(format!(
                "the output does not fit `{}`: {e}",
                std::any::type_name::<T>()
            ))
        })
    }
}

/// Run `agent` on `input`: call its root skill (id `1`) with `{"input": input}`.
/// Every call below it is governed: only tools and sub-skills a skill declares
/// can run, and `policy` is asked before each call. Every step goes to `sinks`.
/// The output is the root skill's result ([`RunResult::text`],
/// [`RunResult::parse`]).
/// Fails with [`Error::StepLimit`] if the run needs more than `limits.max_steps`
/// model calls ([`SkillCtx::converse`](crate::SkillCtx::converse)), and with
/// [`Error::TokenLimit`] or [`Error::TimeLimit`] when those limits are hit (see
/// [`Limits`]); [`Error::Skill`] if the root skill fails or is denied.
pub async fn run(
    agent: &dyn Agent,
    input: &str,
    policy: &dyn Policy,
    sinks: &[&dyn LogSink],
    limits: &Limits,
) -> Result<RunResult> {
    run_with(agent, input, policy, &Emitter::new(sinks), limits).await
}

/// Like [`run`], with an [`Emitter`] you made: give it a build id
/// ([`Emitter::with_build`]) and a profile ([`Emitter::with_profile`]) for the
/// run's manifest.
pub async fn run_with(
    agent: &dyn Agent,
    input: &str,
    policy: &dyn Policy,
    out: &Emitter<'_>,
    limits: &Limits,
) -> Result<RunResult> {
    run_clocked(agent, input, policy, out, limits, Mode::default()).await
}

/// How a run is made: live, or a replay.
pub(crate) struct Mode {
    /// Enforce the time limit (replay, which must not depend on the clock,
    /// still logs the limits it was given).
    pub(crate) clock: bool,
    /// How skill outputs are checked.
    pub(crate) check: Check,
    /// Replay: the logged manifest, logged again as it was.
    pub(crate) manifest: Option<Manifest>,
}

impl Default for Mode {
    fn default() -> Self {
        Self {
            clock: true,
            check: Check::Schema,
            manifest: None,
        }
    }
}

/// [`run_with`] in a [`Mode`]. The run's events: `manifest`, `profile` (if the
/// emitter has one), `start`, the calls, then `end` or `error`.
pub(crate) async fn run_clocked(
    agent: &dyn Agent,
    input: &str,
    policy: &dyn Policy,
    out: &Emitter<'_>,
    limits: &Limits,
    mode: Mode,
) -> Result<RunResult> {
    limits.validate()?;
    let skill = agent.skill();
    let profile = out.profile();
    let manifest = mode.manifest.unwrap_or_else(|| {
        Manifest::new(
            agent,
            skill.as_ref(),
            policy.name(),
            limits,
            profile.map(|(_, settings)| settings),
            out.build(),
        )
    });
    out.emit(0, EventKind::Manifest(Box::new(manifest)))?;
    if let Some((name, settings)) = profile {
        let (name, settings) = (name.clone(), settings.clone());
        out.emit(0, EventKind::Profile { name, settings })?;
    }
    out.emit(
        0,
        EventKind::Start {
            agent: agent.name().into(),
            input: input.into(),
            limits: limits.clone(),
        },
    )?;
    let (clock, check) = (mode.clock, mode.check);
    match run_root(agent, skill, input, policy, out, limits, clock, check).await {
        Ok(mut r) => {
            out.emit(
                0,
                EventKind::End {
                    output: r.output.clone(),
                    steps: r.steps,
                    usage: r.usage,
                },
            )?;
            r.disclosure.log_hash = out.head();
            Ok(r)
        }
        Err(e) => {
            let _ = out.emit(
                0,
                EventKind::Error {
                    message: e.to_string(),
                },
            );
            Err(e)
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_root(
    agent: &dyn Agent,
    skill: Box<dyn Skill>,
    input: &str,
    policy: &dyn Policy,
    out: &Emitter<'_>,
    limits: &Limits,
    clock: bool,
    check: Check,
) -> Result<RunResult> {
    check_tree(skill.as_ref())?;
    // One deadline for the whole run; the timer thread ends when the state drops.
    let timer = limits
        .max_time
        .filter(|_| clock)
        .map(Timer::start)
        .transpose()?;
    let state = RunState::new(policy, out, limits, timer).with_check(check);
    let call = ToolUse {
        id: ROOT_ID.into(),
        name: skill.name().into(),
        input: json!({ "input": input }),
    };
    let cx = CallContext {
        call: &call,
        kind: CallKind::Skill,
        caller: None,
        parent: None,
        depth: 0,
        agent: agent.name(),
    };
    let result = govern(&state, true, &cx, |input| {
        run_skill(&state, skill.as_ref(), ROOT_ID.into(), input, agent.name())
    })
    .await;
    // A failure that ends the run (a limit, a failed log sink) comes first.
    if let Some(e) = state.take_fatal() {
        return Err(e);
    }
    let result = result?;
    if result.is_error {
        return Err(Error::Skill(
            result
                .content
                .as_str()
                .map_or_else(|| result.content.to_string(), String::from),
        ));
    }
    Ok(RunResult {
        output: result.content,
        steps: state.steps(),
        usage: state.usage(),
        disclosure: Disclosure {
            ai_generated: true,
            run_id: out.run_id().into(),
            agent: agent.name().into(),
            models: state.models(),
            // The head of the chain, once the `end` event is logged.
            log_hash: String::new(),
            marlene: env!("CARGO_PKG_VERSION").into(),
        },
    })
}

/// The id of the root skill call.
const ROOT_ID: &str = "1";

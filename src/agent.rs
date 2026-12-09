// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! The [`Agent`] trait and the run loop.

use serde_json::{Value, json};

use crate::error::{Error, Result};
use crate::limits::{Limits, Timer};
use crate::log::{Emitter, EventKind, LogSink};
use crate::message::ToolUse;
use crate::model::Usage;
use crate::policy::Policy;
use crate::skill::{RunState, Skill, SkillCtx, check_tree, govern};

/// An agent: a name and one root skill. Everything it does, calling a model,
/// calling another agent, running a task, is a skill below the root.
/// Downstream projects implement it.
pub trait Agent: Send + Sync {
    /// Agent name.
    fn name(&self) -> &str;
    /// The root skill. [`run`] calls it with `{"input": <text>}`. To use this
    /// agent inside another, list its root skill among the other's sub-skills.
    fn skill(&self) -> Box<dyn Skill>;
}

/// The outcome of a finished run.
#[derive(Debug, Clone, PartialEq)]
pub struct RunResult {
    /// The root skill's result (its text if a string, else its JSON).
    pub output: String,
    /// Model calls made.
    pub steps: usize,
    /// Token usage summed over all steps.
    pub usage: Usage,
}

/// Run `agent` on `input`: call its root skill (id `1`) with `{"input": input}`.
/// Every call below it is governed: only tools and sub-skills a skill declares
/// can run, and `policy` is asked before each call. Every step goes to `sinks`.
/// The output is the root skill's result (its text if a string, else its JSON).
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

/// Like [`run`], with an [`Emitter`] you made, so events emitted before the run
/// (such as the profile) share its `run_id` and `seq`.
pub async fn run_with(
    agent: &dyn Agent,
    input: &str,
    policy: &dyn Policy,
    out: &Emitter<'_>,
    limits: &Limits,
) -> Result<RunResult> {
    run_clocked(agent, input, policy, out, limits, true).await
}

/// [`run_with`], optionally without enforcing the time limit (replay, which
/// must not depend on the clock, still logs the limits it was given).
pub(crate) async fn run_clocked(
    agent: &dyn Agent,
    input: &str,
    policy: &dyn Policy,
    out: &Emitter<'_>,
    limits: &Limits,
    clock: bool,
) -> Result<RunResult> {
    limits.validate()?;
    out.emit(
        0,
        EventKind::Start {
            agent: agent.name().into(),
            input: input.into(),
            limits: limits.clone(),
        },
    )?;
    match run_root(agent, input, policy, out, limits, clock).await {
        Ok(r) => {
            out.emit(
                0,
                EventKind::End {
                    output: r.output.clone(),
                    steps: r.steps,
                    usage: r.usage,
                },
            )?;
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

async fn run_root(
    agent: &dyn Agent,
    input: &str,
    policy: &dyn Policy,
    out: &Emitter<'_>,
    limits: &Limits,
    clock: bool,
) -> Result<RunResult> {
    let skill = agent.skill();
    check_tree(skill.as_ref())?;
    // One deadline for the whole run; the timer thread ends when the state drops.
    let timer = limits
        .max_time
        .filter(|_| clock)
        .map(Timer::start)
        .transpose()?;
    let state = RunState::new(policy, out, limits, timer);
    let ctx = SkillCtx::new(&state, skill.as_ref(), ROOT_ID.into())?;
    let call = ToolUse {
        id: ROOT_ID.into(),
        name: skill.name().into(),
        input: json!({ "input": input }),
    };
    let result = govern(&state, true, "agent", None, &call, |input| {
        skill.run(input, &ctx)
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
    let output = match result.content {
        Value::String(text) => text,
        other => other.to_string(),
    };
    Ok(RunResult {
        output,
        steps: state.steps(),
        usage: state.usage(),
    })
}

/// The id of the root skill call.
const ROOT_ID: &str = "1";

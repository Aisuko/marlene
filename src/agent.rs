// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! The [`Agent`] trait and the run loop.

use std::collections::BTreeMap;
use std::time::Instant;

use crate::error::{Error, Result};
use crate::limits::{Limits, Timer, within};
use crate::log::{Emitter, EventKind, LogSink};
use crate::message::ToolUse;
use crate::message::{ContentBlock, Message, Role, ToolResult};
use crate::model::{InferenceConfig, Model, ModelRequest, Usage};
use crate::policy::{Decision, Policy};
use crate::skill::Skill;
use crate::tool::Tool;

/// An agent: name, instructions, skills and (for the CLI) its models.
/// Downstream projects implement it.
pub trait Agent: Send + Sync {
    /// Agent name.
    fn name(&self) -> &str;
    /// System instructions.
    fn instructions(&self) -> &str;
    /// Skills (may be empty).
    fn skills(&self) -> Vec<Box<dyn Skill>>;
    /// Build the model a profile asks for: `name` is the profile's `[model] provider` and
    /// `settings` are its other `[model]` keys. An agent may define one or several models.
    /// Not needed for [`run`], which takes the model as an argument; the CLI calls it.
    /// The default defines none, so the profile's choice is an error.
    fn model(&self, name: &str, settings: &toml::Table) -> Result<Box<dyn Model>> {
        let _ = settings;
        Err(Error::Config(format!(
            "agent `{}` defines no model `{name}`",
            self.name()
        )))
    }
}

/// The outcome of a finished run.
#[derive(Debug, Clone, PartialEq)]
pub struct RunResult {
    /// The model's final text.
    pub output: String,
    /// Model calls made.
    pub steps: usize,
    /// Token usage summed over all steps.
    pub usage: Usage,
}

/// Run `agent` on `input`: call the model, run the tools it picks, repeat.
/// Only tools the agent declares can run, and `policy` is asked before each
/// call. Every step goes to `sinks`. Fails with [`Error::StepLimit`] if it needs more
/// than `limits.max_steps` model calls, and with [`Error::TokenLimit`] or
/// [`Error::TimeLimit`] when those limits are hit (see [`Limits`]).
pub async fn run(
    agent: &dyn Agent,
    input: &str,
    model: &dyn Model,
    policy: &dyn Policy,
    sinks: &[&dyn LogSink],
    limits: &Limits,
) -> Result<RunResult> {
    run_with(agent, input, model, policy, &Emitter::new(sinks), limits).await
}

/// Like [`run`], with an [`Emitter`] you made, so events emitted before the run
/// (such as the profile) share its `run_id` and `seq`.
pub async fn run_with(
    agent: &dyn Agent,
    input: &str,
    model: &dyn Model,
    policy: &dyn Policy,
    out: &Emitter<'_>,
    limits: &Limits,
) -> Result<RunResult> {
    run_clocked(agent, input, model, policy, out, limits, true).await
}

/// [`run_with`], optionally without enforcing the time limit (replay, which
/// must not depend on the clock, still logs the limits it was given).
pub(crate) async fn run_clocked(
    agent: &dyn Agent,
    input: &str,
    model: &dyn Model,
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
    match run_loop(agent, input, model, policy, out, limits, clock).await {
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

/// The allowlist first (the policy is not asked about an undeclared tool), then
/// the policy; a policy error is a denial.
async fn authorize(
    tools: &BTreeMap<String, Box<dyn Tool>>,
    policy: &dyn Policy,
    call: &ToolUse,
) -> Decision {
    if !tools.contains_key(&call.name) {
        return Decision::Deny(format!("tool `{}` is not declared by the agent", call.name));
    }
    policy
        .check(call)
        .await
        .unwrap_or_else(|e| Decision::Deny(format!("policy error: {e}")))
}

fn millis(since: Instant) -> u64 {
    since.elapsed().as_millis() as u64
}

async fn run_loop(
    agent: &dyn Agent,
    input: &str,
    model: &dyn Model,
    policy: &dyn Policy,
    out: &Emitter<'_>,
    limits: &Limits,
    clock: bool,
) -> Result<RunResult> {
    let mut tools: BTreeMap<String, Box<dyn Tool>> = BTreeMap::new();
    for tool in agent.skills().iter().flat_map(|s| s.tools()) {
        let name = tool.spec().name;
        if tools.insert(name.clone(), tool).is_some() {
            return Err(Error::DuplicateTool(name));
        }
    }
    let specs: Vec<_> = tools.values().map(|t| t.spec()).collect();
    let mut messages = vec![Message::user(input)];
    let mut usage = Usage::default();

    // One deadline for the whole run; the timer thread ends when `timer` drops.
    let timer = limits
        .max_time
        .filter(|_| clock)
        .map(Timer::start)
        .transpose()?;
    let timer = timer.as_ref();
    for step in 1..=limits.max_steps {
        let request = ModelRequest {
            system: agent.instructions().to_string(),
            messages: messages.clone(),
            tools: specs.clone(),
            config: InferenceConfig::default(),
        };
        out.emit(
            step,
            EventKind::ModelRequest {
                request: request.clone(),
            },
        )?;
        let began = Instant::now();
        let response = within(timer, model.converse(request)).await??;
        out.emit(
            step,
            EventKind::ModelReply {
                response: response.clone(),
                duration_ms: millis(began),
            },
        )?;
        usage += response.usage;
        let calls: Vec<_> = response.message.tool_uses().into_iter().cloned().collect();
        if calls.is_empty() {
            return Ok(RunResult {
                output: response.message.text(),
                steps: step,
                usage,
            });
        }
        // Over the token limit: no more tools and no more model calls.
        if let Some(limit) = limits.max_total_tokens
            && usage.total_tokens() > limit
        {
            return Err(Error::TokenLimit {
                used: usage.total_tokens(),
                limit,
            });
        }
        messages.push(response.message);
        let mut results = Vec::new();
        for call in calls {
            out.emit(
                step,
                EventKind::ToolCall {
                    id: call.id.clone(),
                    name: call.name.clone(),
                    input: call.input.clone(),
                },
            )?;
            let result = match within(timer, authorize(&tools, policy, &call)).await? {
                Decision::Deny(reason) => {
                    out.emit(
                        step,
                        EventKind::Denied {
                            id: call.id.clone(),
                            reason: reason.clone(),
                        },
                    )?;
                    ToolResult::error(&call.id, format!("denied: {reason}"))
                }
                Decision::Allow => {
                    let tool = &tools[&call.name];
                    out.emit(
                        step,
                        EventKind::Allowed {
                            id: call.id.clone(),
                        },
                    )?;
                    // If this cannot be recorded, the tool must not run.
                    out.emit(
                        step,
                        EventKind::ToolStarted {
                            id: call.id.clone(),
                        },
                    )?;
                    let began = Instant::now();
                    let result = match within(timer, tool.call(call.input)).await? {
                        Ok(value) => ToolResult::success(&call.id, value),
                        Err(e) => ToolResult::error(&call.id, e.to_string()),
                    };
                    out.emit(
                        step,
                        EventKind::ToolResult {
                            id: call.id,
                            output: result.content.clone(),
                            is_error: result.is_error,
                            duration_ms: millis(began),
                        },
                    )?;
                    result
                }
            };
            results.push(ContentBlock::ToolResult(result));
        }
        messages.push(Message {
            role: Role::User,
            content: results,
        });
    }
    Err(Error::StepLimit(limits.max_steps))
}

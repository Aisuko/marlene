// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! The [`Agent`] trait and the run loop.

use std::collections::BTreeMap;
use std::time::Instant;

use crate::error::{Error, Result};
use crate::limits::{Limits, Timer, within};
use crate::log::{Emitter, EventKind, LogSink};
use crate::message::{ContentBlock, Message, Role};
use crate::model::{InferenceConfig, Model, ModelRequest, Usage};
use crate::policy::Policy;
use crate::skill::{Skill, SkillCtx, govern};
use crate::tool::{Tool, ToolError, ToolSpec};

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

/// One skill's tools by name: its allowlist.
type Tools = BTreeMap<String, Box<dyn Tool>>;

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
    let skills = agent.skills();
    let mut entries: BTreeMap<String, (&dyn Skill, Tools)> = BTreeMap::new();
    for skill in &skills {
        let mut tools = Tools::new();
        for tool in skill.tools() {
            let name = tool.spec().name;
            if tools.insert(name.clone(), tool).is_some() {
                return Err(Error::DuplicateTool(format!("{}/{name}", skill.name())));
            }
        }
        if entries
            .insert(skill.name().to_string(), (skill.as_ref(), tools))
            .is_some()
        {
            return Err(Error::DuplicateTool(skill.name().to_string()));
        }
    }
    // The model sees skills, not tools.
    let specs: Vec<_> = entries
        .values()
        .map(|(s, _)| ToolSpec {
            name: s.name().to_string(),
            description: s.description().to_string(),
            input_schema: s.input_schema(),
        })
        .collect();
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
            let entry = entries.get(&call.name);
            let ctx = entry.map(|(_, tools)| SkillCtx::new(tools, policy, out, step, &call.id));
            let result = govern(
                out,
                step,
                policy,
                timer,
                entry.is_some(),
                "agent",
                None,
                &call,
                |input| async {
                    match (entry, &ctx) {
                        (Some((skill, _)), Some(ctx)) => skill.run(input, ctx).await,
                        _ => Err(ToolError::Failed("skill not found".into())),
                    }
                },
            )
            .await;
            // A failed log sink inside the skill ends the run.
            if let Some(e) = ctx.as_ref().and_then(SkillCtx::take_fatal) {
                return Err(e);
            }
            results.push(ContentBlock::ToolResult(result?));
        }
        messages.push(Message {
            role: Role::User,
            content: results,
        });
    }
    Err(Error::StepLimit(limits.max_steps))
}

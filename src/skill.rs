// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Skills: the actions the model sees. A skill is Rust code that orchestrates
//! tools, and reaches them only through a [`SkillCtx`].
//!
//! The model is shown skills (name, description, input schema), never tools.
//! When it calls a skill, the runtime checks the agent's allowlist and the
//! [`Policy`], then runs [`Skill::run`]. Inside, every tool call goes through
//! [`SkillCtx::call`]: the skill's own tools only, the policy asked again, the
//! limits and the events the same as for any call. Each inner call has its own
//! id (`<skill call id>.<n>`) and its `tool_call` event names the skill call as
//! `parent`.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::error::{Error, Result};
use crate::limits::{Timer, within};
use crate::log::{Emitter, EventKind};
use crate::message::{ToolResult, ToolUse};
use crate::policy::{Decision, Policy};
use crate::tool::{Tool, ToolError};

/// A skill: one action for the model, built from tools. Downstream projects
/// implement it; override [`Skill::run`] to orchestrate the tools.
#[async_trait]
pub trait Skill: Send + Sync {
    /// Skill name: what the model calls. Unique within an agent.
    fn name(&self) -> &str;
    /// What the skill does, for the model.
    fn description(&self) -> &str;
    /// JSON Schema of the skill's input (default: any object).
    fn input_schema(&self) -> Value {
        json!({"type": "object"})
    }
    /// The tools this skill may call; names are unique within the skill.
    fn tools(&self) -> Vec<Box<dyn Tool>>;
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

/// The only way a skill reaches its tools: allowlist (the skill's own tools),
/// policy, limits and events all apply.
pub struct SkillCtx<'a> {
    tools: &'a BTreeMap<String, Box<dyn Tool>>,
    policy: &'a dyn Policy,
    out: &'a Emitter<'a>,
    step: usize,
    parent: &'a str,
    next: AtomicUsize,
    fatal: Mutex<Option<Error>>,
}

impl<'a> SkillCtx<'a> {
    pub(crate) fn new(
        tools: &'a BTreeMap<String, Box<dyn Tool>>,
        policy: &'a dyn Policy,
        out: &'a Emitter<'a>,
        step: usize,
        parent: &'a str,
    ) -> Self {
        Self {
            tools,
            policy,
            out,
            step,
            parent,
            next: AtomicUsize::new(0),
            fatal: Mutex::new(None),
        }
    }

    /// The id of the call that runs this skill; its tool calls are `<id>.<n>`.
    pub fn call_id(&self) -> &str {
        self.parent
    }

    /// Call one of the skill's tools. A tool the skill does not own or a policy
    /// denial gives an error and the tool does not run. If a log sink fails the
    /// run ends: later calls do not start and the run fails once the skill returns.
    pub async fn call(&self, tool: &str, input: Value) -> Result<Value, ToolError> {
        // After a log failure the run is ending: nothing more may start.
        if self
            .fatal
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
        {
            return Err(ToolError::Failed("the run is ending: log error".into()));
        }
        let n = self.next.fetch_add(1, Ordering::Relaxed) + 1;
        let call = ToolUse {
            id: format!("{}.{n}", self.parent),
            name: tool.into(),
            input,
        };
        let tools = self.tools;
        let result = govern(
            self.out,
            self.step,
            self.policy,
            None,
            tools.contains_key(tool),
            "skill",
            Some(self.parent),
            &call,
            |input| async move {
                match tools.get(tool) {
                    Some(t) => t.call(input).await,
                    None => Err(ToolError::Failed("tool not found".into())),
                }
            },
        )
        .await;
        match result {
            Ok(r) if r.is_error => Err(ToolError::Failed(
                r.content
                    .as_str()
                    .map_or_else(|| r.content.to_string(), String::from),
            )),
            Ok(r) => Ok(r.content),
            Err(e) => {
                let text = e.to_string();
                self.fatal
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_or_insert(e);
                Err(ToolError::Failed(text))
            }
        }
    }

    /// The error that must end the run (a failed log sink), if any.
    pub(crate) fn take_fatal(&self) -> Option<Error> {
        self.fatal.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

/// One governed call, for the model's skill calls and a skill's tool calls
/// alike: log the call, check the allowlist (`declared`, the policy is not asked
/// about anything else) and the policy (an error is a denial), then run it.
/// A denied call does not run and the caller gets an error result
/// `denied: <reason>`. If `tool_started` cannot be recorded the call does not
/// run. `timer` cuts off the policy check and the call at the deadline.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn govern<Fut>(
    out: &Emitter<'_>,
    step: usize,
    policy: &dyn Policy,
    timer: Option<&Timer>,
    declared: bool,
    scope: &str,
    parent: Option<&str>,
    call: &ToolUse,
    run: impl FnOnce(Value) -> Fut,
) -> Result<ToolResult>
where
    Fut: Future<Output = Result<Value, ToolError>>,
{
    out.emit(
        step,
        EventKind::ToolCall {
            id: call.id.clone(),
            name: call.name.clone(),
            input: call.input.clone(),
            parent: parent.map(String::from),
        },
    )?;
    let decision = within(timer, async {
        if !declared {
            return Decision::Deny(format!(
                "tool `{}` is not declared by the {scope}",
                call.name
            ));
        }
        policy
            .check(call)
            .await
            .unwrap_or_else(|e| Decision::Deny(format!("policy error: {e}")))
    })
    .await?;
    match decision {
        Decision::Deny(reason) => {
            out.emit(
                step,
                EventKind::Denied {
                    id: call.id.clone(),
                    reason: reason.clone(),
                },
            )?;
            Ok(ToolResult::error(&call.id, format!("denied: {reason}")))
        }
        Decision::Allow => {
            out.emit(
                step,
                EventKind::Allowed {
                    id: call.id.clone(),
                },
            )?;
            // If this cannot be recorded, the call must not run.
            out.emit(
                step,
                EventKind::ToolStarted {
                    id: call.id.clone(),
                },
            )?;
            let began = Instant::now();
            let result = match within(timer, run(call.input.clone())).await? {
                Ok(value) => ToolResult::success(&call.id, value),
                Err(e) => ToolResult::error(&call.id, e.to_string()),
            };
            out.emit(
                step,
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

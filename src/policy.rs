// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Governance: the policy that decides, before each tool call, whether it may run.
//!
//! The runtime first checks the allowlist (only tools the agent declares can
//! run; the policy is not asked about anything else), then asks the [`Policy`]
//! with a [`CallContext`]: the call, its kind, who makes it, how deep and in
//! which agent. A policy error counts as a denial. Every decision is logged.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::message::ToolUse;

/// What kind of call a policy is asked about. In logs (the `operation` of a
/// `tool_call`) the names follow the OpenTelemetry GenAI operation names where
/// one fits: `execute_tool`, `chat`; a skill call is `invoke_skill`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CallKind {
    /// A tool of the calling skill ([`SkillCtx::call`](crate::SkillCtx::call)).
    #[serde(rename = "execute_tool")]
    Tool,
    /// A sub-skill, the root skill or another agent ([`SkillCtx::call_skill`](crate::SkillCtx::call_skill)).
    #[default]
    #[serde(rename = "invoke_skill")]
    Skill,
    /// A model skill, for one model turn ([`SkillCtx::converse`](crate::SkillCtx::converse)).
    #[serde(rename = "chat")]
    Model,
}

/// Everything a [`Policy`] knows about a proposed call.
#[derive(Debug, Clone, Copy)]
pub struct CallContext<'a> {
    /// The call: id, tool or skill name, input.
    pub call: &'a ToolUse,
    /// Tool, skill or model call.
    pub kind: CallKind,
    /// The name of the skill making the call; `None` for the root call.
    pub caller: Option<&'a str>,
    /// The id of the calling skill's call; `None` for the root call.
    pub parent: Option<&'a str>,
    /// How deep the call is: 0 for the root call, 1 for its calls, and so on.
    pub depth: usize,
    /// The agent the call belongs to: the run's agent, or a sub-agent
    /// ([`AgentSkill`](crate::AgentSkill)) for the calls inside it.
    pub agent: &'a str,
}

/// What a [`Policy`] decided about one tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    /// The call may run.
    Allow,
    /// The call must not run; the reason is logged and sent to the model.
    Deny(String),
}

/// A policy could not decide. The runtime treats this as a denial.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct PolicyError(pub String);

/// Decides whether a proposed call may run. Implemented by the project and
/// passed to [`run`](crate::run) explicitly; there is no default.
#[async_trait]
pub trait Policy: Send + Sync {
    /// Decide about `cx.call`. Only calls to tools and skills the calling
    /// skill declares get here.
    async fn check(&self, cx: &CallContext<'_>) -> Result<Decision, PolicyError>;

    /// The policy's name in the run manifest (default: its type name).
    fn name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }
}

/// Allows every call to a tool the agent declares (the allowlist still applies).
/// You must pick it explicitly.
#[derive(Debug, Clone, Copy, Default)]
pub struct AllowDeclared;

#[async_trait]
impl Policy for AllowDeclared {
    async fn check(&self, _: &CallContext<'_>) -> Result<Decision, PolicyError> {
        Ok(Decision::Allow)
    }
}

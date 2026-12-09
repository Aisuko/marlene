// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Governance: the policy that decides, before each tool call, whether it may run.
//!
//! The runtime first checks the allowlist (only tools the agent declares can
//! run; the policy is not asked about anything else), then asks the [`Policy`].
//! A policy error counts as a denial. Every decision is logged.

use async_trait::async_trait;

use crate::message::ToolUse;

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

/// Decides whether a proposed tool call may run. Implemented by the project and
/// passed to [`run`](crate::run) explicitly; there is no default.
#[async_trait]
pub trait Policy: Send + Sync {
    /// Decide about `call`. Only calls to tools the agent declares get here.
    async fn check(&self, call: &ToolUse) -> Result<Decision, PolicyError>;
}

/// Allows every call to a tool the agent declares (the allowlist still applies).
/// You must pick it explicitly.
#[derive(Debug, Clone, Copy, Default)]
pub struct AllowDeclared;

#[async_trait]
impl Policy for AllowDeclared {
    async fn check(&self, _: &ToolUse) -> Result<Decision, PolicyError> {
        Ok(Decision::Allow)
    }
}

// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Errors that stop a run.

/// Errors from running an agent. Tool failures are not errors here: they go
/// back to the model as error results.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The root skill failed or was denied (text of its error).
    #[error("{0}")]
    Skill(String),
    /// Two tools, or two sub-skills, of one skill share a name.
    #[error("duplicate tool name: {0}")]
    DuplicateTool(String),
    /// An MCP server could not be started, reached or listed (feature `mcp`).
    #[error("mcp error: {0}")]
    Mcp(String),
    /// A bad profile or command line.
    #[error("{0}")]
    Config(String),
    /// A log sink or log file failed.
    #[error("log error: {0}")]
    Log(String),
    /// The run's output does not fit the type asked for ([`crate::RunResult::parse`]).
    #[error("output error: {0}")]
    Output(String),
    /// A log's hash chain is broken (`marlene verify`).
    #[error("verify failed: {0}")]
    Verify(String),
    /// A replay did not match its log.
    #[error("replay error: {0}")]
    Replay(String),
    /// The model still wanted tools after the step limit.
    #[error("no final answer within {0} steps")]
    StepLimit(usize),
    /// The run used more tokens than `max_total_tokens` and the model still wanted tools.
    #[error("token limit exceeded: {used} tokens used, limit {limit}")]
    TokenLimit {
        /// Tokens used so far.
        used: u64,
        /// The limit.
        limit: u64,
    },
    /// The run was still going at the deadline.
    #[error("time limit of {0:?} reached")]
    TimeLimit(std::time::Duration),
}

/// Shorthand for `Result<T, marlene::Error>`.
pub type Result<T, E = Error> = std::result::Result<T, E>;

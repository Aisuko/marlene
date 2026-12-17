// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! # marlene
//!
//! A small Rust runtime for AI agents. An [`Agent`] is a name plus one root
//! [`Skill`]. Everything an agent does is a skill: calling a model, calling
//! another agent, running a task. A skill is Rust code that orchestrates [`Tool`]s
//! and sub-skills through a governed [`SkillCtx`]; the core knows no model beyond
//! the provider interface ([`Model`]). [`LlmLoop`] is the prebuilt skill that holds
//! the model loop. [`run`] calls the root skill; every call below it is checked
//! against the skill's allowlist and the [`Policy`], counted against the
//! [`Limits`] and logged to [`LogSink`]s (live print, JSONL), and a log can be
//! [`replay()`]ed offline. With the `mcp` feature, tools of an MCP server are
//! ordinary [`Tool`]s (`mcp` module). [`cli::main`] makes your agent a binary with
//! `run`, `show` and `replay` commands; a [`Profile`] carries free-form
//! `[skill.<name>]` settings your `build` function reads.
//!
//! Tools and skills are Rust functions: `#[marlene::tool]` and
//! `#[marlene::skill]` (feature `macros`, on by default) make an async function
//! a [`Tool`] or a [`Skill`], with JSON Schemas generated from its argument and
//! return types; [`tool_fn`] and [`skill_fn`] do the same without the macros.
//! A skill's output is checked against its output schema, and the run's output
//! is JSON ([`RunResult::parse`] reads it as your type). A skill can run calls
//! in parallel ([`SkillCtx::join`]), call another agent ([`AgentSkill`]), and
//! the [`Policy`] decides each call with its [`CallContext`] (kind, caller,
//! depth, agent).
//!
//! The log is evidence: events are hash-chained ([`verify`]), every run starts
//! with a [`Manifest`] of what ran, a skill can cite the calls its answer rests
//! on ([`SkillCtx::cite`]), and [`MemorySink`] / [`ChannelSink`] hand the
//! events to a wrapper. The output says what it is: [`RunResult::disclosure`]
//! ([`Disclosure`]: AI generated, run, agent, models, log hash), and
//! [`report()`] turns a log into a Markdown summary.
//!
//! ```
//! # #[cfg(feature = "macros")] {
//! use marlene::mock::{self, MockModel, ModelSkill};
//! use marlene::{Agent, AllowDeclared, Limits, LlmLoop, Skill, SkillCtx, ToolError, run};
//! use serde_json::json;
//!
//! /// Add two numbers.
//! #[marlene::tool]
//! async fn add(a: i64, b: i64) -> Result<i64, ToolError> {
//!     Ok(a + b)
//! }
//!
//! /// Arithmetic: the sum of `a` and `b`.
//! #[marlene::skill(tools(add))]
//! async fn maths(ctx: &SkillCtx<'_>, a: i64, b: i64) -> Result<i64, ToolError> {
//!     let sum = ctx.call("add", json!({"a": a, "b": b})).await?;
//!     Ok(sum.as_i64().unwrap_or_default())
//! }
//!
//! // The agent: a name and a root skill. Here the root is a model loop over a
//! // (mock) model skill and `maths`.
//! struct Calc(MockModel);
//! impl Agent for Calc {
//!     fn name(&self) -> &str { "calc" }
//!     fn skill(&self) -> Box<dyn Skill> {
//!         Box::new(
//!             LlmLoop::new("calc", "Use skills for arithmetic.", "model")
//!                 .skill(ModelSkill::new("model", self.0.clone()))
//!                 .skill(maths),
//!         )
//!     }
//! }
//!
//! # tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(async {
//! let model = MockModel::new([
//!     mock::tool_use("1", "maths", json!({"a": 2, "b": 3})),
//!     mock::text("2 + 3 = 5"),
//! ]);
//! let result = run(&Calc(model), "2 + 3?", &AllowDeclared, &[], &Limits::steps(10)).await.unwrap();
//! assert_eq!(result.text(), "2 + 3 = 5");
//! assert_eq!(result.steps, 2);
//! # });
//! # }
//! ```

#![warn(missing_docs)]

// The macros name `::marlene`; this lets them work inside the crate too.
extern crate self as marlene;

pub mod agent;
pub mod chain;
pub mod cli;
pub mod disclosure;
pub mod error;
pub mod limits;
pub mod llm_loop;
pub mod log;
pub mod manifest;
#[cfg(feature = "mcp")]
pub mod mcp;
pub mod message;
pub mod mock;
pub mod model;
pub mod policy;
pub mod profile;
pub mod replay;
pub mod report;
pub mod schema;
pub mod skill;
pub mod tool;

pub use agent::{Agent, AgentSkill, RunResult, run, run_with};
pub use chain::{Broken, verify};
pub use disclosure::Disclosure;
pub use error::{Error, Result};
pub use limits::Limits;
pub use llm_loop::LlmLoop;
pub use log::{
    ChannelSink, Emitter, Event, EventKind, JsonlSink, LogSink, MemorySink, PrintSink, format_log,
    read_log, read_log_partial, unknown_outcomes,
};
pub use manifest::{Manifest, SkillInfo};
pub use message::{ContentBlock, Message, Role, ToolResult, ToolUse};
pub use model::{
    InferenceConfig, Model, ModelError, ModelRequest, ModelResponse, StopReason, Usage,
};
pub use policy::{AllowDeclared, CallContext, CallKind, Decision, Policy, PolicyError};
pub use profile::Profile;
pub use replay::replay;
pub use report::report;
pub use skill::{BoxFuture, Call, FnSkill, Skill, SkillCtx, Sourced, skill_fn};
pub use tool::{FnTool, Tool, ToolError, ToolSpec, tool_fn};

/// `#[marlene::tool]` and `#[marlene::skill]`: async functions as tools and
/// skills (feature `macros`, on by default). See [`marlene_macros`].
#[cfg(feature = "macros")]
pub use marlene_macros::{skill, tool};

/// The `schemars` version marlene uses, for `#[derive(JsonSchema)]` on
/// argument and output types.
pub use schemars;

#[doc(hidden)]
pub mod __private {
    //! What the macros expand to. Not a stable API.
    pub use crate::schema::schema_for;
    pub use crate::tool::{parse_input, to_output};
    pub use async_trait::async_trait;
    pub use schemars;
    pub use serde;
    pub use serde_json::Value;
    pub use std::sync::LazyLock;
}

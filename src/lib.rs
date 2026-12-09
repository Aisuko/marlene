// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! # marlene
//!
//! A small Rust runtime for AI agents. Implement [`Agent`] with [`Skill`]s
//! and [`Tool`]s. The model sees skills (one skill = one action); a skill runs
//! its tools through a governed [`SkillCtx`] (by default one by one, in order).
//! [`run`] drives the loop: call the [`Model`], run the skills
//! it picks (if the [`Policy`] allows, for the skill and for each tool call it makes),
//! repeat until it answers or the step limit
//! is hit. With the `mcp` feature, tools of an MCP server are ordinary [`Tool`]s (`mcp` module). Every step goes
//! to [`LogSink`]s (live print, JSONL) and a log can be [`replay()`]ed offline.
//! [`cli::main`] makes your agent a binary with `run`, `show` and `replay` commands and launch flags; a [`Profile`] picks one of the models the agent defines ([`Agent::model`]).
//!
//! ```
//! use async_trait::async_trait;
//! use marlene::mock::{self, MockModel};
//! use marlene::{Agent, AllowDeclared, Limits, Skill, Tool, ToolError, ToolSpec, run};
//! use serde_json::{Value, json};
//!
//! struct Add;
//! #[async_trait]
//! impl Tool for Add {
//!     fn spec(&self) -> ToolSpec {
//!         ToolSpec {
//!             name: "add".into(),
//!             description: "Add two numbers".into(),
//!             input_schema: json!({"type": "object"}),
//!         }
//!     }
//!     async fn call(&self, input: Value) -> Result<Value, ToolError> {
//!         Ok(json!(input["a"].as_i64().unwrap_or(0) + input["b"].as_i64().unwrap_or(0)))
//!     }
//! }
//! struct Maths;
//! impl Skill for Maths {
//!     fn name(&self) -> &str { "maths" }
//!     fn description(&self) -> &str { "Arithmetic" }
//!     fn tools(&self) -> Vec<Box<dyn Tool>> { vec![Box::new(Add)] }
//! }
//! struct Calc;
//! impl Agent for Calc {
//!     fn name(&self) -> &str { "calc" }
//!     fn instructions(&self) -> &str { "Use tools for arithmetic." }
//!     fn skills(&self) -> Vec<Box<dyn Skill>> { vec![Box::new(Maths)] }
//! }
//!
//! # tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(async {
//! let model = MockModel::new([
//!     mock::tool_use("1", "maths", json!({"a": 2, "b": 3})),
//!     mock::text("2 + 3 = 5"),
//! ]);
//! let result = run(&Calc, "2 + 3?", &model, &AllowDeclared, &[], &Limits::steps(10)).await.unwrap();
//! assert_eq!(result.output, "2 + 3 = 5");
//! assert_eq!(result.steps, 2);
//! # });
//! ```

#![warn(missing_docs)]

pub mod agent;
pub mod cli;
pub mod error;
pub mod limits;
pub mod log;
#[cfg(feature = "mcp")]
pub mod mcp;
pub mod message;
pub mod mock;
pub mod model;
pub mod policy;
pub mod profile;
pub mod replay;
pub mod skill;
pub mod tool;

pub use agent::{Agent, RunResult, run, run_with};
pub use error::{Error, Result};
pub use limits::Limits;
pub use log::{
    Emitter, Event, EventKind, JsonlSink, LogSink, PrintSink, format_log, read_log,
    read_log_partial, unknown_outcomes,
};
pub use message::{ContentBlock, Message, Role, ToolResult, ToolUse};
pub use model::{
    InferenceConfig, Model, ModelError, ModelRequest, ModelResponse, StopReason, Usage,
};
pub use policy::{AllowDeclared, Decision, Policy, PolicyError};
pub use profile::Profile;
pub use replay::replay;
pub use skill::{Skill, SkillCtx};
pub use tool::{Tool, ToolError, ToolSpec};

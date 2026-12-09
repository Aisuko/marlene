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
//! ```
//! use async_trait::async_trait;
//! use marlene::mock::{self, MockModel, ModelSkill};
//! use marlene::{Agent, AllowDeclared, Limits, LlmLoop, Skill, Tool, ToolError, ToolSpec, run};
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
//! // A skill the model can call; by default it runs its tools one by one.
//! struct Maths;
//! impl Skill for Maths {
//!     fn name(&self) -> &str { "maths" }
//!     fn description(&self) -> &str { "Arithmetic" }
//!     fn tools(&self) -> Vec<Box<dyn Tool>> { vec![Box::new(Add)] }
//! }
//! // The agent: a name and a root skill. Here the root is a model loop over a
//! // (mock) model skill and `Maths`.
//! struct Calc(MockModel);
//! impl Agent for Calc {
//!     fn name(&self) -> &str { "calc" }
//!     fn skill(&self) -> Box<dyn Skill> {
//!         Box::new(
//!             LlmLoop::new("calc", "Use skills for arithmetic.", "model")
//!                 .skill(ModelSkill::new("model", self.0.clone()))
//!                 .skill(Maths),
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
//! assert_eq!(result.output, "2 + 3 = 5");
//! assert_eq!(result.steps, 2);
//! # });
//! ```

#![warn(missing_docs)]

pub mod agent;
pub mod cli;
pub mod error;
pub mod limits;
pub mod llm_loop;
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
pub use llm_loop::LlmLoop;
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

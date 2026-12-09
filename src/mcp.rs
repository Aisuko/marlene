// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! MCP client (feature `mcp`): the tools of an MCP server as ordinary [`Tool`]s.
//!
//! Client only, over the official `rmcp` crate; stdio is the first transport
//! ([`stdio`]). Each server tool becomes a [`Tool`], so it belongs to a
//! [`Skill`](crate::Skill) like any other and the same governance applies: the
//! skill's allowlist, the [`Policy`](crate::Policy), the limits and the events.
//!
//! Connecting is async and [`Agent::skills`](crate::Agent::skills) is not, so
//! connect first, then build the agent with the tools:
//!
//! ```no_run
//! # async fn demo() -> marlene::Result<()> {
//! let client = marlene::mcp::stdio("my-mcp-server", &["--stdio"]).await?;
//! let tools = client.tools().await?; // Vec<McpTool>: each is a `Tool`; give them to a Skill
//! # let _ = tools; Ok(()) }
//! ```

use std::sync::Arc;

use async_trait::async_trait;
use rmcp::ServiceExt;
use rmcp::model::{CallToolRequestParams, ContentBlock};
use rmcp::service::{RoleClient, RunningService};
use rmcp::transport::{IntoTransport, TokioChildProcess};
use serde_json::Value;

use crate::error::{Error, Result};
use crate::tool::{Tool, ToolError, ToolSpec};

type Running = RunningService<RoleClient, ()>;

/// A connection to one MCP server. Dropping the last [`Tool`] and the client
/// ends the connection (a child process is stopped).
#[derive(Clone)]
pub struct McpClient(Arc<Running>);

fn mcp(what: &str, e: impl std::fmt::Display) -> Error {
    Error::Mcp(format!("{what}: {e}"))
}

/// Start `command` with `args` as an MCP server over stdio and connect to it.
pub async fn stdio(command: &str, args: &[&str]) -> Result<McpClient> {
    let mut cmd = tokio::process::Command::new(command);
    cmd.args(args);
    let transport = TokioChildProcess::new(cmd).map_err(|e| mcp("cannot start the server", e))?;
    McpClient::connect(transport).await
}

impl McpClient {
    /// Connect over any `rmcp` client transport (used by [`stdio`]; also handy
    /// for tests with an in-process server).
    pub async fn connect<T, E, A>(transport: T) -> Result<Self>
    where
        T: IntoTransport<RoleClient, E, A>,
        E: std::error::Error + Send + Sync + 'static,
    {
        let running = ().serve(transport).await.map_err(|e| mcp("cannot connect", e))?;
        Ok(Self(Arc::new(running)))
    }

    /// The server's tools, each as a [`Tool`] (name, description and input
    /// schema from the server). Put them in a [`Skill`](crate::Skill).
    pub async fn tools(&self) -> Result<Vec<McpTool>> {
        let listed = self
            .0
            .peer()
            .list_all_tools()
            .await
            .map_err(|e| mcp("cannot list tools", e))?;
        Ok(listed
            .into_iter()
            .map(|t| {
                let spec = ToolSpec {
                    name: t.name.to_string(),
                    description: t.description.as_deref().unwrap_or_default().to_string(),
                    input_schema: Value::Object((*t.input_schema).clone()),
                };
                McpTool {
                    client: self.clone(),
                    spec,
                }
            })
            .collect())
    }
}

/// One tool of an MCP server. Cloning is cheap (the connection is shared), so a
/// [`Skill`](crate::Skill) can keep these and hand out a clone from `tools()`.
#[derive(Clone)]
pub struct McpTool {
    client: McpClient,
    spec: ToolSpec,
}

#[async_trait]
impl Tool for McpTool {
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    async fn call(&self, input: Value) -> Result<Value, ToolError> {
        let arguments = match input {
            Value::Object(map) => Some(map),
            Value::Null => None,
            other => {
                return Err(ToolError::InvalidInput(format!(
                    "MCP tool input must be a JSON object, got {other}"
                )));
            }
        };
        let mut params = CallToolRequestParams::new(self.spec.name.clone());
        params.arguments = arguments;
        let result = self
            .client
            .0
            .peer()
            .call_tool(params)
            .await
            .map_err(|e| ToolError::Failed(format!("MCP call failed: {e}")))?;
        let output = match result.structured_content {
            Some(value) => value,
            None => text_of(&result.content),
        };
        match result.is_error {
            Some(true) => Err(ToolError::Failed(match &output {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })),
            _ => Ok(output),
        }
    }
}

/// Text blocks joined by newlines (a single block gives a plain string); if
/// there is any other kind of block, the blocks as JSON.
fn text_of(content: &[ContentBlock]) -> Value {
    let texts: Option<Vec<&str>> = content
        .iter()
        .map(|c| c.as_text().map(|t| t.text.as_str()))
        .collect();
    match texts {
        Some(texts) => Value::String(texts.join("\n")),
        None => serde_json::to_value(content).unwrap_or(Value::Null),
    }
}

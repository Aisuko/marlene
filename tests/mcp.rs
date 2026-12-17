// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! An MCP tool against an in-process mock server (no network, no process),
//! through the skill's allowlist and the policy.
#![cfg(feature = "mcp")]
// rmcp's model types are `#[non_exhaustive]`: they can only be filled in field by field.
#![allow(clippy::field_reassign_with_default)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use marlene::mcp::{McpClient, McpTool};
use marlene::mock::{self, MockModel};
use marlene::{
    CallContext, Decision, Error, Event, EventKind, Limits, LogSink, Policy, PolicyError, Skill,
    Tool, ToolError,
};
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ErrorData,
    ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig,
};
use rmcp::service::RequestContext;
use rmcp::{RoleServer, ServerHandler, ServiceExt};
mod common;
use common::run;
use serde_json::{Value, json};

/// A server with `echo` (returns its input as text) and `explode` (an error result).
#[derive(Clone, Default)]
struct Server(Arc<AtomicUsize>);

impl ServerHandler for Server {
    fn get_info(&self) -> ServerConfig {
        let mut info = ServerConfig::default();
        info.capabilities = ServerCapabilities::builder().enable_tools().build();
        info
    }

    async fn list_tools(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        let schema = |v: Value| Arc::new(v.as_object().cloned().expect("object"));
        let tool = |name: &'static str, desc: &'static str| {
            rmcp::model::Tool::new(name, desc, schema(json!({"type": "object"})))
        };
        let mut listed = ListToolsResult::default();
        listed.tools = vec![tool("echo", "Echo"), tool("explode", "Always fails")];
        Ok(listed)
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        self.0.fetch_add(1, Ordering::SeqCst);
        let args = Value::Object(request.arguments.unwrap_or_default());
        Ok(CallToolResponse::Complete(match &*request.name {
            "echo" => CallToolResult::success(vec![ContentBlock::text(args.to_string())]),
            _ => CallToolResult::error(vec![ContentBlock::text("kaboom")]),
        }))
    }
}

async fn connect(server: Server) -> McpClient {
    let (s, c) = tokio::io::duplex(8192);
    tokio::spawn(async move {
        if let Ok(running) = server.serve(s).await {
            let _ = running.waiting().await;
        }
    });
    McpClient::connect(c).await.expect("connect")
}

/// One skill whose default `run` calls every MCP tool with the skill's input.
struct Remote(Vec<McpTool>);

impl Skill for Remote {
    fn name(&self) -> &str {
        "remote"
    }
    fn description(&self) -> &str {
        "MCP tools"
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        self.0.iter().cloned().map(|t| Box::new(t) as _).collect()
    }
}

struct Bot(Vec<McpTool>);

impl common::Pack for Bot {
    fn name(&self) -> &str {
        "bot"
    }
    fn instructions(&self) -> &str {
        "x"
    }
    fn skills(&self) -> Vec<Box<dyn Skill>> {
        vec![Box::new(Remote(self.0.clone()))]
    }
}

/// Denies the named tool, counts checks.
struct Rule(&'static str, AtomicUsize);

#[async_trait]
impl Policy for Rule {
    async fn check(&self, cx: &CallContext<'_>) -> Result<Decision, PolicyError> {
        let call = cx.call;
        self.1.fetch_add(1, Ordering::SeqCst);
        Ok(match call.name == self.0 {
            true => Decision::Deny("no mcp".into()),
            false => Decision::Allow,
        })
    }
}

#[derive(Default)]
struct Collect(Mutex<Vec<Event>>);

impl LogSink for Collect {
    fn record(&self, event: &Event) -> std::io::Result<()> {
        self.0.lock().expect("lock").push(event.clone());
        Ok(())
    }
}

fn model() -> MockModel {
    MockModel::new([
        mock::tool_use("1", "remote", json!({"q": 1})),
        mock::text("done"),
    ])
}

#[tokio::test]
async fn mcp_tools_list_with_their_specs() {
    let client = connect(Server::default()).await;
    let specs: Vec<_> = client
        .tools()
        .await
        .expect("tools")
        .iter()
        .map(|t| (t.spec().name, t.spec().description))
        .collect();
    assert_eq!(
        specs,
        [
            ("echo".to_string(), "Echo".to_string()),
            ("explode".to_string(), "Always fails".to_string())
        ]
    );
}

#[tokio::test]
async fn an_mcp_tool_runs_through_the_policy_and_is_logged() {
    let server = Server::default();
    let client = connect(server.clone()).await;
    let (bot, model, log) = (
        Bot(client.tools().await.expect("tools")),
        model(),
        Collect::default(),
    );
    let policy = Rule("none", AtomicUsize::new(0));
    run(&bot, "go", &model, &policy, &[&log], &Limits::steps(5))
        .await
        .expect("run");
    assert_eq!(
        policy.1.load(Ordering::SeqCst),
        6,
        "root, two model calls, the skill and two MCP tools"
    );
    assert_eq!(server.0.load(Ordering::SeqCst), 2);
    let message = model.last_request().expect("request").messages.pop();
    let result = serde_json::to_value(message.expect("message").tool_results()[0]).expect("json");
    assert_eq!(
        result["content"],
        json!([
            {"tool": "echo", "is_error": false, "output": "{\"q\":1}"},
            {"tool": "explode", "is_error": true, "output": "kaboom"},
        ])
    );
    let parents: Vec<_> = log
        .0
        .lock()
        .expect("lock")
        .iter()
        .filter_map(|e| match &e.kind {
            EventKind::ToolCall {
                id, parent, name, ..
            } if name == "echo" => Some((id.clone(), parent.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(parents, [("1.2.1".to_string(), Some("1.2".to_string()))]);
}

#[tokio::test]
async fn a_denied_mcp_tool_never_reaches_the_server() {
    let server = Server::default();
    let client = connect(server.clone()).await;
    let (bot, model) = (Bot(client.tools().await.expect("tools")), model());
    let policy = Rule("echo", AtomicUsize::new(0));
    run(&bot, "go", &model, &policy, &[], &Limits::steps(5))
        .await
        .expect("run");
    assert_eq!(
        server.0.load(Ordering::SeqCst),
        1,
        "only `explode` was sent"
    );
    let message = model.last_request().expect("request").messages.pop();
    let result = serde_json::to_value(message.expect("message").tool_results()[0]).expect("json");
    assert_eq!(result["content"][0]["output"], "denied: no mcp");
}

#[tokio::test]
async fn bad_input_and_a_missing_server_are_errors() {
    let client = connect(Server::default()).await;
    let tools = client.tools().await.expect("tools");
    let error = tools[0].call(json!([1])).await.expect_err("array input");
    assert!(matches!(error, ToolError::InvalidInput(_)), "{error}");
    assert_eq!(
        tools[0].call(Value::Null).await.expect("null ok"),
        json!("{}")
    );
    let error = marlene::mcp::stdio("/nonexistent/marlene-mcp-server", &[])
        .await
        .err()
        .expect("cannot start");
    assert!(matches!(error, Error::Mcp(_)), "{error}");
}

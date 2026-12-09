// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! The run loop, driven by `MockModel`.

use async_trait::async_trait;
use marlene::mock::{self, MockModel};
use marlene::{
    Agent, AllowDeclared, Error, Limits, ModelError, Skill, SkillCtx, Tool, ToolError, ToolSpec,
    run,
};
use serde_json::{Value, json};

struct Named(&'static str, bool);

#[async_trait]
impl Tool for Named {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.0.into(),
            description: "test tool".into(),
            input_schema: json!({"type": "object"}),
        }
    }
    async fn call(&self, input: Value) -> Result<Value, ToolError> {
        if self.1 {
            Err(ToolError::Failed("boom".into()))
        } else {
            Ok(json!({"echo": input}))
        }
    }
}

/// A skill named after its one tool; it passes the model's input straight through.
struct Bag(&'static str, bool);

#[async_trait]
impl Skill for Bag {
    fn name(&self) -> &str {
        self.0
    }
    fn description(&self) -> &str {
        "test skill"
    }
    async fn run(&self, input: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        ctx.call(self.0, input).await
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        vec![Box::new(Named(self.0, self.1))]
    }
}

struct TestAgent(Vec<(&'static str, bool)>);

impl Agent for TestAgent {
    fn name(&self) -> &str {
        "test"
    }
    fn instructions(&self) -> &str {
        "be brief"
    }
    fn skills(&self) -> Vec<Box<dyn Skill>> {
        self.0
            .iter()
            .map(|&(n, f)| Box::new(Bag(n, f)) as Box<dyn Skill>)
            .collect()
    }
}

fn last_result(model: &MockModel) -> Value {
    let message = model.last_request().expect("request").messages.pop();
    serde_json::to_value(message.expect("message").tool_results()[0]).expect("json")
}

#[tokio::test]
async fn tool_call_then_answer() {
    let model = MockModel::new([
        mock::tool_use("1", "echo", json!({"x": 1})),
        mock::text("done"),
    ]);
    let result = run(
        &TestAgent(vec![("echo", false)]),
        "hi",
        &model,
        &AllowDeclared,
        &[],
        &Limits::steps(5),
    )
    .await
    .expect("run");
    assert_eq!(result.output, "done");
    assert_eq!(result.steps, 2);
    let first = model.requests().remove(0);
    assert_eq!(first.system, "be brief");
    assert_eq!(first.tools[0].name, "echo");
    let sent = last_result(&model);
    assert_eq!(sent["content"], json!({"echo": {"x": 1}}));
    assert_eq!(sent["is_error"], false);
}

#[tokio::test]
async fn tool_failure_and_unknown_tool_reach_the_model() {
    for (call, text) in [
        ("bad", "boom"),
        (
            "missing",
            "denied: tool `missing` is not declared by the agent",
        ),
    ] {
        let model = MockModel::new([mock::tool_use("1", call, json!({})), mock::text("ok")]);
        let result = run(
            &TestAgent(vec![("bad", true)]),
            "hi",
            &model,
            &AllowDeclared,
            &[],
            &Limits::steps(5),
        )
        .await
        .expect("run");
        assert_eq!(result.output, "ok");
        let sent = last_result(&model);
        assert_eq!(sent["is_error"], true);
        assert_eq!(sent["content"], text);
    }
}

#[tokio::test]
async fn duplicate_tool_names_are_an_error() {
    let model = MockModel::new([mock::text("unused")]);
    let error = run(
        &TestAgent(vec![("a", false), ("a", false)]),
        "hi",
        &model,
        &AllowDeclared,
        &[],
        &Limits::steps(5),
    )
    .await
    .expect_err("duplicate");
    assert!(matches!(error, Error::DuplicateTool(n) if n == "a"));
    assert_eq!(model.call_count(), 0);
}

#[tokio::test]
async fn step_limit_ends_the_run() {
    let model = MockModel::with_handler(|_| Ok(mock::tool_use("1", "echo", json!({}))));
    let error = run(
        &TestAgent(vec![("echo", false)]),
        "hi",
        &model,
        &AllowDeclared,
        &[],
        &Limits::steps(3),
    )
    .await
    .expect_err("limit");
    assert!(matches!(error, Error::StepLimit(3)));
    assert_eq!(model.call_count(), 3);
}

#[tokio::test]
async fn model_error_ends_the_run() {
    let model = MockModel::new([]);
    let error = run(
        &TestAgent(vec![]),
        "hi",
        &model,
        &AllowDeclared,
        &[],
        &Limits::steps(3),
    )
    .await
    .expect_err("model");
    assert!(matches!(
        error,
        Error::Model(ModelError::ScriptExhausted { .. })
    ));
}

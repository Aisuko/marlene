// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Typed tools and skills without the macro: `tool_fn`, `skill_fn`. These run
//! with `--no-default-features` too.

use std::sync::Arc;

use marlene::{
    Agent, AllowDeclared, Limits, Skill, Tool, ToolError, ToolSpec, run, skill_fn, tool_fn,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
mod common;
use common::Collect;

#[derive(Deserialize, JsonSchema)]
struct Pair {
    /// Left.
    a: i64,
    b: i64,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema, PartialEq)]
struct Report {
    sum: i64,
    words: Vec<String>,
}

fn add() -> impl Tool {
    tool_fn("add", "Add two numbers", |p: Pair| async move {
        Ok::<_, ToolError>(p.a + p.b)
    })
}

#[derive(Deserialize, JsonSchema)]
struct Text {
    text: String,
}

struct Root;

impl Agent for Root {
    fn name(&self) -> &str {
        "fn-bot"
    }
    fn skill(&self) -> Box<dyn Skill> {
        let split = skill_fn("split", "Split words", |_, t: Text| {
            Box::pin(async move {
                Ok::<_, ToolError>(t.text.split(' ').map(String::from).collect::<Vec<_>>())
            })
        });
        let root = skill_fn("root", "Add and split", |ctx, t: Text| {
            Box::pin(async move {
                let sum = ctx.call("add", json!({"a": 2, "b": 3})).await?;
                let words = ctx.call_skill("split", json!({"text": t.text})).await?;
                Ok(Report {
                    sum: sum.as_i64().unwrap_or_default(),
                    words: serde_json::from_value(words)
                        .map_err(|e| ToolError::Failed(e.to_string()))?,
                })
            })
        })
        .tool(add())
        .skill(split);
        // The agent's input arrives as `{"input": <text>}`.
        Box::new(
            skill_fn("main", "Entry", |ctx, i: Input| {
                Box::pin(async move { ctx.call_skill("root", json!({"text": i.input})).await })
            })
            .skill(root),
        )
    }
}

#[derive(Deserialize, JsonSchema)]
struct Input {
    input: String,
}

#[tokio::test]
async fn a_typed_tool_has_a_schema_and_parses_its_input() {
    let tool = add();
    let spec = tool.spec();
    assert_eq!(spec.name, "add");
    assert_eq!(spec.input_schema["required"], json!(["a", "b"]));
    assert_eq!(spec.input_schema["properties"]["a"]["description"], "Left.");
    assert_eq!(tool.call(json!({"a": 1, "b": 2})).await, Ok(json!(3)));
    assert!(matches!(
        tool.call(json!({"a": "x"})).await,
        Err(ToolError::InvalidInput(_))
    ));
    assert!(matches!(
        tool.call(json!("text")).await,
        Err(ToolError::InvalidInput(e)) if e.contains("expected an object")
    ));
    // A shared tool is a tool too.
    let shared: Arc<dyn Tool> = Arc::new(add());
    assert_eq!(shared.spec(), spec);
    assert_eq!(shared.call(json!({"a": 1, "b": 1})).await, Ok(json!(2)));
}

#[tokio::test]
async fn typed_skills_run_in_an_agent_and_replay() {
    let log = Collect::default();
    let result = run(&Root, "a b", &AllowDeclared, &[&log], &Limits::default())
        .await
        .expect("run");
    assert_eq!(
        result.parse::<Report>().expect("report"),
        Report {
            sum: 5,
            words: vec!["a".into(), "b".into()]
        }
    );
    let replayed = marlene::replay(&log.events(), &[]).await.expect("replay");
    assert_eq!(replayed.output, result.output);
}

#[test]
fn a_typed_skill_declares_its_schemas_and_allowlist() {
    let skill = skill_fn("s", "d", |_, _: Pair| {
        Box::pin(async { Ok::<_, ToolError>(Value::Null) })
    })
    .tool(add());
    assert_eq!((skill.name(), skill.description()), ("s", "d"));
    assert_eq!(skill.input_schema()["required"], json!(["a", "b"]));
    // `Value` output: any value fits.
    assert_eq!(
        skill.output_schema().map(|s| s["$schema"].is_string()),
        Some(true)
    );
    let tools: Vec<ToolSpec> = skill.tools().iter().map(|t| t.spec()).collect();
    assert_eq!(tools[0].name, "add");
    assert!(skill.skills().is_empty());
}

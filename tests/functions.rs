// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Functions as tools and skills: `#[marlene::tool]`, `#[marlene::skill]`.
#![cfg(feature = "macros")]

use async_trait::async_trait;
use marlene::{
    Agent, AllowDeclared, EventKind, Limits, Skill, SkillCtx, Tool, ToolError, ToolSpec, run,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
mod common;
use common::Collect;

/// Add two numbers.
#[marlene::tool]
async fn add(
    /// The first number.
    a: i64,
    /// The second number.
    b: i64,
) -> Result<i64, ToolError> {
    Ok(a + b)
}

#[derive(Debug, Deserialize, Serialize, JsonSchema, PartialEq)]
struct Point {
    x: i32,
    y: i32,
}

#[marlene::tool(name = "shift", description = "Move a point right")]
async fn move_right(point: Point, by: Option<i32>) -> Result<Point, ToolError> {
    if by == Some(0) {
        return Err(ToolError::Failed("nothing to do".into()));
    }
    Ok(Point {
        x: point.x + by.unwrap_or(1),
        y: point.y,
    })
}

#[marlene::tool(description = "The time")]
async fn now() -> Result<u64, ToolError> {
    Ok(42)
}

/// A hand-written tool, to mix with the macro ones.
struct Twice;

#[async_trait]
impl Tool for Twice {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "twice".into(),
            description: "Double".into(),
            input_schema: json!({"type": "object"}),
        }
    }
    async fn call(&self, input: Value) -> Result<Value, ToolError> {
        Ok(json!(input["n"].as_i64().unwrap_or(0) * 2))
    }
}

#[derive(Debug, Deserialize, Serialize, JsonSchema, PartialEq)]
struct Sum {
    total: i64,
    doubled: i64,
}

/// Sum two numbers and double the sum.
#[marlene::skill(tools(add, Twice))]
async fn sum(ctx: &SkillCtx<'_>, a: i64, b: i64) -> Result<Sum, ToolError> {
    let total = ctx.call("add", json!({"a": a, "b": b})).await?;
    let doubled = ctx.call("twice", json!({"n": total})).await?;
    Ok(Sum {
        total: total.as_i64().unwrap_or_default(),
        doubled: doubled.as_i64().unwrap_or_default(),
    })
}

#[marlene::skill(description = "Root: sums 2 and 3", skills(sum))]
async fn root(ctx: &SkillCtx<'_>, input: String) -> Result<Sum, ToolError> {
    let value = ctx.call_skill("sum", json!({"a": 2, "b": 3})).await?;
    let _ = input;
    serde_json::from_value(value).map_err(|e| ToolError::Failed(e.to_string()))
}

struct Bot;

impl Agent for Bot {
    fn name(&self) -> &str {
        "bot"
    }
    fn skill(&self) -> Box<dyn Skill> {
        Box::new(root)
    }
}

#[test]
fn the_tool_schema_comes_from_the_arguments() {
    let spec = add.spec();
    assert_eq!(spec.name, "add");
    assert_eq!(spec.description, "Add two numbers.");
    assert_eq!(
        spec.input_schema,
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "a": {"type": "integer", "format": "int64", "description": "The first number."},
                "b": {"type": "integer", "format": "int64", "description": "The second number."},
            },
            "required": ["a", "b"],
        })
    );
    let spec = move_right.spec();
    assert_eq!(
        (spec.name.as_str(), spec.description.as_str()),
        ("shift", "Move a point right")
    );
    assert_eq!(spec.input_schema["required"], json!(["point"]));
    assert_eq!(
        spec.input_schema["properties"]["point"]["$ref"],
        "#/$defs/Point"
    );
    assert!(spec.input_schema["$defs"]["Point"]["properties"]["x"].is_object());
    assert_eq!(
        now.spec().input_schema,
        json!({"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object"})
    );
}

#[tokio::test]
async fn typed_arguments_parse_and_bad_ones_are_an_error() {
    assert_eq!(add.call(json!({"a": 2, "b": 3})).await, Ok(json!(5)));
    let moved = move_right
        .call(json!({"point": {"x": 1, "y": 2}, "by": 3}))
        .await;
    assert_eq!(moved, Ok(json!({"x": 4, "y": 2})));
    assert_eq!(
        move_right.call(json!({"point": {"x": 1, "y": 2}})).await,
        Ok(json!({"x": 2, "y": 2}))
    );
    assert_eq!(
        move_right
            .call(json!({"point": {"x": 1, "y": 2}, "by": 0}))
            .await,
        Err(ToolError::Failed("nothing to do".into()))
    );
    for bad in [
        json!({"a": "two", "b": 3}),
        json!({"a": 1}),
        json!([1, 2]),
        json!(7),
    ] {
        assert!(
            matches!(add.call(bad.clone()).await, Err(ToolError::InvalidInput(_))),
            "{bad}"
        );
    }
    // No input reads as no arguments.
    assert_eq!(now.call(Value::Null).await, Ok(json!(42)));
    assert_eq!(now.call(json!({})).await, Ok(json!(42)));
    // The function stays callable as written.
    assert_eq!(add::invoke(1, 1).await, Ok(2));
}

#[test]
fn the_skill_schemas_come_from_its_arguments_and_return_type() {
    assert_eq!(sum.name(), "sum");
    assert_eq!(sum.description(), "Sum two numbers and double the sum.");
    assert_eq!(sum.input_schema()["required"], json!(["a", "b"]));
    let out = sum.output_schema().expect("an output schema");
    assert_eq!(out["required"], json!(["total", "doubled"]));
    let tools: Vec<_> = sum.tools().iter().map(|t| t.spec().name).collect();
    assert_eq!(tools, ["add", "twice"]);
    let skills: Vec<_> = root.skills().iter().map(|s| s.name().to_string()).collect();
    assert_eq!(skills, ["sum"]);
    assert!(sum.skills().is_empty());
    assert_eq!(root.input_schema()["required"], json!(["input"]));
}

#[tokio::test]
async fn macro_and_hand_written_tools_run_together() {
    let log = Collect::default();
    let result = run(&Bot, "go", &AllowDeclared, &[&log], &Limits::default())
        .await
        .expect("run");
    assert_eq!(result.output, json!({"total": 5, "doubled": 10}));
    assert_eq!(
        result.parse::<Sum>().expect("typed"),
        Sum {
            total: 5,
            doubled: 10
        }
    );
    let calls: Vec<_> = log
        .events()
        .into_iter()
        .filter_map(|e| match e.kind {
            EventKind::ToolCall { id, name, .. } => Some(format!("{id} {name}")),
            _ => None,
        })
        .collect();
    assert_eq!(calls, ["1 root", "1.1 sum", "1.1.1 add", "1.1.2 twice"]);
    let replayed = marlene::replay(&log.events(), &[]).await.expect("replay");
    assert_eq!(replayed.output, result.output);
}

#[test]
fn misuse_does_not_compile() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/*.rs");
}

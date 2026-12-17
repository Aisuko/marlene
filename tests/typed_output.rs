// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Typed run output: `RunResult.output` is the root skill's JSON value.

use marlene::{Agent, AllowDeclared, Error, EventKind, Limits, Skill, ToolError, run, skill_fn};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
mod common;
use common::Collect;

/// An agent whose root skill returns `value`.
struct Returns(Value);

#[derive(Deserialize, JsonSchema)]
struct Input {
    #[allow(dead_code)]
    input: String,
}

impl Agent for Returns {
    fn name(&self) -> &str {
        "returns"
    }
    fn skill(&self) -> Box<dyn Skill> {
        let value = self.0.clone();
        Box::new(skill_fn("root", "Return a value", move |_, _: Input| {
            let value = value.clone();
            Box::pin(async move { Ok::<_, ToolError>(value) })
        }))
    }
}

#[derive(Debug, Deserialize, PartialEq)]
struct Verdict {
    ok: bool,
    score: u8,
}

async fn run_logged(value: Value) -> (marlene::RunResult, Collect) {
    let log = Collect::default();
    let result = run(
        &Returns(value),
        "go",
        &AllowDeclared,
        &[&log],
        &Limits::default(),
    )
    .await
    .expect("run");
    (result, log)
}

#[tokio::test]
async fn a_string_output_is_its_text() {
    let (result, log) = run_logged(json!("hello")).await;
    assert_eq!(result.output, json!("hello"));
    assert_eq!(result.text(), "hello");
    assert_eq!(result.parse::<String>().expect("string"), "hello");
    let end = log.events().pop().expect("end");
    assert!(matches!(end.kind, EventKind::End { output, .. } if output == json!("hello")));
}

#[tokio::test]
async fn a_json_output_stays_json_and_parses_typed() {
    let (result, _) = run_logged(json!({"ok": true, "score": 7})).await;
    assert_eq!(result.output, json!({"ok": true, "score": 7}));
    assert_eq!(result.text(), r#"{"ok":true,"score":7}"#);
    assert_eq!(
        result.parse::<Verdict>().expect("typed"),
        Verdict { ok: true, score: 7 }
    );
}

#[tokio::test]
async fn a_typed_parse_that_does_not_fit_is_a_clear_error() {
    let (result, _) = run_logged(json!({"ok": "yes"})).await;
    let err = result.parse::<Verdict>().expect_err("mismatch");
    assert!(matches!(err, Error::Output(_)));
    let text = err.to_string();
    assert!(
        text.starts_with("output error: the output does not fit `"),
        "{text}"
    );
    assert!(text.contains("Verdict"), "{text}");
}

#[tokio::test]
async fn replay_gives_the_same_value() {
    for value in [
        json!("text"),
        json!({"ok": false, "score": 1}),
        json!([1, 2]),
    ] {
        let (result, log) = run_logged(value.clone()).await;
        let replayed = marlene::replay(&log.events(), &[]).await.expect("replay");
        assert_eq!(replayed.output, value);
        assert_eq!(replayed.normalized(), result.normalized());
    }
}

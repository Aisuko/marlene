// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Output schemas on skills, checked by the runtime after each call.

use async_trait::async_trait;
use marlene::{
    Agent, AllowDeclared, Error, EventKind, Limits, Skill, SkillCtx, ToolError, run, skill_fn,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
mod common;
use common::Collect;

/// A hand-written skill that returns `value` and declares `schema`.
struct Says {
    value: Value,
    schema: Option<Value>,
}

#[async_trait]
impl Skill for Says {
    fn name(&self) -> &str {
        "says"
    }
    fn description(&self) -> &str {
        "Return a fixed value"
    }
    fn output_schema(&self) -> Option<Value> {
        self.schema.clone()
    }
    async fn run(&self, _: Value, _: &SkillCtx<'_>) -> Result<Value, ToolError> {
        Ok(self.value.clone())
    }
}

struct Bot {
    says: Says,
}

impl Agent for Bot {
    fn name(&self) -> &str {
        "bot"
    }
    fn skill(&self) -> Box<dyn Skill> {
        Box::new(Wrap(Says {
            value: self.says.value.clone(),
            schema: self.says.schema.clone(),
        }))
    }
}

/// Root skill: calls `says` and reports whether it failed.
struct Wrap(Says);

#[async_trait]
impl Skill for Wrap {
    fn name(&self) -> &str {
        "root"
    }
    fn description(&self) -> &str {
        "root"
    }
    fn skills(&self) -> Vec<&dyn Skill> {
        vec![&self.0]
    }
    async fn run(&self, _: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        Ok(match ctx.call_skill("says", json!({})).await {
            Ok(v) => json!({"ok": v}),
            Err(e) => json!({"error": e.to_string()}),
        })
    }
}

fn score_schema() -> Value {
    json!({
        "type": "object",
        "properties": {"score": {"type": "integer", "minimum": 0, "maximum": 10}},
        "required": ["score"],
    })
}

async fn run_bot(value: Value, schema: Option<Value>) -> (Value, Vec<marlene::Event>) {
    let log = Collect::default();
    let bot = Bot {
        says: Says { value, schema },
    };
    let result = run(&bot, "go", &AllowDeclared, &[&log], &Limits::default())
        .await
        .expect("run");
    (result.output, log.events())
}

fn invalid(events: &[marlene::Event]) -> Vec<(String, Vec<String>)> {
    events
        .iter()
        .filter_map(|e| match &e.kind {
            EventKind::OutputInvalid { id, errors } => Some((id.clone(), errors.clone())),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_valid_output_passes() {
    let (output, events) = run_bot(json!({"score": 3}), Some(score_schema())).await;
    assert_eq!(output, json!({"ok": {"score": 3}}));
    assert!(invalid(&events).is_empty());
}

#[tokio::test]
async fn an_invalid_output_is_logged_and_fails_the_call() {
    let (output, events) = run_bot(json!({"score": 11, "x": 1}), Some(score_schema())).await;
    assert_eq!(
        output,
        json!({"error": "invalid output: /score: 11 is more than 10"})
    );
    assert_eq!(
        invalid(&events),
        [(
            "1.1".to_string(),
            vec!["/score: 11 is more than 10".to_string()]
        )]
    );
    // The call's result is the error, right after `output_invalid`.
    let at = events
        .iter()
        .position(|e| matches!(e.kind, EventKind::OutputInvalid { .. }))
        .expect("logged");
    assert!(matches!(
        &events[at + 1].kind,
        EventKind::ToolResult { id, is_error: true, .. } if id == "1.1"
    ));
    let lines = marlene::format_log(&events);
    assert!(
        lines
            .iter()
            .any(|l| l.contains("invalid output 1.1: /score")),
        "{lines:?}"
    );
}

#[tokio::test]
async fn no_schema_means_no_check() {
    let (output, events) = run_bot(json!("anything"), None).await;
    assert_eq!(output, json!({"ok": "anything"}));
    assert!(invalid(&events).is_empty());
}

#[tokio::test]
async fn a_run_with_an_invalid_output_replays() {
    let (output, events) = run_bot(json!({"score": "high"}), Some(score_schema())).await;
    let again = Collect::default();
    let replayed = marlene::replay(&events, &[&again]).await.expect("replay");
    assert_eq!(replayed.output, output);
    let norm = |es: &[marlene::Event]| {
        es.iter()
            .map(marlene::Event::normalized)
            .collect::<Vec<_>>()
    };
    assert_eq!(norm(&again.events()), norm(&events));
}

#[derive(Deserialize, JsonSchema)]
struct Input {
    #[allow(dead_code)]
    input: String,
}

#[derive(Serialize, JsonSchema)]
struct Score {
    score: u8,
}

/// A root skill with a typed output (its schema comes from `Score`).
struct Typed;

impl Agent for Typed {
    fn name(&self) -> &str {
        "typed"
    }
    fn skill(&self) -> Box<dyn Skill> {
        Box::new(skill_fn("root", "Scores", |_, _: Input| {
            Box::pin(async move { Ok::<_, ToolError>(Score { score: 4 }) })
        }))
    }
}

#[tokio::test]
async fn a_typed_root_output_is_checked_and_an_invalid_root_fails_the_run() {
    let result = run(&Typed, "go", &AllowDeclared, &[], &Limits::default())
        .await
        .expect("run");
    assert_eq!(result.output, json!({"score": 4}));

    struct Bad;
    impl Agent for Bad {
        fn name(&self) -> &str {
            "bad"
        }
        fn skill(&self) -> Box<dyn Skill> {
            Box::new(Says {
                value: json!({"score": -1}),
                schema: Some(score_schema()),
            })
        }
    }
    let log = Collect::default();
    let err = run(&Bad, "go", &AllowDeclared, &[&log], &Limits::default())
        .await
        .expect_err("invalid root output");
    assert!(
        matches!(&err, Error::Skill(t) if t.starts_with("invalid output: /score")),
        "{err}"
    );
    assert_eq!(invalid(&log.events())[0].0, "1");
    let again = marlene::replay(&log.events(), &[])
        .await
        .expect_err("same error");
    assert_eq!(again.to_string(), err.to_string());
}

// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Token and time limits, with short real durations.

use std::io;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use marlene::mock::{self, MockModel};
use marlene::{
    AllowDeclared, CallContext, Decision, Error, Event, EventKind, Limits, LogSink, Model,
    ModelError, ModelRequest, ModelResponse, Policy, PolicyError, Skill, SkillCtx, Tool, ToolError,
    ToolSpec, replay,
};
mod common;
use common::run;
use serde_json::{Value, json};

/// A tool that takes `.0` to answer.
struct Slow(Duration);

#[async_trait]
impl Tool for Slow {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "slow".into(),
            description: "slow".into(),
            input_schema: json!({"type": "object"}),
        }
    }
    async fn call(&self, _: Value) -> Result<Value, ToolError> {
        tokio::time::sleep(self.0).await;
        Ok(json!("done"))
    }
}

struct Pack(Duration);

#[async_trait]
impl Skill for Pack {
    fn name(&self) -> &str {
        "slow"
    }
    fn description(&self) -> &str {
        "test skill"
    }
    async fn run(&self, input: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        ctx.call("slow", input).await
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        vec![Box::new(Slow(self.0))]
    }
}

/// An agent whose `slow` tool takes the given time.
struct Bot(Duration);

impl common::Pack for Bot {
    fn name(&self) -> &str {
        "bot"
    }
    fn instructions(&self) -> &str {
        "x"
    }
    fn skills(&self) -> Vec<Box<dyn Skill>> {
        vec![Box::new(Pack(self.0))]
    }
}

const QUICK: Duration = Duration::from_millis(1);
const FOREVER: Duration = Duration::from_secs(3600);

/// A model that answers after a delay.
#[derive(Clone)]
struct SlowModel(Duration, MockModel);

#[async_trait]
impl Model for SlowModel {
    async fn converse(&self, request: ModelRequest) -> Result<ModelResponse, ModelError> {
        tokio::time::sleep(self.0).await;
        self.1.converse(request).await
    }
    fn name(&self) -> &str {
        "slow"
    }
}

/// A policy that takes a long time to decide.
struct SlowPolicy;

#[async_trait]
impl Policy for SlowPolicy {
    async fn check(&self, _: &CallContext<'_>) -> Result<Decision, PolicyError> {
        tokio::time::sleep(FOREVER).await;
        Ok(Decision::Allow)
    }
}

#[derive(Default)]
struct Collect(Mutex<Vec<Event>>);

impl Collect {
    fn events(&self) -> Vec<Event> {
        self.0.lock().expect("lock").clone()
    }
    fn types(&self) -> Vec<String> {
        self.events()
            .iter()
            .map(|e| {
                serde_json::to_value(e).expect("json")["type"]
                    .as_str()
                    .unwrap_or("")
                    .into()
            })
            .collect()
    }
}

impl LogSink for Collect {
    fn record(&self, event: &Event) -> io::Result<()> {
        self.0.lock().expect("lock").push(event.clone());
        Ok(())
    }
}

fn tokens(max: u64) -> Limits {
    Limits {
        max_total_tokens: Some(max),
        ..Limits::default()
    }
}

fn seconds(ms: u64) -> Limits {
    Limits {
        max_time: Some(Duration::from_millis(ms)),
        ..Limits::default()
    }
}

#[tokio::test]
async fn zero_limits_are_errors_and_nothing_runs() {
    for limits in [
        Limits::steps(0),
        Limits {
            max_total_tokens: Some(0),
            ..Limits::default()
        },
        Limits {
            max_time: Some(Duration::ZERO),
            ..Limits::default()
        },
    ] {
        let (model, log) = (MockModel::new([mock::text("x")]), Collect::default());
        let error = run(&Bot(QUICK), "go", &model, &AllowDeclared, &[&log], &limits)
            .await
            .expect_err("zero");
        assert!(matches!(error, Error::Config(m) if m.contains("at least 1")));
        assert_eq!(model.call_count(), 0);
        assert!(log.events().is_empty());
    }
}

#[tokio::test]
async fn over_the_token_limit_no_tool_and_no_model_call_starts() {
    let log = Collect::default();
    let model = MockModel::new([
        mock::with_usage(mock::tool_use("1", "slow", json!({})), 8, 7),
        mock::text("never"),
    ]);
    let error = run(
        &Bot(QUICK),
        "go",
        &model,
        &AllowDeclared,
        &[&log],
        &tokens(10),
    )
    .await
    .expect_err("limit");
    assert!(matches!(
        error,
        Error::TokenLimit {
            used: 15,
            limit: 10
        }
    ));
    assert!(error.to_string().contains("15") && error.to_string().contains("10"));
    assert_eq!(model.call_count(), 1);
    assert_eq!(
        log.types(),
        [
            "manifest",
            "start",
            "tool_call",
            "allowed",
            "tool_started",
            "model_request",
            "tool_call",
            "allowed",
            "tool_started",
            "tool_result",
            "model_reply",
            "tool_result",
            "error"
        ],
        "the proposed call is in the reply, but no call to the skill follows"
    );
}

#[tokio::test]
async fn tokens_are_summed_and_a_final_answer_is_still_returned() {
    // 6 + 6 tokens over two replies: the second reply pushes past 10 while it
    // wants a tool; a run whose last reply is the answer is returned in full.
    let model = MockModel::new([
        mock::with_usage(mock::tool_use("1", "slow", json!({})), 3, 3),
        mock::with_usage(mock::text("answer"), 500, 500),
    ]);
    let result = run(&Bot(QUICK), "go", &model, &AllowDeclared, &[], &tokens(10))
        .await
        .expect("final answer over the limit is returned");
    assert_eq!(result.output, "answer");
    assert_eq!(result.usage.total_tokens(), 1006);

    let model = MockModel::new([
        mock::with_usage(mock::tool_use("1", "slow", json!({})), 3, 3),
        mock::with_usage(mock::tool_use("2", "slow", json!({})), 3, 3),
        mock::text("never"),
    ]);
    let error = run(&Bot(QUICK), "go", &model, &AllowDeclared, &[], &tokens(10))
        .await
        .expect_err("12 > 10");
    assert!(matches!(error, Error::TokenLimit { used: 12, .. }));
    assert_eq!(model.call_count(), 2);

    // exactly at the limit is not over it
    let model = MockModel::new([
        mock::with_usage(mock::tool_use("1", "slow", json!({})), 5, 5),
        mock::text("ok"),
    ]);
    run(&Bot(QUICK), "go", &model, &AllowDeclared, &[], &tokens(10))
        .await
        .expect("10 is not over 10");
}

#[tokio::test]
async fn the_deadline_cuts_off_a_model_call() {
    let log = Collect::default();
    let model = SlowModel(FOREVER, MockModel::new([mock::text("late")]));
    let began = Instant::now();
    let error = run(
        &Bot(QUICK),
        "go",
        &model,
        &AllowDeclared,
        &[&log],
        &seconds(50),
    )
    .await
    .expect_err("time");
    assert!(matches!(error, Error::TimeLimit(d) if d == Duration::from_millis(50)));
    assert!(began.elapsed() < Duration::from_secs(5));
    // The cut-off model call (and the root above it) never got a result.
    assert_eq!(
        log.types(),
        [
            "manifest",
            "start",
            "tool_call",
            "allowed",
            "tool_started",
            "model_request",
            "tool_call",
            "allowed",
            "tool_started",
            "error"
        ]
    );
}

#[tokio::test]
async fn the_deadline_cuts_off_a_running_tool_which_stays_unknown() {
    let log = Collect::default();
    let model = MockModel::new([mock::tool_use("1", "slow", json!({})), mock::text("late")]);
    let began = Instant::now();
    let error = run(
        &Bot(FOREVER),
        "go",
        &model,
        &AllowDeclared,
        &[&log],
        &seconds(50),
    )
    .await
    .expect_err("time");
    assert!(matches!(error, Error::TimeLimit(_)));
    assert!(began.elapsed() < Duration::from_secs(5));
    let types = log.types();
    assert!(
        types.ends_with(&["tool_started".into(), "error".into()]),
        "{types:?}"
    );
    // Only the skill call above the cut-off tool ends, with an error result.
    assert_eq!(types.iter().filter(|t| *t == "tool_result").count(), 1);
    let last = log.events().pop().expect("event");
    assert!(matches!(last.kind, EventKind::Error { message } if message.contains("time limit")));
}

#[tokio::test]
async fn the_deadline_covers_the_policy_and_the_whole_run() {
    let log = Collect::default();
    let model = MockModel::new([mock::tool_use("1", "slow", json!({})), mock::text("late")]);
    let error = run(
        &Bot(QUICK),
        "go",
        &model,
        &SlowPolicy,
        &[&log],
        &seconds(50),
    )
    .await
    .expect_err("time");
    assert!(matches!(error, Error::TimeLimit(_)));
    assert!(!log.types().contains(&"tool_started".to_string()));

    // The deadline is one for the run, not per call: five 30 ms calls pass 100 ms.
    let model = SlowModel(
        Duration::from_millis(30),
        MockModel::with_handler(|_| Ok(mock::tool_use("1", "slow", json!({})))),
    );
    let error = run(
        &Bot(QUICK),
        "go",
        &model,
        &AllowDeclared,
        &[],
        &seconds(100),
    )
    .await
    .expect_err("many short calls add up");
    assert!(matches!(error, Error::TimeLimit(_)));
}

#[tokio::test]
async fn a_run_inside_its_time_limit_finishes() {
    let model = MockModel::new([mock::tool_use("1", "slow", json!({})), mock::text("ok")]);
    let limits = Limits {
        max_time: Some(FOREVER),
        ..Limits::default()
    };
    let result = run(&Bot(QUICK), "go", &model, &AllowDeclared, &[], &limits)
        .await
        .expect("run");
    assert_eq!(result.output, "ok");
}

#[tokio::test]
async fn the_limits_are_logged_and_replay_repeats_limit_errors_without_the_clock() {
    // token limit
    let log = Collect::default();
    let model = MockModel::new([mock::with_usage(
        mock::tool_use("1", "slow", json!({})),
        8,
        7,
    )]);
    let error = run(
        &Bot(QUICK),
        "go",
        &model,
        &AllowDeclared,
        &[&log],
        &tokens(10),
    )
    .await
    .expect_err("limit");
    let events = log.events();
    assert!(
        matches!(&events[1].kind, EventKind::Start { limits, .. } if limits.max_total_tokens == Some(10))
    );
    let again = Collect::default();
    let repeated = replay(&events, &[&again]).await.expect_err("same limit");
    assert_eq!(repeated.to_string(), error.to_string());
    assert!(matches!(repeated, Error::TokenLimit { .. }));

    // time limit during a model call: replayed at once, whatever the clock says
    let log = Collect::default();
    let model = SlowModel(FOREVER, MockModel::new([mock::text("late")]));
    let error = run(
        &Bot(QUICK),
        "go",
        &model,
        &AllowDeclared,
        &[&log],
        &seconds(30),
    )
    .await
    .expect_err("time");
    let began = Instant::now();
    let repeated = replay(&log.events(), &[]).await.expect_err("same limit");
    assert_eq!(repeated.to_string(), error.to_string());
    assert!(began.elapsed() < Duration::from_millis(20));

    // step limit
    let log = Collect::default();
    let model = MockModel::with_handler(|_| Ok(mock::tool_use("1", "slow", json!({}))));
    let error = run(
        &Bot(QUICK),
        "go",
        &model,
        &AllowDeclared,
        &[&log],
        &Limits::steps(2),
    )
    .await
    .expect_err("steps");
    let repeated = replay(&log.events(), &[]).await.expect_err("same limit");
    assert!(matches!(
        (&error, &repeated),
        (Error::StepLimit(2), Error::StepLimit(2))
    ));
}

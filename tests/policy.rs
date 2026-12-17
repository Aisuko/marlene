// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! The allowlist and the policy: what runs, what is denied, and what is logged.

use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use marlene::mock::{self, MockModel};
use marlene::{
    AllowDeclared, CallContext, Decision, Error, Event, EventKind, Limits, LogSink, Policy,
    PolicyError, Skill, SkillCtx, Tool, ToolError, ToolSpec, replay,
};
mod common;
use common::run;
use serde_json::{Value, json};

/// Counts how often the tool really ran.
struct Count(Arc<AtomicUsize>);

#[async_trait]
impl Tool for Count {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "count".into(),
            description: "counts runs".into(),
            input_schema: json!({"type": "object"}),
        }
    }
    async fn call(&self, _: Value) -> Result<Value, ToolError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(json!("ran"))
    }
}

struct Pack(Arc<AtomicUsize>);

#[async_trait]
impl Skill for Pack {
    fn name(&self) -> &str {
        "count"
    }
    fn description(&self) -> &str {
        "test skill"
    }
    async fn run(&self, input: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        ctx.call("count", input).await
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        vec![Box::new(Count(self.0.clone()))]
    }
}

/// An agent whose one tool, `count`, bumps `.0` each time it runs.
struct Bot(Arc<AtomicUsize>);

impl Bot {
    fn new() -> Self {
        Self(Arc::default())
    }
    fn ran(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }
}

impl common::Pack for Bot {
    fn name(&self) -> &str {
        "bot"
    }
    fn instructions(&self) -> &str {
        "x"
    }
    fn skills(&self) -> Vec<Box<dyn Skill>> {
        vec![Box::new(Pack(self.0.clone()))]
    }
}

/// Denies with a reason, errors, or allows the calls to `count` and `rm_rf`
/// (the other calls, the root and the model skill, are allowed); counts those.
struct Rule {
    mode: &'static str,
    asked: AtomicUsize,
}

impl Rule {
    fn new(mode: &'static str) -> Self {
        Self {
            mode,
            asked: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl Policy for Rule {
    async fn check(&self, cx: &CallContext<'_>) -> Result<Decision, PolicyError> {
        let call = cx.call;
        if !matches!(call.name.as_str(), "count" | "rm_rf") {
            return Ok(Decision::Allow);
        }
        self.asked.fetch_add(1, Ordering::SeqCst);
        match self.mode {
            "deny" => Ok(Decision::Deny("not today".into())),
            "error" => Err(PolicyError("rule book unreadable".into())),
            _ => Ok(Decision::Allow),
        }
    }
}

#[derive(Default)]
struct Collect(Mutex<Vec<Event>>);

impl Collect {
    fn types(&self) -> Vec<String> {
        let events = self.0.lock().expect("lock");
        events
            .iter()
            .map(|e| {
                serde_json::to_value(e).expect("json")["type"]
                    .as_str()
                    .unwrap_or("")
                    .to_string()
            })
            .collect()
    }
    fn events(&self) -> Vec<Event> {
        self.0.lock().expect("lock").clone()
    }
}

impl LogSink for Collect {
    fn record(&self, event: &Event) -> io::Result<()> {
        self.0.lock().expect("lock").push(event.clone());
        Ok(())
    }
}

/// Fails when it sees `tool_started`.
struct FailOnStarted;

impl LogSink for FailOnStarted {
    fn record(&self, event: &Event) -> io::Result<()> {
        match event.kind {
            EventKind::ToolStarted { .. } => Err(io::Error::other("disk full")),
            _ => Ok(()),
        }
    }
}

/// The error result the model got for its tool call in the last request.
fn sent(model: &MockModel) -> Vec<Value> {
    let message = model.last_request().expect("request").messages.pop();
    message
        .expect("message")
        .tool_results()
        .into_iter()
        .map(|r| serde_json::to_value(r).expect("json"))
        .collect()
}

#[tokio::test]
async fn an_allowed_call_is_logged_in_order() {
    let bot = Bot::new();
    let (model, log) = (
        MockModel::new([mock::tool_use("1", "count", json!({})), mock::text("ok")]),
        Collect::default(),
    );
    run(
        &bot,
        "go",
        &model,
        &Rule::new("allow"),
        &[&log],
        &Limits::steps(5),
    )
    .await
    .expect("run");
    assert_eq!(
        log.types(),
        [
            "manifest",
            "start",
            "tool_call", // the root skill
            "allowed",
            "tool_started",
            "model_request",
            "tool_call", // the model skill
            "allowed",
            "tool_started",
            "tool_result",
            "model_reply",
            "tool_call", // the skill the model picked
            "allowed",
            "tool_started",
            "tool_call", // its call to its tool, nested
            "allowed",
            "tool_started",
            "tool_result",
            "tool_result",
            "model_request",
            "tool_call",
            "allowed",
            "tool_started",
            "tool_result",
            "model_reply",
            "tool_result",
            "end"
        ]
    );
    assert_eq!(bot.ran(), 1);
}

#[tokio::test]
async fn a_denied_call_does_not_run_and_the_model_gets_one_reason() {
    let bot = Bot::new();
    let (model, log, rule) = (
        MockModel::new([mock::tool_use("1", "count", json!({})), mock::text("ok")]),
        Collect::default(),
        Rule::new("deny"),
    );
    run(&bot, "go", &model, &rule, &[&log], &Limits::steps(5))
        .await
        .expect("run");

    assert_eq!(bot.ran(), 0);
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
            "tool_call",
            "denied", // the skill the model picked: nothing below it runs
            "model_request",
            "tool_call",
            "allowed",
            "tool_started",
            "tool_result",
            "model_reply",
            "tool_result",
            "end"
        ]
    );
    let denied = log
        .events()
        .into_iter()
        .find(|e| matches!(e.kind, EventKind::Denied { .. }))
        .expect("denied");
    assert!(matches!(denied.kind, EventKind::Denied { reason, .. } if reason == "not today"));
    let results = sent(&model);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0]["is_error"], true);
    assert_eq!(results[0]["content"], "denied: not today");
}

#[tokio::test]
async fn a_repeated_denied_call_is_denied_and_logged_each_time() {
    let bot = Bot::new();
    let model = MockModel::with_handler(|_| Ok(mock::tool_use("1", "count", json!({}))));
    let (log, rule) = (Collect::default(), Rule::new("deny"));
    let error = run(&bot, "go", &model, &rule, &[&log], &Limits::steps(4))
        .await
        .expect_err("limit");
    assert!(matches!(error, Error::StepLimit(4)));
    assert_eq!(rule.asked.load(Ordering::SeqCst), 4);
    assert_eq!(bot.ran(), 0);
    assert_eq!(log.types().iter().filter(|t| *t == "denied").count(), 4);
}

#[tokio::test]
async fn an_undeclared_tool_is_denied_without_asking_the_policy() {
    let bot = Bot::new();
    let model = MockModel::new([mock::tool_use("1", "rm_rf", json!({})), mock::text("ok")]);
    let (log, rule) = (Collect::default(), Rule::new("allow"));
    run(&bot, "go", &model, &rule, &[&log], &Limits::steps(5))
        .await
        .expect("run");
    assert_eq!(rule.asked.load(Ordering::SeqCst), 0);
    let rm = log.events().into_iter().find_map(|e| match e.kind {
        EventKind::ToolCall { id, name, .. } if name == "rm_rf" => Some(id),
        _ => None,
    });
    let rm = rm.expect("the call is logged");
    assert!(!log.events().iter().any(
        |e| matches!(&e.kind, EventKind::ToolStarted { id } | EventKind::Allowed { id } if *id == rm)
    ));
    let reason = log.events().into_iter().find_map(|e| match e.kind {
        EventKind::Denied { reason, .. } => Some(reason),
        _ => None,
    });
    assert_eq!(
        reason.as_deref(),
        Some("`rm_rf` is not declared by the skill")
    );
}

#[tokio::test]
async fn a_policy_error_means_deny() {
    let bot = Bot::new();
    let model = MockModel::new([mock::tool_use("1", "count", json!({})), mock::text("ok")]);
    let (log, rule) = (Collect::default(), Rule::new("error"));
    run(&bot, "go", &model, &rule, &[&log], &Limits::steps(5))
        .await
        .expect("run");
    assert_eq!(bot.ran(), 0);
    assert_eq!(
        sent(&model)[0]["content"],
        "denied: policy error: rule book unreadable"
    );
    assert!(log.types().contains(&"denied".to_string()));
}

#[tokio::test]
async fn a_tool_does_not_run_if_tool_started_cannot_be_recorded() {
    let bot = Bot::new();
    let model = MockModel::new([mock::tool_use("1", "count", json!({})), mock::text("ok")]);
    let error = run(
        &bot,
        "go",
        &model,
        &AllowDeclared,
        &[&FailOnStarted],
        &Limits::steps(5),
    )
    .await
    .expect_err("sink");
    assert!(matches!(error, Error::Log(m) if m.contains("disk full")));
    assert_eq!(bot.ran(), 0);
}

#[tokio::test]
async fn replay_repeats_denials_and_never_asks_the_user_policy() {
    let bot = Bot::new();
    let model = MockModel::new([
        mock::tool_use("1", "count", json!({})),
        mock::tool_use("2", "rm_rf", json!({})),
        mock::text("ok"),
    ]);
    let log = Collect::default();
    let first = run(
        &bot,
        "go",
        &model,
        &Rule::new("deny"),
        &[&log],
        &Limits::steps(5),
    )
    .await
    .expect("run");
    let again = Collect::default();
    let second = replay(&log.events(), &[&again]).await.expect("replay");
    assert_eq!(second.normalized(), first.normalized());
    let norm = |c: &Collect| c.events().iter().map(Event::normalized).collect::<Vec<_>>();
    assert_eq!(norm(&again), norm(&log));
}

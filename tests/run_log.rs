// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Log sinks and replay.

use std::io;
use std::sync::Mutex;

use async_trait::async_trait;
use marlene::mock::{self, MockModel};
use marlene::{AllowDeclared, Limits, read_log, replay};
use marlene::{
    Error, Event, EventKind, JsonlSink, LogSink, Skill, SkillCtx, Tool, ToolError, ToolSpec,
};
mod common;
use common::run;
use serde_json::{Value, json};

struct Echo;

#[async_trait]
impl Tool for Echo {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "echo".into(),
            description: "echo".into(),
            input_schema: json!({"type": "object"}),
        }
    }
    async fn call(&self, input: Value) -> Result<Value, ToolError> {
        match input["fail"].as_bool() {
            Some(true) => Err(ToolError::Failed("boom".into())),
            _ => Ok(input),
        }
    }
}

struct Pack;

#[async_trait]
impl Skill for Pack {
    fn name(&self) -> &str {
        "echo"
    }
    fn description(&self) -> &str {
        "test skill"
    }
    async fn run(&self, input: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        ctx.call("echo", input).await
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        vec![Box::new(Echo)]
    }
}

struct Bot;

impl common::Pack for Bot {
    fn name(&self) -> &str {
        "bot"
    }
    fn instructions(&self) -> &str {
        "be brief"
    }
    fn skills(&self) -> Vec<Box<dyn Skill>> {
        vec![Box::new(Pack)]
    }
}

#[derive(Default)]
struct Collect(Mutex<Vec<Event>>);

impl LogSink for Collect {
    fn record(&self, event: &Event) -> io::Result<()> {
        self.0.lock().expect("lock").push(event.clone());
        Ok(())
    }
}

struct Broken;

impl LogSink for Broken {
    fn record(&self, _: &Event) -> io::Result<()> {
        Err(io::Error::other("disk full"))
    }
}

fn script() -> MockModel {
    MockModel::new([
        mock::tool_use("1", "echo", json!({"x": 1})),
        mock::tool_use("2", "echo", json!({"fail": true})),
        mock::text("done"),
    ])
}

fn normalized(c: &Collect) -> Vec<Event> {
    normalized_all(&c.0.lock().expect("lock"))
}

fn normalized_all(events: &[Event]) -> Vec<Event> {
    let mut all: Vec<_> = events.iter().map(Event::normalized).collect();
    all.iter_mut().for_each(|e| e.seq = 0);
    all
}

fn names(events: &[Event]) -> Vec<&'static str> {
    events
        .iter()
        .map(|e| match &e.kind {
            EventKind::Manifest(_) => "manifest",
            EventKind::Start { .. } => "start",
            EventKind::ModelRequest { .. } => "request",
            EventKind::ModelReply { .. } => "reply",
            EventKind::ToolCall { .. } => "call",
            EventKind::Allowed { .. } => "allowed",
            EventKind::ToolStarted { .. } => "started",
            EventKind::ToolResult { .. } => "result",
            EventKind::End { .. } => "end",
            _ => "other",
        })
        .collect()
}

#[tokio::test]
async fn every_step_reaches_every_sink_and_the_file() {
    let path = std::env::temp_dir().join(format!("marlene-log-{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let (collect, file) = (Collect::default(), JsonlSink::open(&path).expect("open"));

    run(
        &Bot,
        "hi",
        &script(),
        &AllowDeclared,
        &[&collect, &file],
        &Limits::steps(5),
    )
    .await
    .expect("run");

    let events = collect.0.lock().expect("lock").clone();
    assert_eq!(
        names(&events),
        [
            "manifest", "start", "call", "allowed", "started", // the root skill
            "request", "call", "allowed", "started", "result", "reply", // a model turn
            "call", "allowed", "started", "call", "allowed", "started", "result", "result",
            "request", "call", "allowed", "started", "result", "reply", "call", "allowed",
            "started", "call", "allowed", "started", "result", "result", "request", "call",
            "allowed", "started", "result", "reply", "result", "end"
        ]
    );
    assert_eq!(read_log(&path).expect("read"), events);
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn failures_are_logged_and_sink_errors_stop_the_run() {
    let collect = Collect::default();
    let error = run(
        &Bot,
        "hi",
        &MockModel::new([]),
        &AllowDeclared,
        &[&collect],
        &Limits::steps(5),
    )
    .await
    .expect_err("model");
    assert!(matches!(error, Error::Skill(_)));
    let events = collect.0.lock().expect("lock").clone();
    assert!(matches!(
        events.last().map(|e| &e.kind),
        Some(EventKind::Error { .. })
    ));

    let error = run(
        &Bot,
        "hi",
        &script(),
        &AllowDeclared,
        &[&Broken],
        &Limits::steps(5),
    )
    .await
    .expect_err("sink");
    assert!(matches!(error, Error::Log(m) if m.contains("disk full")));
}

#[tokio::test]
async fn replay_repeats_the_run_without_a_model_or_tools() {
    let collect = Collect::default();
    let first = run(
        &Bot,
        "hi",
        &script(),
        &AllowDeclared,
        &[&collect],
        &Limits::steps(5),
    )
    .await
    .expect("run");
    let events = collect.0.lock().expect("lock").clone();

    let again = Collect::default();
    let second = replay(&events, &[&again]).await.expect("replay");

    assert_eq!(second.normalized(), first.normalized());
    assert_eq!(normalized(&again), normalized_all(&events));
}

#[tokio::test]
async fn replay_rejects_a_changed_log() {
    let collect = Collect::default();
    run(
        &Bot,
        "hi",
        &script(),
        &AllowDeclared,
        &[&collect],
        &Limits::steps(5),
    )
    .await
    .expect("run");
    let events = collect.0.lock().expect("lock").clone();

    let mut changed = events.clone();
    // the last `tool_result` is the root skill's
    for e in changed.iter_mut().rev() {
        if let EventKind::ToolResult { output, .. } = &mut e.kind {
            *output = json!("tampered");
            break;
        }
    }
    assert!(replay(&changed, &[]).await.is_err());

    let mut changed = events;
    if let Some(EventKind::End { output, .. }) = changed.last_mut().map(|e| &mut e.kind) {
        *output = "other".into();
    }
    assert!(matches!(replay(&changed, &[]).await, Err(Error::Replay(_))));
    assert!(matches!(replay(&[], &[]).await, Err(Error::Replay(_))));
}

#[tokio::test]
async fn replay_repeats_a_model_failure() {
    let collect = Collect::default();
    let model = MockModel::new([mock::tool_use("1", "echo", json!({"x": 1}))]);
    let error = run(
        &Bot,
        "hi",
        &model,
        &AllowDeclared,
        &[&collect],
        &Limits::steps(5),
    )
    .await
    .expect_err("model fails on step 2");
    let events = collect.0.lock().expect("lock").clone();

    let again = Collect::default();
    let repeated = replay(&events, &[&again]).await.expect_err("same failure");

    assert_eq!(repeated.to_string(), error.to_string());
    assert_eq!(normalized(&again), normalized_all(&events));
}

#[tokio::test]
async fn events_carry_one_envelope_in_order() {
    let (a, b) = (Collect::default(), Collect::default());
    run(
        &Bot,
        "hi",
        &script(),
        &AllowDeclared,
        &[&a, &b],
        &Limits::steps(5),
    )
    .await
    .expect("run");
    let events = a.0.lock().expect("lock").clone();
    assert_eq!(
        events,
        *b.0.lock().expect("lock"),
        "sinks see the same values"
    );

    let id = &events[0].run_id;
    assert!(!id.is_empty());
    for (i, e) in events.iter().enumerate() {
        assert_eq!(&e.run_id, id);
        assert_eq!(e.seq, i as u64 + 1);
        assert!(e.time > 0 && (i == 0 || e.time >= events[i - 1].time));
    }
    // run-level events are step 0; the rest carry their model call number
    let steps: Vec<_> = events.iter().map(|e| e.step).collect();
    assert_eq!(
        steps,
        [
            0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
            2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 0
        ]
    );

    // JSON keys, and durations only on model_reply and tool_result
    let at = |kind: &str| {
        let is = |e: &&Event| serde_json::to_value(e).expect("json")["type"] == kind;
        events.iter().position(|e| is(&e)).expect(kind)
    };
    let json = serde_json::to_value(&events[at("model_reply")]).expect("json");
    assert_eq!(json["type"], "model_reply");
    assert!(json["data"]["duration_ms"].is_u64());
    for key in ["run_id", "seq", "time", "step"] {
        assert!(json.get(key).is_some(), "{key}");
    }
    let json = serde_json::to_value(&events[at("tool_result")]).expect("json");
    assert_eq!(json["type"], "tool_result");
    assert!(json["data"]["duration_ms"].is_u64());
    // `parent` on every call but the root: the first call is the root, the next its model call
    let (root, model) = (
        serde_json::to_value(&events[2]).expect("json"),
        serde_json::to_value(&events[at("model_request") + 1]).expect("json"),
    );
    assert!(root["data"].get("parent").is_none());
    assert_eq!(model["data"]["parent"], root["data"]["id"]);

    // normalized drops run_id, time and durations
    let n = events[at("model_reply")].normalized();
    assert!(n.run_id.is_empty() && n.time == 0);
    assert!(matches!(
        n.kind,
        EventKind::ModelReply { duration_ms: 0, .. }
    ));
}

#[tokio::test]
async fn a_second_run_gets_a_new_id() {
    let (a, b) = (Collect::default(), Collect::default());
    run(
        &Bot,
        "hi",
        &script(),
        &AllowDeclared,
        &[&a],
        &Limits::steps(5),
    )
    .await
    .expect("run");
    run(
        &Bot,
        "hi",
        &script(),
        &AllowDeclared,
        &[&b],
        &Limits::steps(5),
    )
    .await
    .expect("run");
    assert_ne!(
        a.0.lock().expect("lock")[0].run_id,
        b.0.lock().expect("lock")[0].run_id
    );
}

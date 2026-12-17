// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Offline replay and interrupted logs. A replay never runs a tool, a model or
//! the user's policy, and never waits for the clock.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use marlene::mock::{self, MockModel};
use marlene::{
    AllowDeclared, CallContext, Decision, Error, Event, EventKind, JsonlSink, Limits, LogSink,
    Model, ModelError, ModelRequest, ModelResponse, Policy, PolicyError, Skill, SkillCtx, Tool,
    ToolError, ToolSpec, cli, read_log, read_log_partial, replay,
};
mod common;
use common::run;
use serde_json::{Value, json};

/// A tool that counts its runs and takes `delay` to answer.
struct Work(Arc<AtomicUsize>, Duration);

#[async_trait]
impl Tool for Work {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "work".into(),
            description: "work".into(),
            input_schema: json!({"type": "object"}),
        }
    }
    async fn call(&self, input: Value) -> Result<Value, ToolError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(self.1).await;
        Ok(json!({"did": input}))
    }
}

struct Pack(Arc<AtomicUsize>, Duration);

#[async_trait]
impl Skill for Pack {
    fn name(&self) -> &str {
        "work"
    }
    fn description(&self) -> &str {
        "test skill"
    }
    async fn run(&self, input: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        ctx.call("work", input).await
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        vec![Box::new(Work(self.0.clone(), self.1))]
    }
}

struct Bot(Arc<AtomicUsize>, Duration);

impl Bot {
    fn new(delay: Duration) -> Self {
        Self(Arc::default(), delay)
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
        vec![Box::new(Pack(self.0.clone(), self.1))]
    }
}

/// Denies the calls to `work` and counts how often it is asked about them.
#[derive(Default)]
struct Deny(AtomicUsize);

#[async_trait]
impl Policy for Deny {
    async fn check(&self, cx: &CallContext<'_>) -> Result<Decision, PolicyError> {
        let call = cx.call;
        if call.name != "work" {
            return Ok(Decision::Allow);
        }
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(Decision::Deny("closed".into()))
    }
}

#[derive(Clone)]
struct SlowModel(MockModel);

#[async_trait]
impl Model for SlowModel {
    async fn converse(&self, request: ModelRequest) -> Result<ModelResponse, ModelError> {
        tokio::time::sleep(Duration::from_secs(3600)).await;
        self.0.converse(request).await
    }
    fn name(&self) -> &str {
        "slow"
    }
}

#[derive(Default)]
struct Collect(Mutex<Vec<Event>>);

impl Collect {
    fn events(&self) -> Vec<Event> {
        self.0.lock().expect("lock").clone()
    }
}

impl LogSink for Collect {
    fn record(&self, event: &Event) -> std::io::Result<()> {
        self.0.lock().expect("lock").push(event.clone());
        Ok(())
    }
}

fn normalized(events: &[Event]) -> Vec<Event> {
    events.iter().map(Event::normalized).collect()
}

fn work() -> MockModel {
    MockModel::new([
        mock::tool_use("1", "work", json!({"n": 1})),
        mock::text("done"),
    ])
}

/// Replay `events` and check nothing real ran: same result or same error text,
/// same events, tool and policy untouched, and no waiting.
async fn replays_offline(
    events: Vec<Event>,
    original: Result<String, String>,
    bot: &Bot,
    policy: Option<&Deny>,
) {
    let (ran, asked) = (bot.ran(), policy.map(|p| p.0.load(Ordering::SeqCst)));
    let again = Collect::default();
    let began = Instant::now();
    let replayed = replay(&events, &[&again]).await;
    assert!(
        began.elapsed() < Duration::from_millis(500),
        "replay waited"
    );
    let replayed = replayed.map(|r| r.text()).map_err(|e| e.to_string());
    assert_eq!(replayed, original);
    assert_eq!(normalized(&again.events()), normalized(&events));
    assert_eq!(bot.ran(), ran, "replay ran a tool");
    assert_eq!(
        policy.map(|p| p.0.load(Ordering::SeqCst)),
        asked,
        "replay asked the policy"
    );
}

#[tokio::test]
async fn replay_of_a_normal_run_runs_nothing() {
    let (bot, log, model) = (Bot::new(Duration::ZERO), Collect::default(), work());
    let result = run(
        &bot,
        "go",
        &model,
        &AllowDeclared,
        &[&log],
        &Limits::default(),
    )
    .await
    .expect("run");
    assert_eq!(bot.ran(), 1);
    replays_offline(log.events(), Ok(result.text()), &bot, None).await;
}

#[tokio::test]
async fn replay_of_a_denied_call_repeats_the_denial() {
    let (bot, log, policy) = (
        Bot::new(Duration::ZERO),
        Collect::default(),
        Deny::default(),
    );
    let result = run(&bot, "go", &work(), &policy, &[&log], &Limits::default())
        .await
        .expect("run");
    assert_eq!((bot.ran(), policy.0.load(Ordering::SeqCst)), (0, 1));
    replays_offline(log.events(), Ok(result.text()), &bot, Some(&policy)).await;
}

#[tokio::test]
async fn replay_of_each_limit_repeats_the_error_without_the_clock() {
    // steps
    let (bot, log) = (Bot::new(Duration::ZERO), Collect::default());
    let model = MockModel::with_handler(|_| Ok(mock::tool_use("1", "work", json!({}))));
    let error = run(
        &bot,
        "go",
        &model,
        &AllowDeclared,
        &[&log],
        &Limits::steps(2),
    )
    .await
    .expect_err("steps");
    replays_offline(log.events(), Err(error.to_string()), &bot, None).await;

    // tokens
    let (bot, log) = (Bot::new(Duration::ZERO), Collect::default());
    let model = MockModel::new([mock::with_usage(
        mock::tool_use("1", "work", json!({})),
        20,
        5,
    )]);
    let limits = Limits {
        max_total_tokens: Some(10),
        ..Limits::default()
    };
    let error = run(&bot, "go", &model, &AllowDeclared, &[&log], &limits)
        .await
        .expect_err("tokens");
    assert_eq!(bot.ran(), 0);
    replays_offline(log.events(), Err(error.to_string()), &bot, None).await;

    // time, while the model is called
    let (bot, log) = (Bot::new(Duration::ZERO), Collect::default());
    let limits = Limits {
        max_time: Some(Duration::from_millis(30)),
        ..Limits::default()
    };
    let error = run(
        &bot,
        "go",
        &SlowModel(work()),
        &AllowDeclared,
        &[&log],
        &limits,
    )
    .await
    .expect_err("time");
    replays_offline(log.events(), Err(error.to_string()), &bot, None).await;
}

/// A run cut off by the deadline while its tool runs.
async fn cut_off_tool() -> (Bot, Vec<Event>) {
    let (bot, log) = (Bot::new(Duration::from_secs(3600)), Collect::default());
    let limits = Limits {
        max_time: Some(Duration::from_millis(30)),
        ..Limits::default()
    };
    run(&bot, "go", &work(), &AllowDeclared, &[&log], &limits)
        .await
        .expect_err("time");
    (bot, log.events())
}

async fn replay_error(events: &[Event]) -> String {
    match replay(events, &[]).await {
        Err(Error::Replay(message)) => message,
        other => panic!("expected a replay error, got {other:?}"),
    }
}

#[tokio::test]
async fn replay_stops_at_an_interrupted_tool_without_running_it() {
    let (bot, events) = cut_off_tool().await;
    assert_eq!(bot.ran(), 1);
    // only the tool: the skill call above it is open because the tool is
    assert_eq!(marlene::unknown_outcomes(&events).len(), 1);
    let message = replay_error(&events).await;
    assert!(
        message.contains("outcome unknown") && message.contains("`work`"),
        "{message}"
    );
    assert_eq!(bot.ran(), 1, "replay must not run the tool");
}

#[tokio::test]
async fn replay_refuses_a_log_that_was_cut_short() {
    let (bot, log) = (Bot::new(Duration::ZERO), Collect::default());
    run(
        &bot,
        "go",
        &work(),
        &AllowDeclared,
        &[&log],
        &Limits::default(),
    )
    .await
    .expect("run");
    let events = log.events();
    // The first `tool_result` is the skill's inner call; the run's one ends the skill call.
    let position = |kind: &str| {
        let is = |e: &Event| serde_json::to_value(e).expect("json")["type"] == kind;
        match kind {
            "tool_result" => events.iter().rposition(is),
            _ => events.iter().position(is),
        }
        .expect(kind)
    };
    // a crash right after each kind of event
    let cut = |kind: &str| events[..=position(kind)].to_vec();
    assert!(
        replay_error(&cut("tool_call"))
            .await
            .contains("no allowed or denied")
    );
    // a crash right after the last tool of the skill started
    let tool = events
        .iter()
        .rposition(
            |e| matches!(&e.kind, EventKind::ToolStarted { id } if id.matches('.').count() == 2),
        )
        .expect("inner tool");
    assert!(
        replay_error(&events[..=tool])
            .await
            .contains("outcome unknown")
    );
    for kind in ["model_request", "model_reply", "allowed", "tool_result"] {
        let message = replay_error(&cut(kind)).await;
        assert!(message.contains("interrupted"), "{kind}: {message}");
    }
    assert!(replay_error(&[]).await.contains("no run"));
}

async fn show(_: &Bot, path: &Path) -> String {
    let args = ["show".to_string(), path.display().to_string()];
    let build = |_: &marlene::Profile| -> Result<Box<dyn marlene::Agent>, Error> {
        Err(Error::Config("show builds no agent".into()))
    };
    cli::execute(&build, &AllowDeclared, &args, Path::new("."))
        .await
        .expect("show")
}

#[tokio::test]
async fn show_marks_an_unknown_outcome_and_survives_a_crash_cut_log() {
    let dir = std::env::temp_dir().join(format!("marlene-replay-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("run.jsonl");
    let (bot, file) = (
        Bot::new(Duration::from_secs(3600)),
        JsonlSink::open(&path).expect("open"),
    );
    let limits = Limits {
        max_time: Some(Duration::from_millis(30)),
        ..Limits::default()
    };
    run(&bot, "go", &work(), &AllowDeclared, &[&file], &limits)
        .await
        .expect_err("time");

    let shown = show(&bot, &path).await;
    let started = shown
        .lines()
        .find(|l| l.contains("outcome unknown"))
        .expect("a line marked unknown");
    assert!(started.contains("started 1.2.1"), "the tool: {shown}");
    assert_eq!(shown.matches("outcome unknown").count(), 1, "{shown}");
    assert!(
        !shown.contains("interrupted"),
        "this log ends with an error event: {shown}"
    );

    // a crash: no end, and the last line half written
    let full = std::fs::read_to_string(&path).expect("read");
    let lines: Vec<_> = full.lines().collect();
    let keep = lines
        .iter()
        .rposition(|l| l.contains("tool_started"))
        .expect("started")
        + 1;
    let half = &lines[keep][..lines[keep].len() / 2];
    std::fs::write(&path, format!("{}\n{half}", lines[..keep].join("\n"))).expect("write");

    let (events, cut) = read_log_partial(&path).expect("partial");
    assert!(cut && events.len() == keep);
    assert_eq!(read_log(&path).expect("read").len(), keep);
    let shown = show(&bot, &path).await;
    assert!(shown.contains("outcome unknown"), "{shown}");
    assert!(
        shown.contains("interrupted") && shown.contains("half written"),
        "{shown}"
    );
    assert!(replay_error(&events).await.contains("outcome unknown"));

    // damage in the middle is still an error
    let mut bad = lines[..3].join("\n");
    bad.push_str("\n{not json}\n");
    bad.push_str(lines[3]);
    std::fs::write(&path, bad).expect("write");
    assert!(read_log(&path).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

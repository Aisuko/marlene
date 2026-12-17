// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Skills that orchestrate tools: order, governance of inner calls, replay,
//! the time limit and `show`.

use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use marlene::mock::{self, MockModel};
use marlene::{
    AllowDeclared, CallContext, Decision, Error, Event, EventKind, Limits, LogSink, Policy,
    PolicyError, Skill, SkillCtx, Tool, ToolError, ToolSpec, format_log, replay,
};
mod common;
use common::run;
use serde_json::{Value, json};

type Ran = Arc<Mutex<Vec<String>>>;

/// A tool that records its name when it runs, then sleeps `delay`.
struct Rec(&'static str, Ran, Duration, bool);

#[async_trait]
impl Tool for Rec {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.0.into(),
            description: "test tool".into(),
            input_schema: json!({"type": "object"}),
        }
    }
    async fn call(&self, input: Value) -> Result<Value, ToolError> {
        self.1.lock().expect("lock").push(self.0.into());
        tokio::time::sleep(self.2).await;
        match self.3 {
            true => Err(ToolError::Failed(format!("{} failed", self.0))),
            false => Ok(json!({self.0: input})),
        }
    }
}

/// Default `run`: tools `a`, `b`, `c` in this order (`c` fails).
struct Multi(Ran, Duration);

impl Skill for Multi {
    fn name(&self) -> &str {
        "multi"
    }
    fn description(&self) -> &str {
        "runs a, b and c"
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        ["a", "b", "c"]
            .iter()
            .map(|n| Box::new(Rec(n, self.0.clone(), self.1, *n == "c")) as Box<dyn Tool>)
            .collect()
    }
}

/// Custom `run`: asks for a tool it does not own, then pipes `a` into itself.
struct Sneaky(Ran);

#[async_trait]
impl Skill for Sneaky {
    fn name(&self) -> &str {
        "sneaky"
    }
    fn description(&self) -> &str {
        "tries a foreign tool"
    }
    fn input_schema(&self) -> Value {
        json!({"type": "object", "properties": {"q": {"type": "string"}}})
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        vec![Box::new(Rec("a", self.0.clone(), Duration::ZERO, false))]
    }
    async fn run(&self, input: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        let foreign = ctx.call("c", input.clone()).await;
        assert!(ctx.call_id().starts_with("1."));
        let first = ctx.call("a", input).await?;
        let second = ctx.call("a", first).await?;
        Ok(json!({"foreign": foreign.is_err(), "second": second}))
    }
}

struct Bot(Ran, Duration);

impl Bot {
    fn new(delay: Duration) -> Self {
        Self(Ran::default(), delay)
    }
    fn ran(&self) -> Vec<String> {
        self.0.lock().expect("lock").clone()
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
        vec![
            Box::new(Multi(self.0.clone(), self.1)),
            Box::new(Sneaky(self.0.clone())),
        ]
    }
}

/// Denies the tools named in `.0`, counts every check.
struct DenyNamed(&'static [&'static str], AtomicUsize);

#[async_trait]
impl Policy for DenyNamed {
    async fn check(&self, cx: &CallContext<'_>) -> Result<Decision, PolicyError> {
        let call = cx.call;
        self.1.fetch_add(1, Ordering::SeqCst);
        Ok(match self.0.contains(&call.name.as_str()) {
            true => Decision::Deny("not today".into()),
            false => Decision::Allow,
        })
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
    fn record(&self, event: &Event) -> io::Result<()> {
        self.0.lock().expect("lock").push(event.clone());
        Ok(())
    }
}

fn normalized(events: &[Event]) -> Vec<Event> {
    events.iter().map(Event::normalized).collect()
}

fn call_multi() -> MockModel {
    MockModel::new([
        mock::tool_use("1", "multi", json!({"x": 1})),
        mock::text("done"),
    ])
}

fn sent(model: &MockModel) -> Value {
    let message = model.last_request().expect("request").messages.pop();
    serde_json::to_value(message.expect("message").tool_results()[0]).expect("json")
}

#[tokio::test]
async fn the_model_sees_skills_not_tools() {
    let (bot, model) = (Bot::new(Duration::ZERO), call_multi());
    run(&bot, "go", &model, &AllowDeclared, &[], &Limits::steps(5))
        .await
        .expect("run");
    let tools = model.requests().remove(0).tools;
    let names: Vec<_> = tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["multi", "sneaky"]);
    assert_eq!(tools[0].description, "runs a, b and c");
    assert_eq!(tools[0].input_schema, json!({"type": "object"}));
    assert_eq!(tools[1].input_schema["properties"]["q"]["type"], "string");
}

#[tokio::test]
async fn tools_run_one_by_one_and_results_come_back_in_tool_order() {
    let (bot, model, log) = (
        Bot::new(Duration::from_millis(5)),
        call_multi(),
        Collect::default(),
    );
    run(
        &bot,
        "go",
        &model,
        &AllowDeclared,
        &[&log],
        &Limits::steps(5),
    )
    .await
    .expect("run");
    assert_eq!(bot.ran(), ["a", "b", "c"]);
    let result = sent(&model);
    assert_eq!(
        result["is_error"], false,
        "the skill result is not an error"
    );
    assert_eq!(
        result["content"],
        json!([
            {"tool": "a", "is_error": false, "output": {"a": {"x": 1}}},
            {"tool": "b", "is_error": false, "output": {"b": {"x": 1}}},
            {"tool": "c", "is_error": true, "output": "c failed"},
        ])
    );
    // nested ids, each inner call linked to the skill call
    let calls: Vec<_> = log
        .events()
        .into_iter()
        .filter_map(|e| match e.kind {
            EventKind::ToolCall {
                id, name, parent, ..
            } => Some((id, name, parent)),
            _ => None,
        })
        .collect();
    let call = |i: &str, n: &str, p: Option<&str>| (i.into(), n.into(), p.map(String::from));
    assert_eq!(
        calls,
        [
            call("1", "bot", None),
            call("1.1", "model", Some("1")),
            call("1.2", "multi", Some("1")),
            call("1.2.1", "a", Some("1.2")),
            call("1.2.2", "b", Some("1.2")),
            call("1.2.3", "c", Some("1.2")),
            call("1.3", "model", Some("1")),
        ]
    );
}

#[tokio::test]
async fn a_denied_inner_call_does_not_run_and_is_logged() {
    let (bot, model, log) = (Bot::new(Duration::ZERO), call_multi(), Collect::default());
    let policy = DenyNamed(&["b"], AtomicUsize::new(0));
    run(&bot, "go", &model, &policy, &[&log], &Limits::steps(5))
        .await
        .expect("run");
    assert_eq!(bot.ran(), ["a", "c"], "b must not run; the others still do");
    assert_eq!(
        policy.1.load(Ordering::SeqCst),
        7,
        "root, two model calls, the skill call and three tools"
    );
    let denied: Vec<_> = log
        .events()
        .into_iter()
        .filter_map(|e| match e.kind {
            EventKind::Denied { id, reason } => Some((id, reason)),
            _ => None,
        })
        .collect();
    assert_eq!(denied, [("1.2.2".to_string(), "not today".to_string())]);
    let content = sent(&model)["content"].clone();
    assert_eq!(content[1]["is_error"], true);
    assert_eq!(content[1]["output"], "denied: not today");
}

#[tokio::test]
async fn a_denied_skill_never_runs_its_tools() {
    let (bot, model) = (Bot::new(Duration::ZERO), call_multi());
    let policy = DenyNamed(&["multi"], AtomicUsize::new(0));
    run(&bot, "go", &model, &policy, &[], &Limits::steps(5))
        .await
        .expect("run");
    assert!(bot.ran().is_empty());
    // the root, the two model calls and the denied skill call
    assert_eq!(policy.1.load(Ordering::SeqCst), 4);
    assert_eq!(sent(&model)["content"], "denied: not today");
}

#[tokio::test]
async fn a_skill_cannot_call_a_tool_it_does_not_own() {
    let (bot, log) = (Bot::new(Duration::ZERO), Collect::default());
    let model = MockModel::new([
        mock::tool_use("1", "sneaky", json!({"q": "x"})),
        mock::text("done"),
    ]);
    let policy = DenyNamed(&[], AtomicUsize::new(0));
    run(&bot, "go", &model, &policy, &[&log], &Limits::steps(5))
        .await
        .expect("run");
    // `c` belongs to `multi`, so it is denied by the allowlist; the policy is not asked.
    assert_eq!(bot.ran(), ["a", "a"]);
    assert_eq!(
        policy.1.load(Ordering::SeqCst),
        6,
        "root, two model calls, the skill and two `a` calls"
    );
    let reasons: Vec<_> = log
        .events()
        .into_iter()
        .filter_map(|e| match e.kind {
            EventKind::Denied { reason, .. } => Some(reason),
            _ => None,
        })
        .collect();
    assert_eq!(reasons, ["`c` is not declared by the skill"]);
    assert_eq!(sent(&model)["content"]["foreign"], true);
}

#[tokio::test]
async fn a_skill_run_replays_to_the_same_output_with_no_live_calls() {
    let (bot, log) = (Bot::new(Duration::ZERO), Collect::default());
    let policy = DenyNamed(&["b"], AtomicUsize::new(0));
    let model = MockModel::new([
        mock::tool_use("1", "multi", json!({"x": 1})),
        mock::tool_use("1", "sneaky", json!({"q": "x"})),
        mock::text("done"),
    ]);
    let original = run(&bot, "go", &model, &policy, &[&log], &Limits::steps(5))
        .await
        .expect("run");
    let (ran, asked) = (bot.ran(), policy.1.load(Ordering::SeqCst));
    let (events, again) = (log.events(), Collect::default());
    let replayed = replay(&events, &[&again]).await.expect("replay");
    assert_eq!(replayed.output, original.output);
    assert_eq!(normalized(&again.events()), normalized(&events));
    assert_eq!(bot.ran(), ran, "replay ran a tool");
    assert_eq!(
        policy.1.load(Ordering::SeqCst),
        asked,
        "replay asked the policy"
    );
    assert_eq!(model.remaining(), 0);
}

#[tokio::test]
async fn the_time_limit_cuts_off_a_tool_inside_a_skill() {
    let (bot, log) = (Bot::new(Duration::from_secs(5)), Collect::default());
    let limits = Limits {
        max_time: Some(Duration::from_millis(50)),
        ..Limits::steps(5)
    };
    let began = Instant::now();
    let error = run(&bot, "go", &call_multi(), &AllowDeclared, &[&log], &limits)
        .await
        .expect_err("cut off");
    assert!(matches!(error, Error::TimeLimit(_)), "{error}");
    assert!(began.elapsed() < Duration::from_secs(2));
    assert_eq!(bot.ran(), ["a"], "later tools must not start");
    let events = log.events();
    // only the running tool: the calls above it are open because it is
    assert_eq!(marlene::unknown_outcomes(&events).len(), 1);
    let text = format_log(&events).join("\n");
    assert_eq!(text.matches("outcome unknown").count(), 1, "{text}");
}

/// Fails when the first tool of the skill (`1.2.1`) starts, as a full disk would.
struct FailOnInner;

impl LogSink for FailOnInner {
    fn record(&self, event: &Event) -> io::Result<()> {
        match &event.kind {
            EventKind::ToolStarted { id } if id == "1.2.1" => Err(io::Error::other("disk full")),
            _ => Ok(()),
        }
    }
}

#[tokio::test]
async fn a_failing_sink_inside_a_skill_ends_the_run_and_the_tool_does_not_run() {
    let bot = Bot::new(Duration::ZERO);
    let error = run(
        &bot,
        "go",
        &call_multi(),
        &AllowDeclared,
        &[&FailOnInner],
        &Limits::steps(5),
    )
    .await
    .expect_err("log error");
    assert!(matches!(error, Error::Log(_)), "{error}");
    assert!(bot.ran().is_empty());
}

#[tokio::test]
async fn show_makes_clear_which_tool_calls_belong_to_which_skill() {
    let (bot, log) = (Bot::new(Duration::ZERO), Collect::default());
    run(
        &bot,
        "go",
        &call_multi(),
        &AllowDeclared,
        &[&log],
        &Limits::steps(5),
    )
    .await
    .expect("run");
    let lines = format_log(&log.events());
    let skill = lines
        .iter()
        .find(|l| l.contains("call 1.2 multi"))
        .expect("skill line");
    assert!(skill.starts_with("  [1] call 1.2 multi"), "{skill}");
    assert!(skill.ends_with("(in 1)"), "{skill}");
    let inner: Vec<_> = lines.iter().filter(|l| l.starts_with("    ")).collect();
    // each of three tools: call, allowed, started, result
    assert_eq!(inner.len(), 12, "{lines:#?}");
    assert!(inner[0].contains("call 1.2.1 a") && inner[0].ends_with("(in 1.2)"));
    // the skill's own started/result lines sit one level up
    assert!(lines.iter().any(|l| l.starts_with("  [1] started 1.2")));
    assert!(lines.iter().any(|l| l.starts_with("  [1] result 1.2 ")));
    // the root is not indented
    assert!(lines.iter().any(|l| l.starts_with("[0] call 1 bot")));
}

#[tokio::test]
async fn duplicate_names_are_errors() {
    struct Twice(bool);
    impl Skill for Twice {
        fn name(&self) -> &str {
            "twice"
        }
        fn description(&self) -> &str {
            "d"
        }
        fn tools(&self) -> Vec<Box<dyn Tool>> {
            let ran = Ran::default();
            match self.0 {
                true => vec![
                    Box::new(Rec("t", ran.clone(), Duration::ZERO, false)),
                    Box::new(Rec("t", ran, Duration::ZERO, false)),
                ],
                false => vec![],
            }
        }
    }
    struct Dup(bool);
    impl common::Pack for Dup {
        fn name(&self) -> &str {
            "dup"
        }
        fn instructions(&self) -> &str {
            "x"
        }
        fn skills(&self) -> Vec<Box<dyn Skill>> {
            match self.0 {
                true => vec![Box::new(Twice(true))],
                false => vec![Box::new(Twice(false)), Box::new(Twice(false))],
            }
        }
    }
    for (tools, expect) in [(true, "twice/t"), (false, "dup/twice")] {
        let model = MockModel::new([mock::text("unused")]);
        let error = run(
            &Dup(tools),
            "go",
            &model,
            &AllowDeclared,
            &[],
            &Limits::steps(2),
        )
        .await
        .expect_err("duplicate");
        assert!(
            matches!(&error, Error::DuplicateTool(n) if n == expect),
            "{error}"
        );
        assert_eq!(model.call_count(), 0);
    }
}

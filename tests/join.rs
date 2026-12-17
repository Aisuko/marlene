// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Parallel calls inside a skill: `SkillCtx::join`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use marlene::{
    Agent, AllowDeclared, Call, CallContext, Decision, Error, Event, EventKind, Limits, Policy,
    PolicyError, Skill, SkillCtx, Tool, ToolError, ToolSpec, replay, run,
};
use serde_json::{Value, json};
mod common;
use common::Collect;

/// What the sleepers saw: finish order and the most running at once.
#[derive(Default)]
struct Seen {
    finished: Mutex<Vec<String>>,
    running: AtomicUsize,
    most: AtomicUsize,
}

/// A sub-skill that sleeps `ms`, then calls its `echo` tool.
struct Sleeper {
    name: String,
    ms: u64,
    seen: Arc<Seen>,
}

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
        Ok(input)
    }
}

#[async_trait]
impl Skill for Sleeper {
    fn name(&self) -> &str {
        &self.name
    }
    fn description(&self) -> &str {
        "sleeps"
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        vec![Box::new(Echo)]
    }
    async fn run(&self, input: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        let now = self.seen.running.fetch_add(1, Ordering::SeqCst) + 1;
        self.seen.most.fetch_max(now, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(self.ms)).await;
        self.seen.running.fetch_sub(1, Ordering::SeqCst);
        self.seen
            .finished
            .lock()
            .expect("lock")
            .push(self.name.clone());
        ctx.call("echo", json!({"from": self.name, "got": input}))
            .await
    }
}

/// Root: joins the three sleepers (and maybe a tool), returns all results.
struct Root {
    sleepers: Vec<Sleeper>,
}

#[async_trait]
impl Skill for Root {
    fn name(&self) -> &str {
        "root"
    }
    fn description(&self) -> &str {
        "joins"
    }
    fn skills(&self) -> Vec<&dyn Skill> {
        self.sleepers.iter().map(|s| s as &dyn Skill).collect()
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        vec![Box::new(Echo)]
    }
    async fn run(&self, _: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        let mut calls: Vec<Call> = self
            .sleepers
            .iter()
            .map(|s| Call::skill(&s.name, json!({"n": s.ms})))
            .collect();
        calls.push(Call::tool("echo", json!({"tool": true})));
        let results = ctx.join(calls).await;
        Ok(Value::Array(
            results
                .into_iter()
                .map(|r| r.unwrap_or_else(|e| json!({"error": e.to_string()})))
                .collect(),
        ))
    }
}

struct Bot {
    ms: [u64; 3],
    seen: Arc<Seen>,
}

impl Bot {
    fn new(ms: [u64; 3]) -> Self {
        Self {
            ms,
            seen: Arc::default(),
        }
    }
}

impl Agent for Bot {
    fn name(&self) -> &str {
        "bot"
    }
    fn skill(&self) -> Box<dyn Skill> {
        let sleepers = ["a", "b", "c"]
            .iter()
            .zip(self.ms)
            .map(|(name, ms)| Sleeper {
                name: name.to_string(),
                ms,
                seen: self.seen.clone(),
            })
            .collect();
        Box::new(Root { sleepers })
    }
}

/// Denies the sub-skill `b`.
struct DenyB;

#[async_trait]
impl Policy for DenyB {
    async fn check(&self, cx: &CallContext<'_>) -> Result<Decision, PolicyError> {
        Ok(match cx.call.name.as_str() {
            "b" => Decision::Deny("not b".into()),
            _ => Decision::Allow,
        })
    }
}

fn calls(events: &[Event]) -> Vec<(String, String, Option<String>)> {
    events
        .iter()
        .filter_map(|e| match &e.kind {
            EventKind::ToolCall {
                id, name, parent, ..
            } => Some((id.clone(), name.clone(), parent.clone())),
            _ => None,
        })
        .collect()
}

fn from(output: &Value, i: usize) -> &Value {
    &output[i]["from"]
}

#[tokio::test]
async fn three_sub_skills_run_at_once_and_return_in_order() {
    let bot = Bot::new([60, 10, 30]);
    let log = Collect::default();
    let began = Instant::now();
    let result = run(&bot, "go", &AllowDeclared, &[&log], &Limits::default())
        .await
        .expect("run");
    assert!(
        began.elapsed() < Duration::from_millis(90),
        "ran one by one"
    );
    let finished = bot.seen.finished.lock().expect("lock").clone();
    assert_eq!(finished, ["b", "c", "a"], "finish order follows the delays");
    assert_eq!(bot.seen.most.load(Ordering::SeqCst), 3);
    let out = &result.output;
    assert_eq!(
        (from(out, 0), from(out, 1), from(out, 2)),
        (&json!("a"), &json!("b"), &json!("c"))
    );
    assert_eq!(out[1]["got"], json!({"n": 10}));
    assert_eq!(out[3], json!({"tool": true}));
}

#[tokio::test]
async fn events_carry_ids_in_call_order_and_their_parents() {
    let bot = Bot::new([30, 10, 20]);
    let log = Collect::default();
    run(&bot, "go", &AllowDeclared, &[&log], &Limits::default())
        .await
        .expect("run");
    let mut seen = calls(&log.events());
    // Ids are given in call order, whatever order the calls finish in.
    assert_eq!(
        seen[..5],
        [
            ("1".into(), "root".into(), None),
            ("1.1".into(), "a".into(), Some("1".into())),
            ("1.2".into(), "b".into(), Some("1".into())),
            ("1.3".into(), "c".into(), Some("1".into())),
            ("1.4".into(), "echo".into(), Some("1".into())),
        ]
    );
    seen.sort();
    let nested: Vec<_> = seen
        .iter()
        .filter(|c| c.1 == "echo" && c.0 != "1.4")
        .collect();
    assert_eq!(
        nested,
        [
            &("1.1.1".into(), "echo".into(), Some("1.1".into())),
            &("1.2.1".into(), "echo".into(), Some("1.2".into())),
            &("1.3.1".into(), "echo".into(), Some("1.3".into())),
        ]
    );
}

#[tokio::test]
async fn a_denied_call_does_not_stop_the_others() {
    let bot = Bot::new([5, 5, 5]);
    let result = run(&bot, "go", &DenyB, &[], &Limits::default())
        .await
        .expect("run");
    let out = &result.output;
    assert_eq!(out[1], json!({"error": "denied: not b"}));
    assert_eq!((from(out, 0), from(out, 2)), (&json!("a"), &json!("c")));
    let mut finished = bot.seen.finished.lock().expect("lock").clone();
    finished.sort();
    assert_eq!(finished, ["a", "c"]);
}

#[tokio::test]
async fn max_parallel_one_runs_one_at_a_time() {
    let bot = Bot::new([20, 5, 10]);
    let limits = Limits {
        max_parallel: Some(1),
        ..Limits::default()
    };
    let result = run(&bot, "go", &AllowDeclared, &[], &limits)
        .await
        .expect("run");
    assert_eq!(bot.seen.most.load(Ordering::SeqCst), 1);
    assert_eq!(*bot.seen.finished.lock().expect("lock"), ["a", "b", "c"]);
    assert_eq!(from(&result.output, 2), &json!("c"));

    let two = Bot::new([20, 20, 20]);
    let limits = Limits {
        max_parallel: Some(2),
        ..Limits::default()
    };
    run(&two, "go", &AllowDeclared, &[], &limits)
        .await
        .expect("run");
    assert_eq!(two.seen.most.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn the_time_limit_cuts_off_every_running_call() {
    let bot = Bot::new([3_600_000; 3]);
    let log = Collect::default();
    let limits = Limits {
        max_time: Some(Duration::from_millis(100)),
        ..Limits::default()
    };
    let began = Instant::now();
    let err = run(&bot, "go", &AllowDeclared, &[&log], &limits)
        .await
        .expect_err("cut off");
    assert!(began.elapsed() < Duration::from_secs(2));
    assert!(matches!(err, Error::TimeLimit(_)), "{err}");
    assert!(bot.seen.finished.lock().expect("lock").is_empty());
    assert_eq!(
        bot.seen.running.load(Ordering::SeqCst),
        3,
        "all three started"
    );
    let events = log.events();
    let unknown: Vec<_> = marlene::unknown_outcomes(&events)
        .into_iter()
        .filter_map(|i| match &events[i].kind {
            EventKind::ToolStarted { id } => Some(id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(unknown, ["1.1", "1.2", "1.3"]);
}

#[tokio::test]
async fn a_parallel_run_replays_with_the_same_output() {
    let bot = Bot::new([30, 5, 15]);
    let (log, again) = (Collect::default(), Collect::default());
    let result = run(&bot, "go", &AllowDeclared, &[&log], &Limits::default())
        .await
        .expect("run");
    let replayed = replay(&log.events(), &[&again]).await.expect("replay");
    assert_eq!(replayed.output, result.output);
    // Same calls, same ids and parents (replay issues them one by one).
    let (mut a, mut b) = (calls(&log.events()), calls(&again.events()));
    a.sort();
    b.sort();
    assert_eq!(a, b);

    // A denied parallel call replays too.
    let (log, again) = (Collect::default(), Collect::default());
    let denied = run(
        &Bot::new([5, 5, 5]),
        "go",
        &DenyB,
        &[&log],
        &Limits::default(),
    )
    .await
    .expect("run");
    let replayed = replay(&log.events(), &[&again]).await.expect("replay");
    assert_eq!(replayed.output, denied.output);
}

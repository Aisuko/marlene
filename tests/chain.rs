// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! The hash-chained log and `verify`.

use marlene::chain::{GENESIS, event_hash};
use marlene::mock::{self, MockModel, ModelSkill};
use marlene::{
    Agent, AllowDeclared, Event, JsonlSink, Limits, LlmLoop, MemorySink, Skill, read_log, replay,
    run, verify,
};
use serde_json::json;

struct Bot;

impl Agent for Bot {
    fn name(&self) -> &str {
        "bot"
    }
    fn skill(&self) -> Box<dyn Skill> {
        let model = MockModel::new([
            mock::tool_use("1", "nope", json!({"x": 1.5, "t": 0.7})),
            mock::text("done"),
        ]);
        Box::new(LlmLoop::new("bot", "x", "model").skill(ModelSkill::new("model", model)))
    }
}

async fn logged() -> Vec<Event> {
    let log = MemorySink::new();
    run(&Bot, "go", &AllowDeclared, &[&log], &Limits::default())
        .await
        .expect("run");
    log.take()
}

fn reason(events: &[Event]) -> (usize, String) {
    let broken = verify(events).expect_err("broken");
    (broken.position, broken.reason)
}

#[tokio::test]
async fn a_clean_log_verifies() {
    let events = logged().await;
    assert_eq!(verify(&events), Ok(1));
    assert_eq!(events[0].prev_hash, GENESIS);
    for pair in events.windows(2) {
        assert_eq!(pair[1].prev_hash, pair[0].hash);
    }
    for e in &events {
        assert_eq!(e.hash, event_hash(e));
        assert_eq!(e.hash.len(), 64);
    }
    // Through a JSONL file and back, too.
    let path = std::env::temp_dir().join(format!("marlene-chain-{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let file = JsonlSink::open(&path).expect("open");
    run(&Bot, "go", &AllowDeclared, &[&file], &Limits::default())
        .await
        .expect("run");
    run(&Bot, "again", &AllowDeclared, &[&file], &Limits::default())
        .await
        .expect("run");
    assert_eq!(verify(&read_log(&path).expect("read")), Ok(2), "two runs");
}

#[tokio::test]
async fn an_edited_event_is_detected() {
    let mut events = logged().await;
    if let marlene::EventKind::Start { input, .. } = &mut events[1].kind {
        *input = "something else".into();
    }
    assert_eq!(
        reason(&events),
        (2, "hash does not match the event: it was changed".into())
    );
    // Re-hashing the edited event moves the break to the next one.
    events[1].hash = event_hash(&events[1]);
    let (at, why) = reason(&events);
    assert_eq!(at, 3);
    assert!(why.starts_with("prev_hash does not match"), "{why}");
}

#[tokio::test]
async fn a_deleted_event_is_detected() {
    let mut events = logged().await;
    events.remove(4);
    let (at, why) = reason(&events);
    assert_eq!(at, 5);
    assert_eq!(why, "sequence gap: expected seq 5, found 6");
    // Renumbering does not help: the chain is still broken.
    for (i, e) in events.iter_mut().enumerate() {
        e.seq = i as u64 + 1;
    }
    assert!(reason(&events).1.starts_with("prev_hash does not match"));
}

#[tokio::test]
async fn reordered_events_are_detected() {
    let mut events = logged().await;
    events.swap(3, 4);
    assert_eq!(reason(&events).0, 4);
    let (a, b) = (events[3].seq, events[4].seq);
    events[3].seq = b;
    events[4].seq = a;
    assert!(reason(&events).1.starts_with("prev_hash does not match"));
}

#[tokio::test]
async fn a_replayed_log_verifies() {
    let events = logged().await;
    let again = MemorySink::new();
    replay(&events, &[&again]).await.expect("replay");
    let replayed = again.take();
    assert_eq!(verify(&replayed), Ok(1));
    assert_ne!(replayed[0].run_id, events[0].run_id);
}

#[tokio::test]
async fn a_log_cut_mid_run_verifies_up_to_the_cut() {
    let events = logged().await;
    for cut in [1, 5, events.len() - 1] {
        assert_eq!(verify(&events[..cut]), Ok(1), "cut at {cut}");
    }
    assert_eq!(verify(&[]), Ok(0));
    // A log without hashes (older than the chain) does not verify.
    let mut old = events.clone();
    old.iter_mut()
        .for_each(|e| (e.prev_hash, e.hash) = (String::new(), String::new()));
    assert_eq!(reason(&old).0, 1);
    let broken = verify(&old).expect_err("no hashes");
    assert!(
        broken.to_string().starts_with("event 1 (seq 1): prev_hash"),
        "{broken}"
    );
}

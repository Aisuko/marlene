// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! The memory and channel sinks.

use marlene::mock::{self, MockModel, ModelSkill};
use marlene::{
    Agent, AllowDeclared, ChannelSink, Error, Limits, LlmLoop, LogSink, MemorySink, Skill, run,
    verify,
};
use serde_json::json;

struct Bot;

impl Agent for Bot {
    fn name(&self) -> &str {
        "bot"
    }
    fn skill(&self) -> Box<dyn Skill> {
        let model = MockModel::new([mock::tool_use("1", "x", json!({})), mock::text("done")]);
        Box::new(LlmLoop::new("bot", "x", "model").skill(ModelSkill::new("model", model)))
    }
}

#[tokio::test]
async fn both_sinks_get_every_event_in_order_with_the_chain() {
    let memory = MemorySink::new();
    let (channel, events) = ChannelSink::channel();
    let sinks: [&dyn LogSink; 2] = [&memory, &channel];
    run(&Bot, "go", &AllowDeclared, &sinks, &Limits::default())
        .await
        .expect("run");
    drop(channel);
    let streamed: Vec<_> = events.iter().collect();
    assert_eq!(memory.events(), streamed);
    let kept = memory.take();
    assert!(memory.take().is_empty(), "take empties the sink");
    assert_eq!(kept, streamed);
    assert!(kept.iter().enumerate().all(|(i, e)| e.seq == i as u64 + 1));
    assert_eq!(verify(&kept), Ok(1));
}

#[tokio::test]
async fn a_dropped_receiver_ends_the_run_like_any_failed_sink() {
    let (sender, receiver) = std::sync::mpsc::channel();
    drop(receiver);
    let channel = ChannelSink::new(sender);
    let err = run(&Bot, "go", &AllowDeclared, &[&channel], &Limits::default())
        .await
        .expect_err("no receiver");
    assert!(
        matches!(&err, Error::Log(m) if m.contains("receiver is gone")),
        "{err}"
    );

    // A receiver that hangs up later: the next event fails, the run ends.
    let (channel, receiver) = ChannelSink::channel();
    let memory = MemorySink::new();
    let sinks: [&dyn LogSink; 2] = [&memory, &channel];
    run(&Bot, "go", &AllowDeclared, &sinks, &Limits::default())
        .await
        .expect("listened to");
    let heard = receiver.try_iter().count();
    assert_eq!(heard, memory.take().len());
    drop(receiver);
    let err = run(&Bot, "go", &AllowDeclared, &sinks, &Limits::default())
        .await
        .expect_err("hung up");
    assert!(matches!(err, Error::Log(_)), "{err}");
    // The memory sink came first, so it saw the one event that failed.
    assert_eq!(memory.take().len(), 1);
}

// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! The Markdown run report (`marlene show --report`).

use async_trait::async_trait;
use marlene::chain::{GENESIS, event_hash};
use marlene::mock::{self, MockModel, ModelSkill};
use marlene::{
    Agent, AllowDeclared, Call, CallContext, Decision, Event, EventKind, Limits, LlmLoop,
    MemorySink, Policy, PolicyError, Skill, SkillCtx, ToolError, cli, report, run,
};
use serde_json::{Value, json};

struct Lens(&'static str);

#[async_trait]
impl Skill for Lens {
    fn name(&self) -> &str {
        self.0
    }
    fn description(&self) -> &str {
        "An ethics lens"
    }
    async fn run(&self, _: Value, _: &SkillCtx<'_>) -> Result<Value, ToolError> {
        Ok(json!({"lens": self.0, "concern": false}))
    }
}

/// Runs two lenses at once and cites them.
struct Review([Lens; 2]);

#[async_trait]
impl Skill for Review {
    fn name(&self) -> &str {
        "review"
    }
    fn description(&self) -> &str {
        "Review a plan with two lenses"
    }
    fn skills(&self) -> Vec<&dyn Skill> {
        self.0.iter().map(|l| l as &dyn Skill).collect()
    }
    async fn run(&self, _: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        let joined = ctx
            .join_sourced(vec![
                Call::skill("care", json!({})),
                Call::skill("justice", json!({})),
            ])
            .await;
        ctx.cite(joined.iter().map(|s| s.id.as_str()))?;
        Ok(json!("no concerns"))
    }
}

/// Declares a score of at most 10 and returns 11.
struct Grade;

#[async_trait]
impl Skill for Grade {
    fn name(&self) -> &str {
        "grade"
    }
    fn description(&self) -> &str {
        "Grade the plan"
    }
    fn output_schema(&self) -> Option<Value> {
        Some(json!({"type": "object", "properties": {"score": {"maximum": 10}}}))
    }
    async fn run(&self, _: Value, _: &SkillCtx<'_>) -> Result<Value, ToolError> {
        Ok(json!({"score": 11}))
    }
}

struct Reviewer;

impl Agent for Reviewer {
    fn name(&self) -> &str {
        "reviewer"
    }
    fn skill(&self) -> Box<dyn Skill> {
        let model = MockModel::new([
            mock::tool_uses([
                ("a".into(), "review".into(), json!({"plan": "x"})),
                ("b".into(), "grade".into(), json!({})),
                ("c".into(), "publish".into(), json!({})),
            ]),
            mock::text("Reviewed: no concerns."),
        ]);
        Box::new(
            LlmLoop::new("reviewer", "Review plans.", "model")
                .skill(ModelSkill::new("model", model))
                .skill(Review([Lens("care"), Lens("justice")]))
                .skill(Grade)
                .skill(
                    LlmLoop::new("publish", "Publish.", "model")
                        .with_description("Publish the plan"),
                ),
        )
    }
}

/// Denies `publish`.
struct NoPublish;

#[async_trait]
impl Policy for NoPublish {
    async fn check(&self, cx: &CallContext<'_>) -> Result<Decision, PolicyError> {
        Ok(match cx.call.name.as_str() {
            "publish" => Decision::Deny("publishing needs a human".into()),
            _ => Decision::Allow,
        })
    }
    fn name(&self) -> &'static str {
        "NoPublish"
    }
}

/// A run's log with fixed ids, times and durations, chained again.
async fn fixed_log() -> Vec<Event> {
    let log = MemorySink::new();
    run(
        &Reviewer,
        "Review the plan.",
        &NoPublish,
        &[&log],
        &Limits::steps(5),
    )
    .await
    .expect("run");
    let mut prev = GENESIS.to_string();
    log.take()
        .into_iter()
        .map(|mut e| {
            e.run_id = "run-1".into();
            e.time = 1_700_000_000_000 + e.seq * 10;
            if let EventKind::ModelReply { duration_ms, .. }
            | EventKind::ToolResult { duration_ms, .. } = &mut e.kind
            {
                *duration_ms = 0;
            }
            e.prev_hash = prev.clone();
            e.hash = event_hash(&e);
            prev = e.hash.clone();
            e
        })
        .collect()
}

#[tokio::test]
async fn the_report_of_a_fixed_log_matches_its_snapshot() {
    let text = report(&fixed_log().await);
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/snapshots/report.md");
    if std::env::var_os("UPDATE_SNAPSHOTS").is_some() {
        std::fs::write(&path, &text).expect("write snapshot");
    }
    let expected = std::fs::read_to_string(&path).expect("snapshot (UPDATE_SNAPSHOTS=1 writes it)");
    assert_eq!(text, expected);
}

#[tokio::test]
async fn denied_calls_and_invalid_outputs_appear() {
    let text = report(&fixed_log().await);
    for want in [
        "- Verify: ok (",
        "- Outcome: finished",
        "**publish** (skill): **denied**: publishing needs a human",
        "**grade** (skill): allowed, **invalid output**: /score: 11 is more than 10",
        "- `1.2` review cites `1.2.1` care, `1.2.2` justice",
        "| Model calls | 2 | 5 |",
        "> Reviewed: no concerns.",
        "\"ai_generated\": true",
    ] {
        assert!(text.contains(want), "missing {want:?} in\n{text}");
    }
}

#[tokio::test]
async fn a_tampered_log_shows_a_failed_verify() {
    let mut events = fixed_log().await;
    if let EventKind::Denied { reason, .. } = &mut events
        .iter_mut()
        .find(|e| matches!(e.kind, EventKind::Denied { .. }))
        .expect("a denial")
        .kind
    {
        *reason = "fine".into();
    }
    let text = report(&events);
    assert!(
        text.contains("- Verify: **FAILED**: event ")
            && text.contains("hash does not match the event"),
        "{text}"
    );
}

#[tokio::test]
async fn show_report_writes_the_report_and_odd_logs_still_report() {
    let events = fixed_log().await;
    let path = std::env::temp_dir().join(format!("marlene-report-{}.jsonl", std::process::id()));
    let lines: Vec<String> = events
        .iter()
        .map(|e| serde_json::to_string(e).expect("json"))
        .collect();
    std::fs::write(&path, lines.join("\n")).expect("write");
    let build =
        |_: &marlene::Profile| -> marlene::Result<Box<dyn Agent>> { Ok(Box::new(Reviewer)) };
    let a: Vec<String> = ["show", "--report", path.to_str().expect("utf8")]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let shown = cli::execute(&build, &AllowDeclared, &a, std::path::Path::new("."))
        .await
        .expect("report");
    assert_eq!(shown, report(&events));

    assert!(report(&[]).contains("The log is empty."));
    // Cut inside a lens: interrupted, no output, limits counted from replies.
    let started = events
        .iter()
        .position(|e| matches!(&e.kind, EventKind::ToolStarted { id } if id == "1.2.1"))
        .expect("lens started");
    let cut = &events[..=started];
    let text = report(cut);
    assert!(text.contains("- Outcome: interrupted"), "{text}");
    assert!(text.contains("None: the run did not finish."), "{text}");
    assert!(
        text.contains("`1.2.1` **care** (skill): allowed, **outcome unknown**"),
        "{text}"
    );
    assert!(text.contains("| Model calls | 1 | 5 |"), "{text}");
    // Only a start event: no manifest, no calls.
    let start: Vec<Event> = events
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Start { .. }))
        .cloned()
        .collect();
    let text = report(&start);
    assert!(
        text.contains("No manifest in the log.") && text.contains("## Calls\n\nNone."),
        "{text}"
    );
}

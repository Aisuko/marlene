// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Provenance: a skill cites the calls its result rests on.

use async_trait::async_trait;
use marlene::{
    Agent, AllowDeclared, Call, Event, EventKind, Limits, MemorySink, Skill, SkillCtx, ToolError,
    format_log, replay, run,
};
use serde_json::{Value, json};

/// A lens: answers with its name.
struct Lens(&'static str);

#[async_trait]
impl Skill for Lens {
    fn name(&self) -> &str {
        self.0
    }
    fn description(&self) -> &str {
        "an ethics lens"
    }
    async fn run(&self, _: Value, _: &SkillCtx<'_>) -> Result<Value, ToolError> {
        Ok(json!({"lens": self.0, "ok": true}))
    }
}

/// Runs both lenses in parallel and cites them; `extra` also cites an id
/// that is not a call of this run (and ignores the error).
struct Review {
    lenses: [Lens; 2],
    extra: Option<&'static str>,
}

#[async_trait]
impl Skill for Review {
    fn name(&self) -> &str {
        "review"
    }
    fn description(&self) -> &str {
        "review with two lenses"
    }
    fn skills(&self) -> Vec<&dyn Skill> {
        self.lenses.iter().map(|l| l as &dyn Skill).collect()
    }
    async fn run(&self, _: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        let first = ctx.call_skill_sourced("care", json!({})).await;
        assert_eq!(first.id, "1.1");
        let joined = ctx
            .join_sourced(vec![
                Call::skill("care", json!({})),
                Call::skill("justice", json!({})),
            ])
            .await;
        let ids: Vec<&str> = joined.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, ["1.2", "1.3"]);
        ctx.cite(&ids)?;
        if let Some(bad) = self.extra {
            let e = ctx.cite([bad]).expect_err("unknown id");
            assert_eq!(
                e.to_string(),
                format!("cited call(s) not in this run: {bad}")
            );
        }
        let all_ok = joined.iter().all(|s| s.result.is_ok()) && first.result.is_ok();
        Ok(json!({"verdict": all_ok}))
    }
}

struct Bot(Option<&'static str>);

impl Agent for Bot {
    fn name(&self) -> &str {
        "bot"
    }
    fn skill(&self) -> Box<dyn Skill> {
        Box::new(Review {
            lenses: [Lens("care"), Lens("justice")],
            extra: self.0,
        })
    }
}

fn cited(events: &[Event]) -> Vec<(String, Vec<String>)> {
    events
        .iter()
        .filter_map(|e| match &e.kind {
            EventKind::Cited { id, sources } => Some((id.clone(), sources.clone())),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn valid_citations_pass_and_are_logged() {
    let log = MemorySink::new();
    let result = run(
        &Bot(None),
        "go",
        &AllowDeclared,
        &[&log],
        &Limits::default(),
    )
    .await
    .expect("run");
    assert_eq!(result.output, json!({"verdict": true}));
    let events = log.take();
    assert_eq!(
        cited(&events),
        [("1".to_string(), vec!["1.2".to_string(), "1.3".to_string()])]
    );
    let shown = format_log(&events).join("\n");
    assert!(
        shown.contains("cited by 1: 1.2 care, 1.3 justice"),
        "{shown}"
    );
}

#[tokio::test]
async fn a_citation_of_an_unknown_call_is_an_error() {
    for bad in ["9.9", "1"] {
        let log = MemorySink::new();
        let err = run(
            &Bot(Some(bad)),
            "go",
            &AllowDeclared,
            &[&log],
            &Limits::default(),
        )
        .await
        .expect_err("miscited");
        assert_eq!(
            err.to_string(),
            format!("cited call(s) not in this run: {bad}")
        );
        // The valid citation was logged; the bad one was not.
        assert_eq!(cited(&log.take()).len(), 1);
    }
}

#[tokio::test]
async fn citations_survive_replay() {
    let log = MemorySink::new();
    let result = run(
        &Bot(None),
        "go",
        &AllowDeclared,
        &[&log],
        &Limits::default(),
    )
    .await
    .expect("run");
    let events = log.take();
    let again = MemorySink::new();
    let replayed = replay(&events, &[&again]).await.expect("replay");
    assert_eq!(replayed.output, result.output);
    let again = again.take();
    assert_eq!(cited(&again), cited(&events));
    let norm = |es: &[Event]| es.iter().map(Event::normalized).collect::<Vec<_>>();
    assert_eq!(norm(&again), norm(&events));
}

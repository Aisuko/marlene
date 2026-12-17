// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! The run manifest: the first event of every run.

use async_trait::async_trait;
use marlene::chain::GENESIS;
use marlene::mock::{self, MockModel, ModelSkill};
use marlene::{
    Agent, AllowDeclared, CallContext, Decision, Emitter, Error, Event, EventKind, Limits, LlmLoop,
    Manifest, MemorySink, Policy, PolicyError, Profile, Skill, SkillInfo, Tool, ToolError,
    ToolSpec, format_log, replay, run, run_with, verify,
};
use serde_json::{Value, json};

struct Echo;

#[async_trait]
impl Tool for Echo {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "echo".into(),
            description: "Echo the input".into(),
            input_schema: json!({"type": "object", "properties": {"x": {"type": "integer"}}}),
        }
    }
    async fn call(&self, input: Value) -> Result<Value, ToolError> {
        Ok(input)
    }
}

struct Tools;

impl Skill for Tools {
    fn name(&self) -> &str {
        "tools"
    }
    fn description(&self) -> &str {
        "Runs its tools"
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        vec![Box::new(Echo)]
    }
}

struct Helper;

impl Agent for Helper {
    fn name(&self) -> &str {
        "helper"
    }
    fn skill(&self) -> Box<dyn Skill> {
        Box::new(Tools)
    }
}

/// `extra` adds a second tool skill, so the tree differs.
struct Bot {
    extra: bool,
}

impl Agent for Bot {
    fn name(&self) -> &str {
        "bot"
    }
    fn skill(&self) -> Box<dyn Skill> {
        let model = MockModel::new([
            mock::tool_use("1", "tools", json!({"x": 1})),
            mock::text("done"),
        ]);
        let mut root = LlmLoop::new("bot", "x", "model")
            .skill(ModelSkill::new("model", model))
            .skill(Tools)
            .skill(Helper.as_skill());
        if self.extra {
            root = root.skill(LlmLoop::new("more", "y", "model"));
        }
        Box::new(root)
    }
}

struct Strict;

#[async_trait]
impl Policy for Strict {
    async fn check(&self, _: &CallContext<'_>) -> Result<Decision, PolicyError> {
        Ok(Decision::Allow)
    }
    fn name(&self) -> &'static str {
        "strict-v2"
    }
}

fn manifest_of(events: &[Event]) -> Manifest {
    match &events[0].kind {
        EventKind::Manifest(m) => (**m).clone(),
        other => panic!("first event is {other:?}"),
    }
}

async fn logged(agent: &Bot) -> Vec<Event> {
    let log = MemorySink::new();
    run(agent, "go", &AllowDeclared, &[&log], &Limits::steps(7))
        .await
        .expect("run");
    log.take()
}

#[tokio::test]
async fn the_manifest_is_first_and_in_the_hash_chain() {
    let events = logged(&Bot { extra: false }).await;
    let m = manifest_of(&events);
    assert_eq!((events[0].seq, events[0].prev_hash.as_str()), (1, GENESIS));
    assert_eq!(events[1].prev_hash, events[0].hash);
    assert!(matches!(events[1].kind, EventKind::Start { .. }));
    assert_eq!(verify(&events), Ok(1));
    assert_eq!(m.marlene, env!("CARGO_PKG_VERSION"));
    assert_eq!(m.agent, "bot");
    assert_eq!(m.policy, "marlene::policy::AllowDeclared");
    assert_eq!(m.limits, Limits::steps(7));
    assert_eq!((m.profile_hash, m.build), (None, None));
}

#[tokio::test]
async fn the_tree_matches_the_agent() {
    let agent = Bot { extra: false };
    let m = manifest_of(&logged(&agent).await);
    assert_eq!(m.root, SkillInfo::of(agent.skill().as_ref()));
    let names: Vec<_> = m.root.skills.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["model", "tools", "helper"]);
    let tools = &m.root.skills[1];
    assert_eq!(tools.tools[0].name, "echo");
    assert_eq!(
        tools.tools[0].input_schema["properties"]["x"]["type"],
        "integer"
    );
    assert_eq!(m.root.skills[2].agent.as_deref(), Some("helper"));
    assert_eq!(m.root.input_schema["required"], json!(["input"]));
    assert!(m.check(&agent).is_ok());
    // A different agent, or a changed tree, does not match.
    let e = m.check(&Bot { extra: true }).expect_err("changed");
    assert!(
        e.to_string()
            .contains("differs from the logged manifest at `/bot`"),
        "{e}"
    );
    let e = m.check(&Helper).expect_err("other agent");
    assert!(e.to_string().contains("not `helper`"), "{e}");
    let mut changed = m.clone();
    changed.root.skills[1].tools[0].description = "Changed".into();
    let e = changed.check(&agent).expect_err("tool changed");
    assert!(e.to_string().contains("at `/bot/tools/echo`"), "{e}");
    changed.root.skills[1].description = "Changed".into();
    let e = changed.check(&agent).expect_err("skill changed");
    assert!(e.to_string().contains("at `/bot/tools`"), "{e}");
}

#[tokio::test]
async fn the_profile_hash_and_build_go_in_but_no_secret_does() {
    let dir = std::env::temp_dir().join(format!("marlene-manifest-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    std::fs::write(
        dir.join("dev_local.toml"),
        "[skill.model]\napi_key = \"sk-very-secret\"\nregion = \"au\"\n",
    )
    .expect("write");
    let profile = Profile::load(&dir, Some("dev_local")).expect("profile");
    let log = MemorySink::new();
    let sinks: [&dyn marlene::LogSink; 1] = [&log];
    let out = Emitter::new(&sinks)
        .with_profile("dev_local", &profile)
        .with_build("git:abc123");
    run_with(
        &Bot { extra: false },
        "go",
        &Strict,
        &out,
        &Limits::default(),
    )
    .await
    .expect("run");
    let events = log.take();
    let m = manifest_of(&events);
    assert_eq!(m.build.as_deref(), Some("git:abc123"));
    assert_eq!(m.policy, "strict-v2");
    let EventKind::Profile { name, settings } = &events[1].kind else {
        panic!("the profile follows the manifest");
    };
    assert_eq!(name, "dev_local");
    assert_eq!(settings["skill"]["model"]["api_key"], "***");
    assert_eq!(
        m.profile_hash.as_deref(),
        Some(marlene::manifest::profile_hash(settings).as_str())
    );
    let text = serde_json::to_string(&events).expect("json");
    assert!(!text.contains("sk-very-secret"));
    let shown = format_log(&events).join("\n");
    assert!(
        shown.starts_with("manifest: agent bot on marlene ")
            && shown.contains("policy strict-v2, build git:abc123, profile "),
        "{shown}"
    );
    assert!(
        shown.contains("|   skill helper (agent helper): Runs its tools"),
        "{shown}"
    );
    assert!(shown.contains("|     tool echo: Echo the input"), "{shown}");
    // Replay logs the same manifest and profile.
    let again = MemorySink::new();
    replay(&events, &[&again]).await.expect("replay");
    let replayed = again.take();
    assert_eq!(manifest_of(&replayed), m);
    assert_eq!(replayed[1].kind, events[1].kind);
}

#[tokio::test]
async fn replay_checks_the_calls_against_the_manifest() {
    let events = logged(&Bot { extra: false }).await;
    let again = MemorySink::new();
    replay(&events, &[&again]).await.expect("replay");
    assert_eq!(manifest_of(&again.take()), manifest_of(&events));

    // A log whose manifest lacks a skill that was called does not replay.
    let mut forged = events.clone();
    if let EventKind::Manifest(m) = &mut forged[0].kind {
        m.root.skills.retain(|s| s.name != "tools");
    }
    let e = replay(&forged, &[])
        .await
        .expect_err("call not in manifest");
    assert!(matches!(e, Error::Replay(_)));
    assert!(
        e.to_string().contains("to `tools` is not in the manifest"),
        "{e}"
    );
    // Nor one whose manifest names another agent or root skill.
    let mut forged = events.clone();
    if let EventKind::Manifest(m) = &mut forged[0].kind {
        m.agent = "other".into();
    }
    let e = replay(&forged, &[]).await.expect_err("other agent");
    assert!(e.to_string().contains("of agent `other`"), "{e}");
    let mut forged = events;
    if let EventKind::Manifest(m) = &mut forged[0].kind {
        m.root.name = "elsewhere".into();
    }
    let e = replay(&forged, &[]).await.expect_err("other root");
    assert!(e.to_string().contains("root call `bot`"), "{e}");
}

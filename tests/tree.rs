// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Everything is a skill: a root skill with no model, a denied model skill, an
//! agent used inside another agent, and replay of a run with no model.

use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use marlene::mock::{self, MockModel, ModelSkill};
use marlene::{
    Agent, AllowDeclared, Decision, Error, Event, EventKind, Limits, LlmLoop, LogSink, Policy,
    PolicyError, Skill, SkillCtx, Tool, ToolError, ToolSpec, ToolUse, replay, run,
};
use serde_json::{Value, json};

#[derive(Default)]
struct Collect(Mutex<Vec<Event>>);

impl Collect {
    fn events(&self) -> Vec<Event> {
        self.0.lock().expect("lock").clone()
    }
    fn types(&self) -> Vec<String> {
        self.events()
            .iter()
            .map(|e| serde_json::to_value(e).expect("json")["type"].to_string())
            .collect()
    }
}

impl LogSink for Collect {
    fn record(&self, event: &Event) -> io::Result<()> {
        self.0.lock().expect("lock").push(event.clone());
        Ok(())
    }
}

/// A tool that counts its runs and echoes its input.
struct Echo(Arc<AtomicUsize>);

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
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(input)
    }
}

/// A leaf skill: calls its tool once.
struct Leaf(Arc<AtomicUsize>);

#[async_trait]
impl Skill for Leaf {
    fn name(&self) -> &str {
        "leaf"
    }
    fn description(&self) -> &str {
        "calls echo"
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        vec![Box::new(Echo(self.0.clone()))]
    }
    async fn run(&self, input: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        ctx.call("echo", input).await
    }
}

/// A root skill with no model: calls `leaf` twice and `ghost` (not declared).
struct Task(Leaf);

#[async_trait]
impl Skill for Task {
    fn name(&self) -> &str {
        "task"
    }
    fn description(&self) -> &str {
        "a task with no model"
    }
    fn skills(&self) -> Vec<&dyn Skill> {
        vec![&self.0]
    }
    async fn run(&self, input: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        let a = ctx.call_skill("leaf", input["input"].clone()).await?;
        let b = ctx.call_skill("leaf", json!("again")).await?;
        let ghost = ctx.call_skill("ghost", json!(null)).await;
        Ok(json!({"a": a, "b": b, "ghost": ghost.unwrap_err().to_string()}))
    }
}

struct Plain(&'static str, Arc<AtomicUsize>);

impl Agent for Plain {
    fn name(&self) -> &str {
        self.0
    }
    fn skill(&self) -> Box<dyn Skill> {
        Box::new(Task(Leaf(self.1.clone())))
    }
}

/// Denies the calls to the named skill.
struct DenyNamed(&'static str, AtomicUsize);

#[async_trait]
impl Policy for DenyNamed {
    async fn check(&self, call: &ToolUse) -> Result<Decision, PolicyError> {
        Ok(match call.name == self.0 {
            true => {
                self.1.fetch_add(1, Ordering::SeqCst);
                Decision::Deny("no".into())
            }
            false => Decision::Allow,
        })
    }
}

#[tokio::test]
async fn a_root_skill_with_no_model_runs_with_no_model_events() {
    let (ran, log) = (Arc::new(AtomicUsize::new(0)), Collect::default());
    let result = run(
        &Plain("plain", ran.clone()),
        "hi",
        &AllowDeclared,
        &[&log],
        &Limits::default(),
    )
    .await
    .expect("run");
    assert_eq!(result.steps, 0, "no model call, no step");
    let output: Value = serde_json::from_str(&result.output).expect("json output");
    assert_eq!(output["a"], "hi");
    assert_eq!(output["b"], "again");
    assert!(
        output["ghost"]
            .as_str()
            .unwrap_or_default()
            .contains("not declared")
    );
    assert_eq!(ran.load(Ordering::SeqCst), 2);
    let types = log.types();
    assert!(!types.iter().any(|t| t.contains("model")), "{types:?}");
    let ids: Vec<_> = log
        .events()
        .into_iter()
        .filter_map(|e| match e.kind {
            EventKind::ToolCall { id, parent, .. } => Some((id, parent)),
            _ => None,
        })
        .collect();
    let id = |i: &str, p: Option<&str>| (i.to_string(), p.map(String::from));
    assert_eq!(
        ids,
        [
            id("1", None),
            id("1.1", Some("1")),
            id("1.1.1", Some("1.1")),
            id("1.2", Some("1")),
            id("1.2.1", Some("1.2")),
            id("1.3", Some("1")),
        ]
    );
}

#[tokio::test]
async fn a_no_model_run_replays_with_no_live_calls() {
    let (ran, log) = (Arc::new(AtomicUsize::new(0)), Collect::default());
    let original = run(
        &Plain("plain", ran.clone()),
        "hi",
        &AllowDeclared,
        &[&log],
        &Limits::default(),
    )
    .await
    .expect("run");
    let again = Collect::default();
    let replayed = replay(&log.events(), &[&again]).await.expect("replay");
    assert_eq!(replayed.output, original.output);
    assert_eq!(ran.load(Ordering::SeqCst), 2, "replay ran a tool");
    let norm = |c: &Collect| c.events().iter().map(Event::normalized).collect::<Vec<_>>();
    assert_eq!(norm(&again), norm(&log));
}

/// The loop over a model with a leaf skill (to be denied).
struct Llm(MockModel, Arc<AtomicUsize>);

impl Agent for Llm {
    fn name(&self) -> &str {
        "llm"
    }
    fn skill(&self) -> Box<dyn Skill> {
        Box::new(
            LlmLoop::new("llm", "be brief", "brain")
                .skill(ModelSkill::new("brain", self.0.clone()))
                .skill(Leaf(self.1.clone())),
        )
    }
}

#[tokio::test]
async fn a_denied_model_skill_is_not_called_and_the_denial_is_logged() {
    let (model, ran, log) = (
        MockModel::new([mock::text("never")]),
        Arc::new(AtomicUsize::new(0)),
        Collect::default(),
    );
    let policy = DenyNamed("brain", AtomicUsize::new(0));
    let error = run(
        &Llm(model.clone(), ran),
        "hi",
        &policy,
        &[&log],
        &Limits::default(),
    )
    .await
    .expect_err("the loop cannot ask the model");
    assert!(
        matches!(&error, Error::Skill(m) if m.contains("denied: no")),
        "{error}"
    );
    assert_eq!(model.call_count(), 0);
    assert_eq!(policy.1.load(Ordering::SeqCst), 1);
    assert!(log.types().contains(&"\"denied\"".to_string()));
}

#[tokio::test]
async fn the_model_skill_is_not_shown_to_the_model() {
    let (model, ran) = (
        MockModel::new([mock::text("hi")]),
        Arc::new(AtomicUsize::new(0)),
    );
    run(
        &Llm(model.clone(), ran),
        "go",
        &AllowDeclared,
        &[],
        &Limits::default(),
    )
    .await
    .expect("run");
    let names: Vec<_> = model.requests()[0]
        .tools
        .iter()
        .map(|t| t.name.clone())
        .collect();
    assert_eq!(names, ["leaf"]);
}

#[tokio::test]
async fn a_loop_without_its_model_skill_fails_clearly() {
    struct Headless;
    impl Agent for Headless {
        fn name(&self) -> &str {
            "headless"
        }
        fn skill(&self) -> Box<dyn Skill> {
            Box::new(LlmLoop::new("headless", "x", "brain"))
        }
    }
    let error = run(&Headless, "hi", &AllowDeclared, &[], &Limits::default())
        .await
        .expect_err("no model skill");
    assert!(
        matches!(&error, Error::Skill(m) if m.contains("model skill `brain`")),
        "{error}"
    );
}

/// An agent used inside another agent: its root skill is a sub-skill.
struct Outer(MockModel, Arc<AtomicUsize>);

impl Agent for Outer {
    fn name(&self) -> &str {
        "outer"
    }
    fn skill(&self) -> Box<dyn Skill> {
        // the inner agent's root skill, named `inner`, is a sub-skill of the outer loop
        let inner = Llm(
            MockModel::new([mock::text("inner says hi")]),
            self.1.clone(),
        );
        Box::new(
            LlmLoop::new("outer", "x", "brain")
                .skill(ModelSkill::new("brain", self.0.clone()))
                .boxed_skill(inner.skill()),
        )
    }
}

#[tokio::test]
async fn an_agents_root_skill_can_be_a_sub_skill_of_another_agent() {
    let (ran, log) = (Arc::new(AtomicUsize::new(0)), Collect::default());
    let model = MockModel::new([
        mock::tool_use("t1", "llm", json!({"input": "ask"})),
        mock::text("outer done"),
    ]);
    let result = run(
        &Outer(model.clone(), ran.clone()),
        "go",
        &AllowDeclared,
        &[&log],
        &Limits::default(),
    )
    .await
    .expect("run");
    assert_eq!(result.output, "outer done");
    // the outer loop sees the inner agent's root skill and its schema
    let tool = &model.requests()[0].tools[0];
    assert_eq!(tool.name, "llm");
    assert_eq!(tool.input_schema["required"], json!(["input"]));
    // the inner agent's calls carry the parent ids: 1 (outer) > 1.2 (inner) > 1.2.1 (its model)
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
    assert!(
        calls.contains(&("1.2".into(), "llm".into(), Some("1".into()))),
        "{calls:?}"
    );
    assert!(
        calls.contains(&("1.2.1".into(), "brain".into(), Some("1.2".into()))),
        "{calls:?}"
    );
    // and a replay of the whole tree gives the same output
    let replayed = replay(&log.events(), &[]).await.expect("replay");
    assert_eq!(replayed.output, "outer done");
}

#[tokio::test]
async fn a_denied_call_inside_the_inner_agent_does_not_run() {
    let ran = Arc::new(AtomicUsize::new(0));
    let model = MockModel::new([
        mock::tool_use("t1", "llm", json!({"input": "ask"})),
        mock::text("outer done"),
    ]);
    // the inner model asks for `leaf`, which the policy denies
    struct InnerAsks(MockModel, Arc<AtomicUsize>);
    impl Agent for InnerAsks {
        fn name(&self) -> &str {
            "outer"
        }
        fn skill(&self) -> Box<dyn Skill> {
            let inner_model = MockModel::new([
                mock::tool_use("i1", "leaf", json!({"x": 1})),
                mock::text("inner done"),
            ]);
            let inner = Llm(inner_model, self.1.clone());
            Box::new(
                LlmLoop::new("outer", "x", "brain")
                    .skill(ModelSkill::new("brain", self.0.clone()))
                    .boxed_skill(inner.skill()),
            )
        }
    }
    let policy = DenyNamed("leaf", AtomicUsize::new(0));
    let result = run(
        &InnerAsks(model, ran.clone()),
        "go",
        &policy,
        &[],
        &Limits::steps(10),
    )
    .await
    .expect("run");
    assert_eq!(result.output, "outer done");
    assert_eq!(
        ran.load(Ordering::SeqCst),
        0,
        "the denied skill must not run"
    );
    assert_eq!(policy.1.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_bad_model_reply_is_an_error_not_a_panic() {
    struct Junk;
    #[async_trait]
    impl Skill for Junk {
        fn name(&self) -> &str {
            "brain"
        }
        fn description(&self) -> &str {
            "returns junk"
        }
        async fn run(&self, _: Value, _: &SkillCtx<'_>) -> Result<Value, ToolError> {
            Ok(json!("not a response"))
        }
    }
    struct Bad;
    impl Agent for Bad {
        fn name(&self) -> &str {
            "bad"
        }
        fn skill(&self) -> Box<dyn Skill> {
            Box::new(LlmLoop::new("bad", "x", "brain").skill(Junk))
        }
    }
    let error = run(&Bad, "hi", &AllowDeclared, &[], &Limits::default())
        .await
        .expect_err("junk");
    assert!(
        matches!(&error, Error::Skill(m) if m.contains("invalid model response")),
        "{error}"
    );
}

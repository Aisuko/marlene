// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! One agent calls another as a sub-skill: `AgentSkill`.

use async_trait::async_trait;
use marlene::mock::{self, MockModel, ModelSkill};
use marlene::{
    Agent, AgentSkill, AllowDeclared, CallContext, CallKind, Decision, Error, Event, EventKind,
    Limits, LlmLoop, Policy, PolicyError, Skill, SkillCtx, Tool, ToolError, ToolSpec, format_log,
    replay, run,
};
use serde_json::{Value, json};
mod common;
use common::Collect;

struct Lookup;

#[async_trait]
impl Tool for Lookup {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "lookup".into(),
            description: "Look a word up".into(),
            input_schema: json!({"type": "object"}),
        }
    }
    async fn call(&self, input: Value) -> Result<Value, ToolError> {
        Ok(json!({"meaning": format!("{} means x", input["q"].as_str().unwrap_or("?"))}))
    }
}

/// The child agent's root: looks the word up.
struct ChildRoot;

#[async_trait]
impl Skill for ChildRoot {
    fn name(&self) -> &str {
        "define"
    }
    fn description(&self) -> &str {
        "Define a word"
    }
    fn output_schema(&self) -> Option<Value> {
        Some(json!({"type": "object", "required": ["meaning"]}))
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        vec![Box::new(Lookup)]
    }
    async fn run(&self, input: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        assert_eq!(ctx.agent(), "child");
        ctx.call("lookup", input).await
    }
}

struct Child;

impl Agent for Child {
    fn name(&self) -> &str {
        "child"
    }
    fn skill(&self) -> Box<dyn Skill> {
        Box::new(ChildRoot)
    }
}

/// The parent's root: asks the child agent.
struct ParentRoot(AgentSkill);

#[async_trait]
impl Skill for ParentRoot {
    fn name(&self) -> &str {
        "ask"
    }
    fn description(&self) -> &str {
        "Ask the child"
    }
    fn skills(&self) -> Vec<&dyn Skill> {
        vec![&self.0]
    }
    async fn run(&self, _: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        assert_eq!(ctx.agent(), "parent");
        match ctx.call_skill("child", json!({"q": "agere"})).await {
            Ok(v) => Ok(v),
            Err(e) => Ok(json!({"error": e.to_string()})),
        }
    }
}

struct Parent;

impl Agent for Parent {
    fn name(&self) -> &str {
        "parent"
    }
    fn skill(&self) -> Box<dyn Skill> {
        Box::new(ParentRoot(Child.as_skill()))
    }
}

/// Denies every call inside the agent `child`.
struct NoChildCalls;

#[async_trait]
impl Policy for NoChildCalls {
    async fn check(&self, cx: &CallContext<'_>) -> Result<Decision, PolicyError> {
        Ok(match cx.agent {
            "child" => Decision::Deny(format!("{} is not allowed in child", cx.call.name)),
            _ => Decision::Allow,
        })
    }
}

fn kinds(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match &e.kind {
            EventKind::ToolCall { id, name, .. } => Some(format!("call {id} {name}")),
            EventKind::AgentStart { id, agent } => Some(format!("agent_start {id} {agent}")),
            EventKind::AgentEnd { id } => Some(format!("agent_end {id}")),
            EventKind::Denied { id, .. } => Some(format!("denied {id}")),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_parent_calls_a_child_agent_and_the_log_names_it() {
    let log = Collect::default();
    let result = run(&Parent, "go", &AllowDeclared, &[&log], &Limits::default())
        .await
        .expect("run");
    assert_eq!(result.output, json!({"meaning": "agere means x"}));
    let events = log.events();
    assert_eq!(
        kinds(&events),
        [
            "call 1 ask",
            "call 1.1 child",
            "agent_start 1.1 child",
            "call 1.1.1 lookup",
            "agent_end 1.1",
        ]
    );
    let parent = events.iter().find_map(|e| match &e.kind {
        EventKind::ToolCall {
            id, parent, kind, ..
        } if id == "1.1.1" => Some((parent.clone(), *kind)),
        _ => None,
    });
    assert_eq!(parent, Some((Some("1.1".into()), CallKind::Tool)));
    let lines = format_log(&events).join("\n");
    assert!(lines.contains("agent child starts in 1.1"), "{lines}");
    assert!(lines.contains("agent of 1.1 ends"), "{lines}");
    // The sub-agent is its root skill: same description and schemas.
    let skill = Child.as_skill();
    assert_eq!(
        (skill.name(), skill.description()),
        ("child", "Define a word")
    );
    assert_eq!(skill.agent(), Some("child"));
    assert_eq!(skill.output_schema(), ChildRoot.output_schema());
    assert_eq!(skill.input_schema(), json!({"type": "object"}));
    assert_eq!(skill.tools().len(), 1);
    assert!(skill.skills().is_empty());
}

#[tokio::test]
async fn a_policy_can_deny_the_calls_of_a_child_agent() {
    let log = Collect::default();
    let result = run(&Parent, "go", &NoChildCalls, &[&log], &Limits::default())
        .await
        .expect("run");
    assert_eq!(
        result.output,
        json!({"error": "denied: lookup is not allowed in child"})
    );
    assert!(kinds(&log.events()).contains(&"denied 1.1.1".to_string()));
}

#[tokio::test]
async fn a_run_with_a_child_agent_replays() {
    for policy in [&AllowDeclared as &dyn Policy, &NoChildCalls] {
        let (log, again) = (Collect::default(), Collect::default());
        let result = run(&Parent, "go", policy, &[&log], &Limits::default())
            .await
            .expect("run");
        let replayed = replay(&log.events(), &[&again]).await.expect("replay");
        assert_eq!(replayed.output, result.output);
        let norm = |es: Vec<Event>| es.iter().map(Event::normalized).collect::<Vec<_>>();
        assert_eq!(norm(again.events()), norm(log.events()));
    }
}

/// Parent and child both loop over a mock model: the step limit counts both.
struct Thinker(MockModel);

impl Agent for Thinker {
    fn name(&self) -> &str {
        "thinker"
    }
    fn skill(&self) -> Box<dyn Skill> {
        Box::new(
            LlmLoop::new("think", "Think.", "model")
                .skill(ModelSkill::new("model", self.0.clone())),
        )
    }
}

struct Boss(MockModel, MockModel);

impl Agent for Boss {
    fn name(&self) -> &str {
        "boss"
    }
    fn skill(&self) -> Box<dyn Skill> {
        Box::new(
            LlmLoop::new("boss", "Delegate.", "model")
                .skill(ModelSkill::new("model", self.0.clone()))
                .skill(Thinker(self.1.clone()).as_skill()),
        )
    }
}

fn boss() -> Boss {
    Boss(
        MockModel::new([
            mock::tool_use("t1", "thinker", json!({"input": "why?"})),
            mock::text("because"),
        ]),
        MockModel::new([mock::text("it is so")]),
    )
}

#[tokio::test]
async fn limits_are_shared_with_the_child_agent() {
    let result = run(&boss(), "go", &AllowDeclared, &[], &Limits::steps(3))
        .await
        .expect("run");
    assert_eq!((result.text().as_str(), result.steps), ("because", 3));
    assert_eq!(result.usage.total_tokens(), 45);
    let err = run(&boss(), "go", &AllowDeclared, &[], &Limits::steps(2))
        .await
        .expect_err("the child's model step counts");
    assert!(matches!(err, Error::StepLimit(2)), "{err}");
}

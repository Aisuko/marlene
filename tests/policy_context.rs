// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! What a policy sees: `CallContext` (call, kind, caller, parent, depth, agent).

use std::sync::Mutex;

use async_trait::async_trait;
use marlene::{
    Agent, AllowDeclared, CallContext, CallKind, Decision, Limits, Policy, PolicyError, Skill,
    SkillCtx, Tool, ToolError, ToolSpec, run,
};
use serde_json::{Value, json};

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

/// A skill `name` with the tool `echo`; calls it, then its sub-skills.
struct Node {
    name: &'static str,
    kids: Vec<Box<dyn Skill>>,
}

#[async_trait]
impl Skill for Node {
    fn name(&self) -> &str {
        self.name
    }
    fn description(&self) -> &str {
        "node"
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        vec![Box::new(Echo)]
    }
    fn skills(&self) -> Vec<&dyn Skill> {
        self.kids.iter().map(|k| k.as_ref()).collect()
    }
    async fn run(&self, _: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        let mut out =
            vec![json!({"echo": ctx.call("echo", json!({"by": self.name})).await.is_ok()})];
        for kid in &self.kids {
            out.push(match ctx.call_skill(kid.name(), json!({})).await {
                Ok(v) => json!({kid.name(): v}),
                Err(e) => json!({kid.name(): e.to_string()}),
            });
        }
        Ok(Value::Array(out))
    }
}

/// `root` → (`safe`, `risky` → `deep`); `team` is a sub-agent with `member`.
struct Tree;

struct Team;

impl Agent for Team {
    fn name(&self) -> &str {
        "team"
    }
    fn skill(&self) -> Box<dyn Skill> {
        Box::new(Node {
            name: "lead",
            kids: vec![Box::new(Node {
                name: "member",
                kids: vec![],
            })],
        })
    }
}

impl Agent for Tree {
    fn name(&self) -> &str {
        "tree"
    }
    fn skill(&self) -> Box<dyn Skill> {
        let leaf = |name| Box::new(Node { name, kids: vec![] }) as Box<dyn Skill>;
        Box::new(Node {
            name: "root",
            kids: vec![
                leaf("safe"),
                Box::new(Node {
                    name: "risky",
                    kids: vec![leaf("deep")],
                }),
                Box::new(Team.as_skill()),
            ],
        })
    }
}

/// Records every context it sees; denies with `rule`.
struct Watch<F> {
    seen: Mutex<Vec<String>>,
    rule: F,
}

impl<F: Fn(&CallContext<'_>) -> Option<String> + Send + Sync> Watch<F> {
    fn new(rule: F) -> Self {
        Self {
            seen: Mutex::default(),
            rule,
        }
    }
    fn seen(&self) -> Vec<String> {
        self.seen.lock().expect("lock").clone()
    }
}

#[async_trait]
impl<F: Fn(&CallContext<'_>) -> Option<String> + Send + Sync> Policy for Watch<F> {
    async fn check(&self, cx: &CallContext<'_>) -> Result<Decision, PolicyError> {
        let kind = match cx.kind {
            CallKind::Tool => "tool",
            CallKind::Skill => "skill",
            CallKind::Model => "model",
        };
        self.seen.lock().expect("lock").push(format!(
            "{} {} {kind} by={} in={} depth={} agent={}",
            cx.call.id,
            cx.call.name,
            cx.caller.unwrap_or("-"),
            cx.parent.unwrap_or("-"),
            cx.depth,
            cx.agent
        ));
        Ok((self.rule)(cx).map_or(Decision::Allow, Decision::Deny))
    }
}

async fn run_tree(policy: &dyn Policy) -> Value {
    run(&Tree, "go", policy, &[], &Limits::default())
        .await
        .expect("run")
        .output
}

#[tokio::test]
async fn the_policy_sees_kind_caller_parent_depth_and_agent() {
    let watch = Watch::new(|_| None);
    run_tree(&watch).await;
    assert_eq!(
        watch.seen(),
        [
            "1 root skill by=- in=- depth=0 agent=tree",
            "1.1 echo tool by=root in=1 depth=1 agent=tree",
            "1.2 safe skill by=root in=1 depth=1 agent=tree",
            "1.2.1 echo tool by=safe in=1.2 depth=2 agent=tree",
            "1.3 risky skill by=root in=1 depth=1 agent=tree",
            "1.3.1 echo tool by=risky in=1.3 depth=2 agent=tree",
            "1.3.2 deep skill by=risky in=1.3 depth=2 agent=tree",
            "1.3.2.1 echo tool by=deep in=1.3.2 depth=3 agent=tree",
            // The call to the sub-agent is the parent's; the calls in it are the team's.
            "1.4 team skill by=root in=1 depth=1 agent=tree",
            "1.4.1 echo tool by=team in=1.4 depth=2 agent=team",
            "1.4.2 member skill by=team in=1.4 depth=2 agent=team",
            "1.4.2.1 echo tool by=member in=1.4.2 depth=3 agent=team",
        ]
    );
}

#[tokio::test]
async fn a_policy_can_deny_by_depth() {
    let watch = Watch::new(|cx| (cx.depth >= 2).then(|| "too deep".into()));
    let out = run_tree(&watch).await;
    assert_eq!(out[1], json!({"safe": [{"echo": false}]}));
    assert_eq!(out[2]["risky"][1], json!({"deep": "denied: too deep"}));
    assert_eq!(out[0], json!({"echo": true}));
}

#[tokio::test]
async fn a_policy_can_deny_a_tool_only_from_one_skill() {
    let watch = Watch::new(|cx| {
        (cx.kind == CallKind::Tool && cx.caller == Some("risky")).then(|| "not from risky".into())
    });
    let out = run_tree(&watch).await;
    assert_eq!(out[1], json!({"safe": [{"echo": true}]}));
    assert_eq!(out[2]["risky"][0], json!({"echo": false}));
    assert_eq!(out[2]["risky"][1], json!({"deep": [{"echo": true}]}));
}

#[tokio::test]
async fn a_policy_sees_the_sub_agent_name() {
    let watch = Watch::new(|cx| (cx.agent == "team").then(|| "team is closed".into()));
    let out = run_tree(&watch).await;
    assert_eq!(
        out[3],
        json!({"team": [{"echo": false}, {"member": "denied: team is closed"}]})
    );
}

#[tokio::test]
async fn allow_declared_still_allows_only_declared_calls() {
    let out = run_tree(&AllowDeclared).await;
    assert_eq!(out[2]["risky"][1]["deep"], json!([{"echo": true}]));
    struct Undeclared;
    #[async_trait]
    impl Skill for Undeclared {
        fn name(&self) -> &str {
            "u"
        }
        fn description(&self) -> &str {
            "u"
        }
        async fn run(&self, _: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
            Ok(json!(
                ctx.call("echo", json!({})).await.unwrap_err().to_string()
            ))
        }
    }
    struct U;
    impl Agent for U {
        fn name(&self) -> &str {
            "u"
        }
        fn skill(&self) -> Box<dyn Skill> {
            Box::new(Undeclared)
        }
    }
    let out = run(&U, "go", &AllowDeclared, &[], &Limits::default())
        .await
        .expect("run");
    assert_eq!(
        out.output,
        json!("denied: `echo` is not declared by the skill")
    );
}

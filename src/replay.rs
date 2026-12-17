// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Replay a logged run with no live model, tool or skill.
//!
//! The call tree is rebuilt from the log (each `tool_call` names its parent).
//! Every logged call becomes a replay skill that re-issues its logged children
//! in order, through the same governed context as a live run (so the events are
//! the same), and returns its logged result. The policy answers with the logged
//! decisions and the time limit is not enforced.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;

use crate::agent::{Agent, Mode, RunResult, run_clocked};
use crate::error::{Error, Result};
use crate::log::{Emitter, Event, EventKind, LogSink, unknown_outcomes};
use crate::manifest::{Manifest, SkillInfo};
use crate::policy::{CallContext, CallKind, Decision, Policy, PolicyError};
use crate::skill::{Check, Skill, SkillCtx};
use crate::tool::ToolError;

/// One logged call.
#[derive(Default)]
struct Node {
    name: String,
    input: Value,
    /// Ids of the calls it made, in order.
    children: Vec<String>,
    /// The call was the model call of a `converse` (a `model_request` came first).
    model: bool,
    /// Tool, skill or model call, as logged.
    kind: CallKind,
    /// The call ran a sub-agent (`agent_start`): its name.
    agent: Option<String>,
    decision: Option<Decision>,
    result: Option<(Value, bool)>,
    /// The output did not fit the skill's schema (`output_invalid`).
    invalid: Option<Vec<String>>,
    /// Citations (`cited`): after how many of its calls, and the sources.
    cites: Vec<(usize, Vec<String>)>,
}

#[derive(Default)]
struct Plan {
    root: String,
    /// The message of the `error` event that ended the run, if any.
    failure: Option<String>,
    nodes: HashMap<String, Node>,
}

struct Logged(Arc<Plan>);

#[async_trait]
impl Policy for Logged {
    async fn check(&self, cx: &CallContext<'_>) -> Result<Decision, PolicyError> {
        self.0
            .nodes
            .get(&cx.call.id)
            .and_then(|n| n.decision.clone())
            .ok_or_else(|| PolicyError("replay: no logged decision for this call".into()))
    }
}

/// The skill every logged call is replayed with. Which call it is comes from the
/// context's call id; `kids` only declare the names the call may use.
struct Replay {
    name: String,
    plan: Arc<Plan>,
    kids: Vec<Replay>,
    /// The calls of this name ran a sub-agent of this name.
    agent: Option<String>,
}

impl Replay {
    /// One replay skill per distinct name among the children of `ids`.
    fn build(plan: &Arc<Plan>, ids: &[&String]) -> Vec<Replay> {
        let mut by_name: BTreeMap<&str, Vec<&String>> = BTreeMap::new();
        for id in ids {
            for child in &plan.nodes[*id].children {
                by_name
                    .entry(&plan.nodes[child].name)
                    .or_default()
                    .push(child);
            }
        }
        by_name
            .into_iter()
            .map(|(name, same)| Replay {
                name: name.into(),
                plan: plan.clone(),
                kids: Replay::build(plan, &same),
                agent: Replay::agent_of(plan, &same),
            })
            .collect()
    }

    /// The sub-agent the calls `ids` ran, if any.
    fn agent_of(plan: &Plan, ids: &[&String]) -> Option<String> {
        ids.iter().find_map(|id| plan.nodes[*id].agent.clone())
    }
}

#[async_trait]
impl Skill for Replay {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        "replayed"
    }

    fn skills(&self) -> Vec<&dyn Skill> {
        self.kids.iter().map(|k| k as &dyn Skill).collect()
    }

    fn agent(&self) -> Option<&str> {
        self.agent.as_deref()
    }

    async fn run(&self, _: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        let id = ctx.call_id();
        let node = self.plan.nodes.get(id);
        let cites = node.map_or(&[][..], |n| &n.cites[..]);
        let cite = |made: usize| {
            for (_, sources) in cites.iter().filter(|(after, _)| *after == made) {
                // Logged citations were of known calls; repeated as they were.
                let _ = ctx.cite(sources);
            }
        };
        cite(0);
        for (made, child) in node.iter().flat_map(|n| &n.children).enumerate() {
            let child = &self.plan.nodes[child];
            // A failed or denied call is repeated as it was; the logged result
            // of this call says what the skill made of it.
            let _ = match (child.model, serde_json::from_value(child.input.clone())) {
                (true, Ok(request)) => ctx
                    .converse(&child.name, request)
                    .await
                    .map(|_| Value::Null),
                _ => {
                    ctx.replay_call(child.kind, &child.name, child.input.clone())
                        .await
                }
            };
            cite(made + 1);
        }
        if node.is_some_and(|n| n.invalid.is_some()) {
            // The runtime repeats the logged `output_invalid` for this call.
            return Ok(Value::Null);
        }
        let (text, logged) = match node.and_then(|n| n.result.clone()) {
            Some((out, false)) => return Ok(out),
            Some((out, true)) => (
                out.as_str().map_or_else(|| out.to_string(), String::from),
                true,
            ),
            None => ("replay: the call has no result in the log".into(), false),
        };
        if !logged {
            // The log ends inside this call: the run ended as logged.
            let end = self.plan.failure.as_deref();
            ctx.cut_replayed(end.unwrap_or(&text));
        } else if id == self.plan.root {
            // The run failed: repeat a limit as the typed error it was.
            ctx.fail_replayed(&text);
        }
        Err(ToolError::Failed(text))
    }
}

struct Replayed {
    name: String,
    root: Replay,
}

impl Agent for Replayed {
    fn name(&self) -> &str {
        &self.name
    }

    fn skill(&self) -> Box<dyn Skill> {
        let plan = &self.root.plan;
        Box::new(Replay {
            name: self.root.name.clone(),
            plan: plan.clone(),
            kids: Replay::build(plan, &[&plan.root]),
            agent: Replay::agent_of(plan, &[&plan.root]),
        })
    }
}

/// The logged calls must fit the logged manifest: same agent, and every call
/// that was allowed a tool or sub-skill of its caller in the manifest's tree
/// (a denied call may name anything: the allowlist denies undeclared names).
fn check_manifest(manifest: &Manifest, agent: &str, plan: &Plan) -> Result<()> {
    let differs =
        |what: String| Error::Replay(format!("the log differs from its manifest: {what}"));
    if manifest.agent != agent {
        return Err(differs(format!(
            "the manifest is of agent `{}`, the run of `{agent}`",
            manifest.agent
        )));
    }
    let root = &plan.nodes[&plan.root];
    if root.name != manifest.root.name {
        return Err(differs(format!(
            "root call `{}` is not the root skill",
            root.name
        )));
    }
    fn walk(plan: &Plan, id: &str, skill: Option<&SkillInfo>) -> Result<(), String> {
        for child in &plan.nodes[id].children {
            let node = &plan.nodes[child];
            if matches!(node.decision, Some(Decision::Deny(_))) {
                continue;
            }
            let name = &node.name;
            let found = skill.and_then(|s| s.child(name));
            match found {
                None => return Err(format!("call {child} to `{name}` is not in the manifest")),
                Some(sub) => walk(plan, child, sub)?,
            }
        }
        Ok(())
    }
    walk(plan, &plan.root, Some(&manifest.root)).map_err(differs)
}

/// A replay needs a log that says how every call ended. Refuse one that does not.
fn check_complete(events: &[Event]) -> Result<()> {
    let undecided = |id: &str, name: &str| {
        Error::Replay(format!(
            "call {id} to `{name}` has no allowed or denied event: the log was cut before the policy answered"
        ))
    };
    // Calls waiting for their decision. Parallel calls interleave, so several
    // can wait at once; one still waiting at the end was cut off.
    let mut pending: Vec<(&str, &str)> = Vec::new();
    let mut names: HashMap<&str, &str> = HashMap::new();
    // Calls to a model skill (a `model_request` came right before): asking a
    // model has no effect, so a cut-off one is no reason to refuse.
    let mut models: HashSet<&str> = HashSet::new();
    let mut after_request = false;
    for e in events {
        if let EventKind::ToolCall { id, .. } = &e.kind
            && after_request
        {
            models.insert(id);
        }
        after_request = matches!(e.kind, EventKind::ModelRequest { .. });
        match &e.kind {
            EventKind::ToolCall { id, name, .. } => {
                pending.push((id, name));
                names.insert(id, name);
            }
            EventKind::Allowed { id } | EventKind::Denied { id, .. } => {
                pending.retain(|(p, _)| p != id);
            }
            _ => {}
        }
    }
    let unknown = unknown_outcomes(events).into_iter().find(|&i| {
        !matches!(&events[i].kind, EventKind::ToolStarted { id } if models.contains(id.as_str()))
    });
    if let Some(i) = unknown
        && let EventKind::ToolStarted { id } = &events[i].kind
    {
        let name = names.get(id.as_str()).copied().unwrap_or("?");
        return Err(Error::Replay(format!(
            "tool `{name}` ({id}) started but has no result: outcome unknown; \
             replay never runs a tool, so it stops here"
        )));
    }
    if let Some((id, name)) = pending.first() {
        return Err(undecided(id, name));
    }
    if !matches!(
        events.last().map(|e| &e.kind),
        Some(EventKind::End { .. } | EventKind::Error { .. })
    ) {
        return Err(Error::Replay(
            "the log has no end or error event: the run was interrupted".into(),
        ));
    }
    Ok(())
}

/// Re-run the last run in `events` with no live calls: the call tree is rebuilt
/// from the log, every call returns its logged result, the logged policy
/// decisions are repeated and the time limit is not enforced. A logged failure
/// (a failed model call, a limit) is repeated. Fails if the log is cut short or
/// the output differs from the logged one.
pub async fn replay(events: &[Event], sinks: &[&dyn LogSink]) -> Result<RunResult> {
    let start = events
        .iter()
        .rposition(|e| matches!(e.kind, EventKind::Start { .. }))
        .ok_or_else(|| Error::Replay("log has no run".into()))?;
    // The run's manifest and profile come before its start.
    let run_id = &events[start].run_id;
    let before = events[..start].iter().filter(|e| &e.run_id == run_id);
    let (mut manifest, mut profile) = (None, None);
    for e in before {
        match &e.kind {
            EventKind::Manifest(m) => manifest = Some((**m).clone()),
            EventKind::Profile { name, settings } => {
                profile = Some((name.clone(), settings.clone()))
            }
            _ => {}
        }
    }
    let events = &events[start..];
    let EventKind::Start {
        agent,
        input,
        limits,
    } = &events[0].kind
    else {
        return Err(Error::Replay("log has no run".into()));
    };
    check_complete(events)?;
    let mut plan = Plan::default();
    let mut model_next = false;
    if let Some(EventKind::Error { message }) = events.last().map(|e| &e.kind) {
        plan.failure = Some(message.clone());
    }
    for e in events {
        match &e.kind {
            EventKind::ModelRequest { .. } => {
                model_next = true;
                continue;
            }
            EventKind::ToolCall {
                id,
                name,
                input,
                parent,
                kind,
            } => {
                let node = Node {
                    name: name.clone(),
                    input: input.clone(),
                    model: model_next,
                    kind: *kind,
                    ..Node::default()
                };
                plan.nodes.insert(id.clone(), node);
                match parent {
                    Some(parent) => plan
                        .nodes
                        .get_mut(parent)
                        .ok_or_else(|| {
                            Error::Replay(format!("call {id} has an unknown parent {parent}"))
                        })?
                        .children
                        .push(id.clone()),
                    None => plan.root = id.clone(),
                }
            }
            EventKind::Allowed { id } => {
                if let Some(n) = plan.nodes.get_mut(id) {
                    n.decision = Some(Decision::Allow);
                }
            }
            EventKind::Denied { id, reason } => {
                if let Some(n) = plan.nodes.get_mut(id) {
                    n.decision = Some(Decision::Deny(reason.clone()));
                }
            }
            EventKind::ToolResult {
                id,
                output,
                is_error,
                ..
            } => {
                if let Some(n) = plan.nodes.get_mut(id) {
                    n.result = Some((output.clone(), *is_error));
                }
            }
            EventKind::Cited { id, sources } => {
                if let Some(n) = plan.nodes.get_mut(id) {
                    n.cites.push((n.children.len(), sources.clone()));
                }
            }
            EventKind::AgentStart { id, agent } => {
                if let Some(n) = plan.nodes.get_mut(id) {
                    n.agent = Some(agent.clone());
                }
            }
            EventKind::OutputInvalid { id, errors } => {
                if let Some(n) = plan.nodes.get_mut(id) {
                    n.invalid = Some(errors.clone());
                }
            }
            _ => {}
        }
        model_next = false;
    }
    if plan.root.is_empty() {
        return Err(Error::Replay(
            "the log has no root call: it was made before skills were the only way to act".into(),
        ));
    }
    if let Some(m) = &manifest {
        check_manifest(m, agent, &plan)?;
    }
    let plan = Arc::new(plan);
    let agent = Replayed {
        name: agent.clone(),
        root: Replay {
            name: plan.nodes[&plan.root].name.clone(),
            plan: plan.clone(),
            kids: Vec::new(),
            agent: None,
        },
    };
    // Same limits as logged, but the time limit is not enforced: replay never
    // depends on the clock.
    let mut out = Emitter::new(sinks);
    if let Some((name, settings)) = profile {
        out = out.with_profile_settings(name, settings);
    }
    if let Some(build) = manifest.as_ref().and_then(|m| m.build.clone()) {
        out = out.with_build(build);
    }
    let invalid = plan
        .nodes
        .iter()
        .filter_map(|(id, n)| Some((id.clone(), n.invalid.clone()?)))
        .collect();
    let policy = Logged(plan);
    let mode = Mode {
        clock: false,
        check: Check::Logged(invalid),
        manifest,
    };
    let result = run_clocked(&agent, input, &policy, &out, limits, mode).await?;
    if let Some(EventKind::End { output, .. }) = events.last().map(|e| &e.kind)
        && *output != result.output
    {
        return Err(Error::Replay("output differs from the log".into()));
    }
    Ok(result)
}

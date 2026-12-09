// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Replay a logged run with recorded model replies and tool results.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::Value;

use crate::agent::{Agent, RunResult, run_clocked};
use crate::error::{Error, Result};
use crate::log::{Emitter, Event, EventKind, LogSink, unknown_outcomes};
use crate::message::ToolUse;
use crate::model::{Model, ModelError, ModelRequest, ModelResponse};
use crate::policy::{Decision, Policy, PolicyError};
use crate::skill::{Skill, SkillCtx};
use crate::tool::{Tool, ToolError, ToolSpec};

type Queue = Arc<Mutex<VecDeque<(Value, Value, bool)>>>;

/// A call that reached `tool_started`, with its result if the log has one.
struct Started {
    id: String,
    name: String,
    input: Value,
    /// For a skill's own tool call: the skill's name.
    skill: Option<String>,
    result: Option<(Value, bool)>,
}

/// Per skill call id, one entry per run of that call (a model may reuse ids across
/// steps): the tool calls it made, in order.
type Inner = Arc<Mutex<HashMap<String, VecDeque<Vec<(String, Value)>>>>>;
/// Per skill call id, the logged results, one per run.
type Results = Arc<Mutex<HashMap<String, VecDeque<(Value, bool)>>>>;

struct Recorded(ToolSpec, Queue);

#[async_trait]
impl Tool for Recorded {
    fn spec(&self) -> ToolSpec {
        self.0.clone()
    }
    async fn call(&self, input: Value) -> Result<Value, ToolError> {
        let next = self.1.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        match next {
            Some((logged, out, false)) if logged == input => Ok(out),
            Some((logged, out, true)) if logged == input => {
                Err(ToolError::Failed(out.as_str().unwrap_or_default().into()))
            }
            _ => Err(ToolError::Failed("replay: tool call not in log".into())),
        }
    }
}

/// Answers with the decisions in the log; the user's policy is never called.
struct Logged(Mutex<HashMap<String, VecDeque<Decision>>>);

#[async_trait]
impl Policy for Logged {
    async fn check(&self, call: &ToolUse) -> Result<Decision, PolicyError> {
        let next = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(&call.id)
            .and_then(VecDeque::pop_front);
        next.ok_or_else(|| PolicyError("replay: no logged decision for this call".into()))
    }
}

struct Replayed {
    name: String,
    instructions: String,
    skills: Vec<Replay>,
}

/// A skill from the log: it repeats the tool calls the log shows under its call
/// id (through the context, so allowlist, decisions and events are as before)
/// and returns the logged skill result. It never runs real code.
#[derive(Clone)]
struct Replay {
    spec: ToolSpec,
    tools: Vec<(ToolSpec, Queue)>,
    inner: Inner,
    results: Results,
}

#[async_trait]
impl Skill for Replay {
    fn name(&self) -> &str {
        &self.spec.name
    }
    fn description(&self) -> &str {
        &self.spec.description
    }
    fn input_schema(&self) -> Value {
        self.spec.input_schema.clone()
    }
    fn tools(&self) -> Vec<Box<dyn Tool>> {
        self.tools
            .iter()
            .map(|(s, q)| Box::new(Recorded(s.clone(), q.clone())) as Box<dyn Tool>)
            .collect()
    }
    async fn run(&self, _: Value, ctx: &SkillCtx<'_>) -> Result<Value, ToolError> {
        let id = ctx.call_id();
        let calls = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(id)
            .and_then(VecDeque::pop_front)
            .unwrap_or_default();
        for (tool, input) in calls {
            let _ = ctx.call(&tool, input).await;
        }
        let logged = self
            .results
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(id)
            .and_then(VecDeque::pop_front);
        match logged {
            Some((out, false)) => Ok(out),
            Some((out, true)) => Err(ToolError::Failed(out.as_str().unwrap_or_default().into())),
            None => Err(ToolError::Failed("replay: skill call not in log".into())),
        }
    }
}

impl Agent for Replayed {
    fn name(&self) -> &str {
        &self.name
    }
    fn instructions(&self) -> &str {
        &self.instructions
    }
    fn skills(&self) -> Vec<Box<dyn Skill>> {
        self.skills
            .iter()
            .map(|s| Box::new(s.clone()) as Box<dyn Skill>)
            .collect()
    }
}

struct Replies(Mutex<VecDeque<(ModelRequest, Result<ModelResponse, String>)>>);

#[async_trait]
impl Model for Replies {
    async fn converse(&self, request: ModelRequest) -> Result<ModelResponse, ModelError> {
        let next = self.0.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        match next {
            Some((logged, Ok(reply))) if logged == request => Ok(reply),
            Some((logged, Err(msg))) if logged == request => Err(ModelError::Replayed(msg)),
            Some(_) => Err(ModelError::InvalidResponse(
                "replay: request differs from the log".into(),
            )),
            None => Err(ModelError::InvalidResponse(
                "replay: log has no more replies".into(),
            )),
        }
    }
    fn name(&self) -> &str {
        "replay"
    }
}

/// A replay needs a log that says how every call ended. Refuse one that does not.
fn check_complete(events: &[Event]) -> Result<()> {
    let undecided = |id: &str, name: &str| {
        Error::Replay(format!(
            "call {id} to `{name}` has no allowed or denied event: the log was cut before the policy answered"
        ))
    };
    let mut pending: Option<(&str, &str)> = None;
    let mut names: HashMap<&str, &str> = HashMap::new();
    for e in events {
        match &e.kind {
            EventKind::ToolCall { id, name, .. } => {
                if let Some((p, n)) = pending {
                    return Err(undecided(p, n));
                }
                pending = Some((id, name));
                names.insert(id, name);
            }
            EventKind::Allowed { .. } | EventKind::Denied { .. } => pending = None,
            _ => {}
        }
    }
    if let Some(&i) = unknown_outcomes(events).first()
        && let EventKind::ToolStarted { id } = &events[i].kind
    {
        let name = names.get(id.as_str()).copied().unwrap_or("?");
        return Err(Error::Replay(format!(
            "tool `{name}` ({id}) started but has no result: outcome unknown; \
             replay never runs a tool, so it stops here"
        )));
    }
    if let Some((id, name)) = pending {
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

/// Re-run the last run in `events` with no live calls. A logged model failure
/// is repeated with its original message. Fails if a request differs from the
/// log or the output differs from the logged one.
pub async fn replay(events: &[Event], sinks: &[&dyn LogSink]) -> Result<RunResult> {
    let start = events
        .iter()
        .rposition(|e| matches!(e.kind, EventKind::Start { .. }))
        .ok_or_else(|| Error::Replay("log has no run".into()))?;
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
    let mut requests = VecDeque::new();
    let mut replies = VecDeque::new();
    let mut calls: HashMap<String, (String, Value, Option<String>)> = HashMap::new();
    let inner: Inner = Inner::default();
    let mut skill_tools: HashMap<String, BTreeSet<String>> = HashMap::new();
    let mut decisions: HashMap<String, VecDeque<Decision>> = HashMap::new();
    let mut started: Vec<Started> = vec![];
    let first_tools: Vec<&str> = events
        .iter()
        .find_map(|e| match &e.kind {
            EventKind::ModelRequest { request } => {
                Some(request.tools.iter().map(|t| t.name.as_str()).collect())
            }
            _ => None,
        })
        .unwrap_or_default();
    for e in events {
        // A skill's own calls are kept: the skill's allowlist denies again by itself.
        let declared = |id: &String| {
            calls
                .get(id)
                .is_some_and(|(n, _, p)| p.is_some() || first_tools.contains(&n.as_str()))
        };
        match &e.kind {
            EventKind::ModelRequest { request } => requests.push_back(request.clone()),
            EventKind::ModelReply { response, .. } => {
                let request = requests
                    .pop_front()
                    .ok_or_else(|| Error::Replay("log has a reply with no request".into()))?;
                replies.push_back((request, Ok(response.clone())));
            }
            EventKind::ToolCall {
                id,
                name,
                input,
                parent,
            } => {
                if let Some(parent) = parent {
                    if let Some(run) = inner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get_mut(parent)
                        .and_then(VecDeque::back_mut)
                    {
                        run.push((name.clone(), input.clone()));
                    }
                    if let Some((skill, _, _)) = calls.get(parent) {
                        skill_tools
                            .entry(skill.clone())
                            .or_default()
                            .insert(name.clone());
                    }
                }
                calls.insert(id.clone(), (name.clone(), input.clone(), parent.clone()));
            }
            // The allowlist denies an undeclared skill again by itself, so only
            // decisions about declared calls are kept for the policy.
            EventKind::Allowed { id } | EventKind::Denied { id, .. } if !declared(id) => {}
            EventKind::Allowed { id } => decisions
                .entry(id.clone())
                .or_default()
                .push_back(Decision::Allow),
            EventKind::Denied { id, reason } => decisions
                .entry(id.clone())
                .or_default()
                .push_back(Decision::Deny(reason.clone())),
            EventKind::ToolStarted { id } => {
                if let Some((name, input, parent)) = calls.get(id) {
                    // A new run of a skill call starts here; its tool calls follow.
                    if parent.is_none() {
                        inner
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .entry(id.clone())
                            .or_default()
                            .push_back(vec![]);
                    }
                    started.push(Started {
                        id: id.clone(),
                        name: name.clone(),
                        input: input.clone(),
                        skill: parent
                            .as_ref()
                            .and_then(|p| calls.get(p))
                            .map(|c| c.0.clone()),
                        result: None,
                    });
                }
            }
            EventKind::ToolResult {
                id,
                output,
                is_error,
                ..
            } => {
                if let Some(entry) = started
                    .iter_mut()
                    .rev()
                    .find(|s| s.id == *id && s.result.is_none())
                {
                    entry.result = Some((output.clone(), *is_error));
                }
            }
            _ => {}
        }
    }
    if let (Some(request), Some(EventKind::Error { message })) =
        (requests.pop_back(), events.last().map(|e| &e.kind))
    {
        replies.push_back((request, Err(message.clone())));
    } else if replies.is_empty()
        && let Some(EventKind::Error { message }) = events.last().map(|e| &e.kind)
    {
        return Err(Error::Replay(format!(
            "the run failed before any model call: {message}"
        )));
    }
    let first = replies.front().map(|(r, _)| r.clone());
    // Results of the model's skill calls by call id; results of a skill's tool
    // calls queue up per (skill, tool).
    let results: Results = Results::default();
    let mut queues: HashMap<(String, String), Queue> = HashMap::new();
    for Started {
        id,
        name,
        input,
        skill,
        result,
    } in started
    {
        let (out, is_err) = result.unwrap_or((Value::Null, true));
        let Some(skill) = skill else {
            results
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entry(id)
                .or_default()
                .push_back((out, is_err));
            continue;
        };
        queues
            .entry((skill, name))
            .or_default()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back((input, out, is_err));
    }
    let skills = first
        .iter()
        .flat_map(|r| r.tools.clone())
        .map(|spec| {
            // Every tool the log shows this skill calling, even if it never ran.
            let names = skill_tools.remove(&spec.name).unwrap_or_default();
            let tools = names
                .into_iter()
                .map(|n| {
                    let q = queues
                        .remove(&(spec.name.clone(), n.clone()))
                        .unwrap_or_default();
                    let tool = ToolSpec {
                        name: n.clone(),
                        description: String::new(),
                        input_schema: Value::Null,
                    };
                    (tool, q)
                })
                .collect();
            Replay {
                spec,
                tools,
                inner: inner.clone(),
                results: results.clone(),
            }
        })
        .collect();
    let agent = Replayed {
        name: agent.clone(),
        instructions: first.map(|r| r.system).unwrap_or_default(),
        skills,
    };
    let model = Replies(Mutex::new(replies));
    // Same limits as logged, but the time limit is not enforced: replay never
    // depends on the clock.
    let out = Emitter::new(sinks);
    let policy = Logged(Mutex::new(decisions));
    let result = run_clocked(&agent, input, &model, &policy, &out, limits, false).await?;
    if let Some(EventKind::End { output, .. }) = events.last().map(|e| &e.kind)
        && *output != result.output
    {
        return Err(Error::Replay("output differs from the log".into()));
    }
    Ok(result)
}

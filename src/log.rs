// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Run events and log sinks: live printing and a JSONL file.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::chain::{GENESIS, event_hash};
use crate::error::{Error, Result};
use crate::limits::Limits;
use crate::manifest::{Manifest, SkillInfo};
use crate::model::{ModelRequest, ModelResponse, Usage};
use crate::policy::CallKind;
use crate::profile::Profile;

/// One event of a run, as written to a log: an envelope around [`EventKind`].
/// JSON keys: `run_id`, `seq`, `time`, `step`, `type`, `data`, `prev_hash`,
/// `hash` (the hash chain: see [`crate::chain`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Event {
    /// Id of the run this event belongs to.
    pub run_id: String,
    /// Position in the run, from 1, up by one per event.
    pub seq: u64,
    /// Unix time in milliseconds.
    pub time: u64,
    /// Model call number from 1; 0 for run-level events.
    pub step: usize,
    /// What happened (`type` and `data` in JSON).
    #[serde(flatten)]
    pub kind: EventKind,
    /// The `hash` of the run's event before; [`GENESIS`] for the first.
    #[serde(default)]
    pub prev_hash: String,
    /// SHA-256 of this event's canonical JSON without `hash`.
    #[serde(default)]
    pub hash: String,
}

impl Event {
    /// A copy without the values that differ between runs (`run_id`, `time`,
    /// durations, and so the hashes), for comparing a run with its replay.
    pub fn normalized(&self) -> Self {
        let mut e = self.clone();
        e.run_id.clear();
        e.time = 0;
        e.prev_hash.clear();
        e.hash.clear();
        match &mut e.kind {
            EventKind::ModelReply { duration_ms, .. }
            | EventKind::ToolResult { duration_ms, .. } => *duration_ms = 0,
            _ => {}
        }
        e
    }
}

/// What happened in an [`Event`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum EventKind {
    /// What ran: the first event of every run.
    Manifest(Box<Manifest>),
    /// The profile used (keys hidden).
    Profile {
        /// Profile name.
        name: String,
        /// Its settings.
        settings: Value,
    },
    /// A run started.
    Start {
        /// Agent name.
        agent: String,
        /// User input.
        input: String,
        /// The limits this run is held to.
        limits: Limits,
    },
    /// A request sent to the model.
    ModelRequest {
        /// The request.
        request: ModelRequest,
    },
    /// The model's reply.
    ModelReply {
        /// The reply.
        response: ModelResponse,
        /// How long the model call took, in milliseconds.
        duration_ms: u64,
    },
    /// A call: the root skill (id `1`), or a skill calling a tool, a sub-skill or
    /// a model skill.
    ToolCall {
        /// Call id (`<parent id>.<n>`; the root call is `1`).
        id: String,
        /// Skill or tool name.
        name: String,
        /// Input.
        input: Value,
        /// The id of the calling skill's call. Absent for the root call.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parent: Option<String>,
        /// Tool, skill or model call (`operation`: `execute_tool`,
        /// `invoke_skill` or `chat`, after the OpenTelemetry GenAI names).
        #[serde(default, rename = "operation")]
        kind: CallKind,
    },
    /// A sub-agent starts: call `id` runs another agent's root skill
    /// ([`AgentSkill`](crate::AgentSkill); OpenTelemetry `invoke_agent`).
    AgentStart {
        /// Call id.
        id: String,
        /// The sub-agent's name.
        agent: String,
    },
    /// The sub-agent of call `id` finished.
    AgentEnd {
        /// Call id.
        id: String,
    },
    /// The call passed the allowlist and the policy.
    Allowed {
        /// Tool use id.
        id: String,
    },
    /// The call will not run. The model gets the reason as an error result.
    Denied {
        /// Tool use id.
        id: String,
        /// Why (allowlist, policy, or policy error).
        reason: String,
    },
    /// The tool is about to run. A started call with no `tool_result` has an
    /// unknown outcome.
    ToolStarted {
        /// Tool use id.
        id: String,
    },
    /// A tool finished (or failed).
    ToolResult {
        /// Tool use id.
        id: String,
        /// Output, or the error message.
        output: Value,
        /// Whether it was an error.
        is_error: bool,
        /// How long the tool took, in milliseconds.
        duration_ms: u64,
    },
    /// Call `id` cites the results of the calls `sources` (made in this run).
    Cited {
        /// The citing call.
        id: String,
        /// The cited call ids.
        sources: Vec<String>,
    },
    /// A skill's output did not fit its output schema; the call fails.
    OutputInvalid {
        /// Call id.
        id: String,
        /// What is wrong, one entry per error (`<JSON pointer>: <error>`).
        errors: Vec<String>,
    },
    /// The run failed.
    Error {
        /// Error text.
        message: String,
    },
    /// The run finished.
    End {
        /// The root skill's result.
        output: Value,
        /// Model calls made.
        steps: usize,
        /// Total usage.
        usage: Usage,
    },
}

/// Stamps events with the run id, sequence number, time and hash chain, and
/// sends them to the sinks. Every sink gets the same values, in `seq` order.
pub struct Emitter<'a> {
    run_id: String,
    /// The last `seq` and `hash`; locked while the sinks record, so the chain
    /// and the order the sinks see agree.
    chain: Mutex<(u64, String)>,
    sinks: &'a [&'a dyn LogSink],
    build: Option<String>,
    profile: Option<(String, Value)>,
}

impl<'a> Emitter<'a> {
    /// A new run id (unique per process and clock) over `sinks`.
    pub fn new(sinks: &'a [&'a dyn LogSink]) -> Self {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let run_id = format!(
            "{:x}-{:x}-{:x}",
            now_ms(),
            std::process::id(),
            COUNT.fetch_add(1, Ordering::Relaxed)
        );
        Self {
            run_id,
            chain: Mutex::new((0, GENESIS.into())),
            sinks,
            build: None,
            profile: None,
        }
    }

    /// Name the build that runs (a git commit, say) in the run's manifest.
    pub fn with_build(mut self, build: impl Into<String>) -> Self {
        self.build = Some(build.into());
        self
    }

    /// The profile `name` of this run: logged (secret-like settings hidden)
    /// right after the manifest, which holds its hash.
    pub fn with_profile(self, name: impl Into<String>, profile: &Profile) -> Self {
        self.with_profile_settings(name, profile.redacted())
    }

    /// A profile as logged: name and redacted settings.
    pub(crate) fn with_profile_settings(
        mut self,
        name: impl Into<String>,
        settings: Value,
    ) -> Self {
        self.profile = Some((name.into(), settings));
        self
    }

    pub(crate) fn build(&self) -> Option<&str> {
        self.build.as_deref()
    }

    pub(crate) fn profile(&self) -> Option<&(String, Value)> {
        self.profile.as_ref()
    }

    /// The id of this run.
    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    /// The `hash` of the last event recorded ([`GENESIS`] before the first).
    pub fn head(&self) -> String {
        self.chain
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .clone()
    }

    /// Record one event at `step`; the first sink error stops the run.
    pub fn emit(&self, step: usize, kind: EventKind) -> Result<()> {
        let mut chain = self.chain.lock().unwrap_or_else(|e| e.into_inner());
        let mut event = Event {
            run_id: self.run_id.clone(),
            seq: chain.0 + 1,
            time: now_ms(),
            step,
            kind,
            prev_hash: chain.1.clone(),
            hash: String::new(),
        };
        event.hash = event_hash(&event);
        *chain = (event.seq, event.hash.clone());
        self.sinks
            .iter()
            .try_for_each(|s| s.record(&event))
            .map_err(|e| Error::Log(e.to_string()))
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Receives every [`Event`] of a run. The model never sees sinks.
pub trait LogSink: Send + Sync {
    /// Record one event.
    fn record(&self, event: &Event) -> io::Result<()>;
}

/// Appends one JSON line per event.
#[derive(Debug)]
pub struct JsonlSink(Mutex<File>);

impl JsonlSink {
    /// Open `path` for appending, creating it and its folders.
    pub fn open(path: &Path) -> io::Result<Self> {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Self(Mutex::new(file)))
    }
}

impl LogSink for JsonlSink {
    fn record(&self, event: &Event) -> io::Result<()> {
        let mut line = serde_json::to_string(event).map_err(io::Error::other)?;
        line.push('\n');
        let mut file = self.0.lock().unwrap_or_else(|e| e.into_inner());
        file.write_all(line.as_bytes())?;
        file.flush()
    }
}

/// Keeps every event in memory: for a wrapper that returns the trace with the
/// result (an API response, say).
#[derive(Debug, Default)]
pub struct MemorySink(Mutex<Vec<Event>>);

impl MemorySink {
    /// An empty sink.
    pub fn new() -> Self {
        Self::default()
    }

    /// The events so far, leaving the sink empty.
    pub fn take(&self) -> Vec<Event> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// A copy of the events so far.
    pub fn events(&self) -> Vec<Event> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl LogSink for MemorySink {
    fn record(&self, event: &Event) -> io::Result<()> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(event.clone());
        Ok(())
    }
}

/// Sends each event to a [`std::sync::mpsc`] channel as it happens, so a
/// wrapper can stream the run (server-sent events, a GraphQL subscription).
/// Needs no async runtime. If the receiver is gone, recording fails and the
/// run ends, as with any failed sink.
#[derive(Debug)]
pub struct ChannelSink(Sender<Event>);

impl ChannelSink {
    /// A sink over `sender`.
    pub fn new(sender: Sender<Event>) -> Self {
        Self(sender)
    }

    /// A sink and the receiver of its events.
    pub fn channel() -> (Self, Receiver<Event>) {
        let (sender, receiver) = std::sync::mpsc::channel();
        (Self(sender), receiver)
    }
}

impl LogSink for ChannelSink {
    fn record(&self, event: &Event) -> io::Result<()> {
        self.0
            .send(event.clone())
            .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "the event receiver is gone"))
    }
}

/// Prints each step to stderr as it happens.
#[derive(Debug, Default)]
pub struct PrintSink;

impl LogSink for PrintSink {
    fn record(&self, event: &Event) -> io::Result<()> {
        writeln!(io::stderr(), "{}", format_event(event))
    }
}

/// Read a JSONL log written by [`JsonlSink`]. A half-written last line (a crash
/// while writing) is ignored; a bad line anywhere else is an error.
pub fn read_log(path: &Path) -> io::Result<Vec<Event>> {
    read_log_partial(path).map(|(events, _)| events)
}

/// Like [`read_log`], and says whether a half-written last line was ignored.
pub fn read_log_partial(path: &Path) -> io::Result<(Vec<Event>, bool)> {
    let text = fs::read_to_string(path)?;
    let lines: Vec<_> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let mut events = Vec::with_capacity(lines.len());
    for (i, line) in lines.iter().enumerate() {
        match serde_json::from_str(line) {
            Ok(event) => events.push(event),
            Err(_) if i + 1 == lines.len() => return Ok((events, true)),
            Err(e) => return Err(io::Error::other(format!("line {}: {e}", i + 1))),
        }
    }
    Ok((events, false))
}

/// Positions of `tool_started` events that never got a `tool_result`: the call
/// may or may not have finished, so its outcome is unknown. A call that is only
/// open because a call it made is open is not listed, only the innermost one,
/// and neither is the root call (an unfinished run is noted as interrupted).
pub fn unknown_outcomes(events: &[Event]) -> Vec<usize> {
    type Key<'a> = (&'a str, &'a str);
    let mut parents: HashMap<Key, &str> = HashMap::new();
    let mut open: HashMap<Key, usize> = HashMap::new();
    for (i, e) in events.iter().enumerate() {
        match &e.kind {
            EventKind::ToolCall {
                id,
                parent: Some(p),
                ..
            } => {
                parents.insert((&e.run_id, id), p);
            }
            EventKind::ToolStarted { id } => {
                open.insert((&e.run_id, id), i);
            }
            EventKind::ToolResult { id, .. } => {
                open.remove(&(e.run_id.as_str(), id.as_str()));
            }
            _ => {}
        }
    }
    let outer: Vec<Key> = open
        .keys()
        .filter_map(|k| parents.get(k).map(|p| (k.0, *p)))
        .collect();
    let mut positions: Vec<_> = open
        .into_iter()
        .filter(|(k, _)| parents.contains_key(k) && !outer.contains(k))
        .map(|(_, i)| i)
        .collect();
    positions.sort_unstable();
    positions
}

/// The call id an event is about, if any.
fn id_of(e: &Event) -> Option<&str> {
    match &e.kind {
        EventKind::ToolCall { id, .. }
        | EventKind::Allowed { id }
        | EventKind::Denied { id, .. }
        | EventKind::ToolStarted { id }
        | EventKind::OutputInvalid { id, .. }
        | EventKind::AgentStart { id, .. }
        | EventKind::AgentEnd { id }
        | EventKind::Cited { id, .. }
        | EventKind::ToolResult { id, .. } => Some(id.as_str()),
        _ => None,
    }
}

/// One readable line per event. A started tool with no result is marked
/// "outcome unknown", and a log with no `end` or `error` is noted as interrupted.
pub fn format_log(events: &[Event]) -> Vec<String> {
    let unknown = unknown_outcomes(events);
    // Each call is indented by how deep it is below the root skill.
    let parents: HashMap<&str, &str> = events
        .iter()
        .filter_map(|e| match &e.kind {
            EventKind::ToolCall {
                id,
                parent: Some(p),
                ..
            } => Some((id.as_str(), p.as_str())),
            _ => None,
        })
        .collect();
    let depth = |id: &str| {
        let (mut n, mut at) = (0, id);
        while let Some(p) = parents.get(at) {
            n += 1;
            at = p;
        }
        n
    };
    let names: HashMap<&str, &str> = events
        .iter()
        .filter_map(|e| match &e.kind {
            EventKind::ToolCall { id, name, .. } => Some((id.as_str(), name.as_str())),
            _ => None,
        })
        .collect();
    let mut lines: Vec<String> = events
        .iter()
        .enumerate()
        .flat_map(|(i, e)| {
            // The manifest is a header: the run, then its skill tree.
            if let EventKind::Manifest(m) = &e.kind {
                return manifest_lines(m);
            }
            // A model request is indented like the model call that follows it,
            // a model reply like the result that precedes it.
            let level = match &e.kind {
                EventKind::ModelRequest { .. } => events.get(i + 1).and_then(id_of),
                EventKind::ModelReply { .. } => i.checked_sub(1).and_then(|j| id_of(&events[j])),
                _ => id_of(e),
            }
            .map_or(0, depth);
            let indent = "  ".repeat(level);
            let text = match &e.kind {
                // Link each source to the call it names.
                EventKind::Cited { id, sources } => {
                    let linked: Vec<_> = sources
                        .iter()
                        .map(|s| format!("{s} {}", names.get(s.as_str()).unwrap_or(&"?")))
                        .collect();
                    format!("[{}] cited by {id}: {}", e.step, linked.join(", "))
                }
                _ => format_event(e),
            };
            vec![match unknown.contains(&i) {
                true => format!("{indent}{text}  <- no result: outcome unknown"),
                false => format!("{indent}{text}"),
            }]
        })
        .collect();
    if !matches!(
        events.last().map(|e| &e.kind),
        Some(EventKind::End { .. } | EventKind::Error { .. }) | None
    ) {
        lines.push("(the log ends without end or error: the run was interrupted)".into());
    }
    lines
}

/// The manifest as a header: one line for the run, one per skill and tool.
fn manifest_lines(m: &Manifest) -> Vec<String> {
    fn tree(skill: &SkillInfo, level: usize, into: &mut Vec<String>) {
        let indent = format!("| {}", "  ".repeat(level));
        let agent = skill
            .agent
            .as_ref()
            .map_or(String::new(), |a| format!(" (agent {a})"));
        into.push(format!(
            "{indent}skill {}{agent}: {}",
            skill.name, skill.description
        ));
        for tool in &skill.tools {
            into.push(format!(
                "{indent}  tool {}: {}",
                tool.name, tool.description
            ));
        }
        for sub in &skill.skills {
            tree(sub, level + 1, into);
        }
    }
    let mut lines = vec![format_event_kind(
        0,
        &EventKind::Manifest(Box::new(m.clone())),
    )];
    tree(&m.root, 0, &mut lines);
    lines
}

/// A value as one short line: long inputs and outputs (a model request, say) are cut.
fn short(value: &Value) -> String {
    let text = value.to_string();
    match text.char_indices().nth(120) {
        Some((at, _)) => format!("{}…", &text[..at]),
        None => text,
    }
}

/// One readable line for an event.
pub fn format_event(event: &Event) -> String {
    format_event_kind(event.step, &event.kind)
}

fn format_event_kind(step: usize, kind: &EventKind) -> String {
    match kind {
        EventKind::Manifest(m) => format!(
            "manifest: agent {} on marlene {}, policy {}, build {}, profile {}",
            m.agent,
            m.marlene,
            m.policy,
            m.build.as_deref().unwrap_or("-"),
            m.profile_hash
                .as_deref()
                .map_or("-", |h| &h[..h.len().min(12)])
        ),
        EventKind::Cited { id, sources } => {
            format!("[{step}] cited by {id}: {}", sources.join(", "))
        }
        EventKind::Profile { name, .. } => format!("profile {name}"),
        EventKind::Start { agent, input, .. } => format!("agent {agent}: {input}"),
        EventKind::ModelRequest { request } => format!(
            "[{step}] model <- {} messages, {} tools",
            request.messages.len(),
            request.tools.len()
        ),
        EventKind::ModelReply {
            response,
            duration_ms,
        } => {
            let calls: Vec<_> = response
                .message
                .tool_uses()
                .iter()
                .map(|t| t.name.as_str())
                .collect();
            format!(
                "[{step}] model -> {:?} text={:?} tools={calls:?} tokens={} ({duration_ms} ms)",
                response.stop_reason,
                response.message.text(),
                response.usage.total_tokens()
            )
        }
        EventKind::ToolCall {
            id,
            name,
            input,
            parent: None,
            ..
        } => format!("[{step}] call {id} {name} {}", short(input)),
        EventKind::ToolCall {
            id,
            name,
            input,
            parent: Some(parent),
            ..
        } => format!("[{step}] call {id} {name} {} (in {parent})", short(input)),
        EventKind::AgentStart { id, agent } => format!("[{step}] agent {agent} starts in {id}"),
        EventKind::AgentEnd { id } => format!("[{step}] agent of {id} ends"),
        EventKind::Allowed { id } => format!("[{step}] allowed {id}"),
        EventKind::Denied { id, reason } => format!("[{step}] denied {id}: {reason}"),
        EventKind::ToolStarted { id } => format!("[{step}] started {id}"),
        EventKind::ToolResult {
            id,
            output,
            is_error,
            duration_ms,
        } => format!(
            "[{step}] result {id} {} {} ({duration_ms} ms)",
            if *is_error { "error" } else { "ok" },
            short(output)
        ),
        EventKind::OutputInvalid { id, errors } => {
            format!("[{step}] invalid output {id}: {}", errors.join("; "))
        }
        EventKind::Error { message } => format!("error: {message}"),
        EventKind::End {
            output,
            steps,
            usage,
        } => format!(
            "done: {steps} steps, {} tokens: {}",
            usage.total_tokens(),
            output
                .as_str()
                .map_or_else(|| output.to_string(), String::from)
        ),
    }
}

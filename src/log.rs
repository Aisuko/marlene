// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Run events and log sinks: live printing and a JSONL file.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Error, Result};
use crate::limits::Limits;
use crate::model::{ModelRequest, ModelResponse, Usage};

/// One event of a run, as written to a log: an envelope around [`EventKind`].
/// JSON keys: `run_id`, `seq`, `time`, `step`, `type`, `data`.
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
}

impl Event {
    /// A copy without the values that differ between runs (`run_id`, `time`,
    /// durations), for comparing a run with its replay.
    pub fn normalized(&self) -> Self {
        let mut e = self.clone();
        e.run_id.clear();
        e.time = 0;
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
    /// The model proposed a call to a skill, or a skill called one of its tools.
    ToolCall {
        /// Tool use id (`<parent>.<n>` for a skill's own tool call).
        id: String,
        /// Skill or tool name.
        name: String,
        /// Input.
        input: Value,
        /// For a tool called by a skill: the id of the skill call. Absent for the
        /// model's own calls.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parent: Option<String>,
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
    /// The run failed.
    Error {
        /// Error text.
        message: String,
    },
    /// The run finished.
    End {
        /// Final answer.
        output: String,
        /// Model calls made.
        steps: usize,
        /// Total usage.
        usage: Usage,
    },
}

/// Stamps events with the run id, sequence number and time, and sends them to
/// the sinks. Every sink gets the same values.
pub struct Emitter<'a> {
    run_id: String,
    seq: AtomicU64,
    sinks: &'a [&'a dyn LogSink],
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
            seq: AtomicU64::new(0),
            sinks,
        }
    }

    /// The id of this run.
    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    /// Record one event at `step`; the first sink error stops the run.
    pub fn emit(&self, step: usize, kind: EventKind) -> Result<()> {
        let event = Event {
            run_id: self.run_id.clone(),
            seq: self.seq.fetch_add(1, Ordering::Relaxed) + 1,
            time: now_ms(),
            step,
            kind,
        };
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

/// Positions of `tool_started` events that never got a `tool_result`: the tool
/// may or may not have finished, so its outcome is unknown.
pub fn unknown_outcomes(events: &[Event]) -> Vec<usize> {
    let mut open: HashMap<(&str, &str), usize> = HashMap::new();
    for (i, e) in events.iter().enumerate() {
        match &e.kind {
            EventKind::ToolStarted { id } => {
                open.insert((&e.run_id, id), i);
            }
            EventKind::ToolResult { id, .. } => {
                open.remove(&(e.run_id.as_str(), id.as_str()));
            }
            _ => {}
        }
    }
    let mut positions: Vec<_> = open.into_values().collect();
    positions.sort_unstable();
    positions
}

/// One readable line per event. A started tool with no result is marked
/// "outcome unknown", and a log with no `end` or `error` is noted as interrupted.
pub fn format_log(events: &[Event]) -> Vec<String> {
    let unknown = unknown_outcomes(events);
    // Calls made by a skill are indented under it.
    let inner: Vec<&str> = events
        .iter()
        .filter_map(|e| match &e.kind {
            EventKind::ToolCall {
                id,
                parent: Some(_),
                ..
            } => Some(id.as_str()),
            _ => None,
        })
        .collect();
    let mut lines: Vec<String> = events
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let indent = match &e.kind {
                EventKind::ToolCall { id, .. }
                | EventKind::Allowed { id }
                | EventKind::Denied { id, .. }
                | EventKind::ToolStarted { id }
                | EventKind::ToolResult { id, .. }
                    if inner.contains(&id.as_str()) =>
                {
                    "    "
                }
                _ => "",
            };
            match unknown.contains(&i) {
                true => format!("{indent}{}  <- no result: outcome unknown", format_event(e)),
                false => format!("{indent}{}", format_event(e)),
            }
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

/// One readable line for an event.
pub fn format_event(event: &Event) -> String {
    let step = event.step;
    match &event.kind {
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
            name,
            input,
            parent: None,
            ..
        } => format!("[{step}] skill {name} {input}"),
        EventKind::ToolCall {
            name,
            input,
            parent: Some(parent),
            ..
        } => format!("[{step}] tool {name} {input} (in skill call {parent})"),
        EventKind::Allowed { id } => format!("[{step}] allowed {id}"),
        EventKind::Denied { id, reason } => format!("[{step}] denied {id}: {reason}"),
        EventKind::ToolStarted { id } => format!("[{step}] started {id}"),
        EventKind::ToolResult {
            id,
            output,
            is_error,
            duration_ms,
        } => format!(
            "[{step}] result {id} {} {output} ({duration_ms} ms)",
            if *is_error { "error" } else { "ok" }
        ),
        EventKind::Error { message } => format!("error: {message}"),
        EventKind::End {
            output,
            steps,
            usage,
        } => format!(
            "done: {steps} steps, {} tokens: {output}",
            usage.total_tokens()
        ),
    }
}

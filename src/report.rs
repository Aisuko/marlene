// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! A readable Markdown report of a run, from its log (`marlene show --report`):
//! verify status, manifest, input, the call tree with the policy's decisions,
//! the sources cited, the limits used, the output and the disclosure.

use std::collections::HashMap;
use std::fmt::Write;

use serde_json::Value;

use crate::chain::verify;
use crate::disclosure::Disclosure;
use crate::log::{Event, EventKind, unknown_outcomes};
use crate::manifest::{Manifest, SkillInfo};
use crate::policy::CallKind;

/// One call, as the log tells it.
#[derive(Default)]
struct CallInfo<'a> {
    name: &'a str,
    kind: CallKind,
    parent: Option<&'a str>,
    denied: Option<&'a str>,
    allowed: bool,
    result: Option<(&'a Value, bool)>,
    invalid: Option<&'a [String]>,
    agent: Option<&'a str>,
    unknown: bool,
}

/// The Markdown report of the last run in `events` (verify covers the whole log).
pub fn report(events: &[Event]) -> String {
    let mut out = String::new();
    let verified = verify(events);
    let Some(last) = events.last() else {
        return "# Run report\n\nThe log is empty.\n".into();
    };
    let run: Vec<&Event> = events.iter().filter(|e| e.run_id == last.run_id).collect();
    let manifest = run.iter().find_map(|e| match &e.kind {
        EventKind::Manifest(m) => Some(m.as_ref()),
        _ => None,
    });
    let start = run.iter().find_map(|e| match &e.kind {
        EventKind::Start {
            agent,
            input,
            limits,
        } => Some((agent, input, limits)),
        _ => None,
    });
    let agent = start.map_or("?", |s| s.0.as_str());
    let _ = writeln!(out, "# Run report: {agent}\n");
    let _ = writeln!(out, "- Run: `{}`", last.run_id);
    let _ = match &verified {
        Ok(_) => writeln!(
            out,
            "- Verify: ok ({} events, hash chain intact)",
            events.len()
        ),
        Err(broken) => writeln!(out, "- Verify: **FAILED**: {broken}"),
    };
    let ended = run.iter().rev().find_map(|e| match &e.kind {
        EventKind::End { .. } => Some("finished"),
        EventKind::Error { .. } => Some("failed"),
        _ => None,
    });
    let _ = writeln!(
        out,
        "- Outcome: {}",
        ended.unwrap_or("interrupted (no end or error event)")
    );

    out.push_str("\n## Manifest\n\n");
    match manifest {
        Some(m) => manifest_section(&mut out, m),
        None => out.push_str("No manifest in the log.\n"),
    }

    out.push_str("\n## Input\n\n");
    match start {
        Some((_, input, _)) => {
            let _ = writeln!(out, "{}", quote(input));
        }
        None => out.push_str("No start event in the log.\n"),
    }

    out.push_str("\n## Calls\n\n");
    calls_section(&mut out, &run, events);

    out.push_str("\n## Sources cited\n\n");
    let names: HashMap<&str, &str> = run
        .iter()
        .filter_map(|e| match &e.kind {
            EventKind::ToolCall { id, name, .. } => Some((id.as_str(), name.as_str())),
            _ => None,
        })
        .collect();
    let mut cited = false;
    for e in &run {
        if let EventKind::Cited { id, sources } = &e.kind {
            cited = true;
            let linked: Vec<_> = sources
                .iter()
                .map(|s| format!("`{s}` {}", names.get(s.as_str()).unwrap_or(&"?")))
                .collect();
            let _ = writeln!(
                out,
                "- `{id}` {} cites {}",
                names.get(id.as_str()).unwrap_or(&"?"),
                linked.join(", ")
            );
        }
    }
    if !cited {
        out.push_str("None.\n");
    }

    out.push_str("\n## Limits\n\n");
    limits_section(&mut out, &run, start.map(|s| s.2));

    out.push_str("\n## Output\n\n");
    let end = run.iter().rev().find_map(|e| match &e.kind {
        EventKind::End { output, .. } => Some(Ok(output)),
        EventKind::Error { message } => Some(Err(message)),
        _ => None,
    });
    let _ = match end {
        Some(Ok(Value::String(text))) => writeln!(out, "{}", quote(text)),
        Some(Ok(value)) => writeln!(out, "```json\n{}\n```", pretty(value)),
        Some(Err(message)) => writeln!(out, "The run failed: {message}"),
        None => writeln!(out, "None: the run did not finish."),
    };

    out.push_str("\n## Disclosure\n\n");
    let _ = match Disclosure::from_log(events) {
        Some(d) => writeln!(
            out,
            "```json\n{}\n```",
            serde_json::to_string_pretty(&d).unwrap_or_default()
        ),
        None => writeln!(out, "None."),
    };
    out
}

fn pretty(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_default()
}

/// Text as a Markdown block quote.
fn quote(text: &str) -> String {
    text.lines()
        .map(|l| format!("> {l}"))
        .collect::<Vec<_>>()
        .join("\n")
}

fn manifest_section(out: &mut String, m: &Manifest) {
    let _ = writeln!(out, "- Agent: {}", m.agent);
    let _ = writeln!(out, "- Marlene: {}", m.marlene);
    let _ = writeln!(out, "- Policy: `{}`", m.policy);
    let _ = writeln!(out, "- Build: {}", m.build.as_deref().unwrap_or("not set"));
    let _ = writeln!(
        out,
        "- Profile hash: {}",
        m.profile_hash
            .as_deref()
            .map_or("no profile".into(), |h| format!("`{h}`"))
    );
    out.push_str("- Skills and tools:\n");
    fn tree(out: &mut String, skill: &SkillInfo, level: usize) {
        let indent = "  ".repeat(level + 1);
        let agent = skill
            .agent
            .as_ref()
            .map_or(String::new(), |a| format!(" (agent {a})"));
        let checked = match skill.output_schema {
            Some(_) => ", output checked",
            None => "",
        };
        let _ = writeln!(
            out,
            "{indent}- skill **{}**{agent}{checked}: {}",
            skill.name, skill.description
        );
        for tool in &skill.tools {
            let _ = writeln!(
                out,
                "{indent}  - tool **{}**: {}",
                tool.name, tool.description
            );
        }
        for sub in &skill.skills {
            tree(out, sub, level + 1);
        }
    }
    tree(out, &m.root, 0);
}

fn calls_section(out: &mut String, run: &[&Event], all: &[Event]) {
    let mut calls: HashMap<&str, CallInfo> = HashMap::new();
    let mut order: Vec<&str> = Vec::new();
    for e in run {
        match &e.kind {
            EventKind::ToolCall {
                id,
                name,
                parent,
                kind,
                ..
            } => {
                order.push(id);
                calls.insert(
                    id,
                    CallInfo {
                        name,
                        kind: *kind,
                        parent: parent.as_deref(),
                        ..CallInfo::default()
                    },
                );
            }
            EventKind::Allowed { id } => {
                if let Some(c) = calls.get_mut(id.as_str()) {
                    c.allowed = true;
                }
            }
            EventKind::Denied { id, reason } => {
                if let Some(c) = calls.get_mut(id.as_str()) {
                    c.denied = Some(reason);
                }
            }
            EventKind::ToolResult {
                id,
                output,
                is_error,
                ..
            } => {
                if let Some(c) = calls.get_mut(id.as_str()) {
                    c.result = Some((output, *is_error));
                }
            }
            EventKind::OutputInvalid { id, errors } => {
                if let Some(c) = calls.get_mut(id.as_str()) {
                    c.invalid = Some(errors);
                }
            }
            EventKind::AgentStart { id, agent } => {
                if let Some(c) = calls.get_mut(id.as_str()) {
                    c.agent = Some(agent);
                }
            }
            _ => {}
        }
    }
    for i in unknown_outcomes(all) {
        if let EventKind::ToolStarted { id } = &all[i].kind
            && all[i].run_id == run[0].run_id
            && let Some(c) = calls.get_mut(id.as_str())
        {
            c.unknown = true;
        }
    }
    if order.is_empty() {
        out.push_str("None.\n");
        return;
    }
    let (mut allowed, mut denied) = (0, 0);
    for id in &order {
        let c = &calls[id];
        let mut level = 0;
        let mut at = c.parent;
        while let Some(p) = at {
            level += 1;
            at = calls.get(p).and_then(|c| c.parent);
        }
        let kind = match c.kind {
            CallKind::Tool => "tool",
            CallKind::Skill => "skill",
            CallKind::Model => "model",
        };
        let agent = c.agent.map_or(String::new(), |a| format!(", agent {a}"));
        let decision = match (c.denied, c.allowed) {
            (Some(reason), _) => {
                denied += 1;
                format!("**denied**: {reason}")
            }
            (None, true) => {
                allowed += 1;
                "allowed".into()
            }
            (None, false) => "no decision".into(),
        };
        let outcome = match (c.denied, c.invalid, c.result, c.unknown) {
            (Some(_), ..) => String::new(),
            (None, Some(errors), ..) => format!(", **invalid output**: {}", errors.join("; ")),
            (None, None, Some((_, false)), _) => ", ok".into(),
            (None, None, Some((output, true)), _) => format!(
                ", **error**: {}",
                output
                    .as_str()
                    .map_or_else(|| output.to_string(), String::from)
            ),
            (None, None, None, true) => ", **outcome unknown** (started, no result)".into(),
            (None, None, None, false) => ", no result".into(),
        };
        let _ = writeln!(
            out,
            "{}- `{id}` **{}** ({kind}{agent}): {decision}{outcome}",
            "  ".repeat(level),
            c.name
        );
    }
    let _ = writeln!(
        out,
        "\n{} calls: {allowed} allowed, {denied} denied.",
        order.len()
    );
}

fn limits_section(out: &mut String, run: &[&Event], limits: Option<&crate::limits::Limits>) {
    let Some(limits) = limits else {
        out.push_str("No start event in the log.\n");
        return;
    };
    let (steps, tokens) = run
        .iter()
        .rev()
        .find_map(|e| match &e.kind {
            EventKind::End { steps, usage, .. } => Some((*steps, usage.total_tokens())),
            _ => None,
        })
        .unwrap_or_else(|| {
            // No end: count from the model replies.
            run.iter().fold((0, 0), |(s, t), e| match &e.kind {
                EventKind::ModelReply { response, .. } => {
                    (s + 1, t + response.usage.total_tokens())
                }
                _ => (s, t),
            })
        });
    let ms = match (run.first(), run.last()) {
        (Some(a), Some(b)) => b.time.saturating_sub(a.time),
        _ => 0,
    };
    let none = || "none".to_string();
    out.push_str("| Limit | Used | Allowed |\n|---|---|---|\n");
    let _ = writeln!(out, "| Model calls | {steps} | {} |", limits.max_steps);
    let _ = writeln!(
        out,
        "| Tokens | {tokens} | {} |",
        limits.max_total_tokens.map_or_else(none, |t| t.to_string())
    );
    let _ = writeln!(
        out,
        "| Time | {ms} ms | {} |",
        limits
            .max_time
            .map_or_else(none, |t| format!("{} ms", t.as_millis()))
    );
    let _ = writeln!(
        out,
        "| Parallel calls per join | - | {} |",
        limits.max_parallel.map_or_else(none, |p| p.to_string())
    );
}

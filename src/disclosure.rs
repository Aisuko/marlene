// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! What an output says about itself: [`Disclosure`], for a wrapper to attach
//! to an API response or show as a UI label ("AI generated, run X").

use serde::{Deserialize, Serialize};

use crate::log::{Event, EventKind};

/// How an output was made: by an AI agent run, which one, with which models,
/// and the hash that ties it to its log.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Disclosure {
    /// Always `true`: the output comes from an AI agent run. `models` says
    /// whether a model answered in it.
    pub ai_generated: bool,
    /// The run's id (the log's `run_id`).
    pub run_id: String,
    /// The agent that ran.
    pub agent: String,
    /// The models that answered, in order of first reply (the reply's
    /// `model`, else the model skill's name). Empty if no model was called.
    pub models: Vec<String>,
    /// The `hash` of the run's last event: the head of its hash chain.
    pub log_hash: String,
    /// The marlene version that ran.
    pub marlene: String,
}

impl Disclosure {
    /// The disclosure of the last run in a log, if it has one: as the run
    /// returned it, if the log is complete.
    pub fn from_log(events: &[Event]) -> Option<Self> {
        let last = events.last()?;
        let run: Vec<&Event> = events.iter().filter(|e| e.run_id == last.run_id).collect();
        let agent = run.iter().find_map(|e| match &e.kind {
            EventKind::Manifest(m) => Some(m.agent.clone()),
            EventKind::Start { agent, .. } => Some(agent.clone()),
            _ => None,
        })?;
        let marlene = run
            .iter()
            .find_map(|e| match &e.kind {
                EventKind::Manifest(m) => Some(m.marlene.clone()),
                _ => None,
            })
            .unwrap_or_default();
        let mut models: Vec<String> = Vec::new();
        for (i, e) in run.iter().enumerate() {
            if let EventKind::ModelReply { response, .. } = &e.kind {
                // Else the model skill's name: the call right after the request.
                let request = run[..i]
                    .iter()
                    .rposition(|e| matches!(e.kind, EventKind::ModelRequest { .. }));
                let called = request.and_then(|j| match &run.get(j + 1)?.kind {
                    EventKind::ToolCall { name, .. } => Some(name.as_str()),
                    _ => None,
                });
                let model = response.model.as_deref().or(called).unwrap_or("model");
                if !models.iter().any(|m| m == model) {
                    models.push(model.into());
                }
            }
        }
        Some(Self {
            ai_generated: true,
            run_id: last.run_id.clone(),
            agent,
            models,
            log_hash: last.hash.clone(),
            marlene,
        })
    }
}

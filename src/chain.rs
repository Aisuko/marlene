// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! The hash chain that makes a log evidence: each event carries the hash of
//! the one before it (`prev_hash`) and its own (`hash`), so an edited, deleted
//! or reordered event breaks the chain.
//!
//! `hash` is the SHA-256 (lowercase hex) of the event's canonical JSON without
//! its `hash` key: object keys sorted, no whitespace (RFC 8785 style). The
//! first event of a run has `prev_hash` [`GENESIS`]. The [`Emitter`](crate::Emitter)
//! computes the chain, so every sink gets it; [`verify`] checks it.

use std::collections::HashMap;
use std::fmt;

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::log::Event;

/// The `prev_hash` of a run's first event: 64 zeros.
pub const GENESIS: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// `value` as canonical JSON: object keys sorted, no whitespace.
pub fn canonical(value: &Value) -> String {
    let mut out = String::new();
    write_canonical(value, &mut out);
    out
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<_> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String(key.clone()).to_string());
                out.push(':');
                write_canonical(&map[key], out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// SHA-256 of `bytes`, as lowercase hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The hash `event` should carry: over its canonical JSON without `hash`.
pub fn event_hash(event: &Event) -> String {
    let mut value = serde_json::to_value(event).unwrap_or(Value::Null);
    if let Value::Object(map) = &mut value {
        map.remove("hash");
    }
    sha256_hex(canonical(&value).as_bytes())
}

/// Where and why a log's chain is broken.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Broken {
    /// Position of the first bad event in the log, from 1.
    pub position: usize,
    /// Its `seq`.
    pub seq: u64,
    /// What is wrong: a sequence gap, a `prev_hash` that does not match the
    /// event before, or a `hash` that does not match the event.
    pub reason: String,
}

impl fmt::Display for Broken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "event {} (seq {}): {}",
            self.position, self.seq, self.reason
        )
    }
}

impl std::error::Error for Broken {}

/// Check the hash chain of every run in `events`: per run, `seq` counts up
/// from 1, each `prev_hash` is the hash of the run's event before (the first
/// is [`GENESIS`]) and each `hash` matches its event. Returns the number of
/// runs checked, or the first broken event. A log cut short (the end of a run
/// missing) still verifies up to the cut.
pub fn verify(events: &[Event]) -> Result<usize, Broken> {
    // Per run: the last seq and hash seen.
    let mut runs: HashMap<&str, (u64, String)> = HashMap::new();
    for (i, event) in events.iter().enumerate() {
        let broken = |reason: String| Broken {
            position: i + 1,
            seq: event.seq,
            reason,
        };
        let (seq, prev) = runs
            .get(event.run_id.as_str())
            .map_or((0, GENESIS), |(s, h)| (*s, h.as_str()));
        if event.seq != seq + 1 {
            return Err(broken(format!(
                "sequence gap: expected seq {}, found {}",
                seq + 1,
                event.seq
            )));
        }
        if event.prev_hash != prev {
            return Err(broken(
                "prev_hash does not match the event before: an event was removed, moved or changed"
                    .into(),
            ));
        }
        let hash = event_hash(event);
        if event.hash != hash {
            return Err(broken(
                "hash does not match the event: it was changed".into(),
            ));
        }
        runs.insert(&event.run_id, (event.seq, hash));
    }
    Ok(runs.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_json_sorts_keys_and_has_no_spaces() {
        let value = json!({"b": [1, {"z": null, "a": "x y"}], "a": 1.5, "é": true});
        assert_eq!(
            canonical(&value),
            r#"{"a":1.5,"b":[1,{"a":"x y","z":null}],"é":true}"#
        );
    }

    #[test]
    fn sha256_is_hex() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(GENESIS.len(), 64);
    }
}

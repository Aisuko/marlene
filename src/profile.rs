// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Run settings read from `profiles/<name>.toml`. Keys only in `*_local` profiles.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::limits::Limits;

/// Where logs go.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogSettings {
    /// Folder for JSONL logs.
    #[serde(default = "default_dir")]
    pub dir: PathBuf,
    /// Print steps live to stderr.
    #[serde(default = "default_print")]
    pub print: bool,
}

fn default_dir() -> PathBuf {
    "logs".into()
}

fn default_print() -> bool {
    true
}

impl Default for LogSettings {
    fn default() -> Self {
        Self {
            dir: default_dir(),
            print: true,
        }
    }
}

/// Settings for one run: skill settings, log and limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    /// Free-form settings per skill: the `[skill.<name>]` tables. The core never
    /// reads them; the project's `build` function does (see [`Profile::skill`]).
    #[serde(default)]
    pub skill: BTreeMap<String, toml::Table>,
    /// Log settings.
    #[serde(default)]
    pub log: LogSettings,
    /// Most model calls in one run (default 20).
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
    /// Most tokens (input plus output) in one run; no limit when absent.
    #[serde(default)]
    pub max_total_tokens: Option<u64>,
    /// Longest a run may take, in seconds; no limit when absent.
    #[serde(default)]
    pub max_seconds: Option<u64>,
    /// Most calls of one `join` running at once; all at once when absent.
    #[serde(default)]
    pub max_parallel: Option<usize>,
}

fn default_max_steps() -> usize {
    20
}

/// Whether `name` is a local profile (`*_local`), the only kind that may hold keys.
fn is_local(name: &str) -> bool {
    name.ends_with("_local")
}

fn is_secret(key: &str) -> bool {
    let key = key.to_ascii_lowercase();
    ["key", "secret", "token", "password"]
        .iter()
        .any(|w| key.contains(w))
}

impl Profile {
    /// Load `<dir>/<name>.toml` (`default` when no name). No fallbacks.
    pub fn load(dir: &Path, name: Option<&str>) -> Result<Self> {
        let name = name.unwrap_or("default");
        if name.is_empty()
            || !name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(Error::Config(format!("invalid profile name `{name}`")));
        }
        let path = dir.join(format!("{name}.toml"));
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Error::Config(format!("profile `{name}`: {}: {e}", path.display())))?;
        let profile: Self = toml::from_str(&text)
            .map_err(|e| Error::Config(format!("profile `{name}` ({}): {e}", path.display())))?;
        profile
            .limits()
            .validate()
            .map_err(|e| Error::Config(format!("profile `{name}`: {e}")))?;
        if let Some(key) = profile
            .skill
            .values()
            .flat_map(toml::Table::keys)
            .find(|k| is_secret(k))
            && !is_local(name)
        {
            return Err(Error::Config(format!(
                "profile `{name}`: `{key}` looks like a secret; keys only go in `*_local` profiles"
            )));
        }
        Ok(profile)
    }

    /// Apply launch flags over the loaded profile; limits are validated again.
    pub fn override_with(&mut self, flags: &[(&str, &str)]) -> Result<()> {
        for (flag, value) in flags {
            let num = || {
                value
                    .parse::<u64>()
                    .map_err(|_| Error::Config(format!("{flag}: `{value}` is not a number")))
            };
            match *flag {
                "--max-steps" => self.max_steps = num()? as usize,
                "--max-tokens" => self.max_total_tokens = Some(num()?),
                "--max-seconds" => self.max_seconds = Some(num()?),
                "--max-parallel" => self.max_parallel = Some(num()? as usize),
                "--log-dir" => self.log.dir = (*value).into(),
                _ => return Err(Error::Config(format!("unknown flag `{flag}`"))),
            }
        }
        self.limits()
            .validate()
            .map_err(|e| Error::Config(e.to_string()))
    }

    /// The run limits this profile sets.
    pub fn limits(&self) -> Limits {
        Limits {
            max_steps: self.max_steps,
            max_total_tokens: self.max_total_tokens,
            max_time: self.max_seconds.map(Duration::from_secs),
            max_parallel: self.max_parallel,
        }
    }

    /// This profile as JSON with secret-like settings hidden, for logs.
    pub fn redacted(&self) -> serde_json::Value {
        let mut copy = self.clone();
        for (k, v) in copy.skill.values_mut().flat_map(toml::Table::iter_mut) {
            if is_secret(k) {
                *v = "***".into();
            }
        }
        serde_json::to_value(copy).unwrap_or_default()
    }

    /// The settings table `[skill.<name>]`; a clear [`Error::Config`] if the
    /// profile has none.
    pub fn skill(&self, name: &str) -> Result<&toml::Table> {
        self.skill
            .get(name)
            .ok_or_else(|| Error::Config(format!("the profile has no [skill.{name}] table")))
    }
}

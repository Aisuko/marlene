// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! The run manifest: the first event of every run says what ran. Marlene
//! version, agent, the skill and tool tree with descriptions and schemas, the
//! policy type, the limits, a hash of the profile (secret-like settings
//! hidden first, so keys never reach the log) and an optional build id.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::agent::Agent;
use crate::chain::{canonical, sha256_hex};
use crate::error::{Error, Result};
use crate::limits::Limits;
use crate::skill::Skill;
use crate::tool::ToolSpec;

/// What ran: the `manifest` event, first of every run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// The marlene version that ran.
    pub marlene: String,
    /// Agent name.
    pub agent: String,
    /// The root skill and everything below it.
    pub root: SkillInfo,
    /// The policy's type name ([`Policy::name`](crate::Policy::name)).
    pub policy: String,
    /// The run's limits.
    pub limits: Limits,
    /// SHA-256 of the profile with secret-like settings hidden, if the run had one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_hash: Option<String>,
    /// A build id the user set (a git commit, say): [`Emitter::with_build`](crate::Emitter::with_build).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build: Option<String>,
}

/// One skill of the tree: its name, description, schemas, tools and sub-skills.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkillInfo {
    /// Skill name.
    pub name: String,
    /// What it does.
    pub description: String,
    /// JSON Schema of its input.
    pub input_schema: Value,
    /// JSON Schema of its output, if it declares one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_schema: Option<Value>,
    /// The agent it is the root of, if it is a sub-agent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// Its tools.
    #[serde(default)]
    pub tools: Vec<ToolSpec>,
    /// Its sub-skills.
    #[serde(default)]
    pub skills: Vec<SkillInfo>,
}

impl SkillInfo {
    /// The tree below `skill`.
    pub fn of(skill: &dyn Skill) -> Self {
        Self {
            name: skill.name().into(),
            description: skill.description().into(),
            input_schema: skill.input_schema(),
            output_schema: skill.output_schema(),
            agent: skill.agent().map(String::from),
            tools: skill.tools().iter().map(|t| t.spec()).collect(),
            skills: skill.skills().into_iter().map(SkillInfo::of).collect(),
        }
    }

    /// The tool or sub-skill `name` of this skill: `Some(None)` for a tool,
    /// `Some(Some(skill))` for a sub-skill, `None` if it has neither.
    pub(crate) fn child(&self, name: &str) -> Option<Option<&SkillInfo>> {
        if let Some(skill) = self.skills.iter().find(|s| s.name == name) {
            return Some(Some(skill));
        }
        self.tools.iter().any(|t| t.name == name).then_some(None)
    }
}

/// SHA-256 of a profile's settings as logged (secret-like values hidden).
pub fn profile_hash(settings: &Value) -> String {
    sha256_hex(canonical(settings).as_bytes())
}

impl Manifest {
    /// The manifest of a run of `agent` (root skill `root`).
    pub(crate) fn new(
        agent: &dyn Agent,
        root: &dyn Skill,
        policy: &str,
        limits: &Limits,
        profile: Option<&Value>,
        build: Option<&str>,
    ) -> Self {
        Self {
            marlene: env!("CARGO_PKG_VERSION").into(),
            agent: agent.name().into(),
            root: SkillInfo::of(root),
            policy: policy.into(),
            limits: limits.clone(),
            profile_hash: profile.map(profile_hash),
            build: build.map(String::from),
        }
    }

    /// Whether this manifest describes `agent`: same name and the same skill
    /// and tool tree (names, descriptions, schemas). An [`Error::Replay`]
    /// names the first difference.
    pub fn check(&self, agent: &dyn Agent) -> Result<()> {
        if self.agent != agent.name() {
            return Err(Error::Replay(format!(
                "the log is of agent `{}`, not `{}`",
                self.agent,
                agent.name()
            )));
        }
        let live = SkillInfo::of(agent.skill().as_ref());
        match first_difference(&self.root, &live, "") {
            Some(at) => Err(Error::Replay(format!(
                "the agent differs from the logged manifest at `{at}`"
            ))),
            None => Ok(()),
        }
    }
}

/// The path of the first skill or tool that differs between two trees.
fn first_difference(logged: &SkillInfo, live: &SkillInfo, at: &str) -> Option<String> {
    let here = format!("{at}/{}", logged.name);
    let same = logged.name == live.name
        && logged.description == live.description
        && logged.input_schema == live.input_schema
        && logged.output_schema == live.output_schema
        && logged.agent == live.agent;
    if !same {
        return Some(here);
    }
    if logged.tools.len() != live.tools.len() || logged.skills.len() != live.skills.len() {
        return Some(here);
    }
    if let Some((t, _)) = logged.tools.iter().zip(&live.tools).find(|(a, b)| a != b) {
        return Some(format!("{here}/{}", t.name));
    }
    logged
        .skills
        .iter()
        .zip(&live.skills)
        .find_map(|(a, b)| first_difference(a, b, &here))
}

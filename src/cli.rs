// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! The command line, called from a project's `main.rs`:
//! `marlene::cli::main(&build, &MyPolicy).await`, where `build` makes the agent from the
//! [`Profile`] (see [`Profile::skill`]). Commands: `run`, `show` (`--report`:
//! a Markdown report of the run), `replay`,
//! `verify` (the log's hash chain; fails on the first broken event). `run`
//! puts `--build ID` (else `$MARLENE_BUILD_ID`, if set) in the manifest.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::agent::{Agent, run_with};
use crate::chain::verify;
use crate::error::{Error, Result};
use crate::log::{
    Emitter, Event, JsonlSink, LogSink, PrintSink, format_log, read_log, read_log_partial,
};
use crate::policy::Policy;
use crate::profile::Profile;
use crate::replay::replay;
use crate::report::report;
use crate::skill::Skill;

const USAGE: &str = "usage: [--profiles DIR] run [--profile NAME] [--max-steps N] [--max-tokens N] [--max-seconds N] [--max-parallel N] [--log-dir DIR] [--build ID] <input> | show [--report] <log> | replay <log> | verify <log>";

/// The environment variable `run` takes the manifest's build id from when
/// there is no `--build ID`.
pub const BUILD_ENV: &str = "MARLENE_BUILD_ID";

/// Builds the agent for a run from the loaded profile: it reads the `[skill.<name>]`
/// tables and fails with [`Error::Config`] when one is missing.
pub type Build<'a> = dyn Fn(&Profile) -> Result<Box<dyn Agent>> + 'a;

/// Run the CLI with the process arguments; profiles come from `profiles/` or
/// `--profiles DIR`.
pub async fn main(build: &Build<'_>, policy: &dyn Policy) -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut dir = "profiles".to_string();
    if args.first().is_some_and(|a| a == "--profiles") && args.len() >= 2 {
        dir = args.remove(1);
        args.remove(0);
    }
    match execute(build, policy, &args, Path::new(&dir)).await {
        Ok(text) => {
            if !text.is_empty() {
                println!("{text}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Run one command; returns the text for stdout.
pub async fn execute(
    build: &Build<'_>,
    policy: &dyn Policy,
    args: &[String],
    profiles: &Path,
) -> Result<String> {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["run", rest @ ..] => run_cmd(build, policy, profiles, rest).await,
        ["show", path] => {
            let (events, cut) = read_log_partial(Path::new(path))
                .map_err(|e| Error::Log(format!("{path}: {e}")))?;
            let mut lines = format_log(&events);
            if cut {
                lines.push("(the last line was half written and is ignored)".into());
            }
            Ok(lines.join("\n"))
        }
        ["show", "--report", path] => Ok(report(&read(path)?)),
        ["verify", path] => {
            let events = read(path)?;
            match verify(&events) {
                Ok(runs) => Ok(format!(
                    "ok: {} events in {runs} run(s), hash chain intact",
                    events.len()
                )),
                Err(broken) => Err(Error::Verify(format!("{path}: {broken}"))),
            }
        }
        ["replay", path] => {
            let result = replay(&read(path)?, &[&PrintSink]).await?;
            Ok(result.text())
        }
        _ => Err(Error::Config(USAGE.into())),
    }
}

fn read(path: &str) -> Result<Vec<Event>> {
    read_log(Path::new(path)).map_err(|e| Error::Log(format!("{path}: {e}")))
}

/// A new log file path under the profile's log folder.
pub(crate) fn log_path(profile: &Profile, agent: &dyn Agent) -> PathBuf {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    profile
        .log
        .dir
        .join(format!("{millis}-{}.jsonl", agent.name()))
}

async fn run_cmd(
    build: &Build<'_>,
    policy: &dyn Policy,
    profiles: &Path,
    args: &[&str],
) -> Result<String> {
    let usage = || Error::Config(USAGE.into());
    let (input, mut rest) = args.split_last().ok_or_else(usage)?;
    let (mut name, mut flags, mut build_id) = (None, Vec::new(), None);
    while let [flag, value, tail @ ..] = rest {
        match *flag {
            "--profile" if name.is_none() => name = Some(*value),
            "--build" if build_id.is_none() => build_id = Some(value.to_string()),
            "--model" | "--max-steps" | "--max-tokens" | "--max-seconds" | "--max-parallel"
            | "--log-dir"
                if !flags.iter().any(|(f, _)| f == flag) =>
            {
                flags.push((*flag, *value));
            }
            _ => return Err(usage()),
        }
        rest = tail;
    }
    if !rest.is_empty() {
        return Err(usage());
    }
    let mut profile = Profile::load(profiles, name)?;
    profile.override_with(&flags)?;
    let agent = build(&profile)?;
    let agent = &*agent;
    check_settings(&profile, &*agent.skill())?;
    let path = log_path(&profile, agent);
    let file =
        JsonlSink::open(&path).map_err(|e| Error::Log(format!("{}: {e}", path.display())))?;
    let print = PrintSink;
    let mut sinks: Vec<&dyn LogSink> = vec![&file];
    if profile.log.print {
        sinks.push(&print);
    }
    let mut out = Emitter::new(&sinks).with_profile(name.unwrap_or("default"), &profile);
    if let Some(build) = build_id.or_else(|| std::env::var(BUILD_ENV).ok()) {
        out = out.with_build(build);
    }
    let result = run_with(agent, input, policy, &out, &profile.limits()).await?;
    eprintln!("log: {}", path.display());
    Ok(result.text())
}

/// Every `[skill.<name>]` table must name a skill of the agent's tree.
fn check_settings(profile: &Profile, root: &dyn Skill) -> Result<()> {
    fn names<'a>(skill: &'a dyn Skill, into: &mut Vec<&'a str>) {
        into.push(skill.name());
        for sub in skill.skills() {
            names(sub, into);
        }
    }
    let mut known = Vec::new();
    names(root, &mut known);
    match profile.skill.keys().find(|k| !known.contains(&k.as_str())) {
        Some(unknown) => Err(Error::Config(format!(
            "the profile has [skill.{unknown}] but the agent has no skill `{unknown}`"
        ))),
        None => Ok(()),
    }
}

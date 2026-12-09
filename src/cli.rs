// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! The command line, called from a project's `main.rs`:
//! `marlene::cli::main(&MyAgent, &MyPolicy).await`. agent; commands: `run`, `show`, `replay`.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::agent::{Agent, run_with};
use crate::error::{Error, Result};
use crate::log::{
    Emitter, Event, EventKind, JsonlSink, LogSink, PrintSink, format_log, read_log,
    read_log_partial,
};
use crate::policy::Policy;
use crate::profile::Profile;
use crate::replay::replay;

const USAGE: &str = "usage: [--profiles DIR] run [--profile NAME] [--model NAME] [--max-steps N] [--max-tokens N] [--max-seconds N] [--log-dir DIR] <input> | show <log> | replay <log>";

/// Run the CLI for `agent` with the process arguments; profiles come from `profiles/` or
/// `--profiles DIR`.
pub async fn main(agent: &dyn Agent, policy: &dyn Policy) -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut dir = "profiles".to_string();
    if args.first().is_some_and(|a| a == "--profiles") && args.len() >= 2 {
        dir = args.remove(1);
        args.remove(0);
    }
    match execute(agent, policy, &args, Path::new(&dir)).await {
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
    agent: &dyn Agent,
    policy: &dyn Policy,
    args: &[String],
    profiles: &Path,
) -> Result<String> {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["run", rest @ ..] => run_cmd(agent, policy, profiles, rest).await,
        ["show", path] => {
            let (events, cut) = read_log_partial(Path::new(path))
                .map_err(|e| Error::Log(format!("{path}: {e}")))?;
            let mut lines = format_log(&events);
            if cut {
                lines.push("(the last line was half written and is ignored)".into());
            }
            Ok(lines.join("\n"))
        }
        ["replay", path] => {
            let result = replay(&read(path)?, &[&PrintSink]).await?;
            Ok(result.output)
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
    agent: &dyn Agent,
    policy: &dyn Policy,
    profiles: &Path,
    args: &[&str],
) -> Result<String> {
    let usage = || Error::Config(USAGE.into());
    let (input, mut rest) = args.split_last().ok_or_else(usage)?;
    let (mut name, mut flags) = (None, Vec::new());
    while let [flag, value, tail @ ..] = rest {
        match *flag {
            "--profile" if name.is_none() => name = Some(*value),
            "--model" | "--max-steps" | "--max-tokens" | "--max-seconds" | "--log-dir"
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
    let model = profile.build_model(agent)?;
    let path = log_path(&profile, agent);
    let file =
        JsonlSink::open(&path).map_err(|e| Error::Log(format!("{}: {e}", path.display())))?;
    let print = PrintSink;
    let mut sinks: Vec<&dyn LogSink> = vec![&file];
    if profile.log.print {
        sinks.push(&print);
    }
    let out = Emitter::new(&sinks);
    out.emit(
        0,
        EventKind::Profile {
            name: name.unwrap_or("default").into(),
            settings: profile.redacted(),
        },
    )?;
    let result = run_with(agent, input, &*model, policy, &out, &profile.limits()).await?;
    eprintln!("log: {}", path.display());
    Ok(result.output)
}

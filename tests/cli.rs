// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Profiles and the CLI.

use std::path::{Path, PathBuf};

use marlene::mock::{self, MockModel};
use marlene::{Agent, AllowDeclared, Error, Model, Skill, cli};

struct Plain;

impl Agent for Plain {
    fn name(&self) -> &str {
        "plain"
    }
    fn instructions(&self) -> &str {
        "x"
    }
    fn skills(&self) -> Vec<Box<dyn Skill>> {
        vec![]
    }
    /// Two models: `mock` answers with the profile's `reply`, `loud` always shouts.
    fn model(&self, name: &str, settings: &toml::Table) -> Result<Box<dyn Model>, Error> {
        let reply = match name {
            "mock" => settings["reply"].as_str().unwrap_or("ok").to_string(),
            "loud" => "HEY".to_string(),
            other => return Err(Error::Config(format!("unknown provider `{other}`"))),
        };
        Ok(Box::new(MockModel::with_handler(move |_| {
            Ok(mock::text(reply.clone()))
        })))
    }
}

fn dir(tag: &str, profiles: &[(&str, &str)]) -> PathBuf {
    let d = std::env::temp_dir().join(format!("marlene-cli-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("profiles")).expect("mkdir");
    for (name, text) in profiles {
        std::fs::write(d.join("profiles").join(format!("{name}.toml")), text).expect("write");
    }
    d
}

fn args(a: &[&str]) -> Vec<String> {
    a.iter().map(|s| s.to_string()).collect()
}

async fn err(d: &Path, a: &[&str]) -> String {
    match cli::execute(&Plain, &AllowDeclared, &args(a), &d.join("profiles")).await {
        Err(e) => e.to_string(),
        Ok(t) => panic!("expected an error, got {t}"),
    }
}

fn profile(d: &Path, extra: &str) -> String {
    format!(
        "[model]\nprovider = \"mock\"\nreply = \"hello\"\n[log]\ndir = {:?}\nprint = false\n{extra}",
        d.join("logs")
    )
}

#[tokio::test]
async fn run_show_and_replay() {
    let d = dir("ok", &[]);
    std::fs::write(d.join("profiles/default.toml"), profile(&d, "")).expect("write");
    let p = d.join("profiles");

    let out = cli::execute(&Plain, &AllowDeclared, &args(&["run", "hi"]), &p)
        .await
        .expect("run");
    assert_eq!(out, "hello");

    let log = std::fs::read_dir(d.join("logs"))
        .expect("logs")
        .next()
        .expect("one")
        .expect("e")
        .path();
    let events = marlene::read_log(&log).expect("read");
    assert!(matches!(events[0].kind, marlene::EventKind::Profile { .. }));
    assert!(
        events
            .iter()
            .enumerate()
            .all(|(i, e)| e.seq == i as u64 + 1 && e.run_id == events[0].run_id)
    );
    let log = log.to_str().expect("utf8");
    let shown = cli::execute(&Plain, &AllowDeclared, &args(&["show", log]), &p)
        .await
        .expect("show");
    assert!(shown.contains("profile default") && shown.contains("done: 1 steps"));
    let again = cli::execute(&Plain, &AllowDeclared, &args(&["replay", log]), &p)
        .await
        .expect("replay");
    assert_eq!(again, "hello");
}

#[test]
fn max_steps_defaults_to_20_and_can_be_set() {
    let d = dir(
        "steps",
        &[
            ("a", "[model]\nprovider = \"mock\"\n"),
            ("b", "max_steps = 3\n[model]\nprovider = \"mock\"\n"),
        ],
    );
    let load = |n| marlene::Profile::load(&d.join("profiles"), Some(n)).expect("load");
    assert_eq!(load("a").max_steps, 20);
    assert_eq!(load("b").max_steps, 3);
}

#[test]
fn token_and_time_limits_are_optional_and_zero_is_an_error() {
    let d = dir(
        "limits",
        &[
            ("none", "[model]\nprovider = \"mock\"\n"),
            (
                "both",
                "max_total_tokens = 500\nmax_seconds = 30\n[model]\nprovider = \"mock\"\n",
            ),
            (
                "zero_tokens",
                "max_total_tokens = 0\n[model]\nprovider = \"mock\"\n",
            ),
            (
                "zero_seconds",
                "max_seconds = 0\n[model]\nprovider = \"mock\"\n",
            ),
        ],
    );
    let load = |n| marlene::Profile::load(&d.join("profiles"), Some(n));
    let none = load("none").expect("load").limits();
    assert_eq!(none, marlene::Limits::default());
    assert_eq!(
        (none.max_steps, none.max_total_tokens, none.max_time),
        (20, None, None)
    );
    let both = load("both").expect("load").limits();
    assert_eq!(both.max_total_tokens, Some(500));
    assert_eq!(both.max_time, Some(std::time::Duration::from_secs(30)));
    assert!(
        load("zero_tokens")
            .expect_err("zero")
            .to_string()
            .contains("max_total_tokens")
    );
    assert!(
        load("zero_seconds")
            .expect_err("zero")
            .to_string()
            .contains("max_seconds")
    );
}

#[tokio::test]
async fn bad_profiles_fail_clearly() {
    let d = dir(
        "bad",
        &[
            ("unknown_key", "[model]\nprovider = \"mock\"\n[bogus]\n"),
            ("unknown_provider", "[model]\nprovider = \"nope\"\n"),
            ("no_model", "[log]\nprint = false\n"),
            ("zero", "max_steps = 0\n[model]\nprovider = \"mock\"\n"),
            ("top", "extra = 1\n[model]\nprovider = \"mock\"\n"),
        ],
    );
    assert!(err(&d, &["run", "hi"]).await.contains("default"));
    assert!(
        err(&d, &["run", "--profile", "missing", "hi"])
            .await
            .contains("missing")
    );
    assert!(
        err(&d, &["run", "--profile", "../x", "hi"])
            .await
            .contains("invalid profile name")
    );
    assert!(
        err(&d, &["run", "--profile", "unknown_key", "hi"])
            .await
            .contains("bogus")
    );
    assert!(
        err(&d, &["run", "--profile", "unknown_provider", "hi"])
            .await
            .contains("nope")
    );
    assert!(
        err(&d, &["run", "--profile", "no_model", "hi"])
            .await
            .contains("model")
    );
    assert!(
        err(&d, &["run", "--profile", "top", "hi"])
            .await
            .contains("extra")
    );
    assert!(
        err(&d, &["run", "--profile", "zero", "hi"])
            .await
            .contains("max_steps")
    );
    assert!(err(&d, &["bogus"]).await.contains("usage"));
    assert!(
        err(&d, &["show", "/no/such/log"])
            .await
            .contains("/no/such/log")
    );
}

#[test]
fn profile_never_holds_keys() {
    let d = dir(
        "keys",
        &[("k", "[model]\nprovider = \"mock\"\napi_key = \"secret\"\n")],
    );
    let error = marlene::Profile::load(&d.join("profiles"), Some("k")).expect_err("key");
    assert!(error.to_string().contains("api_key"));
}

#[test]
fn local_profile_may_hold_keys_but_logs_hide_them() {
    let d = dir(
        "local",
        &[(
            "k_local",
            "[model]\nprovider = \"mock\"\napi_key = \"s3cret\"\n",
        )],
    );
    let p = marlene::Profile::load(&d.join("profiles"), Some("k_local")).expect("local");
    assert_eq!(p.model.settings["api_key"].as_str(), Some("s3cret"));
    assert!(!p.redacted().to_string().contains("s3cret"));
}

#[test]
fn usage_mentions_profiles_flag() {
    let d = dir("usage", &[]);
    let e = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("rt")
        .block_on(err(&d, &["bogus"]));
    assert!(e.contains("--profiles"));
}

#[tokio::test]
async fn no_command_and_bad_flags_are_usage_errors() {
    let d = dir("flags", &[]);
    for bad in [
        &[][..],
        &["tui"],
        &["--profile", "a"],
        &["run"],
        &["run", "--profile", "a", "--profile", "b", "hi"],
        &["run", "--max-steps", "1", "--max-steps", "2", "hi"],
        &["run", "--bogus", "x", "hi"],
    ] {
        let e = err(&d, bad).await;
        assert!(e.contains("usage"), "{bad:?}: {e}");
    }
}

#[tokio::test]
async fn launch_flags_override_the_profile_and_are_logged() {
    let d = dir("override", &[]);
    std::fs::write(d.join("profiles/default.toml"), profile(&d, "")).expect("write");
    let p = d.join("profiles");
    let other = d.join("other");
    let a = args(&[
        "run",
        "--model",
        "loud",
        "--max-steps",
        "3",
        "--max-tokens",
        "1000",
        "--log-dir",
        other.to_str().expect("utf8"),
        "hi",
    ]);
    assert_eq!(
        cli::execute(&Plain, &AllowDeclared, &a, &p)
            .await
            .expect("run"),
        "HEY"
    );
    let log = std::fs::read_dir(&other)
        .expect("logs")
        .next()
        .expect("one")
        .expect("e");
    let events = marlene::read_log(&log.path()).expect("read");
    let marlene::EventKind::Profile { settings, .. } = &events[0].kind else {
        panic!("first event is the profile");
    };
    assert_eq!(settings["model"]["provider"], "loud");
    assert_eq!(settings["max_steps"], 3);
    assert_eq!(settings["max_total_tokens"], 1000);

    for (bad, want) in [
        (["--max-steps", "0"], "step"),
        (["--max-seconds", "x"], "not a number"),
    ] {
        let a = args(&["run", bad[0], bad[1], "hi"]);
        let e = cli::execute(&Plain, &AllowDeclared, &a, &p)
            .await
            .expect_err("bad");
        assert!(e.to_string().contains(want), "{bad:?}: {e}");
    }
}

#[tokio::test]
async fn the_profile_picks_one_of_the_models_the_agent_defines() {
    let d = dir("models", &[]);
    let p = d.join("profiles");
    let run = |name: &'static str| {
        let p = p.clone();
        async move {
            cli::execute(
                &Plain,
                &AllowDeclared,
                &args(&["run", "--profile", name, "hi"]),
                &p,
            )
            .await
        }
    };
    std::fs::write(p.join("a.toml"), profile(&d, "")).expect("write");
    assert_eq!(run("a").await.expect("run"), "hello");
    let loud = profile(&d, "").replace("provider = \"mock\"", "provider = \"loud\"");
    std::fs::write(p.join("b.toml"), loud).expect("write");
    assert_eq!(run("b").await.expect("run"), "HEY");
    let nope = profile(&d, "").replace("provider = \"mock\"", "provider = \"nope\"");
    std::fs::write(p.join("c.toml"), nope).expect("write");
    let e = run("c").await.expect_err("unknown model").to_string();
    assert!(e.contains("nope"), "{e}");
}

struct NoModels;

impl Agent for NoModels {
    fn name(&self) -> &str {
        "bare"
    }
    fn instructions(&self) -> &str {
        "z"
    }
    fn skills(&self) -> Vec<Box<dyn Skill>> {
        vec![]
    }
}

#[tokio::test]
async fn an_agent_that_defines_no_model_says_so() {
    let d = dir("nomodel", &[]);
    std::fs::write(d.join("profiles/default.toml"), profile(&d, "")).expect("write");
    let e = cli::execute(
        &NoModels,
        &AllowDeclared,
        &args(&["run", "hi"]),
        &d.join("profiles"),
    )
    .await
    .expect_err("no model");
    assert!(e.to_string().contains("defines no model `mock`"), "{e}");
}

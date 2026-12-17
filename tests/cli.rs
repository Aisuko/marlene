// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Profiles and the CLI.

use std::path::{Path, PathBuf};

use marlene::mock::{self, MockModel, ModelSkill};
use marlene::{Agent, AllowDeclared, Error, LlmLoop, Profile, Skill, cli};

/// An agent whose root skill is an `LlmLoop` over a mock model that always
/// answers `reply`.
struct Plain(String);

impl Agent for Plain {
    fn name(&self) -> &str {
        "plain"
    }
    fn skill(&self) -> Box<dyn Skill> {
        let reply = self.0.clone();
        let model = MockModel::with_handler(move |_| Ok(mock::text(reply.clone())));
        Box::new(LlmLoop::new("plain", "x", "model").skill(ModelSkill::new("model", model)))
    }
}

/// The model skill is configured by `[skill.model]`: `reply` (default `ok`).
fn build(profile: &Profile) -> Result<Box<dyn Agent>, Error> {
    let settings = profile.skill("model")?;
    let reply = settings.get("reply").and_then(|r| r.as_str());
    Ok(Box::new(Plain(reply.unwrap_or("ok").to_string())))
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
    match cli::execute(&build, &AllowDeclared, &args(a), &d.join("profiles")).await {
        Err(e) => e.to_string(),
        Ok(t) => panic!("expected an error, got {t}"),
    }
}

fn profile(d: &Path, extra: &str) -> String {
    format!(
        "[skill.model]\nreply = \"hello\"\n[log]\ndir = {:?}\nprint = false\n{extra}",
        d.join("logs")
    )
}

#[tokio::test]
async fn run_show_and_replay() {
    let d = dir("ok", &[]);
    std::fs::write(d.join("profiles/default.toml"), profile(&d, "")).expect("write");
    let p = d.join("profiles");

    let out = cli::execute(&build, &AllowDeclared, &args(&["run", "hi"]), &p)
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
    let marlene::EventKind::Manifest(manifest) = &events[0].kind else {
        panic!("first event is the manifest");
    };
    assert_eq!(manifest.agent, "plain");
    assert_eq!(manifest.policy, "marlene::policy::AllowDeclared");
    let marlene::EventKind::Profile { settings, .. } = &events[1].kind else {
        panic!("then the profile");
    };
    assert_eq!(
        manifest.profile_hash.as_deref(),
        Some(marlene::manifest::profile_hash(settings).as_str())
    );
    assert!(
        events
            .iter()
            .enumerate()
            .all(|(i, e)| e.seq == i as u64 + 1 && e.run_id == events[0].run_id)
    );
    let log = log.to_str().expect("utf8");
    let shown = cli::execute(&build, &AllowDeclared, &args(&["show", log]), &p)
        .await
        .expect("show");
    assert!(shown.contains("profile default") && shown.contains("done: 1 steps"));
    assert!(
        shown.starts_with("manifest: agent plain on marlene "),
        "{shown}"
    );
    assert!(
        shown.contains("\n| skill plain: Language model loop `plain`"),
        "{shown}"
    );
    let again = cli::execute(&build, &AllowDeclared, &args(&["replay", log]), &p)
        .await
        .expect("replay");
    assert_eq!(again, "hello");
    let ok = cli::execute(&build, &AllowDeclared, &args(&["verify", log]), &p)
        .await
        .expect("verify");
    assert_eq!(
        ok,
        format!("ok: {} events in 1 run(s), hash chain intact", events.len())
    );
    // An edited log fails, naming the event.
    let text = std::fs::read_to_string(log).expect("read");
    std::fs::write(log, text.replacen("hello", "HELLO", 1)).expect("write");
    let e = cli::execute(&build, &AllowDeclared, &args(&["verify", log]), &p)
        .await
        .expect_err("tampered");
    assert!(matches!(e, Error::Verify(_)), "{e}");
    assert!(
        e.to_string().contains("hash does not match the event"),
        "{e}"
    );
}

#[tokio::test]
async fn the_build_id_goes_in_the_manifest() {
    let d = dir("build", &[]);
    std::fs::write(d.join("profiles/default.toml"), profile(&d, "")).expect("write");
    let a = args(&["run", "--build", "abc123", "hi"]);
    let out = cli::execute(&build, &AllowDeclared, &a, &d.join("profiles")).await;
    assert_eq!(out.expect("run"), "hello");
    let log = std::fs::read_dir(d.join("logs"))
        .expect("logs")
        .next()
        .expect("one")
        .expect("e")
        .path();
    let events = marlene::read_log(&log).expect("read");
    let marlene::EventKind::Manifest(manifest) = &events[0].kind else {
        panic!("first event is the manifest");
    };
    assert_eq!(manifest.build.as_deref(), Some("abc123"));
}

#[test]
fn max_steps_defaults_to_20_and_can_be_set() {
    let d = dir(
        "steps",
        &[
            ("a", "[skill.model]\n"),
            ("b", "max_steps = 3\n[skill.model]\n"),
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
            ("none", "[skill.model]\n"),
            (
                "both",
                "max_total_tokens = 500\nmax_seconds = 30\n[skill.model]\n",
            ),
            ("zero_tokens", "max_total_tokens = 0\n[skill.model]\n"),
            ("zero_seconds", "max_seconds = 0\n[skill.model]\n"),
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
            ("unknown_key", "[skill.model]\n[bogus]\n"),
            ("unknown_skill", "[skill.model]\n[skill.nope]\n"),
            ("no_model", "[log]\nprint = false\n"),
            ("zero", "max_steps = 0\n[skill.model]\n"),
            ("top", "extra = 1\n[skill.model]\n"),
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
        err(&d, &["run", "--profile", "unknown_skill", "hi"])
            .await
            .contains("no skill `nope`")
    );
    assert!(
        err(&d, &["run", "--profile", "no_model", "hi"])
            .await
            .contains("no [skill.model]")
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
    let d = dir("keys", &[("k", "[skill.model]\napi_key = \"secret\"\n")]);
    let error = marlene::Profile::load(&d.join("profiles"), Some("k")).expect_err("key");
    assert!(error.to_string().contains("api_key"));
}

#[test]
fn local_profile_may_hold_keys_but_logs_hide_them() {
    let d = dir(
        "local",
        &[("k_local", "[skill.model]\napi_key = \"s3cret\"\n")],
    );
    let p = marlene::Profile::load(&d.join("profiles"), Some("k_local")).expect("local");
    assert_eq!(
        p.skill("model").expect("table")["api_key"].as_str(),
        Some("s3cret")
    );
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
        "--max-steps",
        "3",
        "--max-tokens",
        "1000",
        "--max-parallel",
        "2",
        "--log-dir",
        other.to_str().expect("utf8"),
        "hi",
    ]);
    assert_eq!(
        cli::execute(&build, &AllowDeclared, &a, &p)
            .await
            .expect("run"),
        "hello"
    );
    let log = std::fs::read_dir(&other)
        .expect("logs")
        .next()
        .expect("one")
        .expect("e");
    let events = marlene::read_log(&log.path()).expect("read");
    let marlene::EventKind::Profile { settings, .. } = &events[1].kind else {
        panic!("the profile follows the manifest");
    };
    assert_eq!(settings["skill"]["model"]["reply"], "hello");
    assert_eq!(settings["max_steps"], 3);
    assert_eq!(settings["max_total_tokens"], 1000);
    assert_eq!(settings["max_parallel"], 2);
    let marlene::EventKind::Start { limits, .. } = &events[2].kind else {
        panic!("then the start");
    };
    assert_eq!(limits.max_parallel, Some(2));

    for (bad, want) in [
        (["--max-steps", "0"], "step"),
        (["--max-seconds", "x"], "not a number"),
        (["--max-parallel", "0"], "max_parallel must be at least 1"),
    ] {
        let a = args(&["run", bad[0], bad[1], "hi"]);
        let e = cli::execute(&build, &AllowDeclared, &a, &p)
            .await
            .expect_err("bad");
        assert!(e.to_string().contains(want), "{bad:?}: {e}");
    }
}

#[tokio::test]
async fn the_profile_configures_the_model_skill() {
    let d = dir("models", &[]);
    let p = d.join("profiles");
    let run = |name: &'static str| {
        let p = p.clone();
        async move {
            cli::execute(
                &build,
                &AllowDeclared,
                &args(&["run", "--profile", name, "hi"]),
                &p,
            )
            .await
        }
    };
    std::fs::write(p.join("a.toml"), profile(&d, "")).expect("write");
    assert_eq!(run("a").await.expect("run"), "hello");
    let loud = profile(&d, "").replace("hello", "HEY");
    std::fs::write(p.join("b.toml"), loud).expect("write");
    assert_eq!(run("b").await.expect("run"), "HEY");
    // A profile without the table, or with one for a skill the agent lacks.
    std::fs::write(p.join("c.toml"), "[log]\nprint = false\n").expect("write");
    let e = run("c").await.expect_err("missing").to_string();
    assert!(e.contains("no [skill.model] table"), "{e}");
    let extra = profile(&d, "[skill.nope]\nx = 1\n");
    std::fs::write(p.join("d.toml"), extra).expect("write");
    let e = run("d").await.expect_err("unknown").to_string();
    assert!(e.contains("no skill `nope`"), "{e}");
}

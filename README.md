# marlene

[![Release](https://github.com/Aisuko/marlene/actions/workflows/release.yml/badge.svg)](https://github.com/Aisuko/marlene/actions/workflows/release.yml)
[![crates.io](https://img.shields.io/crates/v/marlene.svg)](https://crates.io/crates/marlene)
[![docs.rs](https://docs.rs/marlene/badge.svg)](https://docs.rs/marlene)
[![codecov](https://codecov.io/gh/Aisuko/marlene/branch/main/graph/badge.svg)](https://codecov.io/gh/Aisuko/marlene)

A small Rust runtime that turns every AI agent run into evidence: governed, logged and replayable.

- Tools and skills are Rust functions: `#[marlene::tool]` / `#[marlene::skill]` on an `async fn` (or `tool_fn` / `skill_fn` without macros) generate the JSON Schemas from the argument and return types. The model decides which function runs; your code decides how.
- An agent is a name plus one root skill. A skill is Rust code that reaches tools and sub-skills only through `SkillCtx`, so policy, limits and events apply to every call.
- Orchestration in code: `SkillCtx::join` runs calls in parallel (each governed, `Limits::max_parallel`), `AgentSkill` lets one agent call another, and the policy sees a `CallContext` (kind, caller, depth, agent).
- Every call is logged as an event; any run can be replayed offline from its log. A skill's output is checked against its output schema, and the run's output is JSON (`RunResult::parse::<T>()`).
- The log is evidence: events are hash-chained (SHA-256, checked by `verify`), every run starts with a manifest of what ran (version, skill and tool tree with schemas, policy, limits, profile hash, build id), skills cite the calls their answer rests on (`SkillCtx::cite`), and `MemorySink` / `ChannelSink` hand the events to your API or stream.
- The output says what it is: `RunResult::disclosure` (AI generated, run id, agent, models used, log hash, version) for your API response or UI label, and `show --report` turns a log into a Markdown report (manifest, call tree with decisions, sources, limits, output, disclosure, verify status).
- Your project implements the traits and compiles to one binary (`cli::main`) with `run`, `show [--report]`, `replay` and `verify`.
- MCP client (stdio, feature `mcp`, on by default): MCP tools are ordinary `Tool`s.

## Test coverage

<p align="center">
  <a href="https://app.codecov.io/gh/Aisuko/marlene">
    <img src="https://codecov.io/gh/Aisuko/marlene/graphs/sunburst.svg?token=PX40XqVFk3" alt="Codecov sunburst: test coverage of marlene by folder and file" width="320">
  </a>
</p>

The centre is the whole crate; each ring outward is a folder, then a file. Size is lines of code, colour is coverage (green high, red low). Click to explore.

## Install

Current release: **0.1.2** ([crates.io](https://crates.io/crates/marlene)).

```sh
cargo add marlene
```

```rust
use marlene::{SkillCtx, ToolError};

/// Add two numbers.
#[marlene::tool]
async fn add(a: i64, b: i64) -> Result<i64, ToolError> {
    Ok(a + b)
}

/// The sum of `a` and `b`, through the governed `add` tool.
#[marlene::skill(tools(add))]
async fn maths(ctx: &SkillCtx<'_>, a: i64, b: i64) -> Result<i64, ToolError> {
    let sum = ctx.call("add", serde_json::json!({"a": a, "b": b})).await?;
    Ok(sum.as_i64().unwrap_or_default())
}
```

Releasing: bump `version` in `Cargo.toml` and `macros/Cargo.toml` (and the `marlene-macros` requirement) and this section, then publish a GitHub release tagged `v<version>`; the workflow publishes `marlene-macros` first, then `marlene`.

## License

AGPL-3.0-only. A commercial licence is available; see [COMMERCIAL.md](COMMERCIAL.md).

# marlene

[![Release](https://github.com/Aisuko/marlene/actions/workflows/release.yml/badge.svg)](https://github.com/Aisuko/marlene/actions/workflows/release.yml)
[![crates.io](https://img.shields.io/crates/v/marlene.svg)](https://crates.io/crates/marlene)
[![docs.rs](https://docs.rs/marlene/badge.svg)](https://docs.rs/marlene)
[![codecov](https://codecov.io/gh/Aisuko/marlene/branch/main/graph/badge.svg)](https://codecov.io/gh/Aisuko/marlene)

A small Rust runtime that turns every AI agent run into evidence: governed, logged and replayable.

- **Functions are tools and skills**: `#[marlene::tool]` / `#[marlene::skill]` on an `async fn`; the JSON Schemas come from the types.
- **Governed**: every call goes through `SkillCtx`, so policy and limits apply, also to parallel calls and sub-agents.
- **Evidence**: a hash-chained log with a run manifest and cited sources; `replay`, `verify` and `show --report` work offline.
- **Disclosure**: every result says it is AI generated, by which agent and models.
- **One binary**: `run`, `show`, `replay`, `verify`; MCP tools (stdio) are ordinary tools.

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

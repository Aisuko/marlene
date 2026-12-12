# marlene

[![Release](https://github.com/Aisuko/marlene/actions/workflows/release.yml/badge.svg)](https://github.com/Aisuko/marlene/actions/workflows/release.yml)
[![crates.io](https://img.shields.io/crates/v/marlene.svg)](https://crates.io/crates/marlene)
[![docs.rs](https://docs.rs/marlene/badge.svg)](https://docs.rs/marlene)
[![codecov](https://codecov.io/gh/Aisuko/marlene/branch/main/graph/badge.svg)](https://codecov.io/gh/Aisuko/marlene)

A small Rust runtime that turns every AI agent run into evidence: governed, logged and replayable.

- An agent is a name plus one root skill. A skill is Rust code that reaches tools and sub-skills only through `SkillCtx`, so policy, limits and events apply to every call.
- Every call is logged as an event; any run can be replayed offline from its log.
- Your project implements the traits and compiles to one binary (`cli::main`) with `run`, `show` and `replay`.
- MCP client (stdio, feature `mcp`, on by default): MCP tools are ordinary `Tool`s.

## Install

Current release: **0.1.2** ([crates.io](https://crates.io/crates/marlene)).

```sh
cargo add marlene
```

Releasing: bump `version` in `Cargo.toml` and this section, then publish a GitHub release tagged `v<version>`.

## License

AGPL-3.0-only. A commercial licence is available; see [COMMERCIAL.md](COMMERCIAL.md).

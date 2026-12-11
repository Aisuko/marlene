# marlene

A small Rust runtime that turns every AI agent run into evidence: governed, logged and replayable.

- An agent is a name plus one root skill. A skill is Rust code that reaches tools and sub-skills only through `SkillCtx`, so policy, limits and events apply to every call.
- Every call is logged as an event; any run can be replayed offline from its log.
- Your project implements the traits and compiles to one binary (`cli::main`) with `run`, `show` and `replay`.
- MCP client (stdio, feature `mcp`, on by default): MCP tools are ordinary `Tool`s.

## License

AGPL-3.0-only. A commercial licence is available; see [COMMERCIAL.md](COMMERCIAL.md).

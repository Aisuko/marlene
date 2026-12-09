# marlene

A small Rust runtime for AI agents that makes every run visible and repeatable.

You implement the `Agent` trait (name, instructions, skills) and the runtime owns the loop: call the model, run the skill it picks, return the result, repeat. The model sees skills (one skill = one action); a skill is Rust code that orchestrates tools, by default one by one in order, and reaches them only through a runtime handle (`SkillCtx`) so the skill's allowlist, your policy, the limits and the events apply to every inner call too. Every action is logged as an event (an inner call has its own id and names its skill call as `parent`; `show` indents it under the skill), calls are governed by a policy you write, and any run can be replayed offline from its log. Trait first: your project implements the traits and compiles to one binary (`cli::main`) with `run`, `show` and `replay`; launch flags (`--model`, `--max-steps`, `--max-tokens`, `--max-seconds`, `--log-dir`) override the profile. 

MCP (client only, stdio, feature `mcp`, on by default): the tools of an MCP server are ordinary `Tool`s (`marlene::mcp`, over the official `rmcp` crate, pinned), so they sit in a skill and are governed like any tool. With `--no-default-features` the library has no async runtime dependency; the `mcp` feature brings in `rmcp` and tokio. Your `main` picks the runtime.

## License

AGPL-3.0-only. A commercial licence is available; see [COMMERCIAL.md](COMMERCIAL.md).

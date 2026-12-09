# marlene

A small Rust runtime for AI agents that makes every run visible and repeatable.

You implement the `Agent` trait (name, instructions, skills) and the runtime owns the loop: call the model, run the tool it picks, return the result, repeat. Every action is logged as an event, tool calls are governed by a policy you write, and any run can be replayed offline from its log. Trait first: your project implements the traits and compiles to one binary (`cli::main`) with `run`, `show` and `replay`; launch flags (`--model`, `--max-steps`, `--max-tokens`, `--max-seconds`, `--log-dir`) override the profile. The library has no async runtime dependency; your `main` picks one (for example tokio).

## License

AGPL-3.0-only. A commercial licence is available; see [COMMERCIAL.md](COMMERCIAL.md).

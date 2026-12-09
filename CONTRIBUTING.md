# Contributing

Thanks for your interest in marlene.

marlene is licensed under AGPL-3.0-only, and a separate commercial licence is available (see [COMMERCIAL.md](COMMERCIAL.md)). By contributing you agree your contribution is licensed under the AGPL-3.0-only.

## Before you open a pull request

Run the same checks as the pre-commit hook (`.githooks/pre-commit`):

```sh
cargo fmt --all -- --check
cargo clippy --all-targets --all-features --locked -- -D warnings
cargo clippy --all-targets --no-default-features --locked -- -D warnings
cargo test --all-features --locked
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features --locked
```

Every `.rs` file starts with the copyright and SPDX header lines the hook checks.

# Minimal commands. `make help` lists them.
.PHONY: help test check

help:
	@echo "make test     - all tests"
	@echo "make check    - fmt, clippy, tests, doc, coverage (as the pre-commit hook)"

test:
	cargo test --all-features --locked

check:
	cargo fmt --all -- --check
	cargo clippy --all-targets --all-features --locked -- -D warnings
	cargo clippy --all-targets --no-default-features --locked -- -D warnings
	cargo test --all-features --locked
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features --locked
	cargo llvm-cov --all-features --locked --fail-under-lines 85 --summary-only

# Minimal commands. `make help` lists them.
.PHONY: help test check install-coverage coverage coverage-lcov

# Where `make coverage-lcov` writes the report (the Coverage workflow overrides it).
LCOV ?= lcov.info

help:
	@echo "make test              - all tests"
	@echo "make check             - fmt, clippy, tests, doc, coverage (as the pre-commit hook)"
	@echo "make install-coverage  - install cargo-llvm-cov and llvm-tools-preview if missing"
	@echo "make coverage          - line coverage summary, fails under 85%"
	@echo "make coverage-lcov     - write an lcov report to LCOV (default lcov.info), for Codecov"

test:
	cargo test --workspace --all-features --locked

# Idempotent: does nothing when both are already there.
install-coverage:
	@cargo llvm-cov --version >/dev/null 2>&1 || cargo install cargo-llvm-cov --locked
	@rustup component add llvm-tools-preview

coverage: install-coverage
	cargo llvm-cov --all-features --locked --fail-under-lines 85 --summary-only

coverage-lcov: install-coverage
	cargo llvm-cov --all-features --locked --lcov --output-path "$(LCOV)"

check:
	cargo fmt --all -- --check
	cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
	cargo clippy --workspace --all-targets --no-default-features --locked -- -D warnings
	cargo test --workspace --all-features --locked
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features --locked
	$(MAKE) coverage

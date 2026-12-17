// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

#[marlene::tool(description = "no Result")]
async fn add(a: i64, b: i64) -> i64 {
    a + b
}

fn main() {}

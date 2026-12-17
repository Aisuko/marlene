// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

use marlene::ToolError;

#[marlene::tool(description = "not async")]
fn add(a: i64, b: i64) -> Result<i64, ToolError> {
    Ok(a + b)
}

fn main() {}

// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

use marlene::ToolError;

#[marlene::skill(description = "no context")]
async fn plan() -> Result<String, ToolError> {
    Ok(String::new())
}

#[marlene::tool(description = "tools on a tool", tools(plan))]
async fn add(a: i64, b: i64) -> Result<i64, ToolError> {
    Ok(a + b)
}

#[marlene::tool(description = "a pattern")]
async fn sub((a, b): (i64, i64)) -> Result<i64, ToolError> {
    Ok(a - b)
}

#[marlene::tool(description = "generic")]
async fn id<T>(t: T) -> Result<T, ToolError> {
    Ok(t)
}

#[marlene::tool(description = "wrong key", model = "x")]
async fn one() -> Result<i64, ToolError> {
    Ok(1)
}

fn main() {}

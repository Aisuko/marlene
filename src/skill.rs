// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Skills: named groups of tools.

use crate::tool::Tool;

/// A skill is Rust code that provides one or more tools.
pub trait Skill: Send + Sync {
    /// Skill name.
    fn name(&self) -> &str;
    /// The tools this skill provides.
    fn tools(&self) -> Vec<Box<dyn Tool>>;
}

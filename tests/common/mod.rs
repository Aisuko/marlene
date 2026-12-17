// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Test helpers: an agent whose root skill is an `LlmLoop` over a mock model.
#![allow(dead_code)]

use marlene::mock::ModelSkill;
use marlene::{Agent, Error, Limits, LlmLoop, LogSink, Model, Policy, RunResult, Skill};

/// What a test agent offers the model: instructions and skills (not the model
/// skill, which the helper adds under the name `model`).
pub trait Pack: Sync {
    fn name(&self) -> &str;
    fn instructions(&self) -> &str;
    fn skills(&self) -> Vec<Box<dyn Skill>>;
}

/// `pack` over `model`: root skill `LlmLoop` named after the agent.
pub struct Rooted<'a, M>(pub &'a dyn Pack, pub M);

impl<M: Model + Clone + 'static> Agent for Rooted<'_, M> {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn skill(&self) -> Box<dyn Skill> {
        let mut root = LlmLoop::new(self.0.name(), self.0.instructions(), "model")
            .skill(ModelSkill::new("model", self.1.clone()));
        for skill in self.0.skills() {
            root = root.boxed_skill(skill);
        }
        Box::new(root)
    }
}

/// Run `pack` with the model skill around `model`.
pub async fn run<M: Model + Clone + 'static>(
    pack: &dyn Pack,
    input: &str,
    model: &M,
    policy: &dyn Policy,
    sinks: &[&dyn LogSink],
    limits: &Limits,
) -> Result<RunResult, Error> {
    marlene::run(&Rooted(pack, model.clone()), input, policy, sinks, limits).await
}

/// A sink that keeps every event, for tests.
#[derive(Default)]
pub struct Collect(std::sync::Mutex<Vec<marlene::Event>>);

impl Collect {
    pub fn events(&self) -> Vec<marlene::Event> {
        self.0.lock().expect("lock").clone()
    }
}

impl LogSink for Collect {
    fn record(&self, event: &marlene::Event) -> std::io::Result<()> {
        self.0.lock().expect("lock").push(event.clone());
        Ok(())
    }
}

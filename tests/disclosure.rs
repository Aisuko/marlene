// Copyright (c) 2026 Bowen Street
// SPDX-License-Identifier: AGPL-3.0-only

//! Disclosure metadata on `RunResult`.

use async_trait::async_trait;
use marlene::mock::{self, MockModel, ModelSkill};
use marlene::{
    Agent, AllowDeclared, Disclosure, Limits, LlmLoop, MemorySink, Model, ModelError, ModelRequest,
    ModelResponse, Skill, SkillCtx, ToolError, replay, run,
};
use serde_json::{Value, json};

/// A model that names itself in its replies.
#[derive(Clone)]
struct Named(MockModel, &'static str);

#[async_trait]
impl Model for Named {
    async fn converse(&self, request: ModelRequest) -> Result<ModelResponse, ModelError> {
        let mut response = self.0.converse(request).await?;
        response.model = Some(self.1.into());
        Ok(response)
    }
}

/// A model skill that does not name the model (the skill's name is used).
struct Anonymous(MockModel);

#[async_trait]
impl Skill for Anonymous {
    fn name(&self) -> &str {
        "plain-model"
    }
    fn description(&self) -> &str {
        "a model skill"
    }
    async fn run(&self, input: Value, _: &SkillCtx<'_>) -> Result<Value, ToolError> {
        let request =
            serde_json::from_value(input).map_err(|e| ToolError::Failed(e.to_string()))?;
        let response = self
            .0
            .converse(request)
            .await
            .map_err(|e| ToolError::Failed(e.to_string()))?;
        serde_json::to_value(response).map_err(|e| ToolError::Failed(e.to_string()))
    }
}

/// A loop whose model asks a second loop (another model) once.
struct Writer;

impl Agent for Writer {
    fn name(&self) -> &str {
        "writer"
    }
    fn skill(&self) -> Box<dyn Skill> {
        let main = Named(
            MockModel::new([
                mock::tool_use("1", "editor", json!({"input": "fix"})),
                mock::text("final text"),
            ]),
            "big-model-v1",
        );
        let editor = LlmLoop::new("editor", "Edit.", "plain-model")
            .skill(Anonymous(MockModel::new([mock::text("fixed")])));
        Box::new(
            LlmLoop::new("writer", "Write.", "model")
                .skill(ModelSkill::new("model", main))
                .skill(editor),
        )
    }
}

/// No model at all.
struct Plain;

impl Agent for Plain {
    fn name(&self) -> &str {
        "plain"
    }
    fn skill(&self) -> Box<dyn Skill> {
        struct Root;
        #[async_trait]
        impl Skill for Root {
            fn name(&self) -> &str {
                "root"
            }
            fn description(&self) -> &str {
                "no model"
            }
            async fn run(&self, _: Value, _: &SkillCtx<'_>) -> Result<Value, ToolError> {
                Ok(json!("done"))
            }
        }
        Box::new(Root)
    }
}

#[tokio::test]
async fn the_disclosure_is_filled_from_the_run() {
    let log = MemorySink::new();
    let result = run(&Writer, "go", &AllowDeclared, &[&log], &Limits::default())
        .await
        .expect("run");
    let events = log.take();
    let d = &result.disclosure;
    assert!(d.ai_generated);
    assert_eq!(d.run_id, events[0].run_id);
    assert_eq!(d.agent, "writer");
    assert_eq!(d.models, ["big-model-v1", "plain-model"]);
    assert_eq!(d.marlene, env!("CARGO_PKG_VERSION"));
    // The final hash is the last event's: the head of the chain.
    assert_eq!(d.log_hash, events.last().expect("end").hash);
    // The same disclosure can be read back from the log.
    assert_eq!(Disclosure::from_log(&events).as_ref(), Some(d));
    // Serializable, for an API response or a UI label.
    let json = serde_json::to_value(d).expect("json");
    assert_eq!(json["ai_generated"], true);
    assert_eq!(json["models"], json!(["big-model-v1", "plain-model"]));
    let back: Disclosure = serde_json::from_value(json).expect("back");
    assert_eq!(&back, d);
}

#[tokio::test]
async fn no_model_means_an_empty_model_list() {
    let log = MemorySink::new();
    let result = run(&Plain, "go", &AllowDeclared, &[&log], &Limits::default())
        .await
        .expect("run");
    assert!(result.disclosure.models.is_empty());
    assert!(result.disclosure.ai_generated);
    assert_eq!(
        Disclosure::from_log(&log.take()).map(|d| d.models),
        Some(vec![])
    );
    assert_eq!(Disclosure::from_log(&[]), None);
}

#[tokio::test]
async fn replay_gives_the_same_disclosure_but_its_own_run_and_hash() {
    let (log, again) = (MemorySink::new(), MemorySink::new());
    let result = run(&Writer, "go", &AllowDeclared, &[&log], &Limits::default())
        .await
        .expect("run");
    let replayed = replay(&log.take(), &[&again]).await.expect("replay");
    let (a, b) = (&result.disclosure, &replayed.disclosure);
    assert_ne!(a.run_id, b.run_id);
    assert_ne!(a.log_hash, b.log_hash);
    assert_eq!(b.log_hash, again.take().last().expect("end").hash);
    assert_eq!(
        (&a.agent, &a.models, &a.marlene),
        (&b.agent, &b.models, &b.marlene)
    );
    assert_eq!(replayed.normalized(), result.normalized());
}

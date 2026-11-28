//! The LLM approval judge, as the eval uses it.
//!
//! Everything here is the production judge in [`crate::judge`]: the same
//! system prompt, user message, request and reply parser, so the `judge`
//! suite measures exactly what `judge` approval mode runs.

pub use crate::judge::{
    JUDGE_SYSTEM_PROMPT, Reply, Response, Verdict, ask, json_objects, judge_message,
    parse_judge_reply,
};

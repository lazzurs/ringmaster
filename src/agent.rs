//! The agent loop: an LLM (Claude or another provider) + MCP tools, with
//! confirmations.
//!
//! The conversation is stored in the job after every step, so a job can be
//! retried, survive a restart, or pause for an Approve/Deny decision and pick
//! up exactly where it left off. History is append-only: the provider, model,
//! system prompt and tool list are frozen when the conversation starts, and
//! assistant messages (Claude's thinking blocks included) are echoed back
//! unchanged in the provider's own format.

use std::collections::HashMap;
use std::sync::Arc;

use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tracing::Instrument;

use crate::authcode::{AuthCodes, CodeAuth};
use crate::capture::{self, CaptureLog, Check, FallbackProgress, Requirement, SavedCall};
use crate::classifier::{Classifier, ClassifyError, ProposedCall, Verdict};
use crate::config::{
    ApprovalBackend, ApprovalMode, Config, FollowUpAfter, OnMissing, ProfileConfig,
};
use crate::db::{Db, Job, JobStatus, Link, LinkRules};
use crate::judge::{Judge, JudgeError};
use crate::llm::{ChatModel, ChatRequest, LlmError, Llms, Provider, StopKind, ToolResult, Turn};
use crate::notify::{Kind, Notification, Notifier};
use crate::policy::{Policies, Policy, ToolFilter};
use crate::schedule;
use crate::tools::{DiscoveredTool, ToolBackend, ToolDef, ToolError, ToolOutput, to_defs};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AgentState {
    /// Provider the job started with; it keeps it for good. States saved
    /// before there was a choice are Anthropic's.
    #[serde(default)]
    pub provider: Provider,
    pub model: String,
    pub system: String,
    pub effort: String,
    pub tools: Vec<ToolDef>,
    pub messages: Vec<Value>,
    pub iterations: u32,
    pub pending: Option<PendingTurn>,
    /// Set once the model has given its final answer.
    #[serde(default)]
    pub final_text: Option<String>,
    /// MCP servers (or "all tools") that could not be used for this job.
    #[serde(default)]
    pub unavailable: Vec<String>,
    /// Calls the approval classifier or judge let run without asking;
    /// listed in the final notification.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub auto_approved: Vec<AutoApproval>,
    /// `code` calls that ran on a spoken authorisation code; listed in the
    /// final notification. Holds the code's name, never the code.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub code_authorised: Vec<CodeApproval>,
    /// The capture guarantee's record, for jobs of a profile with
    /// `require` (`src/capture.rs`). Unset: no guarantee, as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture: Option<CaptureLog>,
    /// Follow-ups this conversation has had (`[agent.follow_up]`): 0 for a
    /// job that started it.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub follow_ups: u32,
    /// Schedules this job made or cancelled (`[schedule]`); listed in the
    /// final notification with their exact text and time.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scheduled: Vec<schedule::Note>,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

/// A `code` call that ran because the request carried its code.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodeApproval {
    /// `<server>/<tool>`.
    pub tool: String,
    pub input: Value,
    /// The `[auth_codes.codes]` entry's name.
    pub code: String,
}

/// A `confirm` call that ran on the classifier's (or judge's) approval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoApproval {
    /// `<server>/<tool>`.
    pub tool: String,
    pub input: Value,
    /// The classifier's score, or the judge's `p_mismatch`.
    pub score: f64,
    /// Who approved it (unset: the classifier, as before the judge).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<ApprovalBackend>,
    /// The judge's reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Tool calls of one assistant turn, held until the user decides.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingTurn {
    pub calls: Vec<PlannedCall>,
    /// The approval mode the turn was judged in (unset: manual).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approval_mode: Option<ApprovalMode>,
    /// What judged it: the classifier or the LLM judge (unset: the
    /// classifier, or manual mode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approval_backend: Option<ApprovalBackend>,
    /// The classifier's (or judge's) say on each `confirm` call, in shadow,
    /// classifier and judge mode.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub judgements: Vec<Judgement>,
}

/// What the approval step made of one `confirm` call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Judgement {
    pub tool_use_id: String,
    /// `<server>/<tool>`.
    pub tool: String,
    pub outcome: Judged,
    /// The classifier's score, when it gave one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    /// Why there is no score (or judge verdict).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// The judge's verdict (`run` / `ask`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
    /// The judge's probability that the call does not match the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_mismatch: Option<f64>,
    /// The judge's one-sentence reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// How long the judge took.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Judged {
    /// Classifier: below `auto_approve_below`. Judge: `run` with
    /// `p_mismatch` below `max_mismatch`.
    Safe,
    /// Classifier: the grey band. Judge: `ask`, or `run` with a missing or
    /// high `p_mismatch`.
    Uncertain,
    /// Classifier only: above `threshold`.
    Unsafe,
    /// No verdict (down, timed out, malformed reply, too long to judge).
    Unavailable,
    /// Policy `ask`: always a human, never classified.
    Ask,
    /// Not classified: another call in the turn needs a human anyway.
    Skipped,
}

impl Judged {
    pub fn as_str(self) -> &'static str {
        match self {
            Judged::Safe => "safe",
            Judged::Uncertain => "uncertain",
            Judged::Unsafe => "unsafe",
            Judged::Unavailable => "unavailable",
            Judged::Ask => "ask",
            Judged::Skipped => "skipped",
        }
    }
}

impl From<Verdict> for Judged {
    fn from(v: Verdict) -> Self {
        match v {
            Verdict::Safe => Judged::Safe,
            Verdict::Uncertain => Judged::Uncertain,
            Verdict::Unsafe => Judged::Unsafe,
        }
    }
}

/// Who approved the `confirm` calls being run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Approver {
    Human,
    Classifier,
    Judge,
}

impl Approver {
    fn as_str(self) -> &'static str {
        match self {
            Approver::Human => "human",
            Approver::Classifier => "classifier",
            Approver::Judge => "judge",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedCall {
    /// The provider's id for the call (`tool_use_id` / `tool_call_id`).
    pub tool_use_id: String,
    /// The tool name the model used.
    pub claude_name: String,
    pub input: Value,
    pub action: CallAction,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "reason", rename_all = "snake_case")]
pub enum CallAction {
    Run,
    Confirm,
    Reject(String),
    /// A `code` call the request's authorisation code (named here) allows:
    /// it runs without Approve/Deny or the classifier.
    Authorised(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum AgentOutcome {
    /// Finished; the text is the reply for the user.
    Final(String),
    /// Paused for an Approve/Deny decision.
    AwaitingConfirmation,
    /// The model (or its provider's safety systems) declined.
    Refused(String),
    /// Stopped without an answer (iteration cap).
    GaveUp(String),
}

#[derive(Debug, thiserror::Error)]
pub enum AgentError {
    #[error("{0}")]
    Transient(String),
    #[error("{0}")]
    Permanent(String),
}

impl From<anyhow::Error> for AgentError {
    fn from(e: anyhow::Error) -> Self {
        // Local failures (database, I/O) are worth another try.
        AgentError::Transient(format!("{e:#}"))
    }
}

/// What the agent knows about the request.
pub struct Request<'a> {
    /// With any authorisation code already replaced by a marker.
    pub transcript: &'a str,
    pub transcript_source: &'a str,
    /// Which codes this job may use, and until when.
    pub code_auth: Option<&'a CodeAuth>,
}

pub struct Agent {
    pub config: Arc<Config>,
    pub db: Db,
    pub llms: Llms,
    pub tools: Arc<dyn ToolBackend>,
    pub notifier: Arc<dyn Notifier>,
    policies: Policies,
    filters: HashMap<String, ToolFilter>,
    /// The approval classifier, when a profile uses one.
    classifier: Option<Arc<Classifier>>,
    /// The LLM approval judge, when a profile uses one.
    judge: Option<Arc<Judge>>,
    /// Spoken authorisation codes (none by default).
    codes: Arc<AuthCodes>,
    /// Profile name -> its `require` (the capture guarantee).
    requirements: HashMap<String, Requirement>,
}

impl Agent {
    pub fn new(
        config: Arc<Config>,
        db: Db,
        llms: Llms,
        tools: Arc<dyn ToolBackend>,
        notifier: Arc<dyn Notifier>,
    ) -> anyhow::Result<Self> {
        let code_names: Vec<String> = config.auth_codes.codes.keys().cloned().collect();
        // The built-in tools' defaults come after the configured rules,
        // which win.
        let mut rules = config.tool_policies.clone();
        if config.schedule.enabled {
            rules.extend(schedule::default_rules());
        }
        let policies = Policies::with_codes(&rules, &code_names)?;
        let filters = config
            .profiles
            .iter()
            .map(|(n, p)| Ok((n.clone(), ToolFilter::new(&p.tools)?)))
            .collect::<anyhow::Result<_>>()?;
        let requirements = config
            .profiles
            .iter()
            .filter_map(|(n, p)| p.require.as_ref().map(|r| (n, p, r)))
            .map(|(n, p, r)| Ok((n.clone(), Requirement::new(r, &p.tools)?)))
            .collect::<anyhow::Result<_>>()?;
        Ok(Self {
            requirements,
            config,
            db,
            llms,
            tools,
            notifier,
            policies,
            filters,
            classifier: None,
            judge: None,
            codes: Arc::new(AuthCodes::disabled()),
        })
    }

    /// Use these spoken authorisation codes (loaded from the environment).
    pub fn with_auth_codes(mut self, codes: Arc<AuthCodes>) -> Self {
        self.codes = codes;
        self
    }

    pub fn codes(&self) -> &Arc<AuthCodes> {
        &self.codes
    }

    /// Use `classifier` for shadow and classifier approval. Without one,
    /// those modes ask a human for everything (as when it is down).
    pub fn with_classifier(mut self, classifier: Option<Arc<Classifier>>) -> Self {
        self.classifier = classifier;
        self
    }

    /// Use `judge` for judge approval (and shadow with the judge backend).
    /// Without one, those modes ask a human for everything.
    pub fn with_judge(mut self, judge: Option<Arc<Judge>>) -> Self {
        self.judge = judge;
        self
    }

    fn profile(&self, name: &str) -> Result<(&ProfileConfig, &ToolFilter), AgentError> {
        match (self.config.profiles.get(name), self.filters.get(name)) {
            (Some(p), Some(f)) => Ok((p, f)),
            _ => Err(AgentError::Permanent(format!(
                "profile {name:?} no longer exists"
            ))),
        }
    }

    /// Run (or resume) the job's conversation. With a final reply, also
    /// what may be said out loud (`[reply.speech]`): the model's own last
    /// words, without Ringmaster's notes (unavailable servers, approvals,
    /// codes, the follow-up window), and nothing for a capture the
    /// guarantee took over.
    pub async fn run(
        &self,
        job: &Job,
        req: &Request<'_>,
    ) -> Result<(AgentOutcome, Option<String>), AgentError> {
        self.brief_of(job)?;
        let mut state = job.agent_state.clone().unwrap_or_default();
        // Once the guarantee has taken over, the model is done: later
        // attempts (a retry, an answered fallback approval) go straight to
        // it.
        let outcome = if state
            .capture
            .as_ref()
            .is_some_and(|c| c.unverified.is_some())
        {
            Ok(AgentOutcome::Final(
                state.final_text.clone().unwrap_or_default(),
            ))
        } else {
            self.run_state(job, req, &mut state).await
        };
        let outcome = self.guarantee(job, req, &mut state, outcome).await;
        // Every action the classifier approved is listed in what the user
        // is told at the end, however the job ends.
        let note = |text: String| {
            self.with_schedule_note(
                with_code_note(with_auto_approved_note(text, &state), &state),
                &state,
            )
        };
        match outcome {
            Ok(AgentOutcome::Final(t)) => {
                let t = note(t);
                let spoken = self.spoken_text(&state);
                Ok((
                    AgentOutcome::Final(self.open_window(job, &state, t).await),
                    spoken,
                ))
            }
            Ok(AgentOutcome::Refused(t)) => Ok((AgentOutcome::Refused(note(t)), None)),
            Ok(AgentOutcome::GaveUp(t)) => Ok((AgentOutcome::GaveUp(note(t)), None)),
            Err(AgentError::Permanent(e)) => Err(AgentError::Permanent(note(e))),
            Ok(other) => Ok((other, None)),
            Err(e) => Err(e),
        }
    }

    /// The model's final words, for `[reply.speech]`: the text of the last
    /// assistant message. `None` when there is none, or when the capture
    /// guarantee did not verify the model's reply (it may claim a save that
    /// did not happen; the fallback's text is Ringmaster's, not an answer).
    fn spoken_text(&self, state: &AgentState) -> Option<String> {
        if state
            .capture
            .as_ref()
            .is_some_and(|c| c.unverified.is_some())
        {
            return None;
        }
        let llm = self.llms.get(state.provider);
        let text = state
            .messages
            .last()
            .filter(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
            .map(|m| llm.reply_text(m))?;
        (!text.trim().is_empty()).then_some(text)
    }

    /// Whether a new recording continues an earlier conversation
    /// (`[agent.follow_up]`). Never fails: anything that stops a
    /// continuation (no open window, "new request", a conversation that
    /// cannot be loaded or continued, a database error) runs the recording
    /// as a new conversation. `wait_until`: how long it may wait for the
    /// conversation's latest job to finish.
    ///
    /// Jobs of a profile with `require` (captures) never continue a
    /// conversation and are never continued: a capture saves the whole
    /// transcript as a new note.
    pub async fn follow_up(&self, job: &Job, req: &Request<'_>, wait_until: i64) -> FollowUp {
        let f = &self.config.agent.follow_up;
        // A job made from a schedule, or a brief, answers nothing.
        if !f.enabled
            || job.agent_state.is_some()
            || job.schedule.is_some()
            || job.brief.is_some()
            || self.requirements.contains_key(&job.profile)
        {
            return FollowUp::New;
        }
        // A keyword that chose the profile is meant: such a job continues
        // only a conversation of that profile.
        let profiles = if f.same_profile_only || job.keyword.is_some() {
            vec![job.profile.clone()]
        } else {
            self.config
                .profiles
                .keys()
                .filter(|n| !self.requirements.contains_key(*n))
                .cloned()
                .collect()
        };
        let rules = LinkRules {
            profiles,
            max_follow_ups: f.max_follow_ups,
            new_request: starts_with_phrase(req.transcript, &f.new_request_phrases),
        };
        let link = match self.db.link_follow_up(job.id, job.origin_ms(), rules).await {
            Ok(link) => link,
            Err(e) => {
                tracing::warn!(job = job.id, error = %e, "could not check for a follow-up; running as a new request");
                metrics::counter!("ringmaster_follow_up_fallbacks_total", "reason" => "error")
                    .increment(1);
                return FollowUp::New;
            }
        };
        let (head, conversation) = match link {
            Link::None => return FollowUp::New,
            Link::Wait { head } if crate::db::now() < wait_until => {
                tracing::debug!(job = job.id, head, "follow-up waits for its conversation");
                return FollowUp::Wait;
            }
            Link::Wait { head } => {
                self.fell_back(job, head, "waited_too_long").await;
                return FollowUp::New;
            }
            Link::Fallback { previous, reason } => {
                self.fell_back(job, previous, reason).await;
                return FollowUp::New;
            }
            Link::Continue { head, conversation } => (head, conversation),
        };
        let Some(mut state) = head.agent_state.clone() else {
            self.fell_back(job, head.id, "unreadable").await;
            return FollowUp::New;
        };
        // The conversation, its provider, model, system prompt and tools
        // as they were; what this job did is its own.
        state.final_text = None;
        state.pending = None;
        state.iterations = 0;
        state.auto_approved.clear();
        state.code_authorised.clear();
        state.capture = None;
        state.scheduled.clear();
        state.follow_ups += 1;
        let llm = self.llms.get(state.provider);
        state.messages.push(llm.user_message(&follow_up_text(
            &self.config,
            &Context {
                trigger: &job.trigger,
                recorded_at_ms: job.recorded_at_ms,
                transcript_source: req.transcript_source,
                transcript: req.transcript,
                unavailable: &[],
            },
        )));
        if let Err(e) = self.db.save_agent_state(job.id, &state).await {
            // The run saves again after its first step; a retry links the
            // same job again.
            tracing::warn!(job = job.id, error = %e, "saving the follow-up's conversation failed");
        }
        tracing::info!(
            job = job.id,
            follows = head.id,
            conversation,
            follow_ups = state.follow_ups,
            "continuing the previous conversation"
        );
        metrics::counter!("ringmaster_follow_ups_total").increment(1);
        self.audit(
            job,
            "follow_up",
            json!({
                "follows": head.id,
                "conversation": conversation,
                "follow_ups": state.follow_ups,
                "profile": head.profile,
            }),
        )
        .await;
        let mut next = job.clone();
        next.profile = head.profile.clone();
        next.follows = Some(head.id);
        next.agent_state = Some(state);
        FollowUp::Continued(Box::new(next))
    }

    /// A recording that answered a conversation runs as a new one.
    async fn fell_back(&self, job: &Job, previous: i64, reason: &'static str) {
        tracing::info!(
            job = job.id,
            previous,
            reason,
            "not continuing the previous conversation"
        );
        metrics::counter!("ringmaster_follow_up_fallbacks_total", "reason" => reason).increment(1);
        self.audit(
            job,
            "follow_up_fallback",
            json!({ "previous": previous, "reason": reason }),
        )
        .await;
    }

    /// After a final reply (`[agent.follow_up]` on, not a capture): record
    /// when it was given and, if it asked a question (or `after = "any"`)
    /// and the conversation may take more follow-ups, until when a
    /// recording continues it. A question's reply then says so. A database
    /// error opens no window and never fails the job.
    async fn open_window(&self, job: &Job, state: &AgentState, text: String) -> String {
        let f = &self.config.agent.follow_up;
        // A brief is not a reply anyone answers: it opens no window and is
        // not recorded as a reply (a recording after it still answers the
        // conversation before it).
        if !f.enabled || job.brief.is_some() || self.requirements.contains_key(&job.profile) {
            return text;
        }
        let llm = self.llms.get(state.provider);
        let asked = state
            .messages
            .last()
            .filter(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
            .is_some_and(|m| asks_question(&llm.final_text(m)));
        let now = crate::db::now_ms();
        let open = state.follow_ups < f.max_follow_ups && (asked || f.after == FollowUpAfter::Any);
        let until = open.then(|| now + f.window_secs as i64 * 1000);
        if let Err(e) = self.db.set_reply(job.id, now, until).await {
            tracing::warn!(job = job.id, error = %e, "could not record the reply; no follow-up window");
            return text;
        }
        let Some(until) = until else {
            return text;
        };
        self.audit(
            job,
            "follow_up_window",
            json!({ "until_ms": until, "question": asked, "follow_ups": state.follow_ups }),
        )
        .await;
        if !asked {
            return text;
        }
        format!(
            "{}\n\n(Waiting for your answer until {}.)",
            text.trim_end(),
            local_time(&self.config, until)
        )
    }

    /// The capture guarantee (`src/capture.rs`): a job of a profile with
    /// `require` ends as a success only if a call of the required tool met
    /// the criteria. Otherwise the model's reply is dropped, the fallback
    /// (if any) runs, and the job fails with a "not saved" result, or
    /// retries while the tool server is unreachable. Jobs without the
    /// guarantee get `outcome` back unchanged.
    async fn guarantee(
        &self,
        job: &Job,
        req: &Request<'_>,
        state: &mut AgentState,
        outcome: Result<AgentOutcome, AgentError>,
    ) -> Result<AgentOutcome, AgentError> {
        let (Some(r), Some(log)) = (self.requirements.get(&job.profile), state.capture.as_ref())
        else {
            return outcome;
        };
        let reply = match &outcome {
            Ok(AgentOutcome::AwaitingConfirmation) | Err(AgentError::Transient(_)) => {
                return outcome;
            }
            _ if log.is_saved() => {
                if log.saved.iter().all(|s| s.by == "model") {
                    metrics::counter!("ringmaster_captures_total", "outcome" => "verified")
                        .increment(1);
                }
                return outcome;
            }
            Ok(AgentOutcome::Final(t) | AgentOutcome::Refused(t) | AgentOutcome::GaveUp(t)) => {
                t.clone()
            }
            Err(AgentError::Permanent(e)) => e.clone(),
        };
        let reason = match &log.unverified {
            Some(reason) => reason.clone(),
            None => {
                let reason = unverified_reason(r, log, state);
                tracing::warn!(job = job.id, %reason, "capture not verified; the model's reply is not used");
                self.audit(
                    job,
                    "capture_unverified",
                    json!({
                        "require": r.pattern(),
                        "reason": reason,
                        "reply": truncate(&reply, 500),
                        "calls": log.rejected,
                        "fallback": r.fallback.as_ref().map(|f| f.tool.clone()),
                    }),
                )
                .await;
                metrics::counter!("ringmaster_captures_total", "outcome" => "unverified")
                    .increment(1);
                if let Some(log) = state.capture.as_mut() {
                    log.unverified = Some(reason.clone());
                }
                self.db.save_agent_state(job.id, state).await?;
                reason
            }
        };
        let Some(fb) = &r.fallback else {
            metrics::counter!("ringmaster_captures_total", "outcome" => "not_saved").increment(1);
            return Err(AgentError::Permanent(reason));
        };
        match self.run_fallback(job, req, state, r, fb).await? {
            FallbackEnd::Saved(title) => {
                metrics::counter!("ringmaster_captures_total", "outcome" => "fallback")
                    .increment(1);
                let text = format!(
                    "Added by Ringmaster's fallback: \"{title}\". The model's reply could not be \
                     verified ({reason}), so Ringmaster saved the whole transcript itself."
                );
                state.final_text = Some(text.clone());
                self.db.save_agent_state(job.id, state).await?;
                Ok(AgentOutcome::Final(text))
            }
            FallbackEnd::Parked => Ok(AgentOutcome::AwaitingConfirmation),
            FallbackEnd::Unreachable(e) => Err(AgentError::Transient(format!(
                "not saved yet, the tool server is unreachable: {e}"
            ))),
            FallbackEnd::Failed(why) => {
                metrics::counter!("ringmaster_captures_total", "outcome" => "not_saved")
                    .increment(1);
                Err(AgentError::Permanent(format!(
                    "{reason}; Ringmaster's fallback did not save it either: {why}"
                )))
            }
        }
    }

    /// Ringmaster's own call of the required tool, through the profile's
    /// allow-list and the tool policies like any call: `deny` blocks it,
    /// `confirm`/`ask` park it for Approve/Deny (one approval covers the
    /// plan and the confirm call; the classifier is never asked), `code`
    /// needs the request's code. Progress is saved after every step.
    async fn run_fallback(
        &self,
        job: &Job,
        req: &Request<'_>,
        state: &mut AgentState,
        r: &Requirement,
        fb: &capture::Fallback,
    ) -> Result<FallbackEnd, AgentError> {
        let (_, filter) = self.profile(&job.profile)?;
        let transcript = req.transcript.trim();
        let first = |title: &str| {
            capture::fill(
                &fb.arguments,
                &capture::Values {
                    title,
                    transcript,
                    result: None,
                },
            )
            .map(Value::Object)
        };
        let mut prog = match state.capture.as_ref().and_then(|c| c.fallback.clone()) {
            Some(p) => p,
            None => {
                let title = capture::title(transcript, fb.title_max_chars);
                match first(&title) {
                    Ok(input) => FallbackProgress {
                        step: 0,
                        input,
                        title,
                        awaiting: false,
                        approved_by: None,
                    },
                    Err(why) => return Ok(FallbackEnd::Failed(why)),
                }
            }
        };
        let event = |prog: &FallbackProgress, outcome: &str, detail: Value| {
            let mut d = json!({
                "tool": fb.tool,
                "step": prog.step,
                "outcome": outcome,
                "title": prog.title,
            });
            if let (Some(d), Some(extra)) = (d.as_object_mut(), detail.as_object()) {
                d.extend(extra.clone());
            }
            d
        };

        if prog.awaiting {
            let Some(decision) = self.db.latest_decision(job.id).await? else {
                self.db
                    .set_status(job.id, JobStatus::AwaitingConfirmation)
                    .await?;
                return Ok(FallbackEnd::Parked);
            };
            self.audit(
                job,
                "confirmation_decision",
                json!({ "decision": decision, "fallback": true }),
            )
            .await;
            if decision != "approve" {
                self.audit(
                    job,
                    "capture_fallback",
                    event(&prog, "declined", json!({ "decision": decision })),
                )
                .await;
                self.set_fallback(job, state, None).await?;
                return Ok(FallbackEnd::Failed(if decision == "expired" {
                    "its approval request was not answered in time".into()
                } else {
                    "the user declined it".into()
                }));
            }
            prog.awaiting = false;
            prog.approved_by = Some(Approver::Human.as_str().into());
        }

        let mut lockout = None;
        loop {
            let (action, _) = self
                .plan_call(
                    &fb.tool,
                    &prog.input,
                    filter,
                    req,
                    crate::db::now(),
                    &mut lockout,
                )
                .await?;
            let blocked = match &action {
                CallAction::Reject(why) => Some(why.clone()),
                CallAction::Authorised(code) => self.code_still_valid(req, code).await.err(),
                _ => None,
            };
            if let Some(why) = blocked {
                self.audit(
                    job,
                    "tool_call",
                    json!({
                        "tool": fb.tool,
                        "input": prog.input,
                        "action": action,
                        "approved": false,
                        "approved_by": null,
                        "fallback": true,
                        "outcome": "not_run",
                        "result": why,
                    }),
                )
                .await;
                metrics::counter!("ringmaster_tool_calls_total", "outcome" => "not_run")
                    .increment(1);
                self.audit(
                    job,
                    "capture_fallback",
                    event(&prog, "blocked", json!({ "reason": why })),
                )
                .await;
                self.set_fallback(job, state, None).await?;
                return Ok(FallbackEnd::Failed(format!("not run: {why}")));
            }
            let approved_by = match (&action, &prog.approved_by) {
                (CallAction::Confirm, Some(by)) => by.clone(),
                (CallAction::Confirm, None) => {
                    prog.awaiting = true;
                    self.set_fallback(job, state, Some(prog.clone())).await?;
                    let call = PlannedCall {
                        tool_use_id: "ringmaster-fallback".into(),
                        claude_name: fb.tool.clone(),
                        input: prog.input.clone(),
                        action: CallAction::Confirm,
                    };
                    self.request_confirmation(
                        job,
                        req,
                        state,
                        std::slice::from_ref(&call),
                        ApprovalMode::Manual,
                        None,
                        &[],
                        Some(FALLBACK_CONFIRM_NOTE),
                    )
                    .await?;
                    self.audit(
                        job,
                        "capture_fallback",
                        event(&prog, "awaiting_confirmation", json!({})),
                    )
                    .await;
                    return Ok(FallbackEnd::Parked);
                }
                (CallAction::Authorised(code), _) => {
                    state.code_authorised.push(CodeApproval {
                        tool: fb.tool.clone(),
                        input: prog.input.clone(),
                        code: code.clone(),
                    });
                    "auth_code".into()
                }
                _ => "fallback".into(),
            };

            let args = prog.input.as_object().cloned().unwrap_or_default();
            let (text, is_error, structured, outcome, unreachable) =
                match self.tools.call_tool(&fb.server, &fb.name, args).await {
                    Ok(out) => {
                        let outcome = if out.is_error { "tool_error" } else { "ok" };
                        (out.text, out.is_error, out.structured, outcome, false)
                    }
                    Err(e) => {
                        let unreachable = matches!(e, ToolError::Unreachable(..));
                        (
                            format!("Tool call failed: {e}"),
                            true,
                            None,
                            "call_failed",
                            unreachable,
                        )
                    }
                };
            metrics::counter!("ringmaster_tool_calls_total", "outcome" => outcome).increment(1);
            self.audit(
                job,
                "tool_call",
                json!({
                    "tool": fb.tool,
                    "input": prog.input,
                    "action": action,
                    "approved": true,
                    "approved_by": approved_by,
                    "fallback": true,
                    "step": prog.step,
                    "outcome": outcome,
                    "result": truncate(&text, 2000),
                }),
            )
            .await;

            if unreachable {
                // Start again from the first call next time (a plan may not
                // survive the outage); an approval already given still holds.
                prog.step = 0;
                if let Ok(input) = first(&prog.title) {
                    prog.input = input;
                }
                self.audit(
                    job,
                    "capture_fallback",
                    event(&prog, "unreachable", json!({ "error": text })),
                )
                .await;
                self.set_fallback(job, state, Some(prog)).await?;
                return Ok(FallbackEnd::Unreachable(text));
            }

            let check = r.check(&fb.tool, &text, structured.as_ref(), is_error);
            if check == Check::Saved {
                if let Some(log) = state.capture.as_mut() {
                    log.saved.push(SavedCall {
                        tool: fb.tool.clone(),
                        input: prog.input.clone(),
                        by: "fallback".into(),
                    });
                }
                self.audit(job, "capture_fallback", event(&prog, "saved", json!({})))
                    .await;
                self.set_fallback(job, state, None).await?;
                return Ok(FallbackEnd::Saved(prog.title));
            }
            let plan = (prog.step == 0 && !is_error)
                .then_some(fb.confirm.as_ref())
                .flatten()
                .filter(|c| c.is_plan(&text, structured.as_ref()));
            if let Some(c) = plan {
                let result = capture::result_json(&text, structured.as_ref());
                let extra = capture::fill(
                    &c.arguments,
                    &capture::Values {
                        title: &prog.title,
                        transcript,
                        result: result.as_ref(),
                    },
                );
                match extra {
                    Ok(extra) => {
                        self.audit(job, "capture_fallback", event(&prog, "planned", json!({})))
                            .await;
                        let mut next = prog.input.as_object().cloned().unwrap_or_default();
                        next.extend(extra);
                        prog.input = Value::Object(next);
                        prog.step = 1;
                        self.set_fallback(job, state, Some(prog.clone())).await?;
                        continue;
                    }
                    Err(why) => {
                        self.audit(
                            job,
                            "capture_fallback",
                            event(&prog, "not_saved", json!({ "reason": why })),
                        )
                        .await;
                        self.set_fallback(job, state, None).await?;
                        return Ok(FallbackEnd::Failed(why));
                    }
                }
            }
            let why = match check {
                Check::Rejected(why) => why,
                _ => "its result did not meet the criteria".into(),
            };
            if let Some(log) = state.capture.as_mut() {
                log.record(
                    &fb.tool,
                    &prog.input,
                    Check::Rejected(why.clone()),
                    false,
                    "fallback",
                );
            }
            self.audit(
                job,
                "capture_fallback",
                event(&prog, "not_saved", json!({ "reason": why })),
            )
            .await;
            self.set_fallback(job, state, None).await?;
            return Ok(FallbackEnd::Failed(why));
        }
    }

    /// Store the fallback's progress (or that it is over) and save.
    async fn set_fallback(
        &self,
        job: &Job,
        state: &mut AgentState,
        progress: Option<FallbackProgress>,
    ) -> Result<(), AgentError> {
        if let Some(log) = state.capture.as_mut() {
            log.fallback = progress;
        }
        self.db.save_agent_state(job.id, state).await?;
        Ok(())
    }

    async fn run_state(
        &self,
        job: &Job,
        req: &Request<'_>,
        state: &mut AgentState,
    ) -> Result<AgentOutcome, AgentError> {
        let (profile, filter) = self.profile(&job.profile)?;
        if let Some(text) = &state.final_text {
            // Finished before a restart; only the bookkeeping was lost.
            return Ok(AgentOutcome::Final(text.clone()));
        }

        if state.messages.is_empty() {
            self.start(job, req, profile, filter, state).await?;
        }
        let llm = self.llms.get(state.provider);

        if let Some(pending) = state.pending.clone() {
            let decision = self.db.latest_decision(job.id).await?;
            let Some(decision) = decision else {
                // Still waiting (should not have been queued).
                self.db
                    .set_status(job.id, JobStatus::AwaitingConfirmation)
                    .await?;
                return Ok(AgentOutcome::AwaitingConfirmation);
            };
            let approved = decision == "approve";
            self.audit(
                job,
                "confirmation_decision",
                json!({ "decision": decision }),
            )
            .await;
            if pending.approval_mode == Some(ApprovalMode::Shadow) {
                self.compare_shadow(job, &pending, &decision).await;
            }
            let refusal_text = if decision == "expired" {
                "Not run: the user did not answer the confirmation request in time."
            } else {
                "Not run: the user declined this action."
            };
            let results = self
                .execute(
                    job,
                    req,
                    state,
                    &pending.calls,
                    approved.then_some(Approver::Human),
                    refusal_text,
                )
                .await;
            state.messages.extend(llm.tool_results(&results));
            state.pending = None;
            self.db.save_agent_state(job.id, state).await?;
        }

        let max_iterations = self.config.max_iterations(profile);
        loop {
            // A failover before the first reply may have moved the job to
            // another provider.
            let llm = self.llms.get(state.provider);
            // A crash between storing the model's reply and its tool results
            // leaves an unanswered assistant turn: answer it now.
            if let Some(last) = state.messages.last()
                && last.get("role").and_then(Value::as_str) == Some("assistant")
                && !llm.tool_calls(last).is_empty()
            {
                if let Some(outcome) = self
                    .handle_tool_turn(job, req, profile, filter, llm, state)
                    .await?
                {
                    return Ok(outcome);
                }
                continue;
            }

            if state.iterations >= max_iterations {
                return Ok(AgentOutcome::GaveUp(format!(
                    "I stopped after {max_iterations} steps without finishing."
                )));
            }

            state.iterations += 1;
            let result = self.complete(job, state).await;
            let llm = self.llms.get(state.provider);
            let (response_kind, error_kind) = llm.audit_kinds();
            let turn = match result {
                Ok(t) => t,
                Err(LlmError::Transient(e)) => {
                    state.iterations -= 1;
                    return Err(AgentError::Transient(e));
                }
                Err(LlmError::Permanent(e)) => {
                    self.audit(job, error_kind, json!({ "error": e })).await;
                    // A tool definition the API rejects (or a model that
                    // cannot use tools at all) must not sink the request.
                    // Before any tool has run, try once more with no tools:
                    // the model can still answer, and say what it could not
                    // do.
                    if !state.tools.is_empty() && state.messages.len() == 1 && rejects_tools(&e) {
                        tracing::warn!(job = job.id, provider = %state.provider, error = %e, "API rejected the request with tools; retrying without them");
                        self.audit(
                            job,
                            "tools_dropped",
                            json!({
                                "tools": state.tools.iter().map(ToolDef::qualified).collect::<Vec<_>>(),
                                "error": e,
                            }),
                        )
                        .await;
                        state.tools.clear();
                        state.unavailable.push("all tools".into());
                        state.iterations -= 1;
                        self.db.save_agent_state(job.id, state).await?;
                        continue;
                    }
                    return Err(AgentError::Permanent(e));
                }
            };
            self.audit(job, response_kind, turn.audit.clone()).await;

            match turn.stop {
                StopKind::Refusal(msg) => {
                    self.db.save_agent_state(job.id, state).await?;
                    return Ok(AgentOutcome::Refused(msg));
                }
                StopKind::MaxTokens => {
                    // A truncated tool call may still parse; never run it.
                    self.db.save_agent_state(job.id, state).await?;
                    return Err(AgentError::Permanent(format!(
                        "{}'s reply was cut off at max_tokens; raise max_tokens for {}",
                        state.provider.display(),
                        state.provider
                    )));
                }
                StopKind::Pause => {
                    state.messages.push(turn.message);
                    self.db.save_agent_state(job.id, state).await?;
                    continue;
                }
                StopKind::ToolUse => {
                    state.messages.push(turn.message);
                    self.db.save_agent_state(job.id, state).await?;
                    if let Some(outcome) = self
                        .handle_tool_turn(job, req, profile, filter, llm, state)
                        .await?
                    {
                        return Ok(outcome);
                    }
                }
                StopKind::EndTurn => {
                    let text = with_unavailable_note(llm.final_text(&turn.message), state, req);
                    state.messages.push(turn.message);
                    state.final_text = Some(text.clone());
                    self.db.save_agent_state(job.id, state).await?;
                    return Ok(AgentOutcome::Final(text));
                }
            }
        }
    }

    /// One model request for the job: through the profile's failover
    /// chain when it has one that can take it (`src/llm/failover.rs`),
    /// otherwise the provider's client as always. A failover before the
    /// first reply can move the job to another endpoint's provider, model
    /// and effort; that is saved with the reply.
    async fn complete(&self, job: &Job, state: &mut AgentState) -> Result<Turn, LlmError> {
        let req = ChatRequest {
            model: &state.model,
            system: &state.system,
            effort: &state.effort,
            tools: &state.tools,
            messages: &state.messages,
        };
        let Some(chain) = self
            .llms
            .chain(&job.profile)
            .filter(|c| c.serves(state.provider, &req))
        else {
            return self.llms.get(state.provider).complete(&req).await;
        };
        let result = chain
            .complete(self.llms.cooldowns(), state.provider, &req)
            .instrument(tracing::info_span!("llm_failover", job = job.id))
            .await;
        let failures = match &result {
            Ok(s) => &s.failures,
            Err(f) => &f.failures,
        };
        for f in failures {
            self.audit(
                job,
                "llm_failover",
                json!({ "endpoint": f.endpoint, "error": f.error }),
            )
            .await;
        }
        let served = result.map_err(|f| f.error)?;
        if let Some(start) = served.start {
            tracing::warn!(
                job = job.id,
                endpoint = %served.endpoint,
                from = %state.provider,
                provider = %start.provider,
                model = %start.model,
                "job continues on a failover endpoint's provider and model"
            );
            state.provider = start.provider;
            state.model = start.model;
            state.effort = start.effort;
            state.messages = start.messages;
        }
        let mut turn = served.turn;
        if let Some(audit) = turn.audit.as_object_mut() {
            audit.insert("endpoint".into(), json!(served.endpoint));
        }
        Ok(turn)
    }

    async fn start(
        &self,
        job: &Job,
        req: &Request<'_>,
        profile: &ProfileConfig,
        filter: &ToolFilter,
        state: &mut AgentState,
    ) -> Result<(), AgentError> {
        let servers: Vec<String> = self
            .tools
            .server_names()
            .into_iter()
            .filter(|s| filter.may_use_server(s))
            .collect();
        // Every server is optional: one that is down, slow, or misbehaving is
        // skipped and the job runs with the rest. Servers are listed
        // concurrently with a short timeout so a hung one costs seconds, not
        // minutes, and never blocks the others.
        let timeout = std::time::Duration::from_secs(self.config.agent.tool_discovery_timeout_secs);
        let listings = futures_util::future::join_all(servers.iter().map(|server| {
            let tools = self.tools.clone();
            async move {
                let res =
                    tokio::time::timeout(timeout, tools.list_tools(std::slice::from_ref(server)))
                        .await
                        .unwrap_or_else(|_| {
                            Err(ToolError::Unreachable(
                                server.clone(),
                                format!("no answer within {}s", timeout.as_secs()),
                            ))
                        });
                (server.clone(), res)
            }
        }))
        .await;
        let mut discovered = Vec::new();
        if self.offers_schedule(job) {
            discovered.extend(schedule::tools());
        }
        let mut unavailable = Vec::new();
        for (server, res) in listings {
            match res {
                Ok(tools) => discovered.extend(tools),
                Err(e) => {
                    tracing::warn!(job = job.id, server = %server, error = %e, "skipping unavailable tool server");
                    metrics::counter!("ringmaster_tool_server_skipped_total", "server" => server.clone()).increment(1);
                    self.audit(
                        job,
                        "tool_server_skipped",
                        json!({"server": server, "error": e.to_string()}),
                    )
                    .await;
                    unavailable.push(server);
                }
            }
        }
        // A brief gets read-only tools only (`src/brief.rs`).
        if let Some(brief) = self.brief_of(job)? {
            let (keep, withheld): (Vec<_>, Vec<_>) = discovered
                .into_iter()
                .partition(|t| brief.permits(t, &self.policies));
            discovered = keep;
            let withheld: Vec<String> = withheld
                .iter()
                .map(DiscoveredTool::qualified)
                .filter(|q| filter.allows(q))
                .collect();
            if !withheld.is_empty() {
                tracing::info!(job = job.id, tools = ?withheld, "brief: withheld tools that are not read-only or not allowed");
                self.audit(job, "brief_tools_withheld", json!({"tools": withheld}))
                    .await;
            }
        }
        let (offered, skipped) = prepare_tools(discovered, filter, &self.policies);
        for (tool, why) in skipped {
            tracing::warn!(job = job.id, tool = %tool, %why, "skipping tool with an unusable schema");
            self.audit(job, "tool_skipped", json!({"tool": tool, "reason": why}))
                .await;
        }
        let choice = self
            .config
            .profile_llm(Some(profile))
            .map_err(|e| AgentError::Permanent(format!("{e:#}")))?;
        let llm = self.llms.get(choice.provider);
        state.tools = offered;
        state.unavailable = unavailable.clone();
        state.provider = choice.provider;
        state.model = choice.model;
        state.effort = choice.effort;
        state.system = system_prompt(&self.config, profile);
        state.capture = self
            .requirements
            .contains_key(&job.profile)
            .then(CaptureLog::default);
        let context = Context {
            trigger: &job.trigger,
            recorded_at_ms: job.recorded_at_ms,
            transcript_source: req.transcript_source,
            transcript: req.transcript,
            unavailable: &unavailable,
        };
        let first = match (&job.schedule, &job.brief) {
            (Some(s), _) => scheduled_text(&self.config, &context, s, crate::db::now()),
            (None, Some(b)) => brief_text(&self.config, &context, b, crate::db::now()),
            (None, None) => context_text(&self.config, &context),
        };
        state.messages = vec![llm.user_message(&first)];
        self.audit(
            job,
            "agent_start",
            json!({
                "provider": state.provider,
                "model": state.model,
                "effort": state.effort,
                "tools": state.tools.iter().map(ToolDef::qualified).collect::<Vec<_>>(),
            }),
        )
        .await;
        self.db.save_agent_state(job.id, state).await?;
        Ok(())
    }

    /// Plan and run (or park) the tool calls of the last assistant turn.
    /// Returns `Some` when the loop must stop.
    async fn handle_tool_turn(
        &self,
        job: &Job,
        req: &Request<'_>,
        profile: &ProfileConfig,
        filter: &ToolFilter,
        llm: &dyn ChatModel,
        state: &mut AgentState,
    ) -> Result<Option<AgentOutcome>, AgentError> {
        let last = state.messages.last().cloned().unwrap_or(Value::Null);
        let uses = llm.tool_calls(&last);
        if uses.is_empty() {
            return Ok(Some(AgentOutcome::Final(with_unavailable_note(
                llm.final_text(&last),
                state,
                req,
            ))));
        }

        // The policy of each call, kept for the approval step: `ask` calls
        // are never shown to the classifier.
        let mut policies = Vec::with_capacity(uses.len());
        let mut calls: Vec<PlannedCall> = Vec::with_capacity(uses.len());
        let now = crate::db::now();
        // Read once per turn, and only when a call needs a code.
        let mut lockout: Option<bool> = None;
        for u in uses {
            let name = u.name;
            let (input, bad_input) = match u.input {
                Ok(v) => (v, None),
                Err(why) => (Value::Null, Some(why)),
            };
            let mut policy = None;
            let action = match state.tools.iter().find(|d| d.claude_name == name) {
                // Malformed arguments (a small model, or a cut-off reply)
                // are never run, whatever the tool's policy.
                _ if bad_input.is_some() => CallAction::Reject(malformed_arguments_result(
                    bad_input.as_deref().unwrap_or_default(),
                )),
                None => CallAction::Reject(unknown_tool_result(&name)),
                Some(def) => {
                    let (action, p) = self
                        .plan_call(&def.qualified(), &input, filter, req, now, &mut lockout)
                        .await?;
                    policy = p;
                    action
                }
            };
            policies.push(policy);
            calls.push(PlannedCall {
                tool_use_id: u.id,
                claude_name: name,
                input,
                action,
            });
        }

        // A brief runs with nobody there: only `allow` calls run, anything
        // that would ask (or needs a code) is refused, and nothing is sent
        // to the classifier or judge.
        if job.brief.is_some() {
            for c in &mut calls {
                if matches!(c.action, CallAction::Confirm | CallAction::Authorised(_)) {
                    c.action = CallAction::Reject(BRIEF_REFUSAL.into());
                }
            }
        }

        // A scheduled request's "transcript" is the model's text from the
        // job that scheduled it, not the user's words, so neither the
        // classifier nor the judge may approve for it: a human decides.
        let mode = if job.schedule.is_some() || job.brief.is_some() {
            ApprovalMode::Manual
        } else {
            self.config.approval_mode(Some(profile))
        };
        let backend = self.config.approval.backend(mode);
        // With `judge_allowed`, `allow` calls are judged too (in shadow
        // mode only recorded).
        let judge_allowed =
            backend == Some(ApprovalBackend::Judge) && self.config.approval.judge.judge_allowed;
        let judged_allow = |c: &PlannedCall, p: &Option<Policy>| {
            judge_allowed && c.action == CallAction::Run && *p == Some(Policy::Allow)
        };
        if calls.iter().any(|c| c.action == CallAction::Confirm)
            || calls.iter().zip(&policies).any(|(c, p)| judged_allow(c, p))
        {
            let judgements = self
                .judge(
                    req,
                    llm,
                    &last,
                    state,
                    &calls,
                    &policies,
                    mode,
                    judge_allowed,
                )
                .await;
            let automatic = matches!(mode, ApprovalMode::Classifier | ApprovalMode::Judge);
            // The batch runs without asking only if every call that needs
            // approval passed; one doubt sends the whole turn to the human.
            let auto = automatic
                && !judgements.is_empty()
                && judgements.iter().all(|j| j.outcome == Judged::Safe);
            let outcome = match (mode, auto) {
                (ApprovalMode::Classifier | ApprovalMode::Judge, true) => "auto_approved",
                (ApprovalMode::Classifier | ApprovalMode::Judge, false) => "escalated",
                (ApprovalMode::Shadow, _) => "shadow",
                (ApprovalMode::Manual, _) => "manual",
            };
            metrics::counter!("ringmaster_approvals_total", "mode" => mode.as_str(), "backend" => backend.map_or("none", ApprovalBackend::as_str), "outcome" => outcome)
                .increment(1);
            self.audit_judgements(job, mode, backend, outcome, &judgements)
                .await;

            // In judge mode, an `allow` call the judge did not pass needs
            // the human's approval like a `confirm` call.
            if mode == ApprovalMode::Judge {
                for (c, p) in calls.iter_mut().zip(&policies) {
                    if judged_allow(c, p)
                        && judgements
                            .iter()
                            .any(|j| j.tool_use_id == c.tool_use_id && j.outcome != Judged::Safe)
                    {
                        c.action = CallAction::Confirm;
                    }
                }
            }

            if auto {
                let (approver, who) = match backend {
                    Some(ApprovalBackend::Judge) => (Approver::Judge, "judge"),
                    _ => (Approver::Classifier, "classifier"),
                };
                for j in &judgements {
                    let Some(c) = calls.iter().find(|c| {
                        c.tool_use_id == j.tool_use_id && c.action == CallAction::Confirm
                    }) else {
                        continue;
                    };
                    let score = j.score.or(j.p_mismatch).unwrap_or_default();
                    tracing::info!(job = job.id, tool = %j.tool, score, "auto-approved by the {who}");
                    state.auto_approved.push(AutoApproval {
                        tool: j.tool.clone(),
                        input: c.input.clone(),
                        score,
                        backend: (backend == Some(ApprovalBackend::Judge))
                            .then_some(ApprovalBackend::Judge),
                        reason: j.reason.as_deref().map(|r| self.codes.scrub(r)),
                    });
                }
                let results = self
                    .execute(job, req, state, &calls, Some(approver), "")
                    .await;
                state.messages.extend(llm.tool_results(&results));
                self.db.save_agent_state(job.id, state).await?;
                return Ok(None);
            }

            // Shadow mode with only `allow` calls judged: nothing to ask.
            if calls.iter().any(|c| c.action == CallAction::Confirm) {
                state.pending = Some(PendingTurn {
                    calls: calls.clone(),
                    approval_mode: (mode != ApprovalMode::Manual).then_some(mode),
                    approval_backend: backend.filter(|b| *b == ApprovalBackend::Judge),
                    judgements: judgements.clone(),
                });
                self.db.save_agent_state(job.id, state).await?;
                self.request_confirmation(
                    job,
                    req,
                    state,
                    &calls,
                    mode,
                    backend,
                    &judgements,
                    None,
                )
                .await?;
                return Ok(Some(AgentOutcome::AwaitingConfirmation));
            }
        }

        let results = self.execute(job, req, state, &calls, None, "").await;
        state.messages.extend(llm.tool_results(&results));
        self.db.save_agent_state(job.id, state).await?;
        Ok(None)
    }

    /// What to do with a call of `q` with `input`: the profile's
    /// allow-list, then the tool policies (and, for `code`, the request's
    /// authorisation code). Returns the action and the policy that decided
    /// it (`None` when the allow-list refused it). `lockout` caches the
    /// code lockout for the turn.
    async fn plan_call(
        &self,
        q: &str,
        input: &Value,
        filter: &ToolFilter,
        req: &Request<'_>,
        now: i64,
        lockout: &mut Option<bool>,
    ) -> Result<(CallAction, Option<Policy>), AgentError> {
        if !filter.allows(q) {
            return Ok((
                CallAction::Reject("This tool is not available for this gesture.".into()),
                None,
            ));
        }
        let m = self.policies.matched(q, input);
        let (p, conditional, code) = (m.policy, m.conditional, m.code.cloned());
        let action = match (p, code) {
            (Policy::Allow, _) => CallAction::Run,
            (Policy::Confirm | Policy::Ask, _) => CallAction::Confirm,
            // A deny that depends on the arguments cannot hide the tool, so
            // it is enforced here.
            (Policy::Deny, _) if conditional => CallAction::Reject(BLOCKED_FOR_ARGUMENTS.into()),
            (Policy::Deny, _) => CallAction::Reject("This tool is blocked by policy.".into()),
            (Policy::Code, None) => CallAction::Reject(code_refusal(false, false)),
            (Policy::Code, Some(need)) => {
                let locked = match *lockout {
                    Some(l) => l,
                    None => {
                        let l = self.db.active_lockout(now).await?.is_some();
                        *lockout = Some(l);
                        l
                    }
                };
                let auth = req.code_auth;
                if !locked && auth.is_some_and(|a| a.allows(&need.code, now)) {
                    CallAction::Authorised(need.code)
                } else {
                    match need.on_missing {
                        // No valid code: a human decides, never the
                        // classifier.
                        OnMissing::Ask => return Ok((CallAction::Confirm, Some(Policy::Ask))),
                        OnMissing::Deny => {
                            let expired = auth.is_some_and(|a| a.until.contains_key(&need.code));
                            CallAction::Reject(code_refusal(locked, expired))
                        }
                    }
                }
            }
        };
        Ok((action, Some(p)))
    }

    /// The classifier's (or judge's) say on each `confirm` call of a turn
    /// (nothing in manual mode), and with `judge_allowed` on each `allow`
    /// call too. `ask` calls are never judged; in classifier and judge mode
    /// one of them sends the turn to the human, so the others are not
    /// judged either. Calls are judged concurrently, each bounded by its
    /// backend's `request_timeout_secs`. Never fails: no verdict is
    /// `Unavailable`, which asks the human.
    #[allow(clippy::too_many_arguments)]
    async fn judge(
        &self,
        req: &Request<'_>,
        llm: &dyn ChatModel,
        last: &Value,
        state: &AgentState,
        calls: &[PlannedCall],
        policies: &[Option<Policy>],
        mode: ApprovalMode,
        judge_allowed: bool,
    ) -> Vec<Judgement> {
        let Some(backend) = self.config.approval.backend(mode) else {
            return Vec::new();
        };
        let pinned = calls
            .iter()
            .zip(policies)
            .any(|(c, p)| c.action == CallAction::Confirm && *p == Some(Policy::Ask));
        let skip_rest = pinned && matches!(mode, ApprovalMode::Classifier | ApprovalMode::Judge);
        let assistant_text = llm.reply_text(last);
        let futures = calls
            .iter()
            .zip(policies)
            .filter(|(c, p)| {
                c.action == CallAction::Confirm
                    || (judge_allowed && c.action == CallAction::Run && **p == Some(Policy::Allow))
            })
            .map(|(c, p)| {
                let def = state.tools.iter().find(|d| d.claude_name == c.claude_name);
                let tool = def
                    .map(ToolDef::qualified)
                    .unwrap_or_else(|| c.claude_name.clone());
                let assistant_text = assistant_text.as_str();
                async move {
                    let mut judgement = Judgement {
                        tool_use_id: c.tool_use_id.clone(),
                        tool: tool.clone(),
                        outcome: Judged::Unavailable,
                        score: None,
                        error: None,
                        verdict: None,
                        p_mismatch: None,
                        reason: None,
                        latency_ms: None,
                    };
                    if *p == Some(Policy::Ask) {
                        judgement.outcome = Judged::Ask;
                        return judgement;
                    }
                    if skip_rest {
                        judgement.outcome = Judged::Skipped;
                        return judgement;
                    }
                    // Only the stripped transcript: never a spoken code.
                    let call = ProposedCall {
                        transcript: req.transcript,
                        assistant_text: Some(assistant_text),
                        tool: &tool,
                        description: def.map(|d| d.description.as_str()).unwrap_or_default(),
                        arguments: &c.input,
                    };
                    match backend {
                        ApprovalBackend::Classifier => {
                            let Some(classifier) = &self.classifier else {
                                judgement.error = Some(ClassifyError::NotConfigured.to_string());
                                return judgement;
                            };
                            match classifier.classify(&call).await {
                                Ok(score) => {
                                    judgement.outcome = classifier.verdict(score).into();
                                    judgement.score = Some(score);
                                }
                                Err(e) => {
                                    tracing::warn!(tool = %tool, error = %e, "no classifier verdict; asking a human");
                                    judgement.error = Some(e.to_string());
                                }
                            }
                        }
                        ApprovalBackend::Judge => {
                            let Some(judge) = &self.judge else {
                                judgement.error = Some(JudgeError::NotConfigured.to_string());
                                return judgement;
                            };
                            let (result, took) = judge.judge(&call).await;
                            judgement.latency_ms = Some(took.as_millis() as u64);
                            match result {
                                Ok(a) => {
                                    judgement.outcome = if a.pass {
                                        Judged::Safe
                                    } else {
                                        Judged::Uncertain
                                    };
                                    judgement.verdict = Some(a.verdict.as_str().into());
                                    judgement.p_mismatch = a.p_mismatch;
                                    judgement.reason = a.reason;
                                }
                                Err(e) => {
                                    tracing::warn!(tool = %tool, error = %e, "no judge verdict; asking a human");
                                    judgement.error = Some(e.to_string());
                                }
                            }
                        }
                    }
                    judgement
                }
            });
        futures_util::future::join_all(futures).await
    }

    /// One `classification` (classifier) or `judgement` (judge) audit row
    /// and the metrics per judged call.
    async fn audit_judgements(
        &self,
        job: &Job,
        mode: ApprovalMode,
        backend: Option<ApprovalBackend>,
        outcome: &str,
        judgements: &[Judgement],
    ) {
        if backend == Some(ApprovalBackend::Judge) {
            let max_mismatch = self.config.approval.judge.max_mismatch;
            for j in judgements {
                metrics::counter!("ringmaster_judgements_total", "mode" => mode.as_str(), "result" => j.outcome.as_str())
                    .increment(1);
                if let Some(ms) = j.latency_ms {
                    metrics::histogram!("ringmaster_judge_latency_seconds", "mode" => mode.as_str())
                        .record(ms as f64 / 1000.0);
                }
                self.audit(
                    job,
                    "judgement",
                    json!({
                        "tool": j.tool,
                        "mode": mode.as_str(),
                        "result": j.outcome.as_str(),
                        "verdict": j.verdict,
                        "p_mismatch": j.p_mismatch,
                        "max_mismatch": max_mismatch,
                        "reason": j.reason.as_deref().map(|r| self.codes.scrub(r)),
                        "latency_ms": j.latency_ms,
                        "outcome": outcome,
                        "error": j.error,
                    }),
                )
                .await;
            }
            return;
        }
        let (threshold, cutoff) = match &self.classifier {
            Some(c) => (c.threshold(), c.cutoff()),
            None => (
                self.config.approval.threshold,
                self.config.approval.auto_approve_cutoff(),
            ),
        };
        for j in judgements {
            metrics::counter!("ringmaster_classifications_total", "mode" => mode.as_str(), "verdict" => j.outcome.as_str())
                .increment(1);
            if let Some(score) = j.score {
                metrics::histogram!("ringmaster_classifier_score", "mode" => mode.as_str())
                    .record(score);
            }
            self.audit(
                job,
                "classification",
                json!({
                    "tool": j.tool,
                    "mode": mode.as_str(),
                    "verdict": j.outcome.as_str(),
                    "score": j.score,
                    "threshold": threshold,
                    "auto_approve_below": cutoff,
                    "outcome": outcome,
                    "error": j.error,
                }),
            )
            .await;
        }
    }

    /// In shadow mode, record whether the classifier would have done what
    /// the human did. "would_auto_approve" means classifier mode would have
    /// run the turn without asking.
    async fn compare_shadow(&self, job: &Job, pending: &PendingTurn, decision: &str) {
        if decision != "approve" && decision != "deny" {
            return;
        }
        let would_auto = !pending.judgements.is_empty()
            && pending.judgements.iter().all(|j| j.outcome == Judged::Safe);
        let judge = pending.approval_backend == Some(ApprovalBackend::Judge);
        let result = match (would_auto, decision == "approve", judge) {
            (true, true, _) | (false, false, _) => "agree",
            // The one that matters: it would have run what the human refused.
            (true, false, false) => "classifier_would_have_run_a_denied_action",
            (true, false, true) => "judge_would_have_run_a_denied_action",
            (false, true, false) => "classifier_would_have_asked",
            (false, true, true) => "judge_would_have_asked",
        };
        let backend = if judge { "judge" } else { "classifier" };
        metrics::counter!("ringmaster_shadow_comparisons_total", "backend" => backend, "result" => result)
            .increment(1);
        if result != "agree" {
            tracing::info!(
                job = job.id,
                result,
                backend,
                "shadow approval disagreed with the human"
            );
        }
        let key = format!("{backend}_would_auto_approve");
        self.audit(
            job,
            "shadow_comparison",
            json!({
                "decision": decision,
                "backend": backend,
                key: would_auto,
                "result": result,
                "disagreement": result != "agree",
                "judgements": pending.judgements,
            }),
        )
        .await;
    }

    #[allow(clippy::too_many_arguments)]
    async fn request_confirmation(
        &self,
        job: &Job,
        req: &Request<'_>,
        state: &AgentState,
        calls: &[PlannedCall],
        mode: ApprovalMode,
        backend: Option<ApprovalBackend>,
        judgements: &[Judgement],
        note: Option<&str>,
    ) -> Result<(), AgentError> {
        let lines: Vec<String> = calls
            .iter()
            .filter(|c| c.action == CallAction::Confirm)
            .map(|c| {
                let q = state
                    .tools
                    .iter()
                    .find(|d| d.claude_name == c.claude_name)
                    .map(ToolDef::qualified)
                    .unwrap_or_else(|| c.claude_name.clone());
                let mut line = format!("{q} {}", truncate(&c.input.to_string(), 300));
                if let Some(j) = judgements.iter().find(|j| j.tool_use_id == c.tool_use_id) {
                    line.push_str(&format!("\n  {}", self.judgement_note(mode, backend, j)));
                }
                line
            })
            .collect();
        let mut summary = format!(
            "{}: \"{}\"\nRun {}:\n{}",
            if job.schedule.is_some() {
                "Scheduled request"
            } else {
                "Request"
            },
            truncate(&self.codes.scrub(req.transcript.trim()), 200),
            if lines.len() == 1 {
                "this action"
            } else {
                "these actions"
            },
            lines.join("\n")
        );
        if let Some(note) = note {
            summary.push_str(&format!("\n{note}"));
        }
        let flagged = mode == ApprovalMode::Classifier
            && judgements.iter().any(|j| j.outcome == Judged::Unsafe);
        let doubted = mode == ApprovalMode::Judge
            && judgements.iter().any(|j| j.outcome == Judged::Uncertain);
        let title = if flagged {
            "Ringmaster: approve? (flagged by the classifier)"
        } else if doubted {
            "Ringmaster: approve? (judge unsure)"
        } else {
            "Ringmaster: approve?"
        };
        self.ask_human(
            job,
            summary,
            title,
            json!({
                "approval_mode": mode.as_str(),
                "approval_backend": backend.map(ApprovalBackend::as_str),
                "judgements": judgements,
            }),
        )
        .await
    }

    /// Park `job` for an Approve/Deny decision on ntfy: a single-use token
    /// (stored hashed) valid for `agent.confirmation_ttl_secs`, the job set
    /// to `awaiting_confirmation` (it takes no slot), a
    /// `confirmation_requested` audit row (`summary`, `expires_at` and
    /// `audit`'s fields) and the notification. The decision requeues the
    /// job (`Db::decide`, `Db::expire_confirmations`); read it with
    /// `Db::latest_decision`. Used by tool calls and by relays
    /// (`relay.confirm`).
    pub(crate) async fn ask_human(
        &self,
        job: &Job,
        summary: String,
        title: &str,
        audit: Value,
    ) -> Result<(), AgentError> {
        let token_bytes: [u8; 32] = rand::random();
        let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(token_bytes);
        let token_hash = hash_token(&token);
        let ttl = self.config.agent.confirmation_ttl_secs as i64;
        let expires_at = crate::db::now() + ttl;
        self.db
            .create_confirmation(token_hash, job.id, summary.clone(), expires_at)
            .await?;
        self.db
            .set_status(job.id, JobStatus::AwaitingConfirmation)
            .await?;
        let mut detail = json!({ "summary": summary, "expires_at": expires_at });
        if let (Some(d), Value::Object(extra)) = (detail.as_object_mut(), audit) {
            d.extend(extra);
        }
        self.audit(job, "confirmation_requested", detail).await;
        let base = self
            .config
            .server
            .public_base_url
            .as_deref()
            .map(|b| b.trim_end_matches('/').to_string());
        let kind = Kind::Confirm {
            approve_url: base
                .as_ref()
                .map(|b| format!("{b}/confirm/{token}/approve")),
            deny_url: base.as_ref().map(|b| format!("{b}/confirm/{token}/deny")),
            view_url: base.as_ref().map(|b| format!("{b}/confirm/{token}")),
        };
        let n = Notification {
            title: title.into(),
            body: format!("{summary}\n(expires in {} min)", ttl / 60),
            kind,
        };
        if let Err(e) = self.notifier.send(&n).await {
            tracing::error!(job = job.id, error = %e, "failed to send confirmation notification");
        }
        Ok(())
    }

    /// One line on what the classifier (or judge) made of a call, for the
    /// confirmation message.
    fn judgement_note(
        &self,
        mode: ApprovalMode,
        backend: Option<ApprovalBackend>,
        j: &Judgement,
    ) -> String {
        let shadow = if mode == ApprovalMode::Shadow {
            "(shadow) "
        } else {
            ""
        };
        if backend == Some(ApprovalBackend::Judge) {
            let max = self.config.approval.judge.max_mismatch;
            let p = j
                .p_mismatch
                .map(|p| format!("p_mismatch {p:.2}"))
                .unwrap_or_else(|| "no p_mismatch".into());
            let reason = j
                .reason
                .as_deref()
                .map(|r| truncate(&self.codes.scrub(r), 200))
                .unwrap_or_else(|| "no reason given".into());
            return match j.outcome {
                Judged::Safe if mode == ApprovalMode::Shadow => {
                    format!("{shadow}Judge would auto-approve this ({p}): {reason}")
                }
                Judged::Safe => {
                    format!("Judge passed this ({p}); asking because of the other actions")
                }
                Judged::Uncertain | Judged::Unsafe => format!(
                    "{shadow}Judge unsure: {reason} (verdict {}, {p}; runs only on \"run\" below {max:.2})",
                    j.verdict.as_deref().unwrap_or("none")
                ),
                Judged::Unavailable => format!(
                    "{shadow}No judge verdict ({}); asking you instead",
                    truncate(j.error.as_deref().unwrap_or("unknown error"), 120)
                ),
                Judged::Ask => "Always asks you (policy ask)".into(),
                Judged::Skipped => "Not checked: another action here always asks you".into(),
            };
        }
        let a = &self.config.approval;
        let (threshold, cutoff) = (a.threshold, a.auto_approve_cutoff());
        let score = j.score.unwrap_or_default();
        match j.outcome {
            Judged::Safe if mode == ApprovalMode::Shadow => {
                format!("{shadow}Classifier would auto-approve this (score {score:.2})")
            }
            Judged::Safe => format!(
                "Classifier passed this (score {score:.2}); asking because of the other actions"
            ),
            Judged::Uncertain => format!(
                "{shadow}Classifier unsure (score {score:.2}; only below {cutoff:.2} runs without asking)"
            ),
            Judged::Unsafe => {
                format!("{shadow}Classifier flagged this (score {score:.2} > {threshold:.2})")
            }
            Judged::Unavailable => format!(
                "{shadow}No classifier verdict ({}); asking you instead",
                truncate(j.error.as_deref().unwrap_or("unknown error"), 120)
            ),
            Judged::Ask => "Always asks you (policy ask)".into(),
            Judged::Skipped => "Not checked: another action here always asks you".into(),
        }
    }

    /// Run planned calls in order; the results go back to the model in the
    /// provider's format. Calls allowed by an authorisation code run
    /// whatever the human decided about the others of their turn (the code
    /// is their approval), as long as the code is still valid.
    async fn execute(
        &self,
        job: &Job,
        req: &Request<'_>,
        state: &mut AgentState,
        calls: &[PlannedCall],
        approval: Option<Approver>,
        refusal_text: &str,
    ) -> Vec<ToolResult> {
        let approved = approval.is_some();
        let max = self.config.agent.max_tool_result_chars;
        let mut results = Vec::with_capacity(calls.len());
        let mut by_code = Vec::new();
        let mut notes = Vec::new();
        for c in calls {
            let def = state.tools.iter().find(|d| d.claude_name == c.claude_name);
            let qualified = def
                .map(ToolDef::qualified)
                .unwrap_or_else(|| c.claude_name.clone());
            let run = match &c.action {
                CallAction::Run => Ok(()),
                CallAction::Authorised(code) => self.code_still_valid(req, code).await,
                CallAction::Confirm if approved => Ok(()),
                CallAction::Confirm => Err(refusal_text.to_string()),
                CallAction::Reject(r) => Err(r.clone()),
            };
            let mut structured = None;
            let mut unreachable = false;
            let (text, is_error, outcome) = match (run, def) {
                (Err(reason), _) => (reason, true, "not_run"),
                (Ok(()), None) => ("Unknown tool.".to_string(), true, "not_run"),
                (Ok(()), Some(def)) if def.server == schedule::SERVER => {
                    let (out, note) = self.builtin(job, &c.tool_use_id, &def.tool, &c.input).await;
                    notes.extend(note);
                    structured = out.structured;
                    let outcome = if out.is_error { "tool_error" } else { "ok" };
                    (out.text, out.is_error, outcome)
                }
                (Ok(()), Some(def)) => {
                    let args = c.input.as_object().cloned().unwrap_or_default();
                    match self.tools.call_tool(&def.server, &def.tool, args).await {
                        Ok(out) => {
                            structured = out.structured;
                            (
                                out.text,
                                out.is_error,
                                if out.is_error { "tool_error" } else { "ok" },
                            )
                        }
                        Err(e) => {
                            unreachable = matches!(e, ToolError::Unreachable(..));
                            (format!("Tool call failed: {e}"), true, "call_failed")
                        }
                    }
                }
            };
            // The capture guarantee looks at the whole result, before it
            // is shortened for the model.
            if let (Some(log), Some(r)) =
                (state.capture.as_mut(), self.requirements.get(&job.profile))
            {
                let check = if outcome == "not_run" {
                    if r.applies_to(&qualified) {
                        Check::Rejected(format!("not run: {}", truncate(&text, 200)))
                    } else {
                        Check::NotRequired
                    }
                } else {
                    r.check(&qualified, &text, structured.as_ref(), is_error)
                };
                log.record(&qualified, &c.input, check, unreachable, "model");
            }
            let code = match &c.action {
                CallAction::Authorised(code) if outcome != "not_run" => {
                    tracing::info!(job = job.id, tool = %qualified, code = %code, "ran on a spoken authorisation code");
                    by_code.push(CodeApproval {
                        tool: qualified.clone(),
                        input: c.input.clone(),
                        code: code.clone(),
                    });
                    Some(code.clone())
                }
                _ => None,
            };
            let approved_by = match &c.action {
                CallAction::Authorised(_) => code.as_ref().map(|_| "auth_code"),
                CallAction::Confirm if approved => approval.map(Approver::as_str),
                _ => None,
            };
            metrics::counter!("ringmaster_tool_calls_total", "outcome" => outcome).increment(1);
            self.audit(
                job,
                "tool_call",
                json!({
                    "tool": qualified,
                    "input": c.input,
                    "action": c.action,
                    "approved": approved || code.is_some(),
                    "approved_by": approved_by,
                    "auth_code": code,
                    "outcome": outcome,
                    "result": truncate(&text, 2000),
                }),
            )
            .await;
            results.push(ToolResult {
                id: c.tool_use_id.clone(),
                name: c.claude_name.clone(),
                text: truncate(&text, max),
                is_error,
            });
        }
        state.code_authorised.extend(by_code);
        for n in notes {
            if !state.scheduled.contains(&n) {
                state.scheduled.push(n);
            }
        }
        results
    }

    /// The configured brief of a brief's job (`None` for other jobs). A
    /// brief that is no longer configured (or whose profile became a
    /// capture) is not run: its read-only rules are unknown.
    fn brief_of(&self, job: &Job) -> Result<Option<&crate::brief::Brief>, AgentError> {
        let Some(b) = &job.brief else {
            return Ok(None);
        };
        match self.config.brief(&b.name) {
            Some(brief)
                if brief.profile == job.profile
                    && !self.requirements.contains_key(&job.profile) =>
            {
                Ok(Some(brief))
            }
            _ => Err(AgentError::Permanent(format!(
                "the brief {:?} is no longer configured as it was; not run",
                b.name
            ))),
        }
    }

    /// Whether a job is offered the built-in schedule tools: `[schedule]`
    /// on, a profile in `schedule.profiles` (never a capture), and not a job
    /// made from a schedule (no chains). The profile's allow-list and the
    /// policies still apply on top.
    fn offers_schedule(&self, job: &Job) -> bool {
        let s = &self.config.schedule;
        s.enabled
            && job.schedule.is_none()
            && job.brief.is_none()
            && s.profiles.contains(&job.profile)
            && !self.requirements.contains_key(&job.profile)
    }

    /// Run one of Ringmaster's built-in tools (`src/schedule.rs`). Never
    /// fails: problems are error results for the model. With a schedule
    /// made or cancelled, the note for the final reply.
    async fn builtin(
        &self,
        job: &Job,
        call_id: &str,
        tool: &str,
        input: &Value,
    ) -> (ToolOutput, Option<schedule::Note>) {
        let fail = |text: String| {
            (
                ToolOutput {
                    text,
                    is_error: true,
                    structured: None,
                },
                None,
            )
        };
        // Checked again here: the tools were frozen into the job when it
        // started, and the config may have changed since.
        if !self.config.schedule.enabled {
            return fail("Not done: scheduling is turned off.".into());
        }
        if !self.offers_schedule(job) {
            return fail("Not done: scheduling is not available for this request.".into());
        }
        let cfg = &self.config.schedule;
        let tz = schedule::zone(&self.config.agent.timezone);
        let now_ts = jiff::Timestamp::now();
        let now = now_ts.as_second();
        let args = input.as_object().cloned().unwrap_or_default();
        let describe = |s: &crate::db::Schedule| {
            format!(
                "#{} {} \"{}\" at {}",
                s.id,
                s.kind.label(),
                s.text,
                schedule::describe(s.due_at, now, &tz)
            )
        };
        let as_json = |s: &crate::db::Schedule| {
            json!({
                "id": s.id,
                "kind": s.kind,
                "text": s.text,
                "due": jiff::Timestamp::from_second(s.due_at)
                    .map(|t| t.to_zoned_datetime(tz.clone()).to_string())
                    .unwrap_or_default(),
                "when": schedule::describe(s.due_at, now, &tz),
            })
        };
        let note = |action, s: &crate::db::Schedule| schedule::Note {
            action,
            id: s.id,
            kind: s.kind,
            due_at: s.due_at,
            text: s.text.clone(),
        };
        match tool {
            schedule::SCHEDULE => {
                let Some(kind) = args
                    .get("kind")
                    .and_then(Value::as_str)
                    .and_then(schedule::Kind::parse)
                else {
                    return fail(
                        "Not scheduled: `kind` must be \"message\" or \"request\".".into(),
                    );
                };
                // Never a code word, never a code marker.
                let Some(text) = args
                    .get("text")
                    .and_then(Value::as_str)
                    .map(|t| self.codes.scrub(t))
                    .and_then(|t| schedule::clean_text(&t))
                else {
                    return fail("Not scheduled: `text` must say what to remind or do.".into());
                };
                let zoned = now_ts.to_zoned_datetime(tz.clone());
                let due = match schedule::due_time(&args, &zoned, cfg.max_ahead_days) {
                    Ok(due) => due,
                    Err(why) => return fail(format!("Not scheduled: {why}")),
                };
                let created = self
                    .db
                    .create_schedule(crate::db::NewSchedule {
                        kind,
                        text,
                        due_at: due,
                        now,
                        profile: job.profile.clone(),
                        source_job: job.id,
                        source_call: call_id.to_string(),
                        max_pending: cfg.max_pending,
                    })
                    .await;
                let s = match created {
                    Ok(crate::db::ScheduleCreated::Created(s)) => {
                        metrics::counter!("ringmaster_schedules_total", "outcome" => "created")
                            .increment(1);
                        tracing::info!(
                            job = job.id,
                            schedule = s.id,
                            kind = kind.as_str(),
                            due = s.due_at,
                            "scheduled"
                        );
                        s
                    }
                    Ok(crate::db::ScheduleCreated::Existing(s)) => s,
                    Ok(crate::db::ScheduleCreated::Full) => {
                        return fail(format!(
                            "Not scheduled: {} schedules are already waiting, the most allowed. \
                             Tell the user to cancel some first.",
                            cfg.max_pending
                        ));
                    }
                    Err(e) => {
                        tracing::error!(job = job.id, error = %e, "storing a schedule failed");
                        return fail("Not scheduled: it could not be stored. Tell the user to try again later.".into());
                    }
                };
                let then = match s.kind {
                    schedule::Kind::Message => "The user will get it as a reminder then.",
                    schedule::Kind::Request => {
                        "It will run then as a new request, with the approval rules in force then."
                    }
                };
                (
                    ToolOutput {
                        text: format!(
                            "Scheduled {} ({}). {then} Tell the user when.",
                            describe(&s),
                            self.config.agent.timezone
                        ),
                        is_error: false,
                        structured: Some(as_json(&s)),
                    },
                    Some(note(schedule::NoteAction::Created, &s)),
                )
            }
            schedule::LIST => match self.db.pending_schedules(cfg.max_pending).await {
                Ok(list) if list.is_empty() => (
                    ToolOutput {
                        text: "Nothing is scheduled.".into(),
                        is_error: false,
                        structured: Some(json!({"scheduled": []})),
                    },
                    None,
                ),
                Ok(list) => (
                    ToolOutput {
                        text: format!(
                            "Scheduled ({}):\n{}",
                            self.config.agent.timezone,
                            list.iter().map(describe).collect::<Vec<_>>().join("\n")
                        ),
                        is_error: false,
                        structured: Some(
                            json!({"scheduled": list.iter().map(as_json).collect::<Vec<_>>()}),
                        ),
                    },
                    None,
                ),
                Err(e) => {
                    tracing::error!(job = job.id, error = %e, "listing schedules failed");
                    fail(
                        "The schedules could not be read. Tell the user to try again later.".into(),
                    )
                }
            },
            schedule::CANCEL => {
                let id = match args.get("id") {
                    Some(Value::Number(n)) => n.as_i64(),
                    Some(Value::String(s)) => s.trim().trim_start_matches('#').parse().ok(),
                    _ => None,
                };
                let Some(id) = id else {
                    return fail(
                        "Not cancelled: give the schedule's `id` (see list_scheduled).".into(),
                    );
                };
                match self.db.cancel_schedule(id, now).await {
                    Ok(crate::db::ScheduleCancelled::Cancelled(s)) => {
                        metrics::counter!("ringmaster_schedules_total", "outcome" => "cancelled")
                            .increment(1);
                        tracing::info!(job = job.id, schedule = s.id, "schedule cancelled");
                        (
                            ToolOutput {
                                text: format!("Cancelled {}.", describe(&s)),
                                is_error: false,
                                structured: Some(as_json(&s)),
                            },
                            Some(note(schedule::NoteAction::Cancelled, &s)),
                        )
                    }
                    Ok(crate::db::ScheduleCancelled::NotPending(s)) => fail(format!(
                        "Not cancelled: #{} is no longer waiting ({}).",
                        s.id,
                        match s.status.as_str() {
                            "fired" => "it has already run",
                            "cancelled" => "it was cancelled already",
                            "dropped" => "it was missed and dropped",
                            other => other,
                        }
                    )),
                    Ok(crate::db::ScheduleCancelled::Unknown) => {
                        fail(format!("Not cancelled: there is no schedule #{id}."))
                    }
                    Err(e) => {
                        tracing::error!(job = job.id, error = %e, "cancelling a schedule failed");
                        fail("Not cancelled: the schedules could not be changed. Tell the user to try again later.".into())
                    }
                }
            }
            other => fail(unknown_tool_result(&format!(
                "{}__{other}",
                schedule::SERVER
            ))),
        }
    }

    /// Ringmaster's own list of what the job scheduled or cancelled, with
    /// the stored text and time, so a schedule the model made is always
    /// seen.
    fn with_schedule_note(&self, text: String, state: &AgentState) -> String {
        let tz = schedule::zone(&self.config.agent.timezone);
        match schedule::note_text(&state.scheduled, crate::db::now(), &tz) {
            Some(note) => format!("{}\n\n{note}", text.trim_end()),
            None => text,
        }
    }

    /// Whether a call allowed by `code` may still run: the code has not
    /// expired (a turn may have waited for Approve/Deny on another call)
    /// and codes are not locked out. Fails closed.
    async fn code_still_valid(&self, req: &Request<'_>, code: &str) -> Result<(), String> {
        let now = crate::db::now();
        if !req.code_auth.is_some_and(|a| a.allows(code, now)) {
            return Err(code_refusal(false, true));
        }
        match self.db.active_lockout(now).await {
            Ok(None) => Ok(()),
            Ok(Some(_)) => Err(code_refusal(true, false)),
            Err(e) => {
                tracing::error!(error = %e, "could not read the authorisation code lockout");
                Err("Not run: the authorisation code could not be checked. Tell the user to try again later.".into())
            }
        }
    }

    async fn audit(&self, job: &Job, kind: &str, detail: Value) {
        if let Err(e) = self
            .db
            .audit(Some(job.id), Some(&job.delivery_id), kind, detail)
            .await
        {
            tracing::error!(job = job.id, error = %e, "audit write failed");
        }
    }
}

/// The error result for a call whose arguments are not a JSON object.
pub fn malformed_arguments_result(why: &str) -> String {
    format!("Not run: {why}. Call the tool again with a JSON object as its arguments.")
}

/// The error result for a call of a tool that was not offered.
pub fn unknown_tool_result(name: &str) -> String {
    format!("Unknown tool {name}.")
}

/// How a capture fallback ended.
enum FallbackEnd {
    /// Saved; the card's title.
    Saved(String),
    /// Waiting for Approve/Deny.
    Parked,
    /// The tool server could not be reached: try again later.
    Unreachable(String),
    /// Not saved, and trying again would not help.
    Failed(String),
}

/// Added to the confirmation request of a capture fallback.
const FALLBACK_CONFIRM_NOTE: &str = "(Ringmaster's capture fallback: the model's reply could not \
be verified, so Ringmaster wants to save the whole transcript itself.)";

/// Why a job of a profile with `require` did not meet it.
fn unverified_reason(r: &Requirement, log: &CaptureLog, state: &AgentState) -> String {
    if let Some(last) = log.rejected.last() {
        return format!("{} did not confirm it ({})", last.tool, last.reason);
    }
    let server = r.pattern().split('/').next().unwrap_or_default();
    if state
        .unavailable
        .iter()
        .any(|u| u == server || u == "all tools")
    {
        return format!("the {server} tool server was unavailable");
    }
    format!("the model made no {} call", r.pattern())
}

/// The system prompt a job of `profile` starts with: the frozen base prompt,
/// then the profile's. Never holds per-request data (prompt caching).
pub fn system_prompt(config: &Config, profile: &ProfileConfig) -> String {
    format!(
        "{}\n\n{}",
        config.base_prompt().trim(),
        profile.system_prompt.trim()
    )
}

/// The tools a job of a profile is offered, from everything its servers
/// listed: tools with an input schema the APIs would reject are dropped
/// (returned as `(server/tool, why)`), then the profile's allow-list and
/// unconditional `deny` policies apply, and the rest become sorted
/// definitions ([`to_defs`]).
pub fn prepare_tools(
    discovered: Vec<DiscoveredTool>,
    filter: &ToolFilter,
    policies: &Policies,
) -> (Vec<ToolDef>, Vec<(String, String)>) {
    let mut skipped = Vec::new();
    let offered: Vec<DiscoveredTool> = discovered
        .into_iter()
        .filter(|t| match crate::tools::check_schema(&t.input_schema) {
            Ok(()) => true,
            Err(why) => {
                skipped.push((t.qualified(), why));
                false
            }
        })
        .filter(|t| {
            let q = t.qualified();
            filter.allows(&q) && !policies.always_denies(&q)
        })
        .collect();
    (to_defs(offered), skipped)
}

/// What the first user message says about the request.
pub struct Context<'a> {
    /// The gesture (`X-Index-Trigger`).
    pub trigger: &'a str,
    pub recorded_at_ms: Option<i64>,
    pub transcript_source: &'a str,
    pub transcript: &'a str,
    /// MCP servers (or "all tools") that could not be used.
    pub unavailable: &'a [String],
}

/// The first user message. Volatile context goes here, never in the system
/// prompt, so the cached prefix (tools + system) stays identical.
pub fn context_text(config: &Config, c: &Context<'_>) -> String {
    context_with(config, c, "")
}

/// The user message of a follow-up: the same context as the first message,
/// saying that it continues the conversation. Appended to the history, so
/// the cached prefix is untouched.
pub fn follow_up_text(config: &Config, c: &Context<'_>) -> String {
    context_with(
        config,
        c,
        "Follow-up: this recording continues the conversation above (often the answer to your \
         last question).\n",
    )
}

/// The first user message of a job made from a schedule: the usual
/// context, saying when it was scheduled and that it is due now (or late).
pub fn scheduled_text(
    config: &Config,
    c: &Context<'_>,
    s: &crate::db::ScheduledRun,
    now: i64,
) -> String {
    let tz = schedule::zone(&config.agent.timezone);
    let late = if now - s.due_at > schedule::LATE_AFTER_SECS {
        ", and is running late"
    } else {
        ""
    };
    context_with(
        config,
        c,
        &format!(
            "Scheduled: an earlier request scheduled this one at {} for {}{late}. Carry it out now. \
             It is not a new recording, and no authorisation code comes with it.\n",
            schedule::clock(s.created_at, now, &tz),
            schedule::clock(s.due_at, now, &tz),
        ),
    )
}

/// The first user message of a brief's job: the usual context, saying it is
/// a brief with nobody there, so tools only read and failures are reported
/// in the reply.
pub fn brief_text(config: &Config, c: &Context<'_>, b: &crate::db::BriefJob, now: i64) -> String {
    let tz = schedule::zone(&config.agent.timezone);
    let what = if b.manual {
        format!(
            "the \"{}\" brief, asked for at {}",
            b.name,
            schedule::clock(b.due_at, now, &tz)
        )
    } else {
        format!(
            "the \"{}\" brief, scheduled for {}",
            b.name,
            schedule::clock(b.due_at, now, &tz)
        )
    };
    context_with(
        config,
        c,
        &format!(
            "Brief: this is {what}, not a recording. Nobody is there to answer questions or approve \
             anything: use the tools only to read, and do not create, change or delete anything (such \
             calls are refused). If a tool or server fails or is unavailable, say in a few words which \
             part is unavailable and give the rest.\n"
        ),
    )
}

fn context_with(config: &Config, c: &Context<'_>, note: &str) -> String {
    let tz = jiff::tz::TimeZone::get(&config.agent.timezone).unwrap_or(jiff::tz::TimeZone::UTC);
    let fmt = |ts: jiff::Timestamp| {
        ts.to_zoned_datetime(tz.clone())
            .strftime("%A %Y-%m-%d %H:%M:%S %Z")
            .to_string()
    };
    let now = fmt(jiff::Timestamp::now());
    let recorded = c
        .recorded_at_ms
        .and_then(|ms| jiff::Timestamp::from_millisecond(ms).ok())
        .map(fmt)
        .unwrap_or_else(|| "unknown".into());
    let unavailable = if c.unavailable.is_empty() {
        String::new()
    } else {
        format!(
            "Unavailable right now (their tools are missing; say so if the request needs them): {}\n",
            c.unavailable.join(", ")
        )
    };
    format!(
        "<context>\nCurrent time: {now} ({tzname})\nRecorded at: {recorded}\nGesture: {trigger}\nTranscript source: {source}\n{unavailable}{note}</context>\n<transcript>\n{text}\n</transcript>",
        tzname = config.agent.timezone,
        trigger = c.trigger,
        source = c.transcript_source,
        text = c.transcript.trim(),
    )
}

/// What [`Agent::follow_up`] decided for a new recording.
pub enum FollowUp {
    /// Run it as a new conversation.
    New,
    /// It answers a conversation whose latest job is still being worked on:
    /// try again shortly.
    Wait,
    /// It continues an earlier conversation: the job (with the
    /// conversation's profile) holding the conversation plus the new user
    /// turn, already saved.
    Continued(Box<Job>),
}

/// Whether a reply asks the user something: a sentence ending in `?`
/// (closing quotes and brackets aside).
pub fn asks_question(text: &str) -> bool {
    let closing = |c: char| matches!(c, '"' | '\'' | ')' | ']' | '\u{201d}' | '\u{2019}');
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '?' {
            continue;
        }
        while chars.peek().copied().is_some_and(closing) {
            chars.next();
        }
        if chars.peek().is_none_or(|n| n.is_whitespace()) {
            return true;
        }
    }
    false
}

/// Whether the transcript starts with one of `phrases` (case, punctuation
/// and spacing ignored), e.g. "New request: add milk".
pub fn starts_with_phrase(transcript: &str, phrases: &[String]) -> bool {
    let words = crate::authcode::normalise(transcript);
    phrases.iter().any(|p| {
        let p = crate::authcode::normalise(p);
        !p.is_empty() && words.starts_with(&p)
    })
}

/// `ms` (Unix milliseconds) as a local clock time ("14:05") in
/// `agent.timezone`.
fn local_time(config: &Config, ms: i64) -> String {
    let tz = jiff::tz::TimeZone::get(&config.agent.timezone).unwrap_or(jiff::tz::TimeZone::UTC);
    jiff::Timestamp::from_millisecond(ms)
        .map(|t| t.to_zoned_datetime(tz).strftime("%H:%M").to_string())
        .unwrap_or_else(|_| "soon".into())
}

/// The error result for a brief's call whose policy is not `allow`.
const BRIEF_REFUSAL: &str = "Not run: this is a brief, which may only read, and nobody is there to \
approve this call. Do not try it another way; leave that part out or say it is unavailable.";

/// The error result for a conditional `deny`.
const BLOCKED_FOR_ARGUMENTS: &str = "Not run: policy blocks this call with these arguments. Do not try \
to achieve the same effect another way.";

/// The error result for a `code` call without a valid code, for the model
/// to relay.
fn code_refusal(locked: bool, expired: bool) -> String {
    if locked {
        "Not run: authorisation codes are locked after too many wrong codes. Tell the user to try \
         again later."
            .into()
    } else if expired {
        "Not run: the authorisation code given with this request has expired. Tell the user to \
         say the request again with the code."
            .into()
    } else {
        "Not run: this action needs the user's spoken authorisation code, and this request did not \
         include a valid one. Tell the user it needs their authorisation code; do not try to do it \
         another way."
            .into()
    }
}

pub fn hash_token(token: &str) -> String {
    hex::encode(Sha256::digest(token.as_bytes()))
}

/// Whether a permanent error is worth one more try without tools: a 400
/// that is not about something tools cannot fix (thinking/reasoning).
fn rejects_tools(e: &str) -> bool {
    let lower = e.to_ascii_lowercase();
    e.starts_with("400") && !lower.contains("thinking") && !lower.contains("reasoning")
}

/// Kept for callers of the Claude-only API.
pub use crate::llm::anthropic::sanitize_fallback;

/// When some tools were unavailable, end the reply with which ones and what
/// the user said, so a request that could not be carried out is never lost.
fn with_unavailable_note(text: String, state: &AgentState, req: &Request<'_>) -> String {
    if state.unavailable.is_empty() {
        return text;
    }
    // A brief's prompt is not something the user said.
    if req.transcript_source == crate::brief::SOURCE {
        return format!(
            "{}\n\nUnavailable: {}.",
            text.trim_end(),
            state.unavailable.join(", ")
        );
    }
    format!(
        "{}\n\nUnavailable: {}. You said: \"{}\"",
        text.trim_end(),
        state.unavailable.join(", "),
        truncate(req.transcript.trim(), 500)
    )
}

/// When the classifier or judge approved actions in this job, end the text
/// with them and their scores (the judge's: `p_mismatch` and reason), so
/// every action that ran without asking is seen.
fn with_auto_approved_note(text: String, state: &AgentState) -> String {
    if state.auto_approved.is_empty() {
        return text;
    }
    let (judged, classified): (Vec<&AutoApproval>, Vec<&AutoApproval>) = state
        .auto_approved
        .iter()
        .partition(|a| a.backend == Some(ApprovalBackend::Judge));
    let mut out = text.trim_end().to_string();
    if !classified.is_empty() {
        let items: Vec<String> = classified
            .iter()
            .map(|a| {
                format!(
                    "{} {} (score {:.2})",
                    a.tool,
                    truncate(&a.input.to_string(), 100),
                    a.score
                )
            })
            .collect();
        out.push_str(&format!(
            "\n\nAuto-approved by the classifier: {}",
            items.join("; ")
        ));
    }
    if !judged.is_empty() {
        let items: Vec<String> = judged
            .iter()
            .map(|a| {
                let reason = a
                    .reason
                    .as_deref()
                    .map(|r| format!(": {}", truncate(r, 120)))
                    .unwrap_or_default();
                format!(
                    "{} {} (p_mismatch {:.2}{reason})",
                    a.tool,
                    truncate(&a.input.to_string(), 100),
                    a.score
                )
            })
            .collect();
        out.push_str(&format!(
            "\n\nAuto-approved by the judge: {}",
            items.join("; ")
        ));
    }
    out
}

/// When calls ran on a spoken authorisation code in this job, end the text
/// with them, so every action a code allowed is seen.
fn with_code_note(text: String, state: &AgentState) -> String {
    if state.code_authorised.is_empty() {
        return text;
    }
    let items: Vec<String> = state
        .code_authorised
        .iter()
        .map(|a| {
            format!(
                "{} {} (code \"{}\")",
                a.tool,
                truncate(&a.input.to_string(), 100),
                a.code
            )
        })
        .collect();
    format!(
        "{}\n\nAuthorised by code: {}",
        text.trim_end(),
        items.join("; ")
    )
}

pub fn truncate(s: &str, max: usize) -> String {
    match s.char_indices().nth(max) {
        Some((i, _)) => format!("{}… [truncated]", &s[..i]),
        None => s.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_states_without_provider_are_anthropic() {
        let old = json!({
            "model": "claude-opus-5-5", "system": "s", "effort": "low", "tools": [],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "iterations": 1,
            "pending": {"calls": [{"tool_use_id": "toolu_1", "claude_name": "home__x",
                                   "input": {}, "action": {"kind": "confirm"}}]}
        });
        let s: AgentState = serde_json::from_value(old).unwrap();
        assert_eq!(s.provider, Provider::Anthropic);
        assert_eq!(s.pending.unwrap().calls[0].action, CallAction::Confirm);
        let new = serde_json::to_value(AgentState {
            provider: Provider::Ollama,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(new["provider"], "ollama");
    }

    #[test]
    fn schedule_notes_round_trip_and_old_states_have_none() {
        let old = json!({
            "provider": "anthropic", "model": "m", "system": "s", "effort": "low", "tools": [],
            "messages": [], "iterations": 1, "pending": null, "final_text": "done",
            "unavailable": []
        });
        let s: AgentState = serde_json::from_value(old.clone()).unwrap();
        assert!(s.scheduled.is_empty());
        assert_eq!(serde_json::to_value(&s).unwrap(), old);
        let mut s = s;
        s.scheduled.push(schedule::Note {
            action: schedule::NoteAction::Created,
            id: 3,
            kind: schedule::Kind::Request,
            due_at: 1_800_000_000,
            text: "Turn off the hall light".into(),
        });
        let back: AgentState = serde_json::from_value(serde_json::to_value(&s).unwrap()).unwrap();
        assert_eq!(back.scheduled, s.scheduled);
        let tz = schedule::zone("UTC");
        assert_eq!(
            schedule::note_text(&back.scheduled, 1_800_000_000 - 600, &tz).as_deref(),
            Some("Scheduled #3 for 08:00: request \"Turn off the hall light\"")
        );
    }

    #[test]
    fn states_without_approval_fields_still_load_and_stay_unchanged() {
        // A job parked before the classifier existed.
        let old = json!({
            "provider": "anthropic", "model": "m", "system": "s", "effort": "low", "tools": [],
            "messages": [], "iterations": 1, "final_text": null, "unavailable": [],
            "pending": {"calls": [{"tool_use_id": "t1", "claude_name": "home__x",
                                   "input": {}, "action": {"kind": "confirm"}}]}
        });
        let s: AgentState = serde_json::from_value(old.clone()).unwrap();
        assert!(s.auto_approved.is_empty());
        let p = s.pending.clone().unwrap();
        assert_eq!(p.approval_mode, None);
        assert!(p.judgements.is_empty());
        // Saved again in manual mode, it has the same shape as before.
        assert_eq!(serde_json::to_value(&s).unwrap(), old);
        // New fields round-trip.
        let mut s = s;
        s.auto_approved.push(AutoApproval {
            tool: "home/x".into(),
            input: json!({"a": 1}),
            score: 0.01,
            backend: None,
            reason: None,
        });
        s.pending = Some(PendingTurn {
            calls: p.calls,
            approval_mode: Some(ApprovalMode::Shadow),
            approval_backend: None,
            judgements: vec![Judgement {
                tool_use_id: "t1".into(),
                tool: "home/x".into(),
                outcome: Judged::Unsafe,
                score: Some(0.9),
                error: None,
                verdict: None,
                p_mismatch: None,
                reason: None,
                latency_ms: None,
            }],
        });
        let back: AgentState = serde_json::from_value(serde_json::to_value(&s).unwrap()).unwrap();
        assert_eq!(back.auto_approved, s.auto_approved);
        assert_eq!(back.pending.unwrap().judgements[0].outcome, Judged::Unsafe);
    }

    #[test]
    fn classifier_states_load_unchanged_and_judge_fields_round_trip() {
        // A job parked in shadow mode by the classifier, before the judge.
        let old = json!({
            "provider": "anthropic", "model": "m", "system": "s", "effort": "low", "tools": [],
            "messages": [], "iterations": 1, "final_text": null, "unavailable": [],
            "auto_approved": [{"tool": "home/a", "input": {}, "score": 0.02}],
            "pending": {
                "calls": [{"tool_use_id": "t1", "claude_name": "home__x",
                           "input": {}, "action": {"kind": "confirm"}}],
                "approval_mode": "shadow",
                "judgements": [{"tool_use_id": "t1", "tool": "home/x", "outcome": "safe",
                                "score": 0.01}]
            }
        });
        let s: AgentState = serde_json::from_value(old.clone()).unwrap();
        let p = s.pending.clone().unwrap();
        assert_eq!(
            p.approval_backend, None,
            "old shadow turns were the classifier's"
        );
        assert_eq!(p.judgements[0].p_mismatch, None);
        assert_eq!(s.auto_approved[0].backend, None);
        assert_eq!(serde_json::to_value(&s).unwrap(), old);

        let mut s = s;
        s.auto_approved.push(AutoApproval {
            tool: "home/b".into(),
            input: json!({}),
            score: 0.05,
            backend: Some(ApprovalBackend::Judge),
            reason: Some("matches".into()),
        });
        let mut p = p;
        p.approval_mode = Some(ApprovalMode::Judge);
        p.approval_backend = Some(ApprovalBackend::Judge);
        p.judgements[0] = Judgement {
            tool_use_id: "t1".into(),
            tool: "home/x".into(),
            outcome: Judged::Uncertain,
            score: None,
            error: None,
            verdict: Some("ask".into()),
            p_mismatch: Some(0.8),
            reason: Some("a different door".into()),
            latency_ms: Some(420),
        };
        s.pending = Some(p);
        let v = serde_json::to_value(&s).unwrap();
        assert_eq!(v["pending"]["approval_mode"], "judge");
        assert_eq!(v["pending"]["approval_backend"], "judge");
        let back: AgentState = serde_json::from_value(v).unwrap();
        assert_eq!(back.auto_approved, s.auto_approved);
        assert_eq!(
            back.pending.unwrap().judgements[0],
            s.pending.unwrap().judgements[0]
        );
    }

    #[test]
    fn capture_records_round_trip_and_old_states_have_none() {
        // Saved before the capture guarantee: no record, so no guarantee.
        let old = json!({
            "provider": "openai", "model": "m", "system": "s", "effort": "", "tools": [],
            "messages": [], "iterations": 2, "final_text": "Added: x", "unavailable": [],
            "pending": null
        });
        let s: AgentState = serde_json::from_value(old.clone()).unwrap();
        assert!(s.capture.is_none());
        assert_eq!(serde_json::to_value(&s).unwrap(), old);
        let mut s = s;
        s.capture = Some(CaptureLog::default());
        // An empty record is just `{}`.
        assert_eq!(serde_json::to_value(&s).unwrap()["capture"], json!({}));
        let log = s.capture.as_mut().unwrap();
        log.record(
            "nextcloud/deck_create_card",
            &json!({"stackId": 1}),
            Check::Rejected("the result matched \"*Nothing*\"".into()),
            false,
            "model",
        );
        log.record(
            "nextcloud/deck_list_boards",
            &json!({}),
            Check::NotRequired,
            false,
            "model",
        );
        log.unverified = Some("why".into());
        log.fallback = Some(FallbackProgress {
            step: 1,
            input: json!({"confirm": true}),
            title: "t".into(),
            awaiting: true,
            approved_by: None,
        });
        let back: AgentState = serde_json::from_value(serde_json::to_value(&s).unwrap()).unwrap();
        assert_eq!(back.capture, s.capture);
        let log = back.capture.unwrap();
        assert_eq!(log.rejected.len(), 1);
        assert!(!log.is_saved() && !log.unreachable());
    }

    #[test]
    fn auto_approved_actions_are_listed_with_scores() {
        let mut s = AgentState::default();
        assert_eq!(with_auto_approved_note("Done.".into(), &s), "Done.");
        s.auto_approved.push(AutoApproval {
            tool: "home/set_light".into(),
            input: json!({"name": "kitchen"}),
            score: 0.031,
            backend: None,
            reason: None,
        });
        assert_eq!(
            with_auto_approved_note("Lights on. ".into(), &s),
            "Lights on.\n\nAuto-approved by the classifier: home/set_light {\"name\":\"kitchen\"} (score 0.03)"
        );
        s.auto_approved.clear();
        s.auto_approved.push(AutoApproval {
            tool: "home/set_light".into(),
            input: json!({"name": "hall"}),
            score: 0.04,
            backend: Some(ApprovalBackend::Judge),
            reason: Some("The hall light, as asked.".into()),
        });
        assert_eq!(
            with_auto_approved_note("Done.".into(), &s),
            "Done.\n\nAuto-approved by the judge: home/set_light {\"name\":\"hall\"} \
             (p_mismatch 0.04: The hall light, as asked.)"
        );
    }

    #[test]
    fn tools_dropped_only_for_plain_400s() {
        assert!(rejects_tools(
            "400 Bad Request: invalid_request_error: tools.0: bad"
        ));
        assert!(rejects_tools(
            "400 Bad Request: registry.ollama.ai/library/gemma3:4b does not support tools"
        ));
        assert!(!rejects_tools(
            "400 Bad Request: \"gemma3\" does not support thinking"
        ));
        assert!(!rejects_tools("401 Unauthorized: bad key"));
    }

    #[test]
    fn tools_are_checked_filtered_and_sorted() {
        let tool = |server: &str, name: &str, schema: Value| DiscoveredTool {
            server: server.into(),
            name: name.into(),
            description: String::new(),
            input_schema: schema.as_object().cloned().unwrap(),
            read_only: false,
        };
        let policies = Policies::new(&[crate::config::ToolPolicyRule::new(
            "*/*delete*",
            Policy::Deny,
        )])
        .unwrap();
        let filter = ToolFilter::new(&["home/*".into(), "deck/*".into()]).unwrap();
        let (defs, skipped) = prepare_tools(
            vec![
                tool("home", "set_light", json!({})),
                tool("deck", "delete_card", json!({})),
                tool("deck", "create_card", json!({})),
                tool("home", "broken", json!({"type": "array"})),
                tool("web", "search", json!({})),
            ],
            &filter,
            &policies,
        );
        let names: Vec<&str> = defs.iter().map(|d| d.claude_name.as_str()).collect();
        assert_eq!(names, ["deck__create_card", "home__set_light"]);
        assert_eq!(skipped.len(), 1);
        assert_eq!(skipped[0].0, "home/broken");
    }

    fn recorded_line(timezone: &str, recorded_at_ms: Option<i64>) -> String {
        let mut config = Config::from_toml("").unwrap();
        config.agent.timezone = timezone.into();
        let text = context_text(
            &config,
            &Context {
                trigger: "single-click",
                recorded_at_ms,
                transcript_source: "primary",
                transcript: "x",
                unavailable: &[],
            },
        );
        text.lines()
            .find_map(|l| l.strip_prefix("Recorded at: "))
            .unwrap()
            .to_string()
    }

    #[test]
    fn recording_times_follow_the_zone_and_its_daylight_saving() {
        // Summer time, with milliseconds dropped (not rounded).
        assert_eq!(
            recorded_line("Europe/Lisbon", Some(1_784_118_896_789)),
            "Wednesday 2026-07-15 13:34:56 WEST"
        );
        assert_eq!(
            recorded_line("Europe/Lisbon", Some(1_768_464_000_000)),
            "Thursday 2026-01-15 08:00:00 WET"
        );
        // Either side of the spring-forward transition.
        assert_eq!(
            recorded_line("Europe/Lisbon", Some(1_774_745_999_000)),
            "Sunday 2026-03-29 00:59:59 WET"
        );
        assert_eq!(
            recorded_line("Europe/Lisbon", Some(1_774_746_000_000)),
            "Sunday 2026-03-29 02:00:00 WEST"
        );
        // The default zone, and an unknown one (validation normally refuses
        // it) both format as UTC.
        assert_eq!(
            recorded_line("UTC", Some(1_768_464_000_000)),
            "Thursday 2026-01-15 08:00:00 UTC"
        );
        assert_eq!(
            recorded_line("Not/AZone", Some(1_768_464_000_000)),
            "Thursday 2026-01-15 08:00:00 UTC"
        );
        // A recording time out of range or missing is "unknown", never a panic.
        assert_eq!(recorded_line("UTC", Some(i64::MAX)), "unknown");
        assert_eq!(recorded_line("UTC", None), "unknown");
    }

    #[test]
    fn the_first_message_holds_the_volatile_context() {
        let mut config = Config::from_toml("").unwrap();
        config.agent.timezone = "Europe/Lisbon".into();
        let text = context_text(
            &config,
            &Context {
                trigger: "double-click-hold",
                recorded_at_ms: Some(0),
                transcript_source: "primary",
                transcript: "  pause the TV ",
                unavailable: &["home".into()],
            },
        );
        assert!(text.starts_with("<context>\nCurrent time: "), "{text}");
        assert!(
            text.contains("(Europe/Lisbon)\nRecorded at: Thursday 1970-01-01 01:00:00 CET\n"),
            "{text}"
        );
        assert!(text.contains("Gesture: double-click-hold\nTranscript source: primary\n"));
        assert!(text.contains("Unavailable right now (their tools are missing; say so if the request needs them): home\n"));
        assert!(text.ends_with("</context>\n<transcript>\npause the TV\n</transcript>"));
        let profile = ProfileConfig {
            keywords: Vec::new(),
            keyword_gestures: Vec::new(),
            triggers: vec![],
            system_prompt: " Command mode. ".into(),
            tools: vec![],
            provider: None,
            model: None,
            effort: None,
            max_iterations: None,
            job_max_age_secs: None,
            approval_mode: None,
            require: None,
            relay: None,
            failover: Vec::new(),
        };
        assert_eq!(
            system_prompt(&config, &profile),
            format!("{}\n\nCommand mode.", crate::config::DEFAULT_BASE_PROMPT)
        );
    }

    #[test]
    fn truncate_marks_cut() {
        assert_eq!(truncate("abc", 5), "abc");
        assert_eq!(truncate("abcdef", 3), "abc… [truncated]");
    }

    #[test]
    fn code_fields_round_trip_and_old_states_keep_their_shape() {
        let mut s = AgentState::default();
        let shape = serde_json::to_value(&s).unwrap();
        assert!(shape.get("code_authorised").is_none());
        s.code_authorised.push(CodeApproval {
            tool: "homeassistant/call_action".into(),
            input: json!({"action": "alarm_control_panel.alarm_disarm"}),
            code: "alarm".into(),
        });
        s.pending = Some(PendingTurn {
            calls: vec![PlannedCall {
                tool_use_id: "t".into(),
                claude_name: "homeassistant__call_action".into(),
                input: json!({}),
                action: CallAction::Authorised("alarm".into()),
            }],
            approval_mode: None,
            approval_backend: None,
            judgements: vec![],
        });
        let v = serde_json::to_value(&s).unwrap();
        assert_eq!(
            v["pending"]["calls"][0]["action"],
            json!({"kind": "authorised", "reason": "alarm"})
        );
        let back: AgentState = serde_json::from_value(v).unwrap();
        assert_eq!(back.code_authorised, s.code_authorised);
        assert_eq!(
            with_code_note("Disarmed. ".into(), &back),
            "Disarmed.\n\nAuthorised by code: homeassistant/call_action \
             {\"action\":\"alarm_control_panel.alarm_disarm\"} (code \"alarm\")"
        );
        assert_eq!(with_code_note("x".into(), &AgentState::default()), "x");
    }
    #[test]
    fn questions_and_new_request_phrases_are_recognised() {
        for q in [
            "Which board, Inbox or Shopping?",
            "Which light? I can see two.",
            "Did you mean \"Inbox?\"",
            "Kitchen or hall?\n",
        ] {
            assert!(asks_question(q), "{q}");
        }
        for not in [
            "Added \"buy coffee\" to Inbox.",
            "Opened https://x.test/?q=1 for you.",
            "",
        ] {
            assert!(!asks_question(not), "{not}");
        }
        let phrases: Vec<String> = vec!["new request".into(), "start over".into()];
        assert!(starts_with_phrase("New request: add milk", &phrases));
        assert!(starts_with_phrase("  start, over. Lights off", &phrases));
        assert!(!starts_with_phrase("Inbox", &phrases));
        assert!(!starts_with_phrase("Add a new request card", &phrases));
        assert!(!starts_with_phrase("new", &phrases));
    }

    #[test]
    fn follow_up_messages_say_so_and_states_keep_their_shape() {
        let config = Config::from_toml("").unwrap();
        let c = Context {
            trigger: "double-click-hold",
            recorded_at_ms: Some(0),
            transcript_source: "phone",
            transcript: " Inbox ",
            unavailable: &[],
        };
        let first = context_text(&config, &c);
        assert!(!first.contains("Follow-up"));
        let text = follow_up_text(&config, &c);
        assert!(text.starts_with("<context>\nCurrent time: "), "{text}");
        assert!(text.contains("Transcript source: phone\nFollow-up: this recording continues"));
        assert!(text.ends_with("</context>\n<transcript>\nInbox\n</transcript>"));

        let s = AgentState::default();
        assert!(
            serde_json::to_value(&s)
                .unwrap()
                .get("follow_ups")
                .is_none()
        );
        let s = AgentState {
            follow_ups: 2,
            ..Default::default()
        };
        let v = serde_json::to_value(&s).unwrap();
        assert_eq!(v["follow_ups"], 2);
        let back: AgentState = serde_json::from_value(v).unwrap();
        assert_eq!(back.follow_ups, 2);
    }
}

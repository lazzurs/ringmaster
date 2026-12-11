//! A relay job's life (`Worker::process` hands it here): approval if
//! `relay.confirm`, the post (in the thread of the previous relay when it
//! is a follow-up), then looks at the thread until `await_reply_secs` is
//! over, each reply passed on as it comes.
//!
//! Between looks the job is back in the queue (`Db::relay_wait`): it takes
//! no worker slot while it waits, and a restart picks it up where it was.
//! External problems never wedge the queue: a post that cannot be made
//! fails the job with the words that were said (bounded retries for
//! network trouble), a thread that cannot be read ends the watch with a
//! notice, and a relay that gets no reply says so.

use serde_json::json;

use super::{Relay, RelayState, Stage, TransportError, poll_delay, sort_replies, transcript_text};
use crate::db::{Job, JobStatus, now, now_ms};
use crate::notify::{Kind, Notification};
use crate::worker::{JobError, ToSpeak, Worker, keyword_note};

/// Tries at a post before the job fails (network trouble, Slack errors
/// worth retrying, rate limits); each after the job's usual back-off.
pub const MAX_POST_ATTEMPTS: u32 = 4;
/// Another job is posting in the thread right now: look again this soon.
const HANDOVER_WAIT_SECS: i64 = 2;
/// Failed looks in a row at the end of the watch before giving up.
const MAX_FAILED_LAST_LOOKS: u32 = 3;
/// Used when Slack rate-limits without saying for how long.
const DEFAULT_RATE_LIMIT_WAIT_SECS: i64 = 30;

fn transient(e: anyhow::Error) -> JobError {
    JobError::Transient(e.to_string())
}

impl Worker {
    /// A new job of a relay profile: transcribed, routed, not too old.
    pub(crate) async fn relay_start(
        &self,
        job: &Job,
        text: &str,
    ) -> Result<&'static str, JobError> {
        let Some(relay) = self.relays.get(&job.profile) else {
            return Err(JobError::Permanent(format!(
                "profile {} has no usable relay",
                job.profile
            )));
        };
        if job.schedule.is_some() || job.brief.is_some() {
            return Err(JobError::Permanent(format!(
                "profile {} is a relay; scheduled requests and briefs are never relayed",
                job.profile
            )));
        }
        let Some(clean) = transcript_text(text) else {
            self.finish(
                job,
                JobStatus::Done,
                "Nothing was left to send once the authorisation code was taken out.",
                Kind::Info,
            )
            .await;
            return Ok("empty");
        };
        if relay.config.confirm() {
            let state = RelayState::new(relay, Stage::Confirming);
            self.db
                .save_relay(job.id, &state)
                .await
                .map_err(transient)?;
            let summary = format!(
                "Send to Slack ({}): \"{}\"",
                job.profile,
                crate::agent::truncate(&self.agent.codes().scrub(&clean), 500)
            );
            self.agent
                .ask_human(
                    job,
                    summary,
                    "Ringmaster: send?",
                    json!({ "relay": relay.config.kind() }),
                )
                .await
                .map_err(|e| JobError::Transient(e.to_string()))?;
            return Ok("awaiting_confirmation");
        }
        self.relay_post(job, relay, RelayState::new(relay, Stage::Posting), &clean)
            .await
    }

    /// A relay job that has started: back from Approve/Deny, a post to
    /// try again, or the next look at the thread.
    pub(crate) async fn relay_resume(
        &self,
        job: &Job,
        mut state: RelayState,
        to_speak: &mut Option<ToSpeak>,
    ) -> Result<&'static str, JobError> {
        let said = job
            .transcript
            .as_deref()
            .and_then(transcript_text)
            .unwrap_or_default();
        let Some(relay) = self.relays.get(&job.profile) else {
            // The profile is no longer a relay (config changed).
            if state.post.is_none() {
                return Err(JobError::Permanent(format!(
                    "profile {} is no longer a relay",
                    job.profile
                )));
            }
            state.stage = Stage::Done;
            self.relay_end(
                job,
                &state,
                "Stopped watching the thread: the profile is no longer a relay.",
            )
            .await;
            return Ok("relayed");
        };
        match state.stage {
            Stage::Confirming => {
                let decision = self.db.latest_decision(job.id).await.map_err(transient)?;
                let Some(decision) = decision else {
                    // Still waiting (it should not have been queued).
                    self.db
                        .set_status(job.id, JobStatus::AwaitingConfirmation)
                        .await
                        .map_err(transient)?;
                    return Ok("awaiting_confirmation");
                };
                self.audit(
                    job,
                    "confirmation_decision",
                    json!({ "decision": decision }),
                )
                .await;
                if decision == "approve" {
                    state.stage = Stage::Posting;
                    return self.relay_post(job, relay, state, &said).await;
                }
                let (status, kind, why) = if decision == "expired" {
                    (JobStatus::Failed, Kind::Error, "nobody approved it in time")
                } else {
                    (JobStatus::Done, Kind::Info, "you declined")
                };
                state.stage = Stage::Done;
                let _ = self.db.save_relay(job.id, &state).await;
                metrics::counter!("ringmaster_relay_posts_total", "profile" => job.profile.clone(), "outcome" => "declined")
                    .increment(1);
                self.finish(
                    job,
                    status,
                    &format!("Not sent to Slack: {why}.\n\nYou said: \"{said}\""),
                    kind,
                )
                .await;
                Ok("declined")
            }
            Stage::Posting => self.relay_post(job, relay, state, &said).await,
            Stage::Watching => self.relay_poll(job, relay, state, to_speak).await,
            Stage::Done => {
                // Finished before a restart; only the status was lost.
                self.db
                    .set_status(job.id, JobStatus::Done)
                    .await
                    .map_err(transient)?;
                Ok("relayed")
            }
        }
    }

    /// Post the transcript: in the thread of the profile's previous relay
    /// if this is a follow-up, else as a new message. Then wait for the
    /// first look at the thread.
    async fn relay_post(
        &self,
        job: &Job,
        relay: &Relay,
        mut state: RelayState,
        text: &str,
    ) -> Result<&'static str, JobError> {
        if text.is_empty() {
            return Err(JobError::Permanent("nothing to send".into()));
        }
        if now() - job.origin() > self.max_age(job) {
            return Err(JobError::Permanent("too old to send; not sent".into()));
        }
        if state.thread.is_none()
            && let Some((key, thread)) = self.relay_thread_for(job, relay, text).await
        {
            match self.db.claim_relay_thread(job.id, key).await {
                Ok(place) => {
                    state.thread = Some(thread);
                    state.place = place.try_into().unwrap_or(u32::MAX);
                }
                Err(e) => {
                    tracing::warn!(error = %e, "could not join the previous relay's thread; posting a new message")
                }
            }
        }
        state.stage = Stage::Posting;
        state.post_attempts += 1;
        self.db
            .save_relay(job.id, &state)
            .await
            .map_err(transient)?;
        let profile = job.profile.clone();
        let message = relay.message(text);
        match relay
            .transport
            .post(&message, state.thread.as_deref())
            .await
        {
            Ok(ts) => {
                let follow_up = state.thread.is_some();
                let now = now();
                state.thread.get_or_insert_with(|| ts.clone());
                state.post = Some(ts.clone());
                state.posted_at = Some(now);
                state.last_error = None;
                let wait = relay.config.await_reply_secs() as i64;
                state.watch_until = Some(now + wait);
                state.stage = if wait == 0 {
                    Stage::Done
                } else {
                    Stage::Watching
                };
                if !follow_up
                    && let Err(e) = self.db.set_relay_thread(job.id, state.thread_key()).await
                {
                    // Only follow-ups miss it: they start a new thread.
                    tracing::warn!(error = %e, "could not record the relay's thread");
                }
                tracing::info!(profile = %profile, follow_up, place = state.place, "relayed the recording");
                metrics::counter!(
                    "ringmaster_relay_posts_total",
                    "profile" => profile.clone(),
                    "outcome" => if follow_up { "follow_up" } else { "posted" }
                )
                .increment(1);
                self.audit(
                    job,
                    "relay_posted",
                    json!({
                        "kind": state.kind,
                        "destination": state.destination,
                        "thread": state.thread,
                        "post": ts,
                        "place": state.place,
                        "text": message,
                    }),
                )
                .await;
                let thread_note = if follow_up { " in the same thread" } else { "" };
                let next = if wait == 0 {
                    "Replies are not watched (await_reply_secs = 0)."
                } else {
                    "Replies will come here."
                };
                self.notify(Notification {
                    title: "Ringmaster: sent".into(),
                    body: format!(
                        "Sent to Slack ({profile}){thread_note}. {next}\n\nYou said: \"{text}\"{}",
                        keyword_note(&job.profile, job.keyword.as_deref())
                    ),
                    kind: Kind::Info,
                })
                .await;
                if wait == 0 {
                    self.relay_end(job, &state, "Sent to Slack.").await;
                    return Ok("relayed");
                }
                self.db
                    .relay_wait(job.id, &state, now + poll_delay(0))
                    .await
                    .map_err(transient)?;
                Ok("waiting")
            }
            Err(e) => {
                tracing::warn!(profile = %profile, error = %e, attempt = state.post_attempts, "relay post failed");
                metrics::counter!("ringmaster_relay_errors_total", "profile" => profile.clone(), "op" => "post", "kind" => e.kind())
                    .increment(1);
                // Give up the place in the thread; the next try decides
                // again (the jobs watching it are waiting for this post).
                if state.place > 0 {
                    if let Err(e) = self.db.set_relay_thread(job.id, None).await {
                        tracing::warn!(error = %e, "could not give up the place in the thread");
                    }
                    state.thread = None;
                    state.place = 0;
                }
                state.last_error = Some(e.to_string());
                let _ = self.db.save_relay(job.id, &state).await;
                self.audit(
                    job,
                    "relay_post_failed",
                    json!({"kind": e.kind(), "error": e.to_string(), "attempt": state.post_attempts}),
                )
                .await;
                match e {
                    TransportError::Permanent { message, .. } => Err(JobError::Permanent(message)),
                    e if state.post_attempts >= MAX_POST_ATTEMPTS => Err(JobError::Permanent(
                        format!("{e} (gave up after {} tries)", state.post_attempts),
                    )),
                    e => Err(JobError::Transient(e.to_string())),
                }
            }
        }
    }

    /// The thread a new relay continues, as `(thread key, thread id)`:
    /// with `[agent.follow_up]` on, the profile's latest relay thread, if
    /// the recording was made within `window_secs` of that thread's last
    /// activity (a post or a reply), it has had fewer than
    /// `max_follow_ups` follow-ups, it is in the same place (channel), and
    /// the recording does not start with a new-request phrase.
    async fn relay_thread_for(
        &self,
        job: &Job,
        relay: &Relay,
        text: &str,
    ) -> Option<(String, String)> {
        let f = &self.config.agent.follow_up;
        if !f.enabled || crate::agent::starts_with_phrase(text, &f.new_request_phrases) {
            return None;
        }
        let (key, states) = match self
            .db
            .latest_relay_thread(job.profile.clone(), job.id)
            .await
        {
            Ok(Some(t)) => t,
            Ok(None) => return None,
            Err(e) => {
                tracing::warn!(error = %e, "could not look for the previous relay; posting a new message");
                return None;
            }
        };
        let root = states.iter().find_map(|s| s.thread.clone())?;
        if states.iter().any(|s| s.destination != relay.destination()) {
            return None;
        }
        let last = states.iter().filter_map(RelayState::last_activity).max()?;
        let places = states.iter().map(|s| s.place).max().unwrap_or(0);
        let window_ms = f.window_secs as i64 * 1000;
        if job.origin_ms() > last * 1000 + window_ms || places >= f.max_follow_ups {
            return None;
        }
        Some((key, root))
    }

    /// One look at the thread: pass on the replies that came, then wait
    /// for the next look or end the watch.
    async fn relay_poll(
        &self,
        job: &Job,
        relay: &Relay,
        mut state: RelayState,
        to_speak: &mut Option<ToSpeak>,
    ) -> Result<&'static str, JobError> {
        let (Some(thread), Some(post)) = (state.thread.clone(), state.post.clone()) else {
            state.stage = Stage::Done;
            self.relay_end(job, &state, "Sent to Slack.").await;
            return Ok("relayed");
        };
        let now = now();
        let until = state.watch_until.unwrap_or(now);
        let last_look = now >= until;
        // Later posts in the same thread (follow-ups) take over what comes
        // after them.
        let next = match state.thread_key() {
            Some(key) => self
                .db
                .relay_successors(job.id, key, state.place.into())
                .await
                .unwrap_or_else(|e| {
                    tracing::warn!(error = %e, "could not read the thread's later posts");
                    Vec::new()
                }),
            None => Vec::new(),
        };
        let next_post = next
            .iter()
            .filter_map(|s| s.post.clone())
            .min_by(|a, b| super::ts_cmp(a, b));
        let posting = next
            .iter()
            .any(|s| s.post.is_none() && s.stage == Stage::Posting);
        if posting && !last_look {
            self.db
                .relay_wait(job.id, &state, now + HANDOVER_WAIT_SECS)
                .await
                .map_err(transient)?;
            return Ok("waiting");
        }
        let handed_over = next_post.is_some();
        let ending = last_look || handed_over;
        let profile = job.profile.clone();
        metrics::counter!("ringmaster_relay_polls_total", "profile" => profile.clone())
            .increment(1);
        match relay.transport.replies(&thread, &post).await {
            Ok(messages) => {
                state.poll_errors = 0;
                state.last_error = None;
                let sorted = sort_replies(
                    &mut state,
                    messages,
                    relay.replier(),
                    next_post.as_deref(),
                    ending,
                    now_ms(),
                );
                self.relay_deliver(job, &mut state, sorted.replies, to_speak)
                    .await;
            }
            Err(e) => {
                tracing::warn!(profile = %profile, error = %e, "could not read the relay's thread");
                metrics::counter!("ringmaster_relay_errors_total", "profile" => profile.clone(), "op" => "replies", "kind" => e.kind())
                    .increment(1);
                state.poll_errors += 1;
                state.last_error = Some(e.to_string());
                let give_up = matches!(e, TransportError::Permanent { .. })
                    || (last_look && state.poll_errors >= MAX_FAILED_LAST_LOOKS);
                if give_up {
                    state.stage = Stage::Done;
                    self.audit(
                        job,
                        "relay_unreadable",
                        json!({"kind": e.kind(), "error": e.to_string()}),
                    )
                    .await;
                    let said = job
                        .transcript
                        .as_deref()
                        .and_then(transcript_text)
                        .unwrap_or_default();
                    let got = match state.replies {
                        0 => String::new(),
                        n => format!(
                            " ({n} repl{} passed on before that)",
                            if n == 1 { "y" } else { "ies" }
                        ),
                    };
                    self.notify(Notification {
                        title: "Ringmaster: replies unreadable".into(),
                        body: format!(
                            "Sent to Slack ({profile}), but Ringmaster cannot read the replies{got}: {e}. Check the thread in Slack.\n\nYou said: \"{said}\""
                        ),
                        kind: Kind::Error,
                    })
                    .await;
                    self.relay_end(
                        job,
                        &state,
                        &format!("Sent to Slack; replies unreadable: {e}"),
                    )
                    .await;
                    return Ok("relay_unreadable");
                }
                let wait = match e {
                    TransportError::RateLimited { retry_after } => retry_after
                        .map_or(DEFAULT_RATE_LIMIT_WAIT_SECS, |s| s as i64)
                        .max(poll_delay(state.polls)),
                    _ => poll_delay(state.polls),
                };
                state.polls += 1;
                // A rate limit is respected even past the end of the watch.
                let at = if matches!(e, TransportError::RateLimited { .. }) {
                    now + wait
                } else {
                    (now + wait).min(until.max(now + 1))
                };
                self.db
                    .relay_wait(job.id, &state, at)
                    .await
                    .map_err(transient)?;
                return Ok("waiting");
            }
        }
        if !ending {
            let at = (now + poll_delay(state.polls)).min(until).max(now + 1);
            state.polls += 1;
            self.db
                .relay_wait(job.id, &state, at)
                .await
                .map_err(transient)?;
            return Ok("waiting");
        }
        state.stage = Stage::Done;
        if handed_over {
            self.audit(
                job,
                "relay_handed_over",
                json!({"replies": state.replies, "next_post": next_post}),
            )
            .await;
            self.relay_end(
                job,
                &state,
                &relay_summary(&state, " A follow-up continued the thread."),
            )
            .await;
            return Ok("relayed");
        }
        if state.replies > 0 {
            self.audit(
                job,
                "relay_finished",
                json!({"replies": state.replies, "polls": state.polls}),
            )
            .await;
            self.relay_end(job, &state, &relay_summary(&state, ""))
                .await;
            return Ok("relayed");
        }
        // Nothing came back.
        let mins = relay.config.await_reply_secs().div_ceil(60);
        tracing::warn!(profile = %profile, others = state.others.len(), "no reply to the relay");
        metrics::counter!("ringmaster_relay_unanswered_total", "profile" => profile.clone())
            .increment(1);
        self.health.relay_unanswered(&profile, now);
        self.audit(
            job,
            "relay_no_reply",
            json!({"waited_secs": relay.config.await_reply_secs(), "polls": state.polls, "other_messages": state.others.len()}),
        )
        .await;
        let others = match state.others.len() {
            0 => String::new(),
            n => format!(
                " {n} other message(s) arrived in the thread; if one is the reply, check that relay.mention is its author's member id."
            ),
        };
        let said = job
            .transcript
            .as_deref()
            .and_then(transcript_text)
            .unwrap_or_default();
        self.notify(Notification {
            title: "Ringmaster: no reply".into(),
            body: format!(
                "No reply on Slack ({profile}) within {mins} min. Check the thread in Slack.{others}\n\nYou said: \"{said}\""
            ),
            kind: Kind::Error,
        })
        .await;
        self.relay_end(
            job,
            &state,
            &format!("Sent to Slack; no reply within {mins} min."),
        )
        .await;
        Ok("no_reply")
    }

    /// Pass each reply on: ntfy (one notification each), the audit log,
    /// and (if the profile is in `[reply.speech]` profiles) out loud after
    /// this look.
    async fn relay_deliver(
        &self,
        job: &Job,
        state: &mut RelayState,
        replies: Vec<super::Reply>,
        to_speak: &mut Option<ToSpeak>,
    ) {
        if replies.is_empty() {
            return;
        }
        let mut spoken = Vec::new();
        for r in replies {
            let text = crate::agent::truncate(r.text.trim(), super::MAX_REPLY_CHARS);
            let text = if text.is_empty() {
                "(an empty reply; see Slack)".to_string()
            } else {
                text
            };
            self.audit(
                job,
                "relay_reply",
                json!({"ts": r.ts, "text": r.text, "edited": r.edited}),
            )
            .await;
            metrics::counter!("ringmaster_relay_replies_total", "profile" => job.profile.clone())
                .increment(1);
            self.notify(Notification {
                title: if r.edited {
                    format!("Ringmaster: {} (edited)", job.profile)
                } else {
                    format!("Ringmaster: {}", job.profile)
                },
                body: text.clone(),
                kind: Kind::Result,
            })
            .await;
            state.replies += 1;
            state.last_reply_at = Some(now());
            spoken.push(r.text);
        }
        self.health.relay_answered(&job.profile);
        let _ = self.db.save_relay(job.id, state).await;
        *to_speak = Some(ToSpeak {
            profile: job.profile.clone(),
            text: spoken.join("\n\n"),
        });
    }

    /// Save the final state and finish the job with `result` (no
    /// notification: the relay has sent its own).
    async fn relay_end(&self, job: &Job, state: &RelayState, result: &str) {
        if let Err(e) = self.db.save_relay(job.id, state).await {
            tracing::error!(error = %e, "saving the relay state failed");
        }
        if let Err(e) = self
            .db
            .finish_job(job.id, JobStatus::Done, Some(result.to_string()), None)
            .await
        {
            tracing::error!(error = %e, "storing the job result failed");
        }
        self.audit(
            job,
            "job_finished",
            json!({"status": "done", "text": result}),
        )
        .await;
    }
}

fn relay_summary(state: &RelayState, extra: &str) -> String {
    match state.replies {
        0 => format!("Sent to Slack.{extra}"),
        1 => format!("Sent to Slack; 1 reply passed on.{extra}"),
        n => format!("Sent to Slack; {n} replies passed on.{extra}"),
    }
}

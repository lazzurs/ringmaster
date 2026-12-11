//! The background worker: drains the job queue, retries with back-off while
//! the Mac or the API is unreachable, and does housekeeping.
//!
//! One stuck job must never hold up the others. Each job runs in its own
//! task (up to `agent.worker_concurrency` at once), every attempt has a
//! wall-clock deadline (`agent.attempt_timeout_secs`), a panic fails only its
//! own job, a job that no longer loads is quarantined by the claim, and jobs
//! left `running` without a task (a restart, a lost task) are requeued.
//!
//! The loop beats a heartbeat in [`Health`] on every pass and reports the
//! jobs it runs and how they end, so the watchdog can tell a stalled loop,
//! a job whose deadline did not fire, or a run of failures.

use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use futures_util::FutureExt;
use serde_json::json;
use tokio::sync::Notify;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use crate::agent::{Agent, AgentError, AgentOutcome, FollowUp, Request};
use crate::audio::{Decoded, Decoder};
use crate::authcode::{self, CodeAuth};
use crate::config::{Config, WORKER_LOOP_MAX_WAIT_SECS};
use crate::db::{Claim, Db, Job, JobStatus, LockoutRule, Quarantined, now};
use crate::health::Health;
use crate::notify::{Kind, Notification, Notifier};
use crate::speech::Spoken;
use crate::stt::{SttError, Transcriber};

/// How often a follow-up waiting for its conversation looks again.
const FOLLOW_UP_POLL_SECS: i64 = 2;

pub struct Worker {
    pub config: Arc<Config>,
    pub db: Db,
    pub transcriber: Transcriber,
    pub agent: Arc<Agent>,
    pub notifier: Arc<dyn Notifier>,
    pub wake: Arc<Notify>,
    pub data_dir: PathBuf,
    pub health: Arc<Health>,
    pub decoder: Decoder,
    /// The relay profiles' transports (`src/relay/`).
    pub relays: Arc<crate::relay::Relays>,
}

/// A final reply that may also be spoken (`[reply.speech]`), once the job
/// is done and its notification sent.
pub(crate) struct ToSpeak {
    /// The profile the reply was made under (a follow-up's is its
    /// conversation's).
    pub(crate) profile: String,
    pub(crate) text: String,
}

pub(crate) enum JobError {
    Transient(String),
    Permanent(String),
}

/// The jobs this worker is processing, one task each.
struct InFlight {
    tasks: JoinSet<()>,
    jobs: HashMap<tokio::task::Id, i64>,
    health: Arc<Health>,
}

impl InFlight {
    fn new(health: Arc<Health>) -> Self {
        Self {
            tasks: JoinSet::new(),
            jobs: HashMap::new(),
            health,
        }
    }

    fn len(&self) -> usize {
        self.tasks.len()
    }

    fn ids(&self) -> Vec<i64> {
        self.jobs.values().copied().collect()
    }

    fn spawn(&mut self, worker: Arc<Worker>, job: Job) {
        let id = job.id;
        self.health.job_started(id, now());
        let task = self.tasks.spawn(async move { worker.handle(job).await });
        self.jobs.insert(task.id(), id);
    }

    /// Wait for one job task to end; `None` when there are none.
    async fn join_next(&mut self) -> Option<()> {
        let res = self.tasks.join_next_with_id().await?;
        let task = match &res {
            Ok((id, ())) => *id,
            Err(e) => e.id(),
        };
        let job = self.jobs.remove(&task);
        if let Some(id) = job {
            self.health.job_finished(id);
        }
        if let Err(e) = res {
            // `handle` catches panics, so this is a panic while reporting
            // one. The job is still `running`; the next sweep requeues it.
            tracing::error!(job = ?job, error = %e, "job task ended abnormally");
        }
        Some(())
    }
}

impl Worker {
    pub async fn run(self: Arc<Self>, shutdown: CancellationToken) {
        let mut jobs = InFlight::new(self.health.clone());
        let mut last_retention = None::<std::time::Instant>;
        let max_wait = Duration::from_secs(WORKER_LOOP_MAX_WAIT_SECS);
        loop {
            if shutdown.is_cancelled() {
                break;
            }
            self.health.beat_worker(now());
            self.housekeeping(&jobs).await;
            self.fire_schedules(now()).await;
            self.fire_briefs(now()).await;
            self.start_due(&mut jobs, now(), &shutdown).await;
            self.record_depth().await;
            if last_retention.is_none_or(|t| t.elapsed() > Duration::from_secs(3600)) {
                self.retention().await;
                last_retention = Some(std::time::Instant::now());
            }
            // With every slot busy, a finishing job is what wakes the loop.
            let due: Option<i64> = self
                .db
                .next_due(self.config.schedule.enabled)
                .await
                .unwrap_or_default();
            let due = due.into_iter().chain(self.next_brief_due(now())).min();
            let wait = match due {
                _ if jobs.len() >= self.config.agent.worker_concurrency => max_wait,
                Some(due) => Duration::from_secs(
                    (due - now()).clamp(1, WORKER_LOOP_MAX_WAIT_SECS as i64) as u64,
                ),
                None => max_wait,
            };
            tokio::select! {
                _ = self.wake.notified() => {}
                _ = tokio::time::sleep(wait) => {}
                Some(()) = jobs.join_next() => {}
                _ = shutdown.cancelled() => break,
            }
        }
        // Let the jobs in progress reach a save point; `run_service` stops
        // waiting after `server.shutdown_grace_secs` (dropping this task and
        // its job tasks) and anything unfinished is requeued at the next
        // start.
        while jobs.join_next().await.is_some() {}
        tracing::info!("worker stopped");
    }

    /// Process every job that is due now and wait for all of them (jobs that
    /// become due meanwhile, such as retries, wait for the next tick).
    pub async fn tick(self: &Arc<Self>, shutdown: &CancellationToken) {
        let due = now();
        let mut jobs = InFlight::new(self.health.clone());
        self.housekeeping(&jobs).await;
        self.fire_schedules(due).await;
        loop {
            self.start_due(&mut jobs, due, shutdown).await;
            if jobs.join_next().await.is_none() {
                break;
            }
        }
        self.record_depth().await;
    }

    /// Expire confirmations and requeue jobs left `running` with no task
    /// working on them (a restart, a crash, a lost task).
    async fn housekeeping(&self, jobs: &InFlight) {
        match self.db.expire_confirmations(now()).await {
            Ok(ids) => {
                for id in ids {
                    tracing::info!(job = id, "confirmation expired");
                }
            }
            Err(e) => tracing::error!(error = %e, "expiring confirmations failed"),
        }
        match self.db.requeue_running(now(), &jobs.ids()).await {
            Ok(n) if n > 0 => tracing::info!(jobs = n, "requeued interrupted jobs"),
            Ok(_) => {}
            Err(e) => tracing::error!(error = %e, "requeueing interrupted jobs failed"),
        }
        // Close MCP sessions nobody has used for a while.
        self.agent.tools.housekeeping().await;
    }

    /// Start jobs that were due at `due` while there are free slots.
    async fn start_due(
        self: &Arc<Self>,
        jobs: &mut InFlight,
        due: i64,
        shutdown: &CancellationToken,
    ) {
        let slots = self.config.agent.worker_concurrency.max(1);
        while jobs.len() < slots && !shutdown.is_cancelled() {
            let claim = self.db.claim_next_job(due, &jobs.ids()).await;
            match &claim {
                Ok(_) => self.health.claim_ok(),
                Err(e) => self.health.claim_failed(crate::db::classify(e)),
            }
            match claim {
                Ok(Some(Claim::Ready(job))) => jobs.spawn(self.clone(), *job),
                Ok(Some(Claim::Quarantined(q))) => self.quarantined(q).await,
                Ok(None) => break,
                Err(e) => {
                    tracing::error!(error = %e, "claiming a job failed");
                    break;
                }
            }
        }
    }

    /// Turn the schedules due at `now` into jobs of the queue (they run like
    /// any other job), or drop the ones missed by too much and say so.
    /// Nothing waits on a timer: the loop wakes for the next one
    /// (`Db::next_due`). A database error leaves them pending for the next
    /// pass. With `[schedule]` off, nothing fires; pending schedules wait.
    async fn fire_schedules(&self, now: i64) {
        if !self.config.schedule.enabled {
            return;
        }
        let due = match self.db.due_schedules(now, 20).await {
            Ok(due) => due,
            Err(e) => {
                tracing::error!(error = %e, "reading due schedules failed");
                return;
            }
        };
        let tz = crate::schedule::zone(&self.config.agent.timezone);
        for s in due {
            let late = now - s.due_at;
            let limit = self.late_limit(&s);
            if late > limit {
                match self.db.drop_schedule(s.id, now).await {
                    Ok(Some(s)) => {
                        tracing::warn!(
                            schedule = s.id,
                            late_secs = late,
                            limit,
                            "dropped a schedule missed by too much"
                        );
                        metrics::counter!("ringmaster_schedules_total", "outcome" => "dropped")
                            .increment(1);
                        if let Err(e) = self
                            .db
                            .audit(
                                s.source_job,
                                None,
                                "schedule_dropped",
                                json!({"schedule": s.id, "kind": s.kind, "due_at": s.due_at, "late_secs": late, "limit_secs": limit}),
                            )
                            .await
                        {
                            tracing::error!(error = %e, "audit write failed");
                        }
                        let what = match s.kind {
                            crate::schedule::Kind::Message => {
                                format!("Missed reminder: \"{}\"", s.text)
                            }
                            crate::schedule::Kind::Request => {
                                format!("Not run: the scheduled request \"{}\"", s.text)
                            }
                        };
                        self.notify(Notification {
                            title: "Ringmaster: missed".into(),
                            body: format!(
                                "{what} was due at {} ({} min ago), while Ringmaster could not \
                                 deliver it, and was dropped as too late.",
                                crate::schedule::clock(s.due_at, now, &tz),
                                late / 60
                            ),
                            kind: Kind::Error,
                        })
                        .await;
                    }
                    Ok(None) => {}
                    Err(e) => {
                        tracing::error!(schedule = s.id, error = %e, "dropping a schedule failed")
                    }
                }
                continue;
            }
            match self.db.fire_schedule(s.id, now).await {
                Ok(Some(job)) => {
                    let outcome = if late > crate::schedule::LATE_AFTER_SECS {
                        "late"
                    } else {
                        "fired"
                    };
                    tracing::info!(
                        schedule = s.id,
                        job,
                        late_secs = late,
                        kind = s.kind.as_str(),
                        "schedule due; queued its job"
                    );
                    metrics::counter!("ringmaster_schedules_total", "outcome" => outcome)
                        .increment(1);
                    if let Err(e) = self
                        .db
                        .audit(
                            Some(job),
                            Some(&format!("ringmaster-schedule-{}", s.id)),
                            "schedule_fired",
                            json!({"schedule": s.id, "kind": s.kind, "due_at": s.due_at, "late_secs": late, "source_job": s.source_job}),
                        )
                        .await
                    {
                        tracing::error!(error = %e, "audit write failed");
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    tracing::error!(schedule = s.id, error = %e, "queueing a due schedule failed")
                }
            }
        }
    }

    /// Queue the briefs (`[[briefs]]`) due at `now`, at most one scheduled
    /// run per brief and local day (`Db::fire_brief`), skip the ones missed
    /// by more than their `max_late_secs`, and turn manual requests
    /// (`ringmaster brief run`) into jobs. The jobs then run like any other.
    /// Nothing waits on a timer: the loop wakes for the next brief
    /// (`next_brief_due`). A database error leaves a brief for the next
    /// pass. `tick` does not call this (tests pass their own time).
    pub async fn fire_briefs(&self, now: i64) {
        let briefs = &self.config.valid_briefs;
        if briefs.is_empty() {
            return;
        }
        let tz = crate::schedule::zone(&self.config.agent.timezone);
        let Ok(ts) = jiff::Timestamp::from_second(now) else {
            return;
        };
        let zoned = ts.to_zoned_datetime(tz.clone());
        for b in briefs.iter().filter(|b| b.enabled) {
            let Some((date, due)) = b.last_due(&zoned) else {
                continue;
            };
            let day = crate::brief::day_key(date);
            match self.db.brief_done(&b.name, &day).await {
                Ok(false) => {}
                Ok(true) => continue,
                Err(e) => {
                    tracing::error!(brief = %b.name, error = %e, "reading brief runs failed");
                    continue;
                }
            }
            let late = now - due;
            if late > b.max_late_secs {
                let note = format!(
                    "missed by {} min (max_late_secs {})",
                    late / 60,
                    b.max_late_secs
                );
                match self.db.skip_brief(&b.name, &day, due, now, &note).await {
                    Ok(true) => {
                        tracing::info!(brief = %b.name, day, late_secs = late, "skipped a brief missed by too much");
                        metrics::counter!("ringmaster_briefs_total", "outcome" => "skipped")
                            .increment(1);
                        self.audit_brief(
                            None,
                            "brief_skipped",
                            json!({"brief": b.name, "day": day, "due_at": due, "late_secs": late, "limit_secs": b.max_late_secs}),
                        )
                        .await;
                    }
                    Ok(false) => {}
                    Err(e) => {
                        tracing::error!(brief = %b.name, error = %e, "recording a skipped brief failed")
                    }
                }
                continue;
            }
            let fired = self
                .db
                .fire_brief(crate::db::NewBriefJob {
                    name: b.name.clone(),
                    day: day.clone(),
                    due_at: due,
                    now,
                    profile: b.profile.clone(),
                    prompt: b.prompt.clone(),
                })
                .await;
            match fired {
                Ok(crate::db::BriefFired::Queued(job)) => {
                    tracing::info!(brief = %b.name, job, day, late_secs = late, "brief due; queued its job");
                    metrics::counter!("ringmaster_briefs_total", "outcome" => "queued")
                        .increment(1);
                    self.audit_brief(
                        Some(job),
                        "brief_queued",
                        json!({"brief": b.name, "day": day, "due_at": due, "late_secs": late, "manual": false}),
                    )
                    .await;
                }
                Ok(crate::db::BriefFired::AlreadyDone) => {}
                Err(e) => tracing::error!(brief = %b.name, error = %e, "queueing a brief failed"),
            }
        }
        self.run_requested_briefs(now).await;
    }

    /// Manual runs asked for with `ringmaster brief run`: queued if this
    /// service knows the brief, refused if not, expired if asked for longer
    /// ago than its `max_late_secs`.
    async fn run_requested_briefs(&self, now: i64) {
        let requested = match self.db.requested_briefs(10).await {
            Ok(r) => r,
            Err(e) => {
                tracing::error!(error = %e, "reading requested briefs failed");
                return;
            }
        };
        for r in requested {
            let Some(b) = self.config.brief(&r.name) else {
                self.refuse_brief(
                    &r,
                    "refused",
                    "the running service has no usable brief of that name".into(),
                    now,
                )
                .await;
                continue;
            };
            if now - r.created_at > b.max_late_secs {
                self.refuse_brief(
                    &r,
                    "expired",
                    format!("asked for more than {} s ago", b.max_late_secs),
                    now,
                )
                .await;
                continue;
            }
            let queued = self
                .db
                .queue_requested_brief(
                    r.id,
                    crate::db::NewBriefJob {
                        name: b.name.clone(),
                        day: r.day.clone(),
                        due_at: now,
                        now,
                        profile: b.profile.clone(),
                        prompt: b.prompt.clone(),
                    },
                )
                .await;
            match queued {
                Ok(Some(job)) => {
                    tracing::info!(brief = %b.name, job, "brief asked for by hand; queued its job");
                    metrics::counter!("ringmaster_briefs_total", "outcome" => "manual")
                        .increment(1);
                    self.audit_brief(
                        Some(job),
                        "brief_queued",
                        json!({"brief": b.name, "day": r.day, "due_at": now, "late_secs": 0, "manual": true}),
                    )
                    .await;
                }
                Ok(None) => {}
                Err(e) => {
                    tracing::error!(brief = %b.name, error = %e, "queueing a requested brief failed")
                }
            }
        }
    }

    /// End a manual brief request without running it, and say why.
    async fn refuse_brief(
        &self,
        r: &crate::db::BriefRun,
        status: &'static str,
        note: String,
        now: i64,
    ) {
        tracing::warn!(brief = %r.name, run = r.id, status, %note, "brief request not run");
        metrics::counter!("ringmaster_briefs_total", "outcome" => status).increment(1);
        match self.db.close_brief_request(r.id, status, &note, now).await {
            Ok(_) => {
                self.audit_brief(
                    None,
                    "brief_refused",
                    json!({"brief": r.name, "run": r.id, "status": status, "reason": note}),
                )
                .await
            }
            Err(e) => tracing::error!(error = %e, "closing a brief request failed"),
        }
    }

    /// The next time a brief is due, for the loop's wake-up.
    fn next_brief_due(&self, now: i64) -> Option<i64> {
        let tz = crate::schedule::zone(&self.config.agent.timezone);
        let zoned = jiff::Timestamp::from_second(now)
            .ok()?
            .to_zoned_datetime(tz);
        self.config
            .valid_briefs
            .iter()
            .filter(|b| b.enabled)
            .filter_map(|b| b.next_due(&zoned))
            .min()
    }

    async fn audit_brief(&self, job: Option<i64>, kind: &str, detail: serde_json::Value) {
        if let Err(e) = self.db.audit(job, None, kind, detail).await {
            tracing::error!(error = %e, "audit write failed");
        }
    }

    /// How late a schedule may still be delivered: `schedule.max_late_secs`,
    /// and for a request also its profile's max age (it would not be
    /// started any later).
    fn late_limit(&self, s: &crate::db::Schedule) -> i64 {
        let limit = self.config.schedule.max_late_secs as i64;
        match s.kind {
            crate::schedule::Kind::Message => limit,
            crate::schedule::Kind::Request => {
                let max_age =
                    self.config
                        .profiles
                        .get(&s.profile)
                        .and_then(|p| p.job_max_age_secs)
                        .unwrap_or(self.config.agent.job_max_age_secs) as i64;
                limit.min(max_age)
            }
        }
    }

    async fn record_depth(&self) {
        if let Ok(depth) = self.db.queue_depth().await {
            metrics::gauge!("ringmaster_queue_depth").set(depth as f64);
        }
    }

    /// Tell the user about a job that could not be loaded, with whatever is
    /// left of what they said, so the request is not silently lost.
    async fn quarantined(&self, q: Quarantined) {
        tracing::error!(job = q.id, delivery = ?q.delivery_id, error = %q.error, "quarantined a job that could not be loaded");
        metrics::counter!("ringmaster_jobs_total", "outcome" => "quarantined").increment(1);
        self.health.record_outcome(q.id, "quarantined", now());
        let said = q
            .heard
            .as_deref()
            .map(|t| format!(" You said: \"{}\"", crate::agent::truncate(t.trim(), 500)))
            .unwrap_or_default();
        self.notify(Notification {
            title: "Ringmaster: failed".into(),
            body: format!(
                "A queued request could not be read, so it was not run ({}).{said}",
                short(&q.error)
            ),
            kind: Kind::Error,
        })
        .await;
    }

    #[tracing::instrument(skip_all, fields(job = job.id, delivery = %job.delivery_id, profile = %job.profile))]
    async fn handle(&self, job: Job) {
        let started = std::time::Instant::now();
        let mut to_speak = None;
        // A panic fails this job only; the worker and the other jobs go on.
        let outcome = match AssertUnwindSafe(self.attempt(&job, &mut to_speak))
            .catch_unwind()
            .await
        {
            Ok(outcome) => outcome,
            Err(panic) => {
                let msg = panic_message(panic.as_ref());
                tracing::error!(error = %msg, "job handling panicked");
                self.fail(&job, &format!("internal error: {msg}")).await;
                "panicked"
            }
        };
        // A follow-up waiting for its conversation, or a relay waiting for
        // replies, comes back in a moment; its polls are not job outcomes.
        // A relay's replies passed on this time are still spoken.
        if outcome == "waiting" {
            if let Some(reply) = to_speak
                && let Err(panic) = AssertUnwindSafe(self.speak(&job, reply))
                    .catch_unwind()
                    .await
            {
                let msg = panic_message(panic.as_ref());
                tracing::error!(error = %msg, "speaking the reply panicked");
            }
            return;
        }
        metrics::counter!("ringmaster_jobs_total", "outcome" => outcome).increment(1);
        self.health.record_outcome(job.id, outcome, now());
        metrics::histogram!("ringmaster_job_step_seconds").record(started.elapsed().as_secs_f64());
        // After the job is finished and the ntfy reply sent; outside the
        // attempt deadline (a slow speaker never makes a done job retry),
        // bounded by `reply.speech.timeout_secs`.
        if let Some(reply) = to_speak.filter(|_| matches!(outcome, "done" | "relayed"))
            && let Err(panic) = AssertUnwindSafe(self.speak(&job, reply))
                .catch_unwind()
                .await
        {
            let msg = panic_message(panic.as_ref());
            tracing::error!(error = %msg, "speaking the reply panicked");
        }
    }

    /// Say a final reply through Home Assistant, if `[reply.speech]` says
    /// so. Never fails the job; problems are logged and audited.
    async fn speak(&self, job: &Job, reply: ToSpeak) {
        if !self.config.reply.speech.enabled {
            return;
        }
        // Defence in depth, as for notifications: never a code word.
        let text = self.agent.codes().scrub(&reply.text);
        let spoken = crate::speech::speak(
            &self.config,
            self.agent.tools.as_ref(),
            crate::speech::Reply {
                profile: &reply.profile,
                text: &text,
                origin: Self::origin(job),
                now: now(),
            },
        )
        .await;
        let outcome = spoken.outcome();
        metrics::counter!("ringmaster_spoken_replies_total", "outcome" => outcome).increment(1);
        let detail = match &spoken {
            Spoken::Spoken { chars, shortened } => {
                tracing::info!(chars, shortened, "spoke the reply");
                json!({"outcome": outcome, "chars": chars, "shortened": shortened})
            }
            Spoken::Skipped(reason) => {
                tracing::debug!(reason, "reply not spoken");
                // Rules that never apply to this profile are not worth a
                // row per job.
                if *reason == "profile" {
                    return;
                }
                json!({"outcome": outcome, "reason": reason})
            }
            Spoken::Failed(reason, error) => {
                tracing::warn!(reason, error = %error, "could not speak the reply; it was sent to ntfy only");
                json!({"outcome": outcome, "reason": reason, "error": error})
            }
        };
        self.audit(job, "reply_spoken", detail).await;
    }

    /// One processing attempt, bounded by `agent.attempt_timeout_secs`. A
    /// hung attempt (a provider or MCP server that never answers) counts as
    /// a transient failure: back off and retry, until the job's max age.
    async fn attempt(&self, job: &Job, to_speak: &mut Option<ToSpeak>) -> &'static str {
        let limit = Duration::from_secs(self.config.agent.attempt_timeout_secs);
        // `process` may switch the job to another profile (a keyword);
        // retries and failures then go by that one.
        let mut job = job.clone();
        let result = tokio::time::timeout(limit, self.process(&mut job, to_speak))
            .await
            .unwrap_or_else(|_| {
                Err(JobError::Transient(format!(
                    "no result within {}s (agent.attempt_timeout_secs)",
                    limit.as_secs()
                )))
            });
        match result {
            Ok(label) => label,
            Err(JobError::Transient(e)) => self.retry_later(&job, e).await,
            Err(JobError::Permanent(e)) => {
                tracing::warn!(error = %e, "job failed");
                self.fail(&job, &e).await;
                "failed"
            }
        }
    }

    pub(crate) fn max_age(&self, job: &Job) -> i64 {
        let max_age = self
            .config
            .profiles
            .get(&job.profile)
            .and_then(|p| p.job_max_age_secs)
            .unwrap_or(self.config.agent.job_max_age_secs) as i64;
        // A brief's job is started, and retried, until `max_late_secs` after
        // its time (the limit it was queued under), not later: a stale
        // morning brief is worth nothing.
        match job.brief.as_ref().and_then(|b| self.config.brief(&b.name)) {
            Some(b) => b.max_late_secs,
            None => max_age,
        }
    }

    /// The longest max age a job not yet routed by keyword may turn out to
    /// have: its own profile's, or that of any profile whose keywords may
    /// act on its gesture.
    fn max_age_before_routing(&self, job: &Job) -> i64 {
        let own = self.max_age(job);
        if job.schedule.is_some() || job.brief.is_some() {
            return own;
        }
        let agent = self.config.agent.job_max_age_secs;
        self.config
            .profiles
            .values()
            .filter(|p| !p.keywords.is_empty() && p.keyword_gestures.contains(&job.trigger))
            .map(|p| p.job_max_age_secs.unwrap_or(agent) as i64)
            .fold(own, i64::max)
    }

    fn resume_grace(&self) -> i64 {
        let a = &self.config.agent;
        a.retry_max_secs.saturating_add(a.confirmation_ttl_secs) as i64
    }

    /// When the recording was made (or received, if earlier is unknown).
    fn origin(job: &Job) -> i64 {
        job.origin()
    }

    /// Until when a follow-up may wait for its conversation's latest job:
    /// long enough for that job's attempt, never so long that the
    /// follow-up itself gets too old to run.
    fn follow_up_wait_until(&self, job: &Job) -> i64 {
        let a = &self.config.agent;
        let wait = a
            .follow_up
            .window_secs
            .saturating_add(a.attempt_timeout_secs) as i64;
        let max_age = self.max_age(job);
        Self::origin(job) + wait.min((max_age - 60).max(max_age / 2))
    }

    async fn process(
        &self,
        job: &mut Job,
        to_speak: &mut Option<ToSpeak>,
    ) -> Result<&'static str, JobError> {
        // A reminder is delivered, not run: no model, no tools.
        if let Some(s) = job
            .schedule
            .as_ref()
            .filter(|s| s.kind == crate::schedule::Kind::Message)
        {
            let tz = crate::schedule::zone(&self.config.agent.timezone);
            let late = now() - s.due_at;
            let body = if late > crate::schedule::LATE_AFTER_SECS {
                format!(
                    "Late (due {}): {}",
                    crate::schedule::clock(s.due_at, now(), &tz),
                    s.text
                )
            } else {
                s.text.clone()
            };
            self.finish(job, JobStatus::Done, &body, Kind::Result).await;
            // Spoken under the scheduling job's profile, by the usual
            // `[reply.speech]` rules (a late one is past `max_delay_secs`).
            *to_speak = Some(ToSpeak {
                profile: job.profile.clone(),
                text: s.text.clone(),
            });
            return Ok("done");
        }
        // A relay that has started (asked for approval, posted, watching
        // the thread) goes on from where it was; its own limits apply.
        if let Some(state) = job.relay.clone() {
            return self.relay_resume(job, state, to_speak).await;
        }
        let age = now() - Self::origin(job);
        // Before the transcript, a keyword may still switch the job to a
        // profile that may run later; checked again once it is routed.
        let max_age = match &job.agent_state {
            None => self.max_age_before_routing(job),
            Some(_) => self.max_age(job),
        };
        match &job.agent_state {
            None if age > max_age => {
                // Never transcribed, but the phone heard a code: the
                // recording goes now rather than at the retention sweep.
                if job.phone_code.as_ref().is_some_and(|p| p.contains_code()) {
                    let auth = CodeAuth {
                        contains_code: true,
                        ..CodeAuth::default()
                    };
                    self.delete_code_audio(job, Some(&auth)).await;
                }
                return Err(JobError::Permanent(
                    "too old to run safely; not attempted".into(),
                ));
            }
            // Started jobs also come back after a restart or a lost task, not
            // only through `retry_later` (which stops at the max age). The
            // last scheduled retry, or the answer to a confirmation asked on
            // it, lands within `retry_max_secs + confirmation_ttl_secs` of
            // the max age; past that (a job that keeps crashing the service,
            // a long outage) a half-done request is stopped, not resumed.
            // An answer that was already given is still delivered.
            Some(state) if state.final_text.is_none() && age > max_age + self.resume_grace() => {
                return Err(JobError::Permanent(format!(
                    "too old to resume safely; stopped after {} attempts",
                    job.attempts
                )));
            }
            _ => {}
        }

        let (text, source, code_auth) = match (&job.transcript, &job.transcript_source) {
            (Some(t), Some(s)) => (t.clone(), s.clone(), job.code_auth.clone()),
            _ => self.transcribe(job).await?,
        };
        self.delete_code_audio(job, code_auth.as_ref()).await;

        if text.trim().is_empty() {
            self.finish(
                job,
                JobStatus::Done,
                "I didn't catch anything in that recording.",
                Kind::Info,
            )
            .await;
            return Ok("empty");
        }

        // A keyword may switch a new job to another profile; its max age
        // then applies (`job_max_age_secs` of the profile that runs it).
        self.route_by_keyword(job, &text).await?;
        if job.agent_state.is_none() && age > self.max_age(job) {
            return Err(JobError::Permanent(
                "too old to run safely; not attempted".into(),
            ));
        }
        let job: &Job = job;

        // A relay profile forwards the transcript instead of running the
        // agent (`src/relay/`); it never continues an agent conversation.
        if self.relays.get(&job.profile).is_some() {
            return self.relay_start(job, &text).await;
        }

        let req = Request {
            transcript: &text,
            transcript_source: &source,
            code_auth: code_auth.as_ref(),
        };
        // A recording soon after a reply may continue that conversation;
        // it waits (without taking a slot) while the conversation's latest
        // job is still running.
        let continued;
        let job = match self
            .agent
            .follow_up(job, &req, self.follow_up_wait_until(job))
            .await
        {
            FollowUp::New => job,
            FollowUp::Continued(j) => {
                continued = j;
                &*continued
            }
            FollowUp::Wait => {
                if let Err(e) = self.db.defer(job.id, now() + FOLLOW_UP_POLL_SECS).await {
                    // Left `running`: the next sweep requeues it.
                    tracing::error!(error = %e, "could not put a waiting follow-up back in the queue");
                }
                return Ok("waiting");
            }
        };
        match self.agent.run(job, &req).await {
            Ok((AgentOutcome::Final(reply), spoken)) => {
                let reply = self.late_note(job, reply);
                self.finish(job, JobStatus::Done, &reply, Kind::Result)
                    .await;
                *to_speak = spoken.map(|text| ToSpeak {
                    profile: job.profile.clone(),
                    text,
                });
                Ok("done")
            }
            Ok((AgentOutcome::AwaitingConfirmation, _)) => Ok("awaiting_confirmation"),
            Ok((AgentOutcome::Refused(msg), _)) => {
                self.finish(job, JobStatus::Failed, &msg, Kind::Error).await;
                Ok("refused")
            }
            Ok((AgentOutcome::GaveUp(msg), _)) => {
                self.finish(job, JobStatus::Failed, &msg, Kind::Error).await;
                Ok("gave_up")
            }
            Err(AgentError::Transient(e)) => Err(JobError::Transient(e)),
            Err(AgentError::Permanent(e)) => Err(JobError::Permanent(e)),
        }
    }

    /// Choose the profile by a spoken keyword (`src/keywords.rs`): a job
    /// with no conversation yet, recorded by the user (not a schedule or a
    /// brief), switches to the profile a keyword in its transcript chooses,
    /// if that profile's `keyword_gestures` list the job's gesture. Saved
    /// with the job (`jobs.profile`, `jobs.profile_keyword`) so retries,
    /// audits, the capture guarantee and the reply all go by it.
    async fn route_by_keyword(&self, job: &mut Job, text: &str) -> Result<(), JobError> {
        if job.agent_state.is_some() || job.schedule.is_some() || job.brief.is_some() {
            return Ok(());
        }
        let Some(route) = self.config.keyword_route(&job.trigger, text) else {
            return Ok(());
        };
        if route.profile == job.profile {
            if job.keyword.is_none() {
                tracing::info!(
                    profile = route.profile,
                    keyword = route.keyword,
                    gesture = %job.trigger,
                    "keyword kept the gesture's profile"
                );
            }
            return Ok(());
        }
        let from = job.profile.clone();
        let switched = self
            .db
            .route_by_keyword(job.id, route.profile.to_string(), route.keyword.to_string())
            .await
            .map_err(|e| JobError::Transient(e.to_string()))?;
        if !switched {
            return Ok(());
        }
        tracing::info!(
            from = %from,
            profile = route.profile,
            keyword = route.keyword,
            gesture = %job.trigger,
            "keyword chose the profile"
        );
        metrics::counter!("ringmaster_keyword_routes_total", "profile" => route.profile.to_string())
            .increment(1);
        job.profile = route.profile.to_string();
        job.keyword = Some(route.keyword.to_string());
        self.audit(
            job,
            "profile_keyword",
            json!({
                "from": from,
                "profile": route.profile,
                "keyword": route.keyword,
                "gesture": job.trigger,
            }),
        )
        .await;
        Ok(())
    }

    /// A scheduled request that started late (queued more than
    /// [`crate::schedule::LATE_AFTER_SECS`] after it was due) says so.
    fn late_note(&self, job: &Job, reply: String) -> String {
        match &job.schedule {
            Some(s)
                if s.kind == crate::schedule::Kind::Request
                    && job.created_at - s.due_at > crate::schedule::LATE_AFTER_SECS =>
            {
                let tz = crate::schedule::zone(&self.config.agent.timezone);
                format!(
                    "Late (due {}): {reply}",
                    crate::schedule::clock(s.due_at, now(), &tz)
                )
            }
            _ => reply,
        }
    }

    async fn transcribe(&self, job: &Job) -> Result<(String, String, Option<CodeAuth>), JobError> {
        let wav = match &job.audio_path {
            None => None,
            Some(p) => self.decode(job, &self.data_dir.join(p)).await?,
        };
        match self
            .transcriber
            .transcribe(wav.as_deref(), job.phone_transcription.as_deref())
            .await
        {
            Ok(t) if self.agent.codes().enabled() => self.check_codes(job, t).await,
            Ok(t) => {
                self.audit(
                    job,
                    "transcript",
                    json!({"source": t.source, "text": t.text}),
                )
                .await;
                self.db
                    .save_transcript(job.id, t.text.clone(), t.source.to_string())
                    .await
                    .map_err(|e| JobError::Transient(e.to_string()))?;
                Ok((t.text, t.source.to_string(), None))
            }
            Err(SttError::Transient(e)) => Err(JobError::Transient(e)),
            Err(SttError::Permanent(e)) => Err(JobError::Permanent(e)),
        }
    }

    /// Check the transcripts for authorisation codes before the transcript
    /// goes anywhere: whisper's here, the phone's (already stripped) at the
    /// webhook. A code counts if either transcript has it. The transcript
    /// is saved with the code replaced by a marker, together with "may use
    /// code X until T" and any wrong codes (one transaction).
    async fn check_codes(
        &self,
        job: &Job,
        t: crate::stt::Transcript,
    ) -> Result<(String, String, Option<CodeAuth>), JobError> {
        let codes = self.agent.codes();
        let transient = |e: anyhow::Error| JobError::Transient(e.to_string());
        let whisper = (t.source != "phone").then(|| codes.scan(&t.text));
        let phone = job.phone_code.clone().unwrap_or_default();
        let mut scans = vec![&phone];
        if let Some(w) = &whisper {
            scans.push(&w.summary);
        }
        let now = now();
        let locked = self
            .db
            .active_lockout(now)
            .await
            .map_err(transient)?
            .is_some();
        let d = authcode::decide(&scans, locked, Self::origin(job), codes.valid_for_secs);
        let heard = whisper.as_ref().map(|w| w.summary.clone());
        let text = authcode::set_marker(&whisper.map(|w| w.text).unwrap_or(t.text), d.marker);
        self.audit(job, "transcript", json!({"source": t.source, "text": text}))
            .await;
        if d.auth.contains_code {
            // Names and counts only, never the words.
            self.audit(
                job,
                "auth_code",
                json!({
                    "status": d.auth.status,
                    "authorised": d.auth.until,
                    "failures": d.failures,
                    "locked_out": locked,
                    "whisper": heard,
                    "phone": job.phone_code,
                }),
            )
            .await;
        }
        let rule = LockoutRule {
            max_failures: codes.max_failures,
            window_secs: codes.failure_window_secs,
            lockout_secs: codes.lockout_secs,
        };
        let started = self
            .db
            .save_transcript_with_codes(
                job.id,
                text.clone(),
                t.source.to_string(),
                d.auth.clone(),
                d.failures,
                now,
                rule,
            )
            .await
            .map_err(transient)?;
        if d.failures > 0 {
            metrics::counter!("ringmaster_auth_code_failures_total").increment(d.failures.into());
        }
        if let Some(l) = started {
            tracing::warn!(
                failures = l.failures,
                until = l.until,
                "too many wrong authorisation codes; code actions are locked out"
            );
            metrics::counter!("ringmaster_auth_code_lockouts_total").increment(1);
            self.audit(
                job,
                "auth_code_lockout",
                json!({"since": l.since, "until": l.until, "failures": l.failures}),
            )
            .await;
        }
        Ok((text, t.source.to_string(), Some(d.auth)))
    }

    /// A recording that held an authorisation code is deleted as soon as it
    /// is transcribed, whatever `retention.audio_days` says: the audio
    /// cannot be redacted.
    async fn delete_code_audio(&self, job: &Job, auth: Option<&CodeAuth>) {
        let (Some(auth), Some(path)) = (auth, &job.audio_path) else {
            return;
        };
        if !auth.contains_code {
            return;
        }
        let deleted = match tokio::fs::remove_file(self.data_dir.join(path)).await {
            Ok(()) => true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
            Err(e) => {
                tracing::error!(error = %e, "could not delete a recording holding an authorisation code");
                self.audit(job, "audio_delete_failed", json!({"error": e.to_string()}))
                    .await;
                false
            }
        };
        if deleted {
            if let Err(e) = self.db.clear_audio(&job.delivery_id).await {
                tracing::warn!(error = %e, "could not clear the deleted recording's path");
            }
            tracing::info!("deleted a recording holding an authorisation code");
            self.audit(
                job,
                "audio_deleted",
                json!({"reason": "contained an authorisation code"}),
            )
            .await;
        }
    }

    /// The recording as a WAV, or `None` to go on with the phone's
    /// transcription (missing, oversized or undecodable file, a decoder
    /// that ran out of time or panicked). With every decoder still stuck on
    /// earlier recordings and no phone transcription to use, the job waits
    /// for a later attempt instead.
    async fn decode(&self, job: &Job, path: &std::path::Path) -> Result<Option<Vec<u8>>, JobError> {
        let too_big = match tokio::fs::metadata(path).await {
            Ok(m) => m.len() > self.decoder.max_bytes(),
            Err(e) => {
                self.audit(job, "audio_missing", json!({"error": e.to_string()}))
                    .await;
                return Ok(None);
            }
        };
        let decoded = if too_big {
            Decoded::Failed(format!(
                "recording is over stt.max_audio_bytes ({})",
                self.decoder.max_bytes()
            ))
        } else {
            match tokio::fs::read(path).await {
                Ok(bytes) => self.decoder.decode(bytes).await,
                Err(e) => {
                    self.audit(job, "audio_missing", json!({"error": e.to_string()}))
                        .await;
                    return Ok(None);
                }
            }
        };
        match decoded {
            Decoded::Wav(wav, secs) => {
                tracing::debug!(secs, "decoded recording");
                Ok(Some(wav))
            }
            // As for any undecodable recording (a panic included), fall
            // back to the phone's transcription rather than retrying.
            Decoded::Failed(error) => {
                tracing::warn!(error = %error, "could not decode recording");
                self.audit(job, "audio_decode_failed", json!({"error": error}))
                    .await;
                Ok(None)
            }
            Decoded::Busy => {
                let error = "every audio decoder is busy (stuck on an earlier recording?)";
                tracing::warn!(error, "recording not decoded");
                self.audit(job, "audio_decode_failed", json!({"error": error}))
                    .await;
                let usable = self.config.stt.use_phone_transcription
                    && job
                        .phone_transcription
                        .as_deref()
                        .is_some_and(|t| !t.trim().is_empty());
                if usable {
                    Ok(None)
                } else {
                    Err(JobError::Transient(error.into()))
                }
            }
        }
    }

    async fn retry_later(&self, job: &Job, error: String) -> &'static str {
        let age = now() - Self::origin(job);
        let max_age = self.max_age(job);
        if age >= max_age {
            let msg = format!("gave up after {} attempts: {error}", job.attempts);
            tracing::warn!(error = %msg, "job expired");
            self.fail(job, &msg).await;
            return "expired";
        }
        let cfg = &self.config.agent;
        let exp = (job.attempts.max(1) - 1).min(16) as u32;
        let delay = cfg
            .retry_base_secs
            .saturating_mul(2u64.saturating_pow(exp))
            .min(cfg.retry_max_secs)
            .max(1) as i64;
        let next = now() + delay;
        tracing::info!(error = %error, delay, "job delayed; will retry");
        self.audit(
            job,
            "retry_scheduled",
            json!({"error": error, "delay_secs": delay}),
        )
        .await;
        if let Err(e) = self.db.reschedule(job.id, next, error.clone()).await {
            tracing::error!(error = %e, "rescheduling failed");
        }
        if cfg.notify_on_retry && !job.retry_notified {
            let remaining = (max_age - age).max(0) / 60;
            self.notify(Notification {
                title: "Ringmaster: delayed".into(),
                body: format!("Couldn't process that yet ({}). I'll keep trying for about {remaining} more minutes.", short(&error)),
                kind: Kind::Error,
            })
            .await;
            let _ = self.db.mark_retry_notified(job.id).await;
        }
        "retry"
    }

    async fn fail(&self, job: &Job, error: &str) {
        let _ = self
            .db
            .finish_job(job.id, JobStatus::Failed, None, Some(error.to_string()))
            .await;
        self.audit(job, "job_failed", json!({"error": error})).await;
        // `job` may be the row as claimed; the transcript, the profile (a
        // keyword, a follow-up) and, for the capture guarantee, what was
        // saved may have changed since, in this attempt.
        let saved = self.db.get_job(job.id).await.ok().flatten();
        let profile = saved.as_ref().map_or(&job.profile, |j| &j.profile);
        let keyword = saved
            .as_ref()
            .and_then(|j| j.keyword.as_deref())
            .or(job.keyword.as_deref());
        let guaranteed = self
            .config
            .profiles
            .get(profile)
            .is_some_and(|p| p.require.is_some());
        // A relay that never got its message out: as the capture
        // guarantee, every word, so nothing is lost.
        let unsent = self
            .config
            .profiles
            .get(profile)
            .is_some_and(|p| p.is_relay())
            && saved
                .as_ref()
                .and_then(|j| j.relay.as_ref())
                .is_none_or(|r| r.post.is_none());
        let routed = keyword_note(profile, keyword);
        let said = job
            .transcript
            .as_deref()
            .or_else(|| saved.as_ref().and_then(|j| j.transcript.as_deref()))
            .or(job.phone_transcription.as_deref());
        let captured = saved
            .as_ref()
            .and_then(|j| j.agent_state.as_ref())
            .and_then(|s| s.capture.as_ref())
            .is_some_and(|c| c.is_saved());
        if unsent {
            let said = said
                .and_then(crate::relay::transcript_text)
                .map(|t| format!("\n\nYou said: \"{t}\""))
                .unwrap_or_default();
            metrics::counter!("ringmaster_relay_posts_total", "profile" => profile.clone(), "outcome" => "failed")
                .increment(1);
            self.notify(Notification {
                title: "Ringmaster: not sent".into(),
                body: format!(
                    "Not sent to Slack: {}.{said}{routed}",
                    crate::agent::truncate(error.trim().trim_end_matches('.'), 400)
                ),
                kind: Kind::Error,
            })
            .await;
            return;
        }
        if guaranteed && !captured {
            // The capture guarantee: say plainly that nothing was saved,
            // with every word the user said, so it can be recovered.
            let said = said
                .map(|t| format!("\n\nYou said: \"{}\"", t.trim()))
                .unwrap_or_default();
            self.notify(Notification {
                title: "Ringmaster: not saved".into(),
                body: format!(
                    "Not saved: {}.{said}{routed}",
                    crate::agent::truncate(error.trim().trim_end_matches('.'), 400)
                ),
                kind: Kind::Error,
            })
            .await;
            return;
        }
        let heard = said
            .map(|t| format!(" (\"{}\")", short(t)))
            .unwrap_or_default();
        self.notify(Notification {
            title: "Ringmaster: failed".into(),
            body: format!("That request{heard} failed: {}{routed}", short(error)),
            kind: Kind::Error,
        })
        .await;
    }

    pub(crate) async fn finish(&self, job: &Job, status: JobStatus, text: &str, kind: Kind) {
        if let Err(e) = self
            .db
            .finish_job(job.id, status, Some(text.to_string()), None)
            .await
        {
            tracing::error!(error = %e, "storing the job result failed");
        }
        self.audit(
            job,
            "job_finished",
            json!({"status": status.as_str(), "text": text}),
        )
        .await;
        let title = match (&kind, job.schedule.as_ref().map(|s| s.kind), &job.brief) {
            (Kind::Error, ..) => "Ringmaster: problem".to_string(),
            (_, Some(crate::schedule::Kind::Message), _) => "Ringmaster: reminder".into(),
            (_, Some(crate::schedule::Kind::Request), _) => "Ringmaster: scheduled".into(),
            (_, None, Some(b)) => format!("Ringmaster brief: {}", b.name),
            _ => "Ringmaster".into(),
        };
        self.notify(Notification {
            title,
            body: format!(
                "{text}{}",
                keyword_note(&job.profile, job.keyword.as_deref())
            ),
            kind,
        })
        .await;
    }

    pub(crate) async fn notify(&self, mut n: Notification) {
        // Defence in depth: notifications never carry code words.
        let codes = self.agent.codes();
        n.title = codes.scrub(&n.title);
        n.body = codes.scrub(&n.body);
        if let Err(e) = self.notifier.send(&n).await {
            tracing::error!(error = %e, "notification failed");
        }
    }

    pub(crate) async fn audit(&self, job: &Job, kind: &str, detail: serde_json::Value) {
        if let Err(e) = self
            .db
            .audit(Some(job.id), Some(&job.delivery_id), kind, detail)
            .await
        {
            tracing::error!(error = %e, "audit write failed");
        }
    }

    /// Delete recordings past the retention period.
    pub async fn retention(&self) {
        let days = self.config.retention.audio_days;
        if days == 0 {
            return;
        }
        let cutoff = now() - i64::from(days) * 86_400;
        match self.db.take_expired_audio(cutoff).await {
            Ok(paths) => {
                for p in paths {
                    let full = self.data_dir.join(&p);
                    match tokio::fs::remove_file(&full).await {
                        Ok(()) => tracing::info!(path = %p, "deleted expired recording"),
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Err(e) => {
                            tracing::warn!(path = %p, error = %e, "could not delete recording")
                        }
                    }
                }
            }
            Err(e) => tracing::error!(error = %e, "retention sweep failed"),
        }
    }
}

fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic".into())
}

/// Ringmaster's note at the end of a notification when a keyword chose
/// the profile, so a wrong route is obvious.
pub(crate) fn keyword_note(profile: &str, keyword: Option<&str>) -> String {
    match keyword {
        Some(k) => format!("\n\n(Ran as {profile}: you said \"{k}\".)"),
        None => String::new(),
    }
}

fn short(s: &str) -> String {
    crate::agent::truncate(s.trim(), 160)
}

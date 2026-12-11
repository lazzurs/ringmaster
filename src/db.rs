//! SQLite persistence: deliveries (dedupe), the durable job queue,
//! confirmations and the audit log.
//!
//! One connection behind a mutex, used from `spawn_blocking`. Ringmaster sees a
//! handful of requests a day, so there is nothing to gain from a pool.
//!
//! The mutex is taken asynchronously *before* a blocking thread is used, so a
//! statement that never returns (a hung disk) ties up one blocking thread,
//! not one per caller; the callers wait in async code, where they can time
//! out. Every statement's outcome is classified into [`DbStatus`], which the
//! watchdog, `/healthz` and the webhook read.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde_json::Value;

use crate::agent::AgentState;
use crate::schedule::Kind as ScheduleKind;

const SCHEMA_VERSION: i64 = 7;

const MIGRATION_1: &str = r#"
CREATE TABLE deliveries (
    delivery_id         TEXT PRIMARY KEY,
    received_at         INTEGER NOT NULL,
    trigger             TEXT NOT NULL,
    is_test             INTEGER NOT NULL,
    recorded_at_ms      INTEGER,
    client              TEXT,
    audio_path          TEXT,
    audio_bytes         INTEGER,
    phone_transcription TEXT,
    profile             TEXT,
    outcome             TEXT NOT NULL
);
CREATE INDEX deliveries_received ON deliveries(received_at);

CREATE TABLE jobs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    delivery_id       TEXT NOT NULL UNIQUE REFERENCES deliveries(delivery_id),
    profile           TEXT NOT NULL,
    status            TEXT NOT NULL,
    attempts          INTEGER NOT NULL DEFAULT 0,
    next_attempt_at   INTEGER NOT NULL,
    created_at        INTEGER NOT NULL,
    updated_at        INTEGER NOT NULL,
    transcript        TEXT,
    transcript_source TEXT,
    agent_state       TEXT,
    result_text       TEXT,
    last_error        TEXT,
    retry_notified    INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX jobs_ready ON jobs(status, next_attempt_at);

CREATE TABLE confirmations (
    token_hash  TEXT PRIMARY KEY,
    job_id      INTEGER NOT NULL REFERENCES jobs(id),
    summary     TEXT NOT NULL,
    created_at  INTEGER NOT NULL,
    expires_at  INTEGER NOT NULL,
    decision    TEXT,
    decided_at  INTEGER
);
CREATE INDEX confirmations_job ON confirmations(job_id);

CREATE TABLE audit (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          INTEGER NOT NULL,
    job_id      INTEGER,
    delivery_id TEXT,
    kind        TEXT NOT NULL,
    detail      TEXT NOT NULL
);
CREATE INDEX audit_job ON audit(job_id);
"#;

/// Spoken authorisation codes: the phone transcription's code scan, the
/// job's "authorised for code X until T", wrong codes and lockouts. Never
/// a code. One transaction, the version bump included, so a crash cannot
/// leave it half applied.
const MIGRATION_2: &str = r#"
BEGIN;
ALTER TABLE deliveries ADD COLUMN phone_code TEXT;
ALTER TABLE jobs ADD COLUMN code_auth TEXT;
CREATE TABLE auth_code_failures (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      INTEGER NOT NULL,
    job_id  INTEGER
);
CREATE INDEX auth_code_failures_ts ON auth_code_failures(ts);
CREATE TABLE auth_code_lockouts (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    since     INTEGER NOT NULL,
    until     INTEGER NOT NULL,
    failures  INTEGER NOT NULL
);
PRAGMA user_version = 2;
COMMIT;
"#;

/// Follow-ups (`[agent.follow_up]`): when a job replied and until when a
/// recording continues its conversation (Unix milliseconds), which
/// conversation a job belongs to (the id of its first job) and the job it
/// continued. One transaction, the version bump included.
const MIGRATION_3: &str = r#"
BEGIN;
ALTER TABLE jobs ADD COLUMN replied_at_ms INTEGER;
ALTER TABLE jobs ADD COLUMN follow_up_until_ms INTEGER;
ALTER TABLE jobs ADD COLUMN conversation INTEGER;
ALTER TABLE jobs ADD COLUMN follows INTEGER;
CREATE INDEX jobs_replied ON jobs(replied_at_ms);
CREATE INDEX jobs_conversation ON jobs(conversation);
CREATE INDEX jobs_follows ON jobs(follows);
PRAGMA user_version = 3;
COMMIT;
"#;

/// Schedules (`[schedule]`, `src/schedule.rs`): reminders and requests
/// for later, and which job each one became when it was due. One
/// transaction, the version bump included.
const MIGRATION_4: &str = r#"
BEGIN;
CREATE TABLE schedules (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT NOT NULL,
    text        TEXT NOT NULL,
    due_at      INTEGER NOT NULL,
    created_at  INTEGER NOT NULL,
    profile     TEXT NOT NULL,
    source_job  INTEGER,
    source_call TEXT,
    status      TEXT NOT NULL,
    updated_at  INTEGER NOT NULL,
    job_id      INTEGER
);
CREATE INDEX schedules_due ON schedules(status, due_at);
CREATE UNIQUE INDEX schedules_source ON schedules(source_job, source_call);
ALTER TABLE jobs ADD COLUMN schedule_id INTEGER;
PRAGMA user_version = 4;
COMMIT;
"#;

/// Briefs (`[[briefs]]`, `src/brief.rs`): one row per scheduled run (at
/// most one per brief and local day: the partial unique index) and per
/// manual run (`ringmaster brief run`), and the job each became. One
/// transaction, the version bump included.
const MIGRATION_5: &str = r#"
BEGIN;
CREATE TABLE brief_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    day         TEXT NOT NULL,
    manual      INTEGER NOT NULL,
    due_at      INTEGER NOT NULL,
    created_at  INTEGER NOT NULL,
    status      TEXT NOT NULL,
    updated_at  INTEGER NOT NULL,
    job_id      INTEGER,
    note        TEXT
);
CREATE UNIQUE INDEX brief_runs_day ON brief_runs(name, day) WHERE manual = 0;
CREATE INDEX brief_runs_status ON brief_runs(status);
ALTER TABLE jobs ADD COLUMN brief_run_id INTEGER;
PRAGMA user_version = 5;
COMMIT;
"#;

/// Keyword routing (`keywords` in `[profiles.<name>]`, `src/keywords.rs`):
/// the keyword that switched a job to its `profile`, if one did. One
/// transaction, the version bump included.
const MIGRATION_6: &str = r#"
BEGIN;
ALTER TABLE jobs ADD COLUMN profile_keyword TEXT;
PRAGMA user_version = 6;
COMMIT;
"#;

/// Relays (`relay` in `[profiles.<name>]`, `src/relay/`): the job's relay
/// progress (`RelayState` as JSON), the thread it posted in
/// (`<channel>/<thread ts>`) and its place in that thread (0: it started
/// it; follow-ups count up). One transaction, the version bump included.
const MIGRATION_7: &str = r#"
BEGIN;
ALTER TABLE jobs ADD COLUMN relay_state TEXT;
ALTER TABLE jobs ADD COLUMN relay_thread TEXT;
ALTER TABLE jobs ADD COLUMN relay_seq INTEGER;
CREATE INDEX jobs_relay_thread ON jobs(relay_thread);
PRAGMA user_version = 7;
COMMIT;
"#;

/// A lockout of `code` actions after too many wrong codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lockout {
    pub since: i64,
    pub until: i64,
    /// Wrong codes that caused it.
    pub failures: i64,
}

/// When wrong codes lock codes out (`[auth_codes]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LockoutRule {
    pub max_failures: u32,
    pub window_secs: u64,
    pub lockout_secs: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobStatus {
    Queued,
    Running,
    AwaitingConfirmation,
    Done,
    Failed,
}

impl JobStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            JobStatus::Queued => "queued",
            JobStatus::Running => "running",
            JobStatus::AwaitingConfirmation => "awaiting_confirmation",
            JobStatus::Done => "done",
            JobStatus::Failed => "failed",
        }
    }

    fn parse(s: &str) -> Self {
        match s {
            "running" => JobStatus::Running,
            "awaiting_confirmation" => JobStatus::AwaitingConfirmation,
            "done" => JobStatus::Done,
            "failed" => JobStatus::Failed,
            _ => JobStatus::Queued,
        }
    }
}

/// A new delivery as accepted by the webhook.
#[derive(Debug, Clone)]
pub struct NewDelivery {
    pub delivery_id: String,
    pub received_at: i64,
    pub trigger: String,
    pub is_test: bool,
    pub recorded_at_ms: Option<i64>,
    pub client: Option<String>,
    pub audio_path: Option<String>,
    pub audio_bytes: Option<i64>,
    pub phone_transcription: Option<String>,
    pub profile: Option<String>,
    /// What the phone transcription held of authorisation codes (it is
    /// stored with them already removed).
    pub phone_code: Option<crate::authcode::ScanSummary>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InsertOutcome {
    Duplicate,
    /// Stored without a job (test events).
    Recorded,
    Queued {
        job_id: i64,
    },
}

#[derive(Debug, Clone)]
pub struct Job {
    pub id: i64,
    pub delivery_id: String,
    pub profile: String,
    pub status: JobStatus,
    pub attempts: i64,
    pub created_at: i64,
    pub transcript: Option<String>,
    pub transcript_source: Option<String>,
    pub agent_state: Option<AgentState>,
    pub retry_notified: bool,
    // From the delivery.
    pub trigger: String,
    pub recorded_at_ms: Option<i64>,
    pub audio_path: Option<String>,
    pub phone_transcription: Option<String>,
    pub phone_code: Option<crate::authcode::ScanSummary>,
    /// Set once the transcript is saved, when authorisation codes are on.
    pub code_auth: Option<crate::authcode::CodeAuth>,
    /// The job whose conversation this one continues (a follow-up).
    pub follows: Option<i64>,
    /// Set for a job made from a schedule when it was due.
    pub schedule: Option<ScheduledRun>,
    /// Set for a brief's job (`[[briefs]]`).
    pub brief: Option<BriefJob>,
    /// The keyword that switched the job from its gesture's profile to
    /// `profile` (`src/keywords.rs`).
    pub keyword: Option<String>,
    /// A relay job's progress (`src/relay/`): set once it asked for
    /// approval or started posting.
    pub relay: Option<crate::relay::RelayState>,
}

/// The brief run a job was made for.
#[derive(Debug, Clone, PartialEq)]
pub struct BriefJob {
    /// The `brief_runs` row.
    pub run_id: i64,
    pub name: String,
    /// Unix seconds: the brief's time (a manual run: when it was asked for).
    pub due_at: i64,
    /// Asked for with `ringmaster brief run`.
    pub manual: bool,
}

/// A `brief_runs` row.
#[derive(Debug, Clone, PartialEq)]
pub struct BriefRun {
    pub id: i64,
    pub name: String,
    /// The local date it is for (`YYYY-MM-DD`).
    pub day: String,
    pub manual: bool,
    pub due_at: i64,
    pub created_at: i64,
    /// Scheduled: `queued` or `skipped`. Manual: `requested`, then
    /// `queued`, `refused`, `expired` or `withdrawn`.
    pub status: String,
    pub job_id: Option<i64>,
    /// Why it was skipped or refused.
    pub note: Option<String>,
}

/// A brief run to queue: its job runs `profile` with `prompt` as the
/// transcript.
#[derive(Debug, Clone)]
pub struct NewBriefJob {
    pub name: String,
    pub day: String,
    pub due_at: i64,
    pub now: i64,
    pub profile: String,
    pub prompt: String,
}

/// What [`Db::fire_brief`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BriefFired {
    /// Queued as this job.
    Queued(i64),
    /// This brief already ran (or was skipped) for that day.
    AlreadyDone,
}

/// The schedule a job was made from.
#[derive(Debug, Clone, PartialEq)]
pub struct ScheduledRun {
    pub id: i64,
    pub kind: ScheduleKind,
    pub text: String,
    /// Unix seconds.
    pub due_at: i64,
    pub created_at: i64,
}

/// A schedule (`[schedule]`).
#[derive(Debug, Clone, PartialEq)]
pub struct Schedule {
    pub id: i64,
    pub kind: ScheduleKind,
    pub text: String,
    /// Unix seconds.
    pub due_at: i64,
    pub created_at: i64,
    /// The profile its job runs as (the scheduling job's).
    pub profile: String,
    /// The job that scheduled it.
    pub source_job: Option<i64>,
    /// `pending`, `fired`, `cancelled` or `dropped`.
    pub status: String,
    /// The job it became.
    pub job_id: Option<i64>,
}

/// A schedule to store.
#[derive(Debug, Clone)]
pub struct NewSchedule {
    pub kind: ScheduleKind,
    pub text: String,
    pub due_at: i64,
    pub now: i64,
    pub profile: String,
    pub source_job: i64,
    /// The tool call that made it: a call run again (tool calls are
    /// at-least-once) finds its schedule instead of adding another.
    pub source_call: String,
    pub max_pending: u32,
}

/// What [`Db::create_schedule`] did.
#[derive(Debug, Clone, PartialEq)]
pub enum ScheduleCreated {
    Created(Schedule),
    /// The same call made it before.
    Existing(Schedule),
    /// `max_pending` schedules are already waiting.
    Full,
}

/// What [`Db::cancel_schedule`] did.
#[derive(Debug, Clone, PartialEq)]
pub enum ScheduleCancelled {
    Cancelled(Schedule),
    /// It is no longer pending (fired, cancelled or dropped).
    NotPending(Schedule),
    Unknown,
}

impl Job {
    /// When the recording was made (or received, if earlier or unknown).
    pub fn origin(&self) -> i64 {
        self.recorded_at_ms
            .map(|ms| ms / 1000)
            .map_or(self.created_at, |r| r.min(self.created_at))
    }

    /// [`Job::origin`] in milliseconds (the receipt time is only known to
    /// the second).
    pub fn origin_ms(&self) -> i64 {
        let received = self.created_at.saturating_mul(1000);
        self.recorded_at_ms
            .map_or(received, |r| r.min(received.saturating_add(999)))
    }
}

/// What [`Db::link_follow_up`] may link a job to.
#[derive(Debug, Clone)]
pub struct LinkRules {
    /// Profiles whose replies the job may answer (and whose conversations
    /// it may continue).
    pub profiles: Vec<String>,
    /// A conversation with this many follow-ups takes no more.
    pub max_follow_ups: u32,
    /// The user asked for a new conversation: report an open window as
    /// [`Link::Fallback`] (`new_request`) and link nothing.
    pub new_request: bool,
}

/// How a new recording relates to earlier conversations.
#[derive(Debug)]
pub enum Link {
    /// No open follow-up window covers the recording: a new conversation.
    None,
    /// It answers a conversation whose latest job has not finished yet.
    Wait { head: i64 },
    /// It answers a conversation that cannot be continued; it runs as a new
    /// one.
    Fallback { previous: i64, reason: &'static str },
    /// Linked: the job continues `head`'s conversation (`head` is loaded,
    /// its state usable).
    Continue { head: Box<Job>, conversation: i64 },
}

/// What [`Db::claim_next_job`] took off the queue.
#[derive(Debug)]
pub enum Claim {
    /// A job, now marked `running`.
    Ready(Box<Job>),
    /// A job whose stored data no longer loads. It has been marked `failed`
    /// (and audited as `job_quarantined`) so it is never claimed again.
    Quarantined(Quarantined),
}

/// What could be salvaged from a job that no longer loads.
#[derive(Debug, Clone)]
pub struct Quarantined {
    pub id: i64,
    pub delivery_id: Option<String>,
    /// The job's transcript, else the phone's transcription, if readable.
    pub heard: Option<String>,
    pub error: String,
}

#[derive(Debug, Clone)]
pub struct Confirmation {
    pub job_id: i64,
    pub summary: String,
    pub expires_at: i64,
    pub decision: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecideOutcome {
    Recorded { job_id: i64 },
    AlreadyDecided(String),
    Expired,
    Unknown,
}

/// What kind of failure a SQLite error is, for alerts and metrics. Only the
/// class (and SQLite's fixed description of it) is ever reported, never the
/// statement or the data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DbErrorClass {
    /// `SQLITE_CORRUPT`
    Corrupt,
    /// `SQLITE_NOTADB`
    NotADatabase,
    /// `SQLITE_FULL`
    Full,
    /// `SQLITE_READONLY`
    ReadOnly,
    /// `SQLITE_IOERR`
    Io,
    /// `SQLITE_CANTOPEN`
    CantOpen,
    /// `SQLITE_BUSY` / `SQLITE_LOCKED`
    Busy,
    /// A statement did not return in time.
    Unresponsive,
    /// Any other SQLite error code.
    Other,
}

impl DbErrorClass {
    pub fn as_str(self) -> &'static str {
        match self {
            DbErrorClass::Corrupt => "SQLITE_CORRUPT",
            DbErrorClass::NotADatabase => "SQLITE_NOTADB",
            DbErrorClass::Full => "SQLITE_FULL",
            DbErrorClass::ReadOnly => "SQLITE_READONLY",
            DbErrorClass::Io => "SQLITE_IOERR",
            DbErrorClass::CantOpen => "SQLITE_CANTOPEN",
            DbErrorClass::Busy => "SQLITE_BUSY",
            DbErrorClass::Unresponsive => "unresponsive",
            DbErrorClass::Other => "other",
        }
    }

    pub fn describe(self) -> &'static str {
        match self {
            DbErrorClass::Corrupt => "database disk image is malformed",
            DbErrorClass::NotADatabase => "file is not a database",
            DbErrorClass::Full => "disk is full",
            DbErrorClass::ReadOnly => "database is read-only",
            DbErrorClass::Io => "disk I/O error",
            DbErrorClass::CantOpen => "database file cannot be opened",
            DbErrorClass::Busy => "database is locked",
            DbErrorClass::Unresponsive => "database did not answer in time",
            DbErrorClass::Other => "database error",
        }
    }

    /// The file itself is damaged.
    pub fn is_corruption(self) -> bool {
        matches!(self, DbErrorClass::Corrupt | DbErrorClass::NotADatabase)
    }

    /// Writes cannot succeed until someone fixes the disk or the mount.
    pub fn is_storage(self) -> bool {
        matches!(
            self,
            DbErrorClass::Full | DbErrorClass::ReadOnly | DbErrorClass::Io | DbErrorClass::CantOpen
        )
    }

    fn from_code(code: rusqlite::ErrorCode) -> Self {
        use rusqlite::ErrorCode as C;
        match code {
            C::DatabaseCorrupt => DbErrorClass::Corrupt,
            C::NotADatabase => DbErrorClass::NotADatabase,
            C::DiskFull => DbErrorClass::Full,
            C::ReadOnly => DbErrorClass::ReadOnly,
            C::SystemIoFailure => DbErrorClass::Io,
            C::CannotOpen => DbErrorClass::CantOpen,
            C::DatabaseBusy | C::DatabaseLocked => DbErrorClass::Busy,
            _ => DbErrorClass::Other,
        }
    }
}

impl std::fmt::Display for DbErrorClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.describe(), self.as_str())
    }
}

/// The SQLite error class of `e`, if it is (or wraps) a SQLite failure.
/// Errors that are about the data (a column of the wrong type, bad JSON) or
/// the code are not database health problems and give `None`.
pub fn classify(e: &anyhow::Error) -> Option<DbErrorClass> {
    e.chain()
        .find_map(|c| match c.downcast_ref::<rusqlite::Error>()? {
            rusqlite::Error::SqliteFailure(f, _) => Some(DbErrorClass::from_code(f.code)),
            _ => None,
        })
}

/// What the service currently knows about the database's health.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DbHealth {
    /// Why the database is considered corrupt: a corruption error from a
    /// statement, or `PRAGMA quick_check` problems. Cleared only by a clean
    /// check.
    pub corrupt: Option<String>,
    /// A full disk, read-only database or I/O error; cleared only by a
    /// successful write probe.
    pub storage: Option<DbErrorClass>,
    /// Statements that failed in a row (any statement succeeding resets it).
    pub consecutive_failures: u32,
    pub last_error: Option<DbErrorClass>,
    /// The last health check did not finish in time.
    pub unresponsive: bool,
    /// When the last health check finished (unix seconds).
    pub last_check: Option<i64>,
}

/// Shared, in-memory record of database errors, fed by every statement.
#[derive(Default)]
pub struct DbStatus {
    inner: Mutex<StatusInner>,
    /// Wakes the watchdog after a corruption or storage error so it checks
    /// (and alerts) at once.
    pub wake: tokio::sync::Notify,
    /// A health check is running (they are never started twice, so a hung
    /// disk cannot pile up blocking threads).
    checking: AtomicBool,
}

#[derive(Default)]
struct StatusInner {
    health: DbHealth,
    /// Bumped on every corruption error, so a check that started before one
    /// does not clear it.
    corruption_seen: u64,
}

impl DbStatus {
    fn lock(&self) -> std::sync::MutexGuard<'_, StatusInner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn snapshot(&self) -> DbHealth {
        self.lock().health.clone()
    }

    /// Why new data must not be accepted right now, if it must not.
    pub fn refuse_writes(&self) -> Option<String> {
        self.lock().health.corrupt.clone()
    }

    fn record_ok(&self) {
        let mut s = self.lock();
        s.health.consecutive_failures = 0;
    }

    /// Record a failed statement.
    pub fn record_error(&self, class: DbErrorClass) {
        metrics::counter!("ringmaster_db_errors_total", "class" => class.as_str()).increment(1);
        let mut s = self.lock();
        s.health.consecutive_failures = s.health.consecutive_failures.saturating_add(1);
        s.health.last_error = Some(class);
        if class == DbErrorClass::Unresponsive {
            s.health.unresponsive = true;
        }
        // Wake the watchdog only for news: while a problem lasts, its own
        // checks keep failing and must not turn into a busy loop.
        let urgent = if class.is_corruption() {
            s.corruption_seen += 1;
            let new = s.health.corrupt.is_none();
            if new {
                s.health.corrupt = Some(class.to_string());
            }
            new
        } else if class.is_storage() {
            let new = s.health.storage != Some(class);
            s.health.storage = Some(class);
            new
        } else {
            false
        };
        drop(s);
        if urgent {
            self.wake.notify_one();
        }
    }

    fn set_unresponsive(&self, value: bool) {
        self.lock().health.unresponsive = value;
    }
}

/// Outcome of [`Db::health_check`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckOutcome {
    /// `quick_check` passed and a write went through.
    Healthy,
    /// `quick_check` found problems (their count).
    Corrupt(usize),
    /// A statement of the check failed.
    Failed(DbErrorClass),
    /// The previous check has not finished yet.
    StillRunning,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueueStats {
    /// The job that has been due the longest and its due time.
    pub oldest_due: Option<(i64, i64)>,
    /// Queued jobs that are due.
    pub due: i64,
    pub running: i64,
}

#[derive(Clone)]
pub struct Db {
    conn: Arc<tokio::sync::Mutex<Connection>>,
    path: Option<PathBuf>,
    status: Arc<DbStatus>,
}

impl Db {
    pub fn open(path: &Path) -> Result<Self> {
        let conn = Connection::open(path)
            .with_context(|| format!("opening database {}", path.display()))?;
        Self::init(conn, Some(path.to_path_buf()))
    }

    pub fn open_in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory()?, None)
    }

    /// The shared health record.
    pub fn status(&self) -> &Arc<DbStatus> {
        &self.status
    }

    fn init(conn: Connection, path: Option<PathBuf>) -> Result<Self> {
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        // WAL for concurrent readers; FULL sync because a 2xx tells the phone
        // it can forget the recording.
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "FULL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        let version: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if version < 1 {
            conn.execute_batch(MIGRATION_1)?;
        }
        if version < 2 {
            conn.execute_batch(MIGRATION_2)?;
        }
        if version < 3 {
            conn.execute_batch(MIGRATION_3)?;
        }
        if version < 4 {
            conn.execute_batch(MIGRATION_4)?;
        }
        if version < 5 {
            conn.execute_batch(MIGRATION_5)?;
        }
        if version < 6 {
            conn.execute_batch(MIGRATION_6)?;
        }
        if version < 7 {
            conn.execute_batch(MIGRATION_7)?;
        }
        conn.pragma_update(None, "user_version", SCHEMA_VERSION)?;
        Ok(Self {
            conn: Arc::new(tokio::sync::Mutex::new(conn)),
            path,
            status: Arc::default(),
        })
    }

    async fn call<F, R>(&self, f: F) -> Result<R>
    where
        F: FnOnce(&mut Connection) -> Result<R> + Send + 'static,
        R: Send + 'static,
    {
        // Waiting for the connection happens here, not on a blocking thread.
        let mut guard = self.conn.clone().lock_owned().await;
        let result = tokio::task::spawn_blocking(move || f(&mut guard))
            .await
            .context("database task panicked")?;
        match &result {
            Ok(_) => self.status.record_ok(),
            Err(e) => {
                if let Some(class) = classify(e) {
                    self.status.record_error(class);
                }
            }
        }
        result
    }

    /// Check the database file: `PRAGMA quick_check` on a fresh connection
    /// (so the main connection's page cache cannot hide damage on disk) and
    /// a one-page write probe (a full disk or read-only mount fails it).
    /// Updates [`DbStatus`]. Never runs twice at once; bounded by `limit`.
    pub async fn health_check(&self, now: i64, limit: std::time::Duration) -> CheckOutcome {
        if self.status.checking.swap(true, Ordering::SeqCst) {
            self.status.set_unresponsive(true);
            return CheckOutcome::StillRunning;
        }
        let seen_before = self.status.lock().corruption_seen;
        let path = self.path.clone();
        let status = self.status.clone();
        let conn = self.conn.clone();
        // The main connection is held while the check runs: the probe's
        // write on a second connection would otherwise make the main
        // connection's deferred transactions fail with SQLITE_BUSY (WAL
        // cannot wait to upgrade a read to a write).
        let task = tokio::spawn(async move {
            let mut guard = conn.lock_owned().await;
            let out = tokio::task::spawn_blocking(move || match path {
                Some(path) => check_file(&path),
                // In memory (tests): the main connection is all there is.
                None => check_conn(&mut guard),
            })
            .await
            .unwrap_or(CheckOutcome::Failed(DbErrorClass::Other));
            status.checking.store(false, Ordering::SeqCst);
            out
        });
        let outcome = match tokio::time::timeout(limit, task).await {
            Ok(Ok(outcome)) => outcome,
            Ok(Err(_)) => CheckOutcome::Failed(DbErrorClass::Other),
            Err(_) => {
                // The task is left to finish on its own; `checking` stays
                // set until it does, so no second one is started.
                self.status.set_unresponsive(true);
                return CheckOutcome::Failed(DbErrorClass::Unresponsive);
            }
        };
        {
            let mut s = self.status.lock();
            s.health.unresponsive = false;
            s.health.last_check = Some(now);
            match &outcome {
                CheckOutcome::Healthy => {
                    if s.corruption_seen == seen_before {
                        s.health.corrupt = None;
                    }
                    s.health.storage = None;
                    s.health.consecutive_failures = 0;
                }
                CheckOutcome::Corrupt(n) => {
                    s.health.corrupt = Some(format!("PRAGMA quick_check found {n} problem(s)"));
                }
                CheckOutcome::Failed(_) | CheckOutcome::StillRunning => {}
            }
        }
        if let CheckOutcome::Failed(class) = outcome {
            self.status.record_error(class);
        }
        outcome
    }

    /// Due and running jobs, for the stalled-queue check.
    pub async fn queue_stats(&self, now: i64) -> Result<QueueStats> {
        self.call(move |c| {
            let oldest_due = c
                .query_row(
                    "SELECT id, next_attempt_at FROM jobs WHERE status = 'queued' \
                     AND next_attempt_at <= ?1 ORDER BY next_attempt_at, id LIMIT 1",
                    [now],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            let (due, running) = c.query_row(
                "SELECT COALESCE(SUM(status = 'queued' AND next_attempt_at <= ?1), 0), \
                 COALESCE(SUM(status = 'running'), 0) FROM jobs WHERE status IN ('queued', 'running')",
                [now],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?;
            Ok(QueueStats {
                oldest_due,
                due,
                running,
            })
        })
        .await
    }

    pub async fn ping(&self) -> Result<()> {
        self.call(|c| {
            c.query_row("SELECT 1", [], |_| Ok(()))?;
            Ok(())
        })
        .await
    }

    pub async fn delivery_exists(&self, delivery_id: &str) -> Result<bool> {
        let id = delivery_id.to_string();
        self.call(move |c| {
            Ok(c.query_row(
                "SELECT 1 FROM deliveries WHERE delivery_id = ?1",
                [id],
                |_| Ok(()),
            )
            .optional()?
            .is_some())
        })
        .await
    }

    /// Insert a delivery and, when `queue` is set, its job, atomically.
    /// A delivery id seen before is reported as a duplicate and not touched.
    pub async fn insert_delivery(&self, d: NewDelivery, queue: bool) -> Result<InsertOutcome> {
        self.call(move |c| {
            let tx = c.transaction()?;
            let outcome = if queue { "queued" } else { "recorded" };
            let inserted = tx.execute(
                "INSERT OR IGNORE INTO deliveries (delivery_id, received_at, trigger, is_test, \
                 recorded_at_ms, client, audio_path, audio_bytes, phone_transcription, profile, outcome, \
                 phone_code) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                params![
                    d.delivery_id,
                    d.received_at,
                    d.trigger,
                    d.is_test,
                    d.recorded_at_ms,
                    d.client,
                    d.audio_path,
                    d.audio_bytes,
                    d.phone_transcription,
                    d.profile,
                    outcome,
                    d.phone_code
                        .as_ref()
                        .map(serde_json::to_string)
                        .transpose()?
                ],
            )?;
            if inserted == 0 {
                return Ok(InsertOutcome::Duplicate);
            }
            let result = if queue {
                let profile = d.profile.clone().context("queued delivery needs a profile")?;
                tx.execute(
                    "INSERT INTO jobs (delivery_id, profile, status, next_attempt_at, created_at, updated_at) \
                     VALUES (?1, ?2, 'queued', ?3, ?3, ?3)",
                    params![d.delivery_id, profile, d.received_at],
                )?;
                InsertOutcome::Queued {
                    job_id: tx.last_insert_rowid(),
                }
            } else {
                InsertOutcome::Recorded
            };
            tx.commit()?;
            Ok(result)
        })
        .await
    }

    /// Jobs left `running` by a crash, a restart or a lost worker task go
    /// back to the queue. `in_flight` are the jobs this process is working on
    /// right now; they are left alone.
    pub async fn requeue_running(&self, now: i64, in_flight: &[i64]) -> Result<usize> {
        let in_flight = serde_json::to_string(in_flight)?;
        self.call(move |c| {
            Ok(c.execute(
                "UPDATE jobs SET status = 'queued', next_attempt_at = ?1, updated_at = ?1 \
                 WHERE status = 'running' AND id NOT IN (SELECT value FROM json_each(?2))",
                params![now, in_flight],
            )?)
        })
        .await
    }

    /// Claim the oldest ready job that is not in `in_flight`, marking it
    /// running. Claiming is one `UPDATE ... RETURNING` in an immediate
    /// transaction, so two workers (even on separate connections) never take
    /// the same job.
    ///
    /// A job whose stored data no longer loads (an `AgentState` from an
    /// incompatible version, a corrupted column, a missing delivery) is
    /// quarantined in the same transaction instead of being left at the head
    /// of the queue, where it would block every job behind it.
    pub async fn claim_next_job(&self, now: i64, in_flight: &[i64]) -> Result<Option<Claim>> {
        let in_flight = serde_json::to_string(in_flight)?;
        self.call(move |c| {
            let tx = c.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let id: Option<i64> = tx
                .query_row(
                    "UPDATE jobs SET status = 'running', attempts = attempts + 1, updated_at = ?1 \
                     WHERE id = (SELECT id FROM jobs WHERE status = 'queued' AND next_attempt_at <= ?1 \
                                 AND id NOT IN (SELECT value FROM json_each(?2)) \
                                 ORDER BY next_attempt_at, id LIMIT 1) \
                     AND status = 'queued' RETURNING id",
                    params![now, in_flight],
                    |r| r.get(0),
                )
                .optional()?;
            let Some(id) = id else {
                return Ok(None);
            };
            let reason = match load_job(&tx, id) {
                Ok(Some(job)) => {
                    tx.commit()?;
                    return Ok(Some(Claim::Ready(Box::new(job))));
                }
                Ok(None) => "its delivery record is missing".to_string(),
                Err(LoadError::Unreadable(why)) => why,
                Err(LoadError::Db(e)) => return Err(e),
            };
            let q = quarantine(&tx, id, now, reason)?;
            tx.commit()?;
            Ok(Some(Claim::Quarantined(q)))
        })
        .await
    }

    pub async fn get_job(&self, id: i64) -> Result<Option<Job>> {
        self.call(move |c| {
            load_job(c, id).map_err(|e| match e {
                LoadError::Unreadable(why) => anyhow::anyhow!(why),
                LoadError::Db(e) => e,
            })
        })
        .await
    }

    /// A keyword switched the job to `profile` (`src/keywords.rs`). Only
    /// before the job has a conversation: a started job keeps its profile.
    /// Returns whether the job was changed.
    pub async fn route_by_keyword(
        &self,
        id: i64,
        profile: String,
        keyword: String,
    ) -> Result<bool> {
        self.call(move |c| {
            let n = c.execute(
                "UPDATE jobs SET profile = ?2, profile_keyword = ?3, updated_at = ?4 \
                 WHERE id = ?1 AND agent_state IS NULL",
                params![id, profile, keyword, now()],
            )?;
            Ok(n > 0)
        })
        .await
    }

    pub async fn save_transcript(&self, id: i64, text: String, source: String) -> Result<()> {
        self.call(move |c| {
            c.execute(
                "UPDATE jobs SET transcript = ?2, transcript_source = ?3, updated_at = ?4 WHERE id = ?1",
                params![id, text, source, now()],
            )?;
            Ok(())
        })
        .await
    }

    /// Save the transcript with what it held of authorisation codes, and
    /// count `failures` wrong codes, in one transaction (a retry after a
    /// crash cannot count them twice). Returns the lockout this started.
    #[allow(clippy::too_many_arguments)]
    pub async fn save_transcript_with_codes(
        &self,
        id: i64,
        text: String,
        source: String,
        auth: crate::authcode::CodeAuth,
        failures: u32,
        now: i64,
        rule: LockoutRule,
    ) -> Result<Option<Lockout>> {
        let auth = serde_json::to_string(&auth)?;
        self.call(move |c| {
            let tx = c.transaction()?;
            tx.execute(
                "UPDATE jobs SET transcript = ?2, transcript_source = ?3, code_auth = ?4, \
                 updated_at = ?5 WHERE id = ?1",
                params![id, text, source, auth, now],
            )?;
            let started = if failures > 0 {
                record_failures(&tx, id, failures, now, rule)?
            } else {
                None
            };
            tx.commit()?;
            Ok(started)
        })
        .await
    }

    /// The lockout in force at `now`, if any.
    pub async fn active_lockout(&self, now: i64) -> Result<Option<Lockout>> {
        self.call(move |c| active_lockout(c, now)).await
    }

    /// Forget a delivery's recording (deleted because it held a code).
    pub async fn clear_audio(&self, delivery_id: &str) -> Result<()> {
        let id = delivery_id.to_string();
        self.call(move |c| {
            c.execute(
                "UPDATE deliveries SET audio_path = NULL WHERE delivery_id = ?1",
                [id],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn save_agent_state(&self, id: i64, state: &AgentState) -> Result<()> {
        let json = serde_json::to_string(state)?;
        self.call(move |c| {
            c.execute(
                "UPDATE jobs SET agent_state = ?2, updated_at = ?3 WHERE id = ?1",
                params![id, json, now()],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn set_status(&self, id: i64, status: JobStatus) -> Result<()> {
        self.call(move |c| {
            c.execute(
                "UPDATE jobs SET status = ?2, updated_at = ?3 WHERE id = ?1",
                params![id, status.as_str(), now()],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn finish_job(
        &self,
        id: i64,
        status: JobStatus,
        result_text: Option<String>,
        error: Option<String>,
    ) -> Result<()> {
        self.call(move |c| {
            c.execute(
                "UPDATE jobs SET status = ?2, result_text = ?3, last_error = COALESCE(?4, last_error), \
                 updated_at = ?5 WHERE id = ?1",
                params![id, status.as_str(), result_text, error, now()],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn reschedule(&self, id: i64, next_attempt_at: i64, error: String) -> Result<()> {
        self.call(move |c| {
            c.execute(
                "UPDATE jobs SET status = 'queued', next_attempt_at = ?2, last_error = ?3, updated_at = ?4 \
                 WHERE id = ?1",
                params![id, next_attempt_at, error, now()],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn mark_retry_notified(&self, id: i64) -> Result<()> {
        self.call(move |c| {
            c.execute("UPDATE jobs SET retry_notified = 1 WHERE id = ?1", [id])?;
            Ok(())
        })
        .await
    }

    pub async fn queue_depth(&self) -> Result<i64> {
        self.call(|c| {
            Ok(c.query_row(
                "SELECT COUNT(*) FROM jobs WHERE status IN ('queued', 'running')",
                [],
                |r| r.get(0),
            )?)
        })
        .await
    }

    /// When the next queued job is due, or (with `schedules`) the next
    /// pending schedule, whichever is first.
    pub async fn next_due(&self, schedules: bool) -> Result<Option<i64>> {
        self.call(move |c| {
            let sql = if schedules {
                "SELECT MIN(t) FROM (SELECT MIN(next_attempt_at) AS t FROM jobs WHERE status = 'queued' \
                 UNION ALL SELECT MIN(due_at) FROM schedules WHERE status = 'pending')"
            } else {
                "SELECT MIN(next_attempt_at) FROM jobs WHERE status = 'queued'"
            };
            Ok(c.query_row(sql, [], |r| r.get(0))?)
        })
        .await
    }

    // ---- schedules ----

    /// Store a schedule, unless the same tool call stored one already or
    /// `max_pending` are waiting (one immediate transaction).
    pub async fn create_schedule(&self, n: NewSchedule) -> Result<ScheduleCreated> {
        self.call(move |c| {
            let tx = c.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let existing: Option<i64> = tx
                .query_row(
                    "SELECT id FROM schedules WHERE source_job = ?1 AND source_call = ?2",
                    params![n.source_job, n.source_call],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(id) = existing {
                let s = load_schedule(&tx, id)?.context("schedule vanished")?;
                return Ok(ScheduleCreated::Existing(s));
            }
            let pending: i64 = tx.query_row(
                "SELECT COUNT(*) FROM schedules WHERE status = 'pending'",
                [],
                |r| r.get(0),
            )?;
            if pending >= i64::from(n.max_pending) {
                return Ok(ScheduleCreated::Full);
            }
            tx.execute(
                "INSERT INTO schedules (kind, text, due_at, created_at, profile, source_job, \
                 source_call, status, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'pending', ?4)",
                params![
                    n.kind.as_str(),
                    n.text,
                    n.due_at,
                    n.now,
                    n.profile,
                    n.source_job,
                    n.source_call
                ],
            )?;
            let s = load_schedule(&tx, tx.last_insert_rowid())?.context("schedule vanished")?;
            tx.commit()?;
            Ok(ScheduleCreated::Created(s))
        })
        .await
    }

    pub async fn get_schedule(&self, id: i64) -> Result<Option<Schedule>> {
        self.call(move |c| load_schedule(c, id)).await
    }

    /// Pending schedules, soonest first.
    pub async fn pending_schedules(&self, limit: u32) -> Result<Vec<Schedule>> {
        self.call(move |c| schedules_where(c, "status = 'pending'", i64::MIN, limit))
            .await
    }

    /// Pending schedules due at `now`, soonest first.
    pub async fn due_schedules(&self, now: i64, limit: u32) -> Result<Vec<Schedule>> {
        self.call(move |c| schedules_where(c, "status = 'pending' AND due_at <= ?1", now, limit))
            .await
    }

    /// Cancel a pending schedule.
    pub async fn cancel_schedule(&self, id: i64, now: i64) -> Result<ScheduleCancelled> {
        self.call(move |c| {
            let tx = c.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let n = tx.execute(
                "UPDATE schedules SET status = 'cancelled', updated_at = ?2 \
                 WHERE id = ?1 AND status = 'pending'",
                params![id, now],
            )?;
            let s = load_schedule(&tx, id)?;
            tx.commit()?;
            Ok(match (n, s) {
                (_, None) => ScheduleCancelled::Unknown,
                (0, Some(s)) => ScheduleCancelled::NotPending(s),
                (_, Some(s)) => ScheduleCancelled::Cancelled(s),
            })
        })
        .await
    }

    /// Turn a due schedule into a job of the queue, due now: a delivery
    /// (`ringmaster-schedule-<id>`, gesture `schedule`, "recorded" at the due
    /// time) and a job holding the text as its transcript, in one
    /// transaction with marking the schedule `fired`. `None` when it is no
    /// longer pending (cancelled meanwhile).
    pub async fn fire_schedule(&self, id: i64, now: i64) -> Result<Option<i64>> {
        self.call(move |c| {
            let tx = c.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let Some(s) = load_schedule(&tx, id)? else {
                return Ok(None);
            };
            if s.status != "pending" {
                return Ok(None);
            }
            let delivery = format!("ringmaster-schedule-{id}");
            tx.execute(
                "INSERT INTO deliveries (delivery_id, received_at, trigger, is_test, recorded_at_ms, \
                 client, profile, outcome) VALUES (?1, ?2, ?3, 0, ?4, 'ringmaster', ?5, 'queued')",
                params![
                    delivery,
                    now,
                    crate::schedule::SOURCE,
                    s.due_at.saturating_mul(1000),
                    s.profile
                ],
            )?;
            tx.execute(
                "INSERT INTO jobs (delivery_id, profile, status, next_attempt_at, created_at, updated_at, \
                 transcript, transcript_source, schedule_id) \
                 VALUES (?1, ?2, 'queued', ?3, ?3, ?3, ?4, ?5, ?6)",
                params![
                    delivery,
                    s.profile,
                    now,
                    s.text,
                    crate::schedule::SOURCE,
                    id
                ],
            )?;
            let job = tx.last_insert_rowid();
            tx.execute(
                "UPDATE schedules SET status = 'fired', job_id = ?2, updated_at = ?3 WHERE id = ?1",
                params![id, job, now],
            )?;
            tx.commit()?;
            Ok(Some(job))
        })
        .await
    }

    /// Give up on a pending schedule that was missed by too much. `None`
    /// when it is no longer pending.
    pub async fn drop_schedule(&self, id: i64, now: i64) -> Result<Option<Schedule>> {
        self.call(move |c| {
            let n = c.execute(
                "UPDATE schedules SET status = 'dropped', updated_at = ?2 \
                 WHERE id = ?1 AND status = 'pending'",
                params![id, now],
            )?;
            if n == 0 {
                return Ok(None);
            }
            load_schedule(c, id)
        })
        .await
    }

    // ---- briefs ----

    /// Whether brief `name` already has its scheduled run for `day` (queued
    /// or skipped). A plain read, so the worker loop can ask on every pass.
    pub async fn brief_done(&self, name: &str, day: &str) -> Result<bool> {
        let (name, day) = (name.to_string(), day.to_string());
        self.call(move |c| {
            Ok(c.query_row(
                "SELECT EXISTS(SELECT 1 FROM brief_runs WHERE name = ?1 AND day = ?2 AND manual = 0)",
                params![name, day],
                |r| r.get(0),
            )?)
        })
        .await
    }

    /// Queue the scheduled run of a brief for its day: the run row, a
    /// delivery (`ringmaster-brief-<run id>`, trigger `brief:<name>`,
    /// "recorded" at its time) and a queued job holding the prompt as its
    /// transcript, in one transaction. At most once per brief and day,
    /// whatever happens around it (restarts, two passes at once).
    pub async fn fire_brief(&self, b: NewBriefJob) -> Result<BriefFired> {
        self.call(move |c| {
            let tx = c.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let n = tx.execute(
                "INSERT OR IGNORE INTO brief_runs (name, day, manual, due_at, created_at, status, updated_at) \
                 VALUES (?1, ?2, 0, ?3, ?4, 'queued', ?4)",
                params![b.name, b.day, b.due_at, b.now],
            )?;
            if n == 0 {
                return Ok(BriefFired::AlreadyDone);
            }
            let run = tx.last_insert_rowid();
            let job = queue_brief_job(&tx, run, &b)?;
            tx.commit()?;
            Ok(BriefFired::Queued(job))
        })
        .await
    }

    /// Record that the scheduled run of a brief for `day` was missed by too
    /// much and skipped. `false` when that day already has its run.
    pub async fn skip_brief(
        &self,
        name: &str,
        day: &str,
        due_at: i64,
        now: i64,
        note: &str,
    ) -> Result<bool> {
        let (name, day, note) = (name.to_string(), day.to_string(), note.to_string());
        self.call(move |c| {
            Ok(c.execute(
                "INSERT OR IGNORE INTO brief_runs (name, day, manual, due_at, created_at, status, updated_at, note) \
                 VALUES (?1, ?2, 0, ?3, ?4, 'skipped', ?4, ?5)",
                params![name, day, due_at, now, note],
            )? == 1)
        })
        .await
    }

    /// Ask the running service for a run of brief `name` now (`ringmaster
    /// brief run`): a `requested` row its worker loop picks up.
    pub async fn request_brief(&self, name: &str, day: &str, now: i64) -> Result<i64> {
        let (name, day) = (name.to_string(), day.to_string());
        self.call(move |c| {
            c.execute(
                "INSERT INTO brief_runs (name, day, manual, due_at, created_at, status, updated_at) \
                 VALUES (?1, ?2, 1, ?3, ?3, 'requested', ?3)",
                params![name, day, now],
            )?;
            Ok(c.last_insert_rowid())
        })
        .await
    }

    /// Manual runs waiting for the service, oldest first.
    pub async fn requested_briefs(&self, limit: u32) -> Result<Vec<BriefRun>> {
        self.call(move |c| brief_runs_where(c, "status = 'requested'", 0, limit))
            .await
    }

    pub async fn get_brief_run(&self, id: i64) -> Result<Option<BriefRun>> {
        self.call(move |c| Ok(brief_runs_where(c, "id = ?1", id, 1)?.pop()))
            .await
    }

    /// Turn a requested manual run into a queued job (as [`Db::fire_brief`]
    /// does for a scheduled one). `None` when it is no longer requested
    /// (withdrawn meanwhile).
    pub async fn queue_requested_brief(&self, id: i64, b: NewBriefJob) -> Result<Option<i64>> {
        self.call(move |c| {
            let tx = c.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let n = tx.execute(
                "UPDATE brief_runs SET status = 'queued', due_at = ?2, updated_at = ?2 \
                 WHERE id = ?1 AND status = 'requested'",
                params![id, b.due_at],
            )?;
            if n == 0 {
                return Ok(None);
            }
            let job = queue_brief_job(&tx, id, &b)?;
            tx.commit()?;
            Ok(Some(job))
        })
        .await
    }

    /// End a manual run that is still `requested` with `status`
    /// (`refused`, `expired`, `withdrawn`) and why. `false` when it was no
    /// longer requested.
    pub async fn close_brief_request(
        &self,
        id: i64,
        status: &str,
        note: &str,
        now: i64,
    ) -> Result<bool> {
        let (status, note) = (status.to_string(), note.to_string());
        self.call(move |c| {
            Ok(c.execute(
                "UPDATE brief_runs SET status = ?2, note = ?3, updated_at = ?4 \
                 WHERE id = ?1 AND status = 'requested'",
                params![id, status, note, now],
            )? == 1)
        })
        .await
    }

    // ---- follow-ups ----

    /// Record that a job replied at `replied_at_ms`, and until when a
    /// recording continues its conversation (`None`: it does not), both in
    /// Unix milliseconds.
    pub async fn set_reply(
        &self,
        id: i64,
        replied_at_ms: i64,
        until_ms: Option<i64>,
    ) -> Result<()> {
        self.call(move |c| {
            c.execute(
                "UPDATE jobs SET replied_at_ms = ?2, follow_up_until_ms = ?3 WHERE id = ?1",
                params![id, replied_at_ms, until_ms],
            )?;
            Ok(())
        })
        .await
    }

    /// Put a claimed job back in the queue until `next_attempt_at` without
    /// counting the attempt (it is waiting for its conversation, not
    /// failing).
    pub async fn defer(&self, id: i64, next_attempt_at: i64) -> Result<()> {
        self.call(move |c| {
            c.execute(
                "UPDATE jobs SET status = 'queued', next_attempt_at = ?2, \
                 attempts = MAX(attempts - 1, 0), updated_at = ?3 WHERE id = ?1",
                params![id, next_attempt_at, now()],
            )?;
            Ok(())
        })
        .await
    }

    /// Decide whether job `id`, recorded at `origin_ms`, continues an earlier
    /// conversation, and if so link it, in one immediate transaction: two
    /// recordings never extend the same job.
    ///
    /// The reply it answers is the latest reply of `rules.profiles` given
    /// at or before `origin_ms`; it counts only while that reply's window is
    /// open. The job then continues the conversation's latest job (its
    /// head), once that has finished: [`Link::Wait`] while it is queued or
    /// running, [`Link::Fallback`] when it failed, waits for Approve/Deny,
    /// no longer loads, cannot take another turn, or has had
    /// `max_follow_ups`. A job linked before (an attempt that stopped
    /// before saving its state) continues the same job again.
    pub async fn link_follow_up(&self, id: i64, origin_ms: i64, rules: LinkRules) -> Result<Link> {
        let profiles = serde_json::to_string(&rules.profiles)?;
        self.call(move |c| {
            let tx = c.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let linked: Option<(i64, i64)> = tx
                .query_row(
                    "SELECT j.follows, COALESCE(p.conversation, p.id) FROM jobs j \
                     JOIN jobs p ON p.id = j.follows WHERE j.id = ?1",
                    [id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            let (head, conversation, relink) = match linked {
                Some((head, conversation)) => (head, conversation, true),
                None => {
                    let previous: Option<(i64, Option<i64>, i64)> = tx
                        .query_row(
                            "SELECT id, follow_up_until_ms, COALESCE(conversation, id) FROM jobs \
                             WHERE replied_at_ms IS NOT NULL AND replied_at_ms <= ?2 AND id != ?1 \
                             AND profile IN (SELECT value FROM json_each(?3)) \
                             ORDER BY replied_at_ms DESC, id DESC LIMIT 1",
                            params![id, origin_ms, profiles],
                            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                        )
                        .optional()?;
                    let Some((previous, Some(until), conversation)) = previous else {
                        return Ok(Link::None);
                    };
                    if origin_ms > until {
                        return Ok(Link::None);
                    }
                    if rules.new_request {
                        return Ok(Link::Fallback {
                            previous,
                            reason: "new_request",
                        });
                    }
                    // The conversation's latest job: the one nobody follows.
                    let head: i64 = tx.query_row(
                        "SELECT id FROM jobs WHERE (id = ?1 OR conversation = ?1) AND id != ?2 \
                         AND id NOT IN (SELECT follows FROM jobs WHERE follows IS NOT NULL) \
                         ORDER BY id DESC LIMIT 1",
                        params![conversation, id],
                        |r| r.get(0),
                    )?;
                    (head, conversation, false)
                }
            };
            let status: String =
                tx.query_row("SELECT status FROM jobs WHERE id = ?1", [head], |r| r.get(0))?;
            let reason = match JobStatus::parse(&status) {
                JobStatus::Queued | JobStatus::Running => return Ok(Link::Wait { head }),
                JobStatus::AwaitingConfirmation => "awaiting_confirmation",
                JobStatus::Failed => "previous_failed",
                JobStatus::Done => match load_job(&tx, head) {
                    Ok(Some(job)) => match continuable(&job, &rules) {
                        Ok(()) => {
                            if !relink {
                                tx.execute(
                                    "UPDATE jobs SET follows = ?2, conversation = ?3, profile = ?4, \
                                     updated_at = ?5 WHERE id = ?1",
                                    params![id, head, conversation, job.profile, now()],
                                )?;
                                tx.execute(
                                    "UPDATE jobs SET conversation = ?1 WHERE id = ?1 AND conversation IS NULL",
                                    [conversation],
                                )?;
                                tx.commit()?;
                            }
                            return Ok(Link::Continue {
                                head: Box::new(job),
                                conversation,
                            });
                        }
                        Err(reason) => reason,
                    },
                    Ok(None) | Err(LoadError::Unreadable(_)) => "unreadable",
                    Err(LoadError::Db(e)) => return Err(e),
                },
            };
            Ok(Link::Fallback {
                previous: head,
                reason,
            })
        })
        .await
    }

    // ---- relays ----

    /// Save a relay job's progress.
    pub async fn save_relay(&self, id: i64, state: &crate::relay::RelayState) -> Result<()> {
        let json = serde_json::to_string(state)?;
        self.call(move |c| {
            c.execute(
                "UPDATE jobs SET relay_state = ?2, updated_at = ?3 WHERE id = ?1",
                params![id, json, now()],
            )?;
            Ok(())
        })
        .await
    }

    /// Save a relay job's progress and put it back in the queue until
    /// `next_attempt_at` (its next look at the thread) without counting the
    /// attempt: it is waiting for a reply, not failing, and takes no slot.
    pub async fn relay_wait(
        &self,
        id: i64,
        state: &crate::relay::RelayState,
        next_attempt_at: i64,
    ) -> Result<()> {
        let json = serde_json::to_string(state)?;
        self.call(move |c| {
            c.execute(
                "UPDATE jobs SET relay_state = ?2, status = 'queued', next_attempt_at = ?3, \
                 attempts = MAX(attempts - 1, 0), updated_at = ?4 WHERE id = ?1",
                params![id, json, next_attempt_at, now()],
            )?;
            Ok(())
        })
        .await
    }

    /// Record the thread a relay job started by posting (`seq` 0), or
    /// (`None`) that it holds none: a post that failed gives up its place.
    pub async fn set_relay_thread(&self, id: i64, thread: Option<String>) -> Result<()> {
        self.call(move |c| {
            c.execute(
                "UPDATE jobs SET relay_thread = ?2, relay_seq = CASE WHEN ?2 IS NULL THEN NULL ELSE 0 END, \
                 updated_at = ?3 WHERE id = ?1",
                params![id, thread, now()],
            )?;
            Ok(())
        })
        .await
    }

    /// Take the next place in `thread` for a follow-up about to post in it,
    /// before posting (so the jobs already watching it know a post is
    /// coming). Returns the place (1 for the first follow-up).
    pub async fn claim_relay_thread(&self, id: i64, thread: String) -> Result<i64> {
        self.call(move |c| {
            let tx = c.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let seq: i64 = tx.query_row(
                "SELECT COALESCE(MAX(relay_seq), 0) + 1 FROM jobs WHERE relay_thread = ?1 AND id != ?2",
                params![thread, id],
                |r| r.get(0),
            )?;
            tx.execute(
                "UPDATE jobs SET relay_thread = ?2, relay_seq = ?3, updated_at = ?4 WHERE id = ?1",
                params![id, thread, seq, now()],
            )?;
            tx.commit()?;
            Ok(seq)
        })
        .await
    }

    /// The latest relay thread of `profile` other than job `id`'s: its key
    /// and the states of every job in it (for the follow-up window).
    pub async fn latest_relay_thread(
        &self,
        profile: String,
        id: i64,
    ) -> Result<Option<(String, Vec<crate::relay::RelayState>)>> {
        self.call(move |c| {
            let thread: Option<String> = c
                .query_row(
                    "SELECT relay_thread FROM jobs WHERE profile = ?1 AND id != ?2 \
                     AND relay_thread IS NOT NULL ORDER BY id DESC LIMIT 1",
                    params![profile, id],
                    |r| r.get(0),
                )
                .optional()?;
            let Some(thread) = thread else {
                return Ok(None);
            };
            let states = relay_states(c, &thread, id, -1)?;
            Ok(Some((thread, states)))
        })
        .await
    }

    /// The states of the jobs that posted (or are posting) in `thread` after
    /// place `seq`: a watcher hands over what comes after their posts.
    pub async fn relay_successors(
        &self,
        id: i64,
        thread: String,
        seq: i64,
    ) -> Result<Vec<crate::relay::RelayState>> {
        self.call(move |c| relay_states(c, &thread, id, seq)).await
    }

    // ---- confirmations ----

    pub async fn create_confirmation(
        &self,
        token_hash: String,
        job_id: i64,
        summary: String,
        expires_at: i64,
    ) -> Result<()> {
        self.call(move |c| {
            c.execute(
                "INSERT INTO confirmations (token_hash, job_id, summary, created_at, expires_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![token_hash, job_id, summary, now(), expires_at],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn get_confirmation(&self, token_hash: String) -> Result<Option<Confirmation>> {
        self.call(move |c| {
            Ok(c.query_row(
                "SELECT job_id, summary, expires_at, decision FROM confirmations WHERE token_hash = ?1",
                [token_hash],
                |r| {
                    Ok(Confirmation {
                        job_id: r.get(0)?,
                        summary: r.get(1)?,
                        expires_at: r.get(2)?,
                        decision: r.get(3)?,
                    })
                },
            )
            .optional()?)
        })
        .await
    }

    /// Record a decision once. The job goes back to the queue to resume.
    pub async fn decide(
        &self,
        token_hash: String,
        decision: String,
        now: i64,
    ) -> Result<DecideOutcome> {
        self.call(move |c| {
            let tx = c.transaction()?;
            let row: Option<(i64, i64, Option<String>)> = tx
                .query_row(
                    "SELECT job_id, expires_at, decision FROM confirmations WHERE token_hash = ?1",
                    [&token_hash],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()?;
            let outcome = match row {
                None => DecideOutcome::Unknown,
                Some((_, _, Some(d))) => DecideOutcome::AlreadyDecided(d),
                Some((_, exp, None)) if exp <= now => DecideOutcome::Expired,
                Some((job_id, _, None)) => {
                    tx.execute(
                        "UPDATE confirmations SET decision = ?2, decided_at = ?3 \
                         WHERE token_hash = ?1 AND decision IS NULL",
                        params![token_hash, decision, now],
                    )?;
                    tx.execute(
                        "UPDATE jobs SET status = 'queued', next_attempt_at = ?2, updated_at = ?2 \
                         WHERE id = ?1 AND status = 'awaiting_confirmation'",
                        params![job_id, now],
                    )?;
                    DecideOutcome::Recorded { job_id }
                }
            };
            tx.commit()?;
            Ok(outcome)
        })
        .await
    }

    /// Mark undecided, expired confirmations and requeue their jobs. Returns
    /// the affected job ids.
    pub async fn expire_confirmations(&self, now: i64) -> Result<Vec<i64>> {
        self.call(move |c| {
            let tx = c.transaction()?;
            let ids: Vec<i64> = {
                let mut st = tx.prepare(
                    "SELECT job_id FROM confirmations WHERE decision IS NULL AND expires_at <= ?1",
                )?;
                st.query_map([now], |r| r.get(0))?
                    .collect::<rusqlite::Result<_>>()?
            };
            tx.execute(
                "UPDATE confirmations SET decision = 'expired', decided_at = ?1 \
                 WHERE decision IS NULL AND expires_at <= ?1",
                [now],
            )?;
            for id in &ids {
                tx.execute(
                    "UPDATE jobs SET status = 'queued', next_attempt_at = ?2, updated_at = ?2 \
                     WHERE id = ?1 AND status = 'awaiting_confirmation'",
                    params![id, now],
                )?;
            }
            tx.commit()?;
            Ok(ids)
        })
        .await
    }

    /// The latest decision for a job's confirmation, if any.
    pub async fn latest_decision(&self, job_id: i64) -> Result<Option<String>> {
        self.call(move |c| {
            Ok(c.query_row(
                "SELECT decision FROM confirmations WHERE job_id = ?1 ORDER BY created_at DESC, rowid DESC LIMIT 1",
                [job_id],
                |r| r.get::<_, Option<String>>(0),
            )
            .optional()?
            .flatten())
        })
        .await
    }

    // ---- audit ----

    pub async fn audit(
        &self,
        job_id: Option<i64>,
        delivery_id: Option<&str>,
        kind: &str,
        detail: Value,
    ) -> Result<()> {
        let delivery_id = delivery_id.map(str::to_string);
        let kind = kind.to_string();
        let detail = detail.to_string();
        self.call(move |c| {
            c.execute(
                "INSERT INTO audit (ts, job_id, delivery_id, kind, detail) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![now(), job_id, delivery_id, kind, detail],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn audit_entries(&self, job_id: i64) -> Result<Vec<(String, Value)>> {
        self.call(move |c| {
            let mut st =
                c.prepare("SELECT kind, detail FROM audit WHERE job_id = ?1 ORDER BY id")?;
            let rows = st
                .query_map([job_id], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows
                .into_iter()
                .map(|(k, d)| (k, serde_json::from_str(&d).unwrap_or(Value::String(d))))
                .collect())
        })
        .await
    }

    // ---- retention ----

    /// Audio files of deliveries received before `cutoff`; their paths are
    /// cleared in the same step so each file is reported once.
    pub async fn take_expired_audio(&self, cutoff: i64) -> Result<Vec<String>> {
        self.call(move |c| {
            let tx = c.transaction()?;
            let paths: Vec<String> = {
                let mut st = tx.prepare(
                    "SELECT audio_path FROM deliveries WHERE audio_path IS NOT NULL AND received_at < ?1",
                )?;
                st.query_map([cutoff], |r| r.get(0))?
                    .collect::<rusqlite::Result<_>>()?
            };
            tx.execute(
                "UPDATE deliveries SET audio_path = NULL WHERE audio_path IS NOT NULL AND received_at < ?1",
                [cutoff],
            )?;
            tx.commit()?;
            Ok(paths)
        })
        .await
    }
}

/// Why a job could not be loaded.
enum LoadError {
    /// The row itself is bad: a column of the wrong type, invalid UTF-8, or
    /// an `AgentState` that no longer deserialises. Retrying cannot help.
    Unreadable(String),
    /// The database failed (I/O, busy...); worth another try.
    Db(anyhow::Error),
}

impl From<rusqlite::Error> for LoadError {
    fn from(e: rusqlite::Error) -> Self {
        use rusqlite::Error as E;
        match e {
            E::FromSqlConversionFailure(..)
            | E::IntegralValueOutOfRange(..)
            | E::Utf8Error(..)
            | E::InvalidColumnType(..) => LoadError::Unreadable(format!("unreadable job row: {e}")),
            e => LoadError::Db(e.into()),
        }
    }
}

fn load_job(c: &Connection, id: i64) -> Result<Option<Job>, LoadError> {
    let row = c
        .query_row(
            "SELECT j.id, j.delivery_id, j.profile, j.status, j.attempts, j.created_at, j.transcript, \
             j.transcript_source, j.agent_state, j.retry_notified, d.trigger, d.recorded_at_ms, \
             d.audio_path, d.phone_transcription, d.phone_code, j.code_auth, j.follows, \
             j.schedule_id, s.kind, s.text, s.due_at, s.created_at, \
             j.brief_run_id, b.name, b.due_at, b.manual, j.profile_keyword, j.relay_state \
             FROM jobs j JOIN deliveries d ON d.delivery_id = j.delivery_id \
             LEFT JOIN schedules s ON s.id = j.schedule_id \
             LEFT JOIN brief_runs b ON b.id = j.brief_run_id WHERE j.id = ?1",
            [id],
            |r| {
                Ok((
                    Job {
                        id: r.get(0)?,
                        delivery_id: r.get(1)?,
                        profile: r.get(2)?,
                        status: JobStatus::parse(&r.get::<_, String>(3)?),
                        attempts: r.get(4)?,
                        created_at: r.get(5)?,
                        transcript: r.get(6)?,
                        transcript_source: r.get(7)?,
                        agent_state: None,
                        retry_notified: r.get(9)?,
                        trigger: r.get(10)?,
                        recorded_at_ms: r.get(11)?,
                        audio_path: r.get(12)?,
                        phone_transcription: r.get(13)?,
                        // Unreadable code columns read as "no code": the
                        // safe side, and never a reason to quarantine.
                        phone_code: r
                            .get::<_, Option<String>>(14)?
                            .and_then(|s| serde_json::from_str(&s).ok()),
                        code_auth: r
                            .get::<_, Option<String>>(15)?
                            .and_then(|s| serde_json::from_str(&s).ok()),
                        follows: r.get(16)?,
                        schedule: None,
                        brief: None,
                        keyword: r.get(26)?,
                        relay: None,
                    },
                    r.get::<_, Option<String>>(8)?,
                    (
                        r.get::<_, Option<i64>>(17)?,
                        r.get::<_, Option<String>>(18)?,
                        r.get::<_, Option<String>>(19)?,
                        r.get::<_, Option<i64>>(20)?,
                        r.get::<_, Option<i64>>(21)?,
                    ),
                    (
                        r.get::<_, Option<i64>>(22)?,
                        r.get::<_, Option<String>>(23)?,
                        r.get::<_, Option<i64>>(24)?,
                        r.get::<_, Option<bool>>(25)?,
                    ),
                    r.get::<_, Option<String>>(27)?,
                ))
            },
        )
        .optional()?;
    let Some((mut job, state, schedule, brief, relay)) = row else {
        return Ok(None);
    };
    match brief {
        (None, ..) => {}
        (Some(run_id), Some(name), Some(due_at), Some(manual)) => {
            job.brief = Some(BriefJob {
                run_id,
                name,
                due_at,
                manual,
            });
        }
        (Some(id), ..) => {
            return Err(LoadError::Unreadable(format!(
                "the job's brief run {id} is missing"
            )));
        }
    }
    match schedule {
        (None, ..) => {}
        (Some(id), Some(kind), Some(text), Some(due_at), Some(created_at)) => {
            let kind = ScheduleKind::parse(&kind).ok_or_else(|| {
                LoadError::Unreadable(format!("schedule {id} has an unknown kind {kind:?}"))
            })?;
            job.schedule = Some(ScheduledRun {
                id,
                kind,
                text,
                due_at,
                created_at,
            });
        }
        (Some(id), ..) => {
            return Err(LoadError::Unreadable(format!(
                "the job's schedule {id} is missing"
            )));
        }
    }
    if let Some(r) = relay {
        job.relay = Some(
            serde_json::from_str(&r)
                .map_err(|e| LoadError::Unreadable(format!("decoding relay state: {e}")))?,
        );
    }
    if let Some(s) = state {
        job.agent_state = Some(
            serde_json::from_str(&s)
                .map_err(|e| LoadError::Unreadable(format!("decoding agent state: {e}")))?,
        );
    }
    Ok(Some(job))
}

/// The readable relay states of the jobs in `thread` other than `id`, with
/// a place after `seq` (`-1`: all).
fn relay_states(
    c: &Connection,
    thread: &str,
    id: i64,
    seq: i64,
) -> Result<Vec<crate::relay::RelayState>> {
    let mut st = c.prepare(
        "SELECT relay_state FROM jobs WHERE relay_thread = ?1 AND id != ?2 \
         AND COALESCE(relay_seq, 0) > ?3 AND relay_state IS NOT NULL ORDER BY relay_seq, id",
    )?;
    let rows = st
        .query_map(params![thread, id, seq], |r| r.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    // One unreadable row must not stop the others' replies.
    Ok(rows
        .iter()
        .filter_map(|s| serde_json::from_str(s).ok())
        .collect())
}

/// The delivery and queued job of brief run `run` (inside the caller's
/// transaction); also records the job on the run.
fn queue_brief_job(tx: &rusqlite::Transaction<'_>, run: i64, b: &NewBriefJob) -> Result<i64> {
    let delivery = format!("ringmaster-brief-{run}");
    tx.execute(
        "INSERT INTO deliveries (delivery_id, received_at, trigger, is_test, recorded_at_ms, \
         client, profile, outcome) VALUES (?1, ?2, ?3, 0, ?4, 'ringmaster', ?5, 'queued')",
        params![
            delivery,
            b.now,
            crate::brief::trigger(&b.name),
            b.due_at.saturating_mul(1000),
            b.profile
        ],
    )?;
    tx.execute(
        "INSERT INTO jobs (delivery_id, profile, status, next_attempt_at, created_at, updated_at, \
         transcript, transcript_source, brief_run_id) \
         VALUES (?1, ?2, 'queued', ?3, ?3, ?3, ?4, ?5, ?6)",
        params![
            delivery,
            b.profile,
            b.now,
            b.prompt,
            crate::brief::SOURCE,
            run
        ],
    )?;
    let job = tx.last_insert_rowid();
    tx.execute(
        "UPDATE brief_runs SET job_id = ?2, updated_at = ?3 WHERE id = ?1",
        params![run, job, b.now],
    )?;
    Ok(job)
}

/// Brief runs matching `filter` (which may use `?1` = `arg`), oldest first.
fn brief_runs_where(c: &Connection, filter: &str, arg: i64, limit: u32) -> Result<Vec<BriefRun>> {
    let sql = format!(
        "SELECT id, name, day, manual, due_at, created_at, status, job_id, note \
         FROM brief_runs WHERE {filter} AND ?1 = ?1 ORDER BY id LIMIT ?2"
    );
    let mut st = c.prepare(&sql)?;
    let rows = st
        .query_map(params![arg, limit], |r| {
            Ok(BriefRun {
                id: r.get(0)?,
                name: r.get(1)?,
                day: r.get(2)?,
                manual: r.get(3)?,
                due_at: r.get(4)?,
                created_at: r.get(5)?,
                status: r.get(6)?,
                job_id: r.get(7)?,
                note: r.get(8)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(rows)
}

fn load_schedule(c: &Connection, id: i64) -> Result<Option<Schedule>> {
    let mut rows = schedules_where(c, "id = ?1", id, 1)?;
    Ok(rows.pop())
}

/// Schedules matching `filter` (which may use `?1` = `arg`), by due time.
fn schedules_where(c: &Connection, filter: &str, arg: i64, limit: u32) -> Result<Vec<Schedule>> {
    let sql = format!(
        "SELECT id, kind, text, due_at, created_at, profile, source_job, status, job_id \
         FROM schedules WHERE {filter} AND ?1 = ?1 ORDER BY due_at, id LIMIT ?2"
    );
    let mut st = c.prepare(&sql)?;
    let rows = st
        .query_map(params![arg, limit], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)?,
                r.get::<_, i64>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, Option<i64>>(6)?,
                r.get::<_, String>(7)?,
                r.get::<_, Option<i64>>(8)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    rows.into_iter()
        .map(
            |(id, kind, text, due_at, created_at, profile, source_job, status, job_id)| {
                Ok(Schedule {
                    id,
                    kind: ScheduleKind::parse(&kind)
                        .with_context(|| format!("schedule {id} has an unknown kind {kind:?}"))?,
                    text,
                    due_at,
                    created_at,
                    profile,
                    source_job,
                    status,
                    job_id,
                })
            },
        )
        .collect()
}

/// Whether a finished job's conversation can take another user turn.
fn continuable(job: &Job, rules: &LinkRules) -> Result<(), &'static str> {
    if !rules.profiles.contains(&job.profile) {
        return Err("profile");
    }
    let Some(state) = &job.agent_state else {
        return Err("unreadable");
    };
    if state.follow_ups >= rules.max_follow_ups {
        return Err("limit");
    }
    let last_is_reply = state
        .messages
        .last()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        == Some("assistant");
    // Only a plain final reply: no pending turn, no capture guarantee.
    if state.final_text.is_none()
        || state.pending.is_some()
        || state.capture.is_some()
        || !last_is_reply
    {
        return Err("unusable");
    }
    Ok(())
}

/// Mark an unloadable job failed and audit it, salvaging whatever is still
/// readable so the user can be told what was lost.
fn quarantine(c: &Connection, id: i64, now: i64, reason: String) -> Result<Quarantined> {
    // Each column on its own: one bad column must not hide the others.
    let text = |r: &rusqlite::Row<'_>, i: usize| r.get::<_, Option<String>>(i).ok().flatten();
    let (delivery_id, transcript, phone) = c
        .query_row(
            "SELECT j.delivery_id, j.transcript, d.phone_transcription \
             FROM jobs j LEFT JOIN deliveries d ON d.delivery_id = j.delivery_id WHERE j.id = ?1",
            [id],
            |r| Ok((text(r, 0), text(r, 1), text(r, 2))),
        )
        .optional()?
        .unwrap_or_default();
    let error = format!("quarantined, not retried: {reason}");
    c.execute(
        "UPDATE jobs SET status = 'failed', last_error = ?2, updated_at = ?3 WHERE id = ?1",
        params![id, error, now],
    )?;
    c.execute(
        "INSERT INTO audit (ts, job_id, delivery_id, kind, detail) \
         VALUES (?1, ?2, ?3, 'job_quarantined', ?4)",
        params![
            now,
            id,
            delivery_id,
            serde_json::json!({ "error": error }).to_string()
        ],
    )?;
    Ok(Quarantined {
        id,
        delivery_id,
        heard: transcript.filter(|t| !t.trim().is_empty()).or(phone),
        error,
    })
}

fn active_lockout(c: &Connection, now: i64) -> Result<Option<Lockout>> {
    Ok(c.query_row(
        "SELECT since, until, failures FROM auth_code_lockouts \
         WHERE since <= ?1 AND until > ?1 ORDER BY until DESC LIMIT 1",
        [now],
        |r| {
            Ok(Lockout {
                since: r.get(0)?,
                until: r.get(1)?,
                failures: r.get(2)?,
            })
        },
    )
    .optional()?)
}

/// Count wrong codes and start a lockout when there are too many within
/// the window (failures from before the last lockout ended do not count
/// again).
fn record_failures(
    c: &Connection,
    job_id: i64,
    failures: u32,
    now: i64,
    rule: LockoutRule,
) -> Result<Option<Lockout>> {
    for _ in 0..failures {
        c.execute(
            "INSERT INTO auth_code_failures (ts, job_id) VALUES (?1, ?2)",
            params![now, job_id],
        )?;
    }
    // A week is far longer than any window; keep the table small.
    c.execute(
        "DELETE FROM auth_code_failures WHERE ts < ?1",
        [now - 7 * 86_400],
    )?;
    if active_lockout(c, now)?.is_some() {
        return Ok(None);
    }
    let last_end: i64 = c.query_row(
        "SELECT COALESCE(MAX(until), 0) FROM auth_code_lockouts WHERE until <= ?1",
        [now],
        |r| r.get(0),
    )?;
    let recent: i64 = c.query_row(
        "SELECT COUNT(*) FROM auth_code_failures WHERE ts > ?1 AND ts >= ?2",
        params![now - rule.window_secs as i64, last_end],
        |r| r.get(0),
    )?;
    if recent < i64::from(rule.max_failures) {
        return Ok(None);
    }
    let lockout = Lockout {
        since: now,
        until: now + rule.lockout_secs as i64,
        failures: recent,
    };
    c.execute(
        "INSERT INTO auth_code_lockouts (since, until, failures) VALUES (?1, ?2, ?3)",
        params![lockout.since, lockout.until, lockout.failures],
    )?;
    Ok(Some(lockout))
}

pub fn now() -> i64 {
    jiff::Timestamp::now().as_second()
}

/// Now, in milliseconds (follow-up windows: an answer can come within the
/// second of the question).
pub fn now_ms() -> i64 {
    jiff::Timestamp::now().as_millisecond()
}

fn check_file(path: &Path) -> CheckOutcome {
    use rusqlite::OpenFlags;
    // Never create a missing file: that would hide a deleted database.
    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let mut conn = match Connection::open_with_flags(path, flags) {
        Ok(c) => c,
        Err(e) => return CheckOutcome::Failed(class_of(&e)),
    };
    if let Err(e) = conn.busy_timeout(std::time::Duration::from_secs(5)) {
        return CheckOutcome::Failed(class_of(&e));
    }
    check_conn(&mut conn)
}

fn check_conn(conn: &mut Connection) -> CheckOutcome {
    let problems = (|| -> rusqlite::Result<Vec<String>> {
        let mut st = conn.prepare("PRAGMA quick_check")?;
        let rows = st
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    })();
    let problems = match problems {
        Ok(rows) => rows,
        Err(e) => return CheckOutcome::Failed(class_of(&e)),
    };
    if problems.len() != 1 || problems[0] != "ok" {
        // The details go to the log only (they name pages and indexes).
        tracing::error!(problems = ?problems.iter().take(10).collect::<Vec<_>>(), "PRAGMA quick_check failed");
        return CheckOutcome::Corrupt(problems.len());
    }
    // Rewrites the header page: a full disk or a read-only file fails here.
    let probe = format!("BEGIN IMMEDIATE; PRAGMA user_version = {SCHEMA_VERSION}; COMMIT;");
    if let Err(e) = conn.execute_batch(&probe) {
        let _ = conn.execute_batch("ROLLBACK");
        return CheckOutcome::Failed(class_of(&e));
    }
    CheckOutcome::Healthy
}

fn class_of(e: &rusqlite::Error) -> DbErrorClass {
    match e {
        rusqlite::Error::SqliteFailure(f, _) => DbErrorClass::from_code(f.code),
        _ => DbErrorClass::Other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn delivery(id: &str, profile: Option<&str>) -> NewDelivery {
        NewDelivery {
            delivery_id: id.into(),
            received_at: 1000,
            trigger: "double-click-hold".into(),
            is_test: false,
            recorded_at_ms: Some(999_000),
            client: Some("ring".into()),
            audio_path: Some("/data/audio/x.m4a".into()),
            audio_bytes: Some(10),
            phone_transcription: Some("hello".into()),
            profile: profile.map(Into::into),
            phone_code: None,
        }
    }

    fn ready(claim: Option<Claim>) -> Job {
        match claim {
            Some(Claim::Ready(job)) => *job,
            other => panic!("expected a ready job, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn unreadable_job_is_quarantined_not_left_at_the_head() {
        let db = Db::open_in_memory().unwrap();
        for id in ["bad", "good"] {
            db.insert_delivery(delivery(id, Some("command")), true)
                .await
                .unwrap();
        }
        db.call(|c| {
            c.execute(
                "UPDATE jobs SET agent_state = '{not json', transcript = 'turn on the hall light' \
                 WHERE delivery_id = 'bad'",
                [],
            )?;
            Ok(())
        })
        .await
        .unwrap();

        let Some(Claim::Quarantined(q)) = db.claim_next_job(1000, &[]).await.unwrap() else {
            panic!("the bad job should be quarantined");
        };
        assert_eq!(q.delivery_id.as_deref(), Some("bad"));
        assert_eq!(q.heard.as_deref(), Some("turn on the hall light"));
        assert!(q.error.contains("decoding agent state"), "{}", q.error);
        // The good job behind it is next, and the bad one never comes back.
        let good = ready(db.claim_next_job(1000, &[]).await.unwrap());
        assert_eq!(good.delivery_id, "good");
        assert_eq!(db.requeue_running(1000, &[]).await.unwrap(), 1);
        assert_eq!(
            ready(db.claim_next_job(1000, &[]).await.unwrap()).delivery_id,
            "good"
        );
        assert!(db.claim_next_job(5000, &[]).await.unwrap().is_none());
        let kinds: Vec<String> = db
            .audit_entries(q.id)
            .await
            .unwrap()
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        assert_eq!(kinds, ["job_quarantined"]);
        // A column of the wrong type is quarantined too; the phone's
        // transcription is what is left of the request.
        db.insert_delivery(delivery("typed", Some("command")), true)
            .await
            .unwrap();
        db.call(|c| {
            c.execute(
                "UPDATE jobs SET created_at = 'yesterday' WHERE delivery_id = 'typed'",
                [],
            )?;
            Ok(())
        })
        .await
        .unwrap();
        let Some(Claim::Quarantined(q)) = db.claim_next_job(1000, &[]).await.unwrap() else {
            panic!("the mistyped job should be quarantined");
        };
        assert_eq!(q.heard.as_deref(), Some("hello"));
    }

    #[tokio::test]
    async fn concurrent_claims_never_take_the_same_job() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("q.db");
        let db = Db::open(&path).unwrap();
        for i in 0..40 {
            db.insert_delivery(delivery(&format!("d{i}"), Some("command")), true)
                .await
                .unwrap();
        }
        // Separate connections, as two worker processes would have.
        let workers: Vec<_> = (0..4)
            .map(|_| {
                let db = Db::open(&path).unwrap();
                tokio::spawn(async move {
                    let mut got = Vec::new();
                    while let Some(claim) = db.claim_next_job(1000, &[]).await.unwrap() {
                        got.push(ready(Some(claim)).id);
                    }
                    got
                })
            })
            .collect();
        let mut all = Vec::new();
        for w in workers {
            all.extend(w.await.unwrap());
        }
        all.sort_unstable();
        assert_eq!(all, (1..=40).collect::<Vec<i64>>());
    }

    #[tokio::test]
    async fn dedupe_and_claim() {
        let db = Db::open_in_memory().unwrap();
        let first = db
            .insert_delivery(delivery("a", Some("command")), true)
            .await
            .unwrap();
        assert!(matches!(first, InsertOutcome::Queued { .. }));
        let again = db
            .insert_delivery(delivery("a", Some("command")), true)
            .await
            .unwrap();
        assert_eq!(again, InsertOutcome::Duplicate);
        assert!(db.delivery_exists("a").await.unwrap());

        let job = ready(db.claim_next_job(1000, &[]).await.unwrap());
        assert_eq!(job.status, JobStatus::Running);
        assert_eq!(job.attempts, 1);
        assert_eq!(job.phone_transcription.as_deref(), Some("hello"));
        assert!(db.claim_next_job(1000, &[]).await.unwrap().is_none());

        // Jobs this process is still working on are left alone...
        assert_eq!(db.requeue_running(2000, &[job.id]).await.unwrap(), 0);
        // ...anything else left running (a restart) goes back.
        assert_eq!(db.requeue_running(2000, &[]).await.unwrap(), 1);
        // A job still in flight is not claimed twice.
        assert!(db.claim_next_job(2000, &[job.id]).await.unwrap().is_none());
        assert!(db.claim_next_job(2000, &[]).await.unwrap().is_some());
    }

    #[tokio::test]
    async fn reschedule_respects_time() {
        let db = Db::open_in_memory().unwrap();
        db.insert_delivery(delivery("a", Some("command")), true)
            .await
            .unwrap();
        let job = ready(db.claim_next_job(1000, &[]).await.unwrap());
        db.reschedule(job.id, 1500, "mac asleep".into())
            .await
            .unwrap();
        assert!(db.claim_next_job(1499, &[]).await.unwrap().is_none());
        assert_eq!(db.next_due(false).await.unwrap(), Some(1500));
        assert!(db.claim_next_job(1500, &[]).await.unwrap().is_some());
    }

    #[tokio::test]
    async fn confirmations_are_one_shot_and_expire() {
        let db = Db::open_in_memory().unwrap();
        let InsertOutcome::Queued { job_id } = db
            .insert_delivery(delivery("a", Some("command")), true)
            .await
            .unwrap()
        else {
            panic!()
        };
        db.set_status(job_id, JobStatus::AwaitingConfirmation)
            .await
            .unwrap();
        db.create_confirmation("h1".into(), job_id, "lock".into(), 2000)
            .await
            .unwrap();
        assert_eq!(
            db.decide("nope".into(), "approve".into(), 1500)
                .await
                .unwrap(),
            DecideOutcome::Unknown
        );
        assert_eq!(
            db.decide("h1".into(), "approve".into(), 1500)
                .await
                .unwrap(),
            DecideOutcome::Recorded { job_id }
        );
        assert_eq!(
            db.decide("h1".into(), "deny".into(), 1501).await.unwrap(),
            DecideOutcome::AlreadyDecided("approve".into())
        );
        assert_eq!(
            db.latest_decision(job_id).await.unwrap().as_deref(),
            Some("approve")
        );
        assert_eq!(
            db.get_job(job_id).await.unwrap().unwrap().status,
            JobStatus::Queued
        );

        db.set_status(job_id, JobStatus::AwaitingConfirmation)
            .await
            .unwrap();
        db.create_confirmation("h2".into(), job_id, "lock".into(), 3000)
            .await
            .unwrap();
        assert_eq!(
            db.decide("h2".into(), "approve".into(), 3000)
                .await
                .unwrap(),
            DecideOutcome::Expired
        );
        assert_eq!(db.expire_confirmations(3000).await.unwrap(), vec![job_id]);
        assert_eq!(
            db.latest_decision(job_id).await.unwrap().as_deref(),
            Some("expired")
        );
        assert_eq!(
            db.get_job(job_id).await.unwrap().unwrap().status,
            JobStatus::Queued
        );
    }

    #[tokio::test]
    async fn corruption_on_disk_is_found_and_cleared_by_a_clean_check() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("h.db");
        let db = Db::open(&path).unwrap();
        db.insert_delivery(delivery("a", Some("command")), true)
            .await
            .unwrap();
        let limit = std::time::Duration::from_secs(10);
        assert_eq!(db.health_check(1, limit).await, CheckOutcome::Healthy);
        assert_eq!(db.status().snapshot().last_check, Some(1));

        Connection::open(&path)
            .unwrap()
            .execute_batch("PRAGMA wal_checkpoint(TRUNCATE)")
            .unwrap();
        let good = std::fs::read(&path).unwrap();
        let mut bad = good.clone();
        bad[..16].copy_from_slice(b"not a database!!");
        std::fs::write(&path, &bad).unwrap();

        assert_eq!(
            db.health_check(2, limit).await,
            CheckOutcome::Failed(DbErrorClass::NotADatabase)
        );
        let h = db.status().snapshot();
        assert!(
            h.corrupt.as_deref().unwrap().contains("SQLITE_NOTADB"),
            "{h:?}"
        );
        assert!(db.status().refuse_writes().is_some());

        std::fs::write(&path, &good).unwrap();
        assert_eq!(db.health_check(3, limit).await, CheckOutcome::Healthy);
        assert_eq!(db.status().snapshot().corrupt, None);
        assert!(db.status().refuse_writes().is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn health_checks_never_make_other_statements_fail() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("c.db")).unwrap();
        db.insert_delivery(delivery("a", Some("command")), true)
            .await
            .unwrap();
        let checker = {
            let db = db.clone();
            tokio::spawn(async move {
                for i in 0..100 {
                    let out = db.health_check(i, std::time::Duration::from_secs(10)).await;
                    assert!(
                        matches!(out, CheckOutcome::Healthy | CheckOutcome::StillRunning),
                        "{out:?}"
                    );
                }
            })
        };
        // Read-then-write transactions, as the sweeps and `decide` run.
        for i in 0..300 {
            db.take_expired_audio(0).await.unwrap();
            db.expire_confirmations(i).await.unwrap();
        }
        checker.await.unwrap();
        assert_eq!(db.status().snapshot().consecutive_failures, 0);
    }

    #[tokio::test]
    async fn failing_statements_are_classified_and_a_write_probe_clears_them() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("r.db")).unwrap();
        // Writes on this connection now fail with SQLITE_READONLY.
        db.call(|c| Ok(c.pragma_update(None, "query_only", true)?))
            .await
            .unwrap();
        for id in ["a", "b", "c"] {
            assert!(
                db.insert_delivery(delivery(id, Some("command")), true)
                    .await
                    .is_err()
            );
        }
        let h = db.status().snapshot();
        assert_eq!(h.storage, Some(DbErrorClass::ReadOnly));
        assert_eq!(h.consecutive_failures, 3);
        assert_eq!(h.last_error, Some(DbErrorClass::ReadOnly));
        // A read does not prove writes work again...
        db.queue_depth().await.unwrap();
        assert_eq!(db.status().snapshot().consecutive_failures, 0);
        assert_eq!(db.status().snapshot().storage, Some(DbErrorClass::ReadOnly));
        // ...a write probe does.
        db.call(|c| Ok(c.pragma_update(None, "query_only", false)?))
            .await
            .unwrap();
        assert_eq!(
            db.health_check(5, std::time::Duration::from_secs(10)).await,
            CheckOutcome::Healthy
        );
        assert_eq!(db.status().snapshot().storage, None);
        // Errors about the data are not database health problems.
        let data = anyhow::Error::new(rusqlite::Error::InvalidColumnType(
            0,
            "x".into(),
            rusqlite::types::Type::Null,
        ));
        assert_eq!(classify(&data), None);
        let full = anyhow::Error::new(rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_FULL),
            None,
        ))
        .context("inserting");
        assert_eq!(classify(&full), Some(DbErrorClass::Full));
    }

    #[tokio::test]
    async fn queue_stats_report_the_oldest_due_job() {
        let db = Db::open_in_memory().unwrap();
        for id in ["a", "b"] {
            db.insert_delivery(delivery(id, Some("command")), true)
                .await
                .unwrap();
        }
        let job = ready(db.claim_next_job(1000, &[]).await.unwrap());
        let s = db.queue_stats(1600).await.unwrap();
        assert_eq!(
            s,
            QueueStats {
                oldest_due: Some((job.id + 1, 1000)),
                due: 1,
                running: 1
            }
        );
        assert_eq!(db.queue_stats(999).await.unwrap().due, 0);
    }

    #[tokio::test]
    async fn audio_retention() {
        let db = Db::open_in_memory().unwrap();
        db.insert_delivery(delivery("a", Some("command")), true)
            .await
            .unwrap();
        assert!(db.take_expired_audio(1000).await.unwrap().is_empty());
        assert_eq!(
            db.take_expired_audio(1001).await.unwrap(),
            vec!["/data/audio/x.m4a".to_string()]
        );
        assert!(db.take_expired_audio(5000).await.unwrap().is_empty());
    }

    const RULE: LockoutRule = LockoutRule {
        max_failures: 3,
        window_secs: 600,
        lockout_secs: 900,
    };

    #[tokio::test]
    async fn wrong_codes_lock_out_persist_and_expire() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        let db = Db::open(&path).unwrap();
        db.insert_delivery(delivery("a", Some("command")), true)
            .await
            .unwrap();
        let job = ready(db.claim_next_job(1000, &[]).await.unwrap());
        let auth = crate::authcode::CodeAuth::default();
        let save = |failures, now| {
            db.save_transcript_with_codes(
                job.id,
                "t".into(),
                "primary".into(),
                auth.clone(),
                failures,
                now,
                RULE,
            )
        };
        assert_eq!(save(1, 1000).await.unwrap(), None);
        // Out of the window by now: still only two recent ones.
        assert_eq!(save(1, 1700).await.unwrap(), None);
        assert_eq!(save(1, 1800).await.unwrap(), None);
        let l = save(1, 1900).await.unwrap().unwrap();
        assert_eq!(
            l,
            Lockout {
                since: 1900,
                until: 2800,
                failures: 3
            }
        );
        // More wrong codes during a lockout start nothing new.
        assert_eq!(save(1, 1950).await.unwrap(), None);
        assert_eq!(db.active_lockout(2799).await.unwrap(), Some(l));
        drop(db);
        // A restart keeps it, and it ends on time.
        let db = Db::open(&path).unwrap();
        assert_eq!(db.active_lockout(2000).await.unwrap(), Some(l));
        assert_eq!(db.active_lockout(2800).await.unwrap(), None);
        // Failures from before the lockout ended do not count again.
        let job = db.get_job(job.id).await.unwrap().unwrap();
        let again = db
            .save_transcript_with_codes(job.id, "t".into(), "p".into(), auth, 1, 2801, RULE)
            .await
            .unwrap();
        assert_eq!(again, None);
        assert!(job.code_auth.is_some());
    }

    #[tokio::test]
    async fn version_1_databases_are_migrated_and_their_jobs_still_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("old.db");
        {
            let c = Connection::open(&path).unwrap();
            c.execute_batch(MIGRATION_1).unwrap();
            c.pragma_update(None, "user_version", 1).unwrap();
            c.execute(
                "INSERT INTO deliveries (delivery_id, received_at, trigger, is_test, outcome, \
                 phone_transcription, profile) VALUES ('d', 1000, 't', 0, 'queued', 'hi', 'command')",
                [],
            )
            .unwrap();
            c.execute(
                "INSERT INTO jobs (delivery_id, profile, status, next_attempt_at, created_at, updated_at) \
                 VALUES ('d', 'command', 'queued', 1000, 1000, 1000)",
                [],
            )
            .unwrap();
        }
        let db = Db::open(&path).unwrap();
        let job = ready(db.claim_next_job(1000, &[]).await.unwrap());
        assert_eq!(job.phone_transcription.as_deref(), Some("hi"));
        assert!(job.phone_code.is_none() && job.code_auth.is_none());
        assert_eq!(
            (job.profile.as_str(), job.keyword.as_deref()),
            ("command", None)
        );
        assert_eq!(db.active_lockout(1000).await.unwrap(), None);
        drop(db);
        // Opening again does not run the migration twice.
        Db::open(&path).unwrap();
    }
    #[tokio::test]
    async fn a_keyword_switches_the_profile_only_before_the_conversation_starts() {
        let db = Db::open_in_memory().unwrap();
        db.insert_delivery(delivery("d1", Some("command")), true)
            .await
            .unwrap();
        assert!(
            db.route_by_keyword(1, "capture".into(), "make a note".into())
                .await
                .unwrap()
        );
        let job = db.get_job(1).await.unwrap().unwrap();
        assert_eq!(
            (job.profile.as_str(), job.keyword.as_deref()),
            ("capture", Some("make a note"))
        );
        // The delivery keeps the gesture's profile.
        let gesture: String = db
            .call(|c| Ok(c.query_row("SELECT profile FROM deliveries", [], |r| r.get(0))?))
            .await
            .unwrap();
        assert_eq!(gesture, "command");
        // A started job keeps its profile.
        db.save_agent_state(1, &AgentState::default())
            .await
            .unwrap();
        assert!(
            !db.route_by_keyword(1, "command".into(), "turn on".into())
                .await
                .unwrap()
        );
        assert_eq!(db.get_job(1).await.unwrap().unwrap().profile, "capture");
    }

    /// A finished job of `profile` recorded and received at `at`, that
    /// replied at `at + 10`, its window open until `until`.
    async fn replied(db: &Db, id: &str, profile: &str, at: i64, until: Option<i64>) -> i64 {
        let job = queued(db, id, profile, at).await;
        let state = AgentState {
            model: "m".into(),
            messages: vec![
                serde_json::json!({"role": "user", "content": "q"}),
                serde_json::json!({"role": "assistant", "content": "Which one?"}),
            ],
            final_text: Some("Which one?".into()),
            ..Default::default()
        };
        db.save_agent_state(job, &state).await.unwrap();
        db.finish_job(job, JobStatus::Done, Some("Which one?".into()), None)
            .await
            .unwrap();
        db.set_reply(job, at + 10, until).await.unwrap();
        job
    }

    async fn queued(db: &Db, id: &str, profile: &str, at: i64) -> i64 {
        let mut d = delivery(id, Some(profile));
        d.received_at = at;
        d.recorded_at_ms = Some(at * 1000);
        match db.insert_delivery(d, true).await.unwrap() {
            InsertOutcome::Queued { job_id } => job_id,
            other => panic!("{other:?}"),
        }
    }

    fn rules(profiles: &[&str]) -> LinkRules {
        LinkRules {
            profiles: profiles.iter().map(|p| p.to_string()).collect(),
            max_follow_ups: 3,
            new_request: false,
        }
    }

    async fn link(db: &Db, id: i64, origin: i64, rules: LinkRules) -> Link {
        db.link_follow_up(id, origin, rules).await.unwrap()
    }

    #[tokio::test]
    async fn follow_ups_link_inside_the_window_only() {
        let db = Db::open_in_memory().unwrap();
        let a = replied(&db, "a", "command", 1000, Some(1190)).await;
        // Recorded before the reply, after the window, or answering another
        // profile: a new conversation.
        let b = queued(&db, "b", "command", 1005).await;
        assert!(matches!(
            link(&db, b, 1005, rules(&["command"])).await,
            Link::None
        ));
        assert!(matches!(
            link(&db, b, 1191, rules(&["command"])).await,
            Link::None
        ));
        assert!(matches!(
            link(&db, b, 1100, rules(&["other"])).await,
            Link::None
        ));
        // "New request" inside the window: reported, not linked.
        let mut r = rules(&["command"]);
        r.new_request = true;
        assert!(matches!(
            link(&db, b, 1100, r).await,
            Link::Fallback { previous, reason: "new_request" } if previous == a
        ));
        // Inside the window: linked to A.
        match link(&db, b, 1100, rules(&["command"])).await {
            Link::Continue { head, conversation } => {
                assert_eq!((head.id, conversation), (a, a));
                assert_eq!(head.agent_state.unwrap().messages.len(), 2);
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(db.get_job(b).await.unwrap().unwrap().follows, Some(a));
        // Asking again (an attempt that stopped before saving) links the
        // same job, whatever the window says now.
        assert!(matches!(
            link(&db, b, 5000, rules(&["command"])).await,
            Link::Continue { head, .. } if head.id == a
        ));
        // A later reply without a window closes A's.
        let c = replied(&db, "c", "command", 1120, None).await;
        let d = queued(&db, "d", "command", 1140).await;
        assert!(matches!(
            link(&db, d, 1140, rules(&["command"])).await,
            Link::None
        ));
        let _ = c;
    }

    #[tokio::test]
    async fn two_recordings_never_extend_the_same_job() {
        let db = Db::open_in_memory().unwrap();
        let a = replied(&db, "a", "command", 1000, Some(1190)).await;
        let b = queued(&db, "b", "command", 1100).await;
        let c = queued(&db, "c", "command", 1101).await;
        let _b_claim = db.claim_next_job(2000, &[]).await.unwrap();
        assert!(
            matches!(link(&db, b, 1100, rules(&["command"])).await, Link::Continue { head, .. } if head.id == a)
        );
        // B is running: C waits for it, then continues B, not A.
        assert!(
            matches!(link(&db, c, 1101, rules(&["command"])).await, Link::Wait { head } if head == b)
        );
        db.defer(b, 2000).await.unwrap();
        assert!(
            matches!(link(&db, c, 1101, rules(&["command"])).await, Link::Wait { head } if head == b)
        );
        let state = AgentState {
            messages: vec![
                serde_json::json!({"role": "user", "content": "q"}),
                serde_json::json!({"role": "assistant", "content": "a"}),
                serde_json::json!({"role": "user", "content": "b"}),
                serde_json::json!({"role": "assistant", "content": "done"}),
            ],
            final_text: Some("done".into()),
            follow_ups: 1,
            ..Default::default()
        };
        db.save_agent_state(b, &state).await.unwrap();
        db.finish_job(b, JobStatus::Done, None, None).await.unwrap();
        match link(&db, c, 1101, rules(&["command"])).await {
            Link::Continue { head, conversation } => {
                assert_eq!((head.id, conversation), (b, a));
                assert_eq!(head.agent_state.unwrap().messages.len(), 4);
            }
            other => panic!("{other:?}"),
        }
        let job = db.get_job(c).await.unwrap().unwrap();
        assert_eq!(job.follows, Some(b));
        // The deferred attempt was not counted.
        assert_eq!(db.get_job(b).await.unwrap().unwrap().attempts, 0);
    }

    #[tokio::test]
    async fn conversations_that_cannot_continue_fall_back() {
        let db = Db::open_in_memory().unwrap();
        let fallback = |l: Link| match l {
            Link::Fallback { reason, .. } => reason,
            other => panic!("{other:?}"),
        };
        // Waiting for Approve/Deny, failed, unreadable, at the limit.
        let a = replied(&db, "a", "command", 1000, Some(1190)).await;
        let b = queued(&db, "b", "command", 1100).await;
        db.set_status(a, JobStatus::AwaitingConfirmation)
            .await
            .unwrap();
        assert_eq!(
            fallback(link(&db, b, 1100, rules(&["command"])).await),
            "awaiting_confirmation"
        );
        db.set_status(a, JobStatus::Failed).await.unwrap();
        assert_eq!(
            fallback(link(&db, b, 1100, rules(&["command"])).await),
            "previous_failed"
        );
        db.set_status(a, JobStatus::Done).await.unwrap();
        let mut r = rules(&["command"]);
        r.max_follow_ups = 0;
        assert_eq!(fallback(link(&db, b, 1100, r).await), "limit");
        db.call(move |c| {
            c.execute(
                "UPDATE jobs SET agent_state = '{not json' WHERE id = ?1",
                [a],
            )?;
            Ok(())
        })
        .await
        .unwrap();
        assert_eq!(
            fallback(link(&db, b, 1100, rules(&["command"])).await),
            "unreadable"
        );
        // None of these linked anything.
        assert_eq!(db.get_job(b).await.unwrap().unwrap().follows, None);
        // A reply that is not a plain final answer cannot take a turn.
        let c = replied(&db, "c", "command", 2000, Some(2190)).await;
        let mut job = db.get_job(c).await.unwrap().unwrap();
        let state = job.agent_state.as_mut().unwrap();
        state.messages.pop();
        db.save_agent_state(c, state).await.unwrap();
        let d = queued(&db, "d", "command", 2100).await;
        assert_eq!(
            fallback(link(&db, d, 2100, rules(&["command"])).await),
            "unusable"
        );
    }

    #[tokio::test]
    async fn version_2_databases_get_the_follow_up_columns() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v2.db");
        {
            let c = Connection::open(&path).unwrap();
            c.execute_batch(MIGRATION_1).unwrap();
            c.execute_batch(MIGRATION_2).unwrap();
            c.execute(
                "INSERT INTO deliveries (delivery_id, received_at, trigger, is_test, outcome, \
                 phone_transcription, profile) VALUES ('d', 1000, 't', 0, 'queued', 'hi', 'command')",
                [],
            )
            .unwrap();
            c.execute(
                "INSERT INTO jobs (delivery_id, profile, status, next_attempt_at, created_at, updated_at) \
                 VALUES ('d', 'command', 'queued', 1000, 1000, 1000)",
                [],
            )
            .unwrap();
        }
        let db = Db::open(&path).unwrap();
        let job = ready(db.claim_next_job(1000, &[]).await.unwrap());
        assert_eq!(job.follows, None);
        assert!(matches!(
            link(&db, job.id, 1000, rules(&["command"])).await,
            Link::None
        ));
    }

    fn new_schedule(kind: ScheduleKind, due_at: i64, call: &str) -> NewSchedule {
        NewSchedule {
            kind,
            text: "Check the oven".into(),
            due_at,
            now: 1000,
            profile: "command".into(),
            source_job: 1,
            source_call: call.into(),
            max_pending: 2,
        }
    }

    fn created(c: ScheduleCreated) -> Schedule {
        match c {
            ScheduleCreated::Created(s) => s,
            other => panic!("expected a new schedule, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn schedules_are_stored_once_per_call_and_capped() {
        let db = Db::open_in_memory().unwrap();
        let a = created(
            db.create_schedule(new_schedule(ScheduleKind::Message, 2000, "toolu_1"))
                .await
                .unwrap(),
        );
        assert_eq!(
            (a.status.as_str(), a.due_at, a.job_id),
            ("pending", 2000, None)
        );
        // The same call run again (at-least-once) finds it.
        assert_eq!(
            db.create_schedule(new_schedule(ScheduleKind::Message, 2500, "toolu_1"))
                .await
                .unwrap(),
            ScheduleCreated::Existing(a.clone())
        );
        let b = created(
            db.create_schedule(new_schedule(ScheduleKind::Request, 1500, "toolu_2"))
                .await
                .unwrap(),
        );
        assert_eq!(
            db.create_schedule(new_schedule(ScheduleKind::Message, 3000, "toolu_3"))
                .await
                .unwrap(),
            ScheduleCreated::Full
        );
        // Soonest first.
        let ids: Vec<i64> = db
            .pending_schedules(10)
            .await
            .unwrap()
            .iter()
            .map(|s| s.id)
            .collect();
        assert_eq!(ids, vec![b.id, a.id]);
        // Cancelling frees a place; a cancelled one stays cancelled.
        assert!(matches!(
            db.cancel_schedule(a.id, 1100).await.unwrap(),
            ScheduleCancelled::Cancelled(s) if s.status == "cancelled"
        ));
        assert!(matches!(
            db.cancel_schedule(a.id, 1100).await.unwrap(),
            ScheduleCancelled::NotPending(_)
        ));
        assert_eq!(
            db.cancel_schedule(99, 1100).await.unwrap(),
            ScheduleCancelled::Unknown
        );
        created(
            db.create_schedule(new_schedule(ScheduleKind::Message, 3000, "toolu_3"))
                .await
                .unwrap(),
        );
    }

    #[tokio::test]
    async fn due_schedules_become_queued_jobs_once() {
        let db = Db::open_in_memory().unwrap();
        let s = created(
            db.create_schedule(new_schedule(ScheduleKind::Request, 2000, "toolu_1"))
                .await
                .unwrap(),
        );
        assert_eq!(db.next_due(false).await.unwrap(), None);
        assert_eq!(db.next_due(true).await.unwrap(), Some(2000));
        assert!(db.due_schedules(1999, 10).await.unwrap().is_empty());
        assert_eq!(db.due_schedules(2000, 10).await.unwrap().len(), 1);

        let job_id = db.fire_schedule(s.id, 2010).await.unwrap().unwrap();
        assert_eq!(db.fire_schedule(s.id, 2010).await.unwrap(), None);
        assert!(db.due_schedules(3000, 10).await.unwrap().is_empty());
        assert!(matches!(
            db.cancel_schedule(s.id, 2011).await.unwrap(),
            ScheduleCancelled::NotPending(s) if s.status == "fired" && s.job_id == Some(job_id)
        ));

        let job = ready(db.claim_next_job(2010, &[]).await.unwrap());
        assert_eq!(job.id, job_id);
        assert_eq!(job.transcript.as_deref(), Some("Check the oven"));
        assert_eq!(job.transcript_source.as_deref(), Some("schedule"));
        assert_eq!(job.trigger, "schedule");
        assert_eq!(job.code_auth, None);
        // Its time is the due time, not when it was queued.
        assert_eq!(job.origin(), 2000);
        assert_eq!(
            job.schedule,
            Some(ScheduledRun {
                id: s.id,
                kind: ScheduleKind::Request,
                text: "Check the oven".into(),
                due_at: 2000,
                created_at: 1000,
            })
        );
    }

    #[tokio::test]
    async fn missed_schedules_are_dropped_and_cancelled_ones_never_fire() {
        let db = Db::open_in_memory().unwrap();
        let a = created(
            db.create_schedule(new_schedule(ScheduleKind::Message, 2000, "toolu_1"))
                .await
                .unwrap(),
        );
        let b = created(
            db.create_schedule(new_schedule(ScheduleKind::Message, 2000, "toolu_2"))
                .await
                .unwrap(),
        );
        db.cancel_schedule(b.id, 1500).await.unwrap();
        assert_eq!(db.fire_schedule(b.id, 2000).await.unwrap(), None);
        let dropped = db.drop_schedule(a.id, 9000).await.unwrap().unwrap();
        assert_eq!(dropped.status, "dropped");
        assert_eq!(db.drop_schedule(a.id, 9000).await.unwrap(), None);
        assert_eq!(db.fire_schedule(a.id, 9000).await.unwrap(), None);
        assert_eq!(db.queue_depth().await.unwrap(), 0);
    }

    #[tokio::test]
    async fn schedules_survive_a_restart_and_old_databases_get_the_table() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v3.db");
        {
            let c = Connection::open(&path).unwrap();
            for m in [MIGRATION_1, MIGRATION_2, MIGRATION_3] {
                c.execute_batch(m).unwrap();
            }
            c.execute(
                "INSERT INTO deliveries (delivery_id, received_at, trigger, is_test, outcome, \
                 phone_transcription, profile) VALUES ('d', 1000, 't', 0, 'queued', 'hi', 'command')",
                [],
            )
            .unwrap();
            c.execute(
                "INSERT INTO jobs (delivery_id, profile, status, next_attempt_at, created_at, updated_at) \
                 VALUES ('d', 'command', 'queued', 1000, 1000, 1000)",
                [],
            )
            .unwrap();
        }
        {
            let db = Db::open(&path).unwrap();
            let job = ready(db.claim_next_job(1000, &[]).await.unwrap());
            assert_eq!(job.schedule, None);
            created(
                db.create_schedule(new_schedule(ScheduleKind::Message, 5000, "toolu_1"))
                    .await
                    .unwrap(),
            );
        }
        // "Restarted": the schedule is still there and fires.
        let db = Db::open(&path).unwrap();
        let due = db.due_schedules(5000, 10).await.unwrap();
        assert_eq!(due.len(), 1);
        assert!(db.fire_schedule(due[0].id, 5001).await.unwrap().is_some());
    }

    fn brief_job(day: &str, due_at: i64, now: i64) -> NewBriefJob {
        NewBriefJob {
            name: "morning".into(),
            day: day.into(),
            due_at,
            now,
            profile: "brief".into(),
            prompt: "Summarise today.".into(),
        }
    }

    #[tokio::test]
    async fn a_brief_runs_once_per_day_even_across_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("briefs.db");
        let job = {
            let db = Db::open(&path).unwrap();
            assert!(!db.brief_done("morning", "2026-11-30").await.unwrap());
            let BriefFired::Queued(job) = db
                .fire_brief(brief_job("2026-11-30", 1000, 1005))
                .await
                .unwrap()
            else {
                panic!("not queued");
            };
            assert_eq!(
                db.fire_brief(brief_job("2026-11-30", 1000, 1010))
                    .await
                    .unwrap(),
                BriefFired::AlreadyDone
            );
            job
        };
        // "Restarted".
        let db = Db::open(&path).unwrap();
        assert!(db.brief_done("morning", "2026-11-30").await.unwrap());
        assert_eq!(
            db.fire_brief(brief_job("2026-11-30", 1000, 2000))
                .await
                .unwrap(),
            BriefFired::AlreadyDone
        );
        assert!(
            !db.skip_brief("morning", "2026-11-30", 1000, 9000, "late")
                .await
                .unwrap()
        );
        assert_eq!(db.queue_depth().await.unwrap(), 1);
        let j = ready(db.claim_next_job(2000, &[]).await.unwrap());
        assert_eq!(j.id, job);
        assert_eq!(j.trigger, "brief:morning");
        assert_eq!(j.profile, "brief");
        assert_eq!(j.transcript.as_deref(), Some("Summarise today."));
        assert_eq!(j.transcript_source.as_deref(), Some("brief"));
        assert_eq!(j.code_auth, None);
        assert_eq!(j.schedule, None);
        assert_eq!(j.origin(), 1000);
        assert_eq!(
            j.brief,
            Some(BriefJob {
                run_id: 1,
                name: "morning".into(),
                due_at: 1000,
                manual: false
            })
        );
        // The next day is a new run; a skipped day stays skipped.
        assert!(
            db.skip_brief("morning", "2026-12-01", 87_400, 99_000, "late")
                .await
                .unwrap()
        );
        assert!(db.brief_done("morning", "2026-12-01").await.unwrap());
        assert_eq!(
            db.fire_brief(brief_job("2026-12-01", 87_400, 99_001))
                .await
                .unwrap(),
            BriefFired::AlreadyDone
        );
        // Another brief on the same day is its own.
        let mut evening = brief_job("2026-11-30", 1000, 1005);
        evening.name = "evening".into();
        assert!(matches!(
            db.fire_brief(evening).await.unwrap(),
            BriefFired::Queued(_)
        ));
    }

    #[tokio::test]
    async fn manual_brief_requests_are_queued_once_or_closed() {
        let db = Db::open_in_memory().unwrap();
        // Manual runs do not count as the day's scheduled run, and there
        // may be several.
        let a = db
            .request_brief("morning", "2026-11-30", 1000)
            .await
            .unwrap();
        let b = db
            .request_brief("morning", "2026-11-30", 1001)
            .await
            .unwrap();
        assert!(!db.brief_done("morning", "2026-11-30").await.unwrap());
        let ids: Vec<i64> = db
            .requested_briefs(10)
            .await
            .unwrap()
            .iter()
            .map(|r| r.id)
            .collect();
        assert_eq!(ids, vec![a, b]);
        let job = db
            .queue_requested_brief(a, brief_job("2026-11-30", 1002, 1002))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            db.queue_requested_brief(a, brief_job("2026-11-30", 1003, 1003))
                .await
                .unwrap(),
            None
        );
        let run = db.get_brief_run(a).await.unwrap().unwrap();
        assert_eq!((run.status.as_str(), run.job_id), ("queued", Some(job)));
        let j = ready(db.claim_next_job(1002, &[]).await.unwrap());
        assert!(j.brief.as_ref().unwrap().manual);
        // Withdrawn before the service saw it: never queued.
        assert!(
            db.close_brief_request(b, "withdrawn", "too slow", 1050)
                .await
                .unwrap()
        );
        assert!(
            !db.close_brief_request(b, "refused", "x", 1051)
                .await
                .unwrap()
        );
        assert_eq!(
            db.queue_requested_brief(b, brief_job("2026-11-30", 1060, 1060))
                .await
                .unwrap(),
            None
        );
        let run = db.get_brief_run(b).await.unwrap().unwrap();
        assert_eq!(
            (run.status.as_str(), run.note.as_deref()),
            ("withdrawn", Some("too slow"))
        );
        assert!(db.requested_briefs(10).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn version_4_databases_get_the_brief_runs_table() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v4.db");
        {
            let c = Connection::open(&path).unwrap();
            for m in [MIGRATION_1, MIGRATION_2, MIGRATION_3, MIGRATION_4] {
                c.execute_batch(m).unwrap();
            }
            c.execute(
                "INSERT INTO deliveries (delivery_id, received_at, trigger, is_test, outcome, \
                 phone_transcription, profile) VALUES ('d', 1000, 't', 0, 'queued', 'hi', 'command')",
                [],
            )
            .unwrap();
            c.execute(
                "INSERT INTO jobs (delivery_id, profile, status, next_attempt_at, created_at, updated_at) \
                 VALUES ('d', 'command', 'queued', 1000, 1000, 1000)",
                [],
            )
            .unwrap();
        }
        let db = Db::open(&path).unwrap();
        let job = ready(db.claim_next_job(1000, &[]).await.unwrap());
        assert_eq!(job.brief, None);
        assert!(matches!(
            db.fire_brief(brief_job("2026-11-30", 1000, 1005))
                .await
                .unwrap(),
            BriefFired::Queued(_)
        ));
    }
}

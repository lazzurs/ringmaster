//! Relays: a profile with `relay = { kind = "...", ... }` forwards the
//! transcript, exactly as heard, to a chat destination instead of running
//! the agent, and passes the replies it gets there back to the user
//! (ntfy, and `[reply.speech]`). No model is involved.
//!
//! The only transport so far is Slack ([`slack`]): post in a channel with
//! an app's bot token, mentioning another member (an AI agent that is
//! itself a Slack app), then watch the post's thread for that member's
//! replies. Another transport (e-mail, say) is a new [`RelayConfig`]
//! variant and a [`Transport`] implementation; the job flow
//! (`src/relay/job.rs`) only sees the trait.
//!
//! Waiting for a reply never holds a worker slot: after posting, the job
//! goes back to the queue (`Db::relay_wait`) with its progress in
//! `jobs.relay_state` and comes back for each look at the thread, quickly
//! at first and then less often ([`poll_delay`]). The state survives
//! restarts like any queued job.

pub mod job;
pub mod slack;

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::{Config, RelayConfig};

/// How a transport call failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportError {
    /// Told to slow down (HTTP 429 or `ratelimited`), with the wait asked
    /// for in seconds, if given.
    RateLimited { retry_after: Option<u64> },
    /// Worth another try later (network, timeouts, server errors). `kind`
    /// is a fixed word for metrics.
    Transient { kind: &'static str, message: String },
    /// Will not work until the setup is fixed (token, scopes, channel).
    Permanent { kind: &'static str, message: String },
}

impl TransportError {
    /// A fixed word for metrics: `ratelimited`, `network`, `server`,
    /// `auth`, `scope`, `channel`, `http`, `other`.
    pub fn kind(&self) -> &'static str {
        match self {
            TransportError::RateLimited { .. } => "ratelimited",
            TransportError::Transient { kind, .. } | TransportError::Permanent { kind, .. } => kind,
        }
    }
}

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TransportError::RateLimited {
                retry_after: Some(s),
            } => write!(f, "rate limited by Slack (retry after {s} s)"),
            TransportError::RateLimited { retry_after: None } => {
                write!(f, "rate limited by Slack")
            }
            TransportError::Transient { message, .. }
            | TransportError::Permanent { message, .. } => f.write_str(message),
        }
    }
}

/// A message in a relay thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Incoming {
    /// Its id, which also orders it (Slack: `ts`, `<seconds>.<micros>`).
    pub ts: String,
    /// Who wrote it (Slack: a member id), when the transport says.
    pub author: Option<String>,
    /// When it was last edited, if it was (same format as `ts`).
    pub edited_ts: Option<String>,
    /// Plain text for a notification.
    pub text: String,
}

/// Where a relay posts and reads its replies.
#[async_trait]
pub trait Transport: Send + Sync {
    /// Post `text` (in `thread`, when given); returns the post's id.
    async fn post(&self, text: &str, thread: Option<&str>) -> Result<String, TransportError>;
    /// The messages of `thread` newer than `oldest`.
    async fn replies(&self, thread: &str, oldest: &str) -> Result<Vec<Incoming>, TransportError>;
}

/// One relay profile, ready to use.
pub struct Relay {
    pub config: RelayConfig,
    pub transport: Arc<dyn Transport>,
}

impl Relay {
    /// The member whose replies are passed on (Slack: `mention`).
    pub fn replier(&self) -> &str {
        match &self.config {
            RelayConfig::Slack(s) => &s.mention,
        }
    }

    /// Where it posts (Slack: the channel id); part of the thread key.
    pub fn destination(&self) -> &str {
        match &self.config {
            RelayConfig::Slack(s) => &s.channel,
        }
    }

    /// The message to post: the mention, then the transcript.
    pub fn message(&self, transcript: &str) -> String {
        match &self.config {
            RelayConfig::Slack(s) => format!("<@{}> {}", s.mention, slack_escape(transcript)),
        }
    }
}

/// The relay profiles, by profile name.
#[derive(Default)]
pub struct Relays {
    relays: HashMap<String, Relay>,
}

impl Relays {
    /// Build every relay profile's transport, reading each token with
    /// `secret` (`config::secret_from_env` in production). A token that is
    /// not set is a warning, not an error: those relays fail their jobs
    /// with the transcript in the notification, and everything else runs.
    pub fn from_config(
        config: &Config,
        secret: impl Fn(&str) -> anyhow::Result<Option<String>>,
    ) -> anyhow::Result<(Self, Vec<String>)> {
        let mut relays = HashMap::new();
        let mut warnings = Vec::new();
        for (name, p) in &config.profiles {
            let Some(cfg) = &p.relay else { continue };
            let var = cfg.token_env();
            let token = match secret(var) {
                Ok(Some(t)) => Some(t),
                Ok(None) => {
                    warnings.push(format!(
                        "profile {name}: {var} is not set; its relays fail until it is"
                    ));
                    None
                }
                Err(e) => {
                    warnings.push(format!(
                        "profile {name}: {e:#}; its relays fail until it is fixed"
                    ));
                    None
                }
            };
            let transport: Arc<dyn Transport> = match cfg {
                RelayConfig::Slack(s) => Arc::new(slack::Slack::new(s, token)?),
            };
            relays.insert(
                name.clone(),
                Relay {
                    config: cfg.clone(),
                    transport,
                },
            );
        }
        Ok((Self { relays }, warnings))
    }

    /// With these transports (tests).
    pub fn with(relays: HashMap<String, Relay>) -> Self {
        Self { relays }
    }

    pub fn get(&self, profile: &str) -> Option<&Relay> {
        self.relays.get(profile)
    }
}

/// Where a relay job is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// Waiting for Approve/Deny (`relay.confirm`).
    Confirming,
    /// About to post, or a post failed and will be tried again.
    Posting,
    /// Posted; watching the thread for replies.
    Watching,
    /// Finished.
    Done,
}

/// A message seen in the thread: its id and a hash of its text (an edit
/// changes it).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Seen {
    pub ts: String,
    pub hash: String,
}

/// A relay job's progress, saved in `jobs.relay_state` after every step.
/// Fields are `serde(default)`: states saved by this version must keep
/// loading after later changes (as `AgentState`, invariant 7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelayState {
    /// The transport (`slack`).
    pub kind: String,
    pub stage: Stage,
    /// Where it posts (Slack: the channel id).
    #[serde(default)]
    pub destination: String,
    /// The thread: this job's own post, or (a follow-up) the post that
    /// started it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread: Option<String>,
    /// This job's post.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post: Option<String>,
    /// Its place in the thread: 0 started it, 1 is the first follow-up.
    #[serde(default)]
    pub place: u32,
    #[serde(default)]
    pub post_attempts: u32,
    /// Unix seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub posted_at: Option<i64>,
    /// Replies are watched for until then (Unix seconds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub watch_until: Option<i64>,
    #[serde(default)]
    pub polls: u32,
    /// Looks at the thread that failed in a row.
    #[serde(default)]
    pub poll_errors: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    /// Replies passed on.
    #[serde(default)]
    pub replies: u32,
    /// When the last one was (Unix seconds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_reply_at: Option<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub delivered: Vec<Seen>,
    /// Replies seen once and not passed on yet: one more look (or the
    /// last one) confirms they are finished, so a reply written in steps
    /// (posted, then edited as it streams) is passed on once, complete.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending: Vec<Seen>,
    /// Messages in the thread from anyone else (capped), for the "no
    /// reply" notice: replies the relay could not match.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub others: Vec<String>,
}

impl RelayState {
    pub fn new(relay: &Relay, stage: Stage) -> Self {
        Self {
            kind: relay.config.kind().into(),
            stage,
            destination: relay.destination().into(),
            thread: None,
            post: None,
            place: 0,
            post_attempts: 0,
            posted_at: None,
            watch_until: None,
            polls: 0,
            poll_errors: 0,
            last_error: None,
            replies: 0,
            last_reply_at: None,
            delivered: Vec::new(),
            pending: Vec::new(),
            others: Vec::new(),
        }
    }

    /// `jobs.relay_thread` for this state's thread.
    pub fn thread_key(&self) -> Option<String> {
        self.thread
            .as_ref()
            .map(|t| format!("{}/{t}", self.destination))
    }

    /// When the thread last saw this job's activity (its post or its last
    /// reply), Unix seconds.
    pub fn last_activity(&self) -> Option<i64> {
        self.posted_at.max(self.last_reply_at)
    }
}

/// Longest a message to post may be (characters); Slack allows far more,
/// but a recording is never this long.
pub const MAX_TRANSCRIPT_CHARS: usize = 4000;
/// Longest reply text in one notification (ntfy takes 4096 bytes).
pub const MAX_REPLY_CHARS: usize = 3500;
/// Most "other" messages remembered.
const MAX_OTHERS: usize = 50;
/// A reply unchanged for this long counts as finished at once.
const SETTLED_MS: i64 = 10_000;

/// The transcript to post: authorisation-code markers out, one line,
/// no control characters. `None` when nothing is left.
pub fn transcript_text(transcript: &str) -> Option<String> {
    let mut t = transcript.to_string();
    for m in crate::authcode::MARKERS
        .iter()
        .chain([&crate::authcode::MARKER_REDACTED])
    {
        t = t.replace(m, " ");
    }
    let t: String = t
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .filter(|c| !c.is_control())
        .take(MAX_TRANSCRIPT_CHARS)
        .collect();
    let t = t.trim();
    (!t.is_empty()).then(|| t.to_string())
}

/// Slack's three escapes in message text (`&`, `<`, `>`), so a transcript
/// cannot turn into a mention or a link.
pub fn slack_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Slack message text (mrkdwn) as plain text: `<url|label>` becomes
/// "label (url)", `<@U123>` "@U123", `<#C123|name>` "#name", `<!here>`
/// "@here", and the escapes are undone.
pub fn plain_text(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(start) = rest.find('<') {
        out.push_str(&rest[..start]);
        let Some(len) = rest[start..].find('>') else {
            out.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let inner = &rest[start + 1..start + len];
        let (target, label) = match inner.split_once('|') {
            Some((t, l)) => (t, Some(l)),
            None => (inner, None),
        };
        let shown = if let Some(id) = target.strip_prefix('@') {
            format!("@{}", label.unwrap_or(id))
        } else if let Some(id) = target.strip_prefix('#') {
            format!("#{}", label.unwrap_or(id))
        } else if let Some(cmd) = target.strip_prefix('!') {
            format!("@{}", label.unwrap_or(cmd.split('^').next().unwrap_or(cmd)))
        } else {
            match label {
                Some(l) if l != target => format!("{l} ({target})"),
                _ => target.to_string(),
            }
        };
        out.push_str(&shown);
        rest = &rest[start + len + 1..];
    }
    out.push_str(rest);
    out.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .trim()
        .to_string()
}

/// Seconds until the next look at the thread after `polls` looks: every
/// 3 s at first (most replies come within seconds), then less often,
/// then once a minute. About 17 looks in the default 5 minutes; Slack
/// allows an internal app 50+ `conversations.replies` calls a minute.
pub fn poll_delay(polls: u32) -> i64 {
    const STEPS: [i64; 12] = [3, 3, 3, 5, 5, 5, 10, 10, 15, 15, 20, 30];
    STEPS.get(polls as usize).copied().unwrap_or(60)
}

/// A Slack-style `ts` (`<seconds>.<micros>`) in milliseconds, for age
/// checks. `None` if it does not parse.
pub fn ts_ms(ts: &str) -> Option<i64> {
    let (s, frac) = ts.split_once('.').unwrap_or((ts, "0"));
    let secs: i64 = s.parse().ok()?;
    let frac: String = frac.chars().chain(std::iter::repeat('0')).take(3).collect();
    Some(secs * 1000 + frac.parse::<i64>().ok()?)
}

/// Compare two ids of the same thread (Slack `ts`): by value, so
/// `9.5 < 10.1` whatever their lengths.
pub fn ts_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let key = |t: &str| {
        let (s, f) = t.split_once('.').unwrap_or((t, ""));
        (
            s.parse::<u64>().unwrap_or(0),
            format!("{f:0<9}").parse::<u64>().unwrap_or(0),
        )
    };
    key(a).cmp(&key(b))
}

fn text_hash(text: &str) -> String {
    hex::encode(&Sha256::digest(text.as_bytes())[..8])
}

/// One reply to pass on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reply {
    pub ts: String,
    pub text: String,
    /// It was passed on before and has changed since.
    pub edited: bool,
}

/// What one look at the thread found.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Sorted {
    /// Replies to pass on now, oldest first.
    pub replies: Vec<Reply>,
}

/// Sort the messages of one look at the thread into replies to pass on
/// (updating `state`): those after this job's post and before `until`
/// (the next post in the thread, if another job posted one), written by
/// `replier`. A reply is passed on once it is finished: seen unchanged on
/// two looks in a row, unchanged for [`SETTLED_MS`], or on the last look
/// (`last`). A reply passed on and changed later is passed on again,
/// marked as edited. Messages from anyone else are only counted.
pub fn sort_replies(
    state: &mut RelayState,
    messages: Vec<Incoming>,
    replier: &str,
    until: Option<&str>,
    last: bool,
    now_ms: i64,
) -> Sorted {
    let Some(post) = state.post.clone() else {
        return Sorted::default();
    };
    let mut messages: Vec<Incoming> = messages
        .into_iter()
        .filter(|m| ts_cmp(&m.ts, &post).is_gt())
        .filter(|m| until.is_none_or(|u| ts_cmp(&m.ts, u).is_lt()))
        .collect();
    messages.sort_by(|a, b| ts_cmp(&a.ts, &b.ts));
    messages.dedup_by(|a, b| a.ts == b.ts);
    let mut out = Sorted::default();
    let mut pending = Vec::new();
    for m in messages {
        if m.author.as_deref() != Some(replier) {
            if !state.others.contains(&m.ts) && state.others.len() < MAX_OTHERS {
                state.others.push(m.ts);
            }
            continue;
        }
        let hash = text_hash(&m.text);
        let delivered = state.delivered.iter().position(|s| s.ts == m.ts);
        if let Some(i) = delivered
            && state.delivered[i].hash == hash
        {
            continue;
        }
        let changed_ms = m
            .edited_ts
            .as_deref()
            .and_then(ts_ms)
            .or_else(|| ts_ms(&m.ts))
            .unwrap_or(now_ms);
        let settled = last
            || now_ms - changed_ms >= SETTLED_MS
            || state.pending.iter().any(|s| s.ts == m.ts && s.hash == hash);
        if !settled {
            pending.push(Seen { ts: m.ts, hash });
            continue;
        }
        let seen = Seen {
            ts: m.ts.clone(),
            hash,
        };
        match delivered {
            Some(i) => state.delivered[i] = seen,
            None => state.delivered.push(seen),
        }
        out.replies.push(Reply {
            ts: m.ts,
            text: m.text,
            edited: delivered.is_some(),
        });
    }
    state.pending = pending;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(ts: &str, author: &str, text: &str) -> Incoming {
        Incoming {
            ts: ts.into(),
            author: Some(author.into()),
            edited_ts: None,
            text: text.into(),
        }
    }

    fn watching() -> RelayState {
        RelayState {
            post: Some("1000.000100".into()),
            thread: Some("1000.000100".into()),
            ..RelayState::new(
                &Relay {
                    config: watching_config(),
                    transport: Arc::new(NoTransport),
                },
                Stage::Watching,
            )
        }
    }

    struct NoTransport;

    #[async_trait]
    impl Transport for NoTransport {
        async fn post(&self, _: &str, _: Option<&str>) -> Result<String, TransportError> {
            unreachable!()
        }
        async fn replies(&self, _: &str, _: &str) -> Result<Vec<Incoming>, TransportError> {
            unreachable!()
        }
    }

    const DOT: &str = "U0123456789";

    #[test]
    fn the_message_mentions_first_and_escapes_the_transcript() {
        let r = Relay {
            config: watching_config(),
            transport: Arc::new(NoTransport),
        };
        assert_eq!(
            r.message("Sage, is 3 < 4 & <@U999>?"),
            "<@U0123456789> Sage, is 3 &lt; 4 &amp; &lt;@U999&gt;?"
        );
    }

    fn watching_config() -> RelayConfig {
        crate::config::RelayConfig::Slack(crate::config::SlackRelayConfig {
            channel: "C0123456789".into(),
            mention: DOT.into(),
            token_env: "SLACK_BOT_TOKEN".into(),
            await_reply_secs: 300,
            confirm: false,
            alert_after_unanswered: 3,
            api_base_url: "https://slack.test/api".into(),
        })
    }

    #[test]
    fn transcripts_lose_code_markers_and_extra_space() {
        assert_eq!(
            transcript_text("Sage,  [authorisation code accepted] what\nnext? [redacted]")
                .as_deref(),
            Some("Sage, what next?")
        );
        assert_eq!(transcript_text(" [redacted] \n"), None);
    }

    #[test]
    fn slack_markup_becomes_plain_text() {
        assert_eq!(
            plain_text(
                "See <https://example.com/a|the page> &amp; <https://example.com/b>, ask <@U0123456789> in <#C0123456789|general> <!here> 3 &lt; 4"
            ),
            "See the page (https://example.com/a) & https://example.com/b, ask @U0123456789 in #general @here 3 < 4"
        );
        assert_eq!(plain_text("a <b"), "a <b");
    }

    #[test]
    fn polls_start_fast_and_back_off() {
        assert_eq!(poll_delay(0), 3);
        assert!((0..30).map(poll_delay).is_sorted());
        assert_eq!(poll_delay(100), 60);
        let in_five_minutes = (0..)
            .scan(0, |t, n| {
                *t += poll_delay(n);
                (*t <= 300).then_some(())
            })
            .count();
        assert!(in_five_minutes < 25, "{in_five_minutes}");
    }

    #[test]
    fn ids_compare_by_value() {
        assert!(ts_cmp("9.5", "10.1").is_lt());
        assert!(ts_cmp("1000.000100", "1000.0002").is_lt());
        assert!(ts_cmp("1000.1", "1000.100000").is_eq());
        assert_eq!(ts_ms("1700000000.123456"), Some(1_700_000_000_123));
    }

    #[test]
    fn only_finished_replies_from_the_replier_after_the_post_are_passed_on() {
        let mut s = watching();
        let now = 1_000_500; // 0.5 s after the post, in ms
        let msgs = vec![
            msg("1000.000100", "UBOT0000001", "<@U0123456789> question"), // the post
            msg("999.000000", DOT, "older"),
            msg("1000.200000", "UOTHER00001", "someone else"),
            msg("1000.300000", DOT, "On it"),
        ];
        // First look: seen, not yet finished.
        let out = sort_replies(&mut s, msgs.clone(), DOT, None, false, now);
        assert!(out.replies.is_empty());
        assert_eq!(s.pending.len(), 1);
        assert_eq!(s.others, vec!["1000.200000".to_string()]);
        // Second look, unchanged: passed on once.
        let out = sort_replies(&mut s, msgs.clone(), DOT, None, false, now + 3000);
        assert_eq!(out.replies.len(), 1);
        assert_eq!(out.replies[0].text, "On it");
        assert!(!out.replies[0].edited);
        let out = sort_replies(&mut s, msgs, DOT, None, false, now + 6000);
        assert!(out.replies.is_empty());
        assert_eq!(s.others.len(), 1);
    }

    #[test]
    fn a_reply_that_grows_is_passed_on_when_it_stops_changing() {
        let mut s = watching();
        let now = 1_000_500;
        let one = |t: &str| vec![msg("1000.300000", DOT, t)];
        assert!(
            sort_replies(&mut s, one("The ans"), DOT, None, false, now)
                .replies
                .is_empty()
        );
        assert!(
            sort_replies(&mut s, one("The answer is"), DOT, None, false, now + 3000)
                .replies
                .is_empty()
        );
        let out = sort_replies(&mut s, one("The answer is 4."), DOT, None, true, now + 6000);
        assert_eq!(out.replies[0].text, "The answer is 4.");
        // Edited after it was passed on: passed on again, marked.
        let out = sort_replies(&mut s, one("The answer is 5."), DOT, None, true, now + 9000);
        assert_eq!(out.replies.len(), 1);
        assert!(out.replies[0].edited);
    }

    #[test]
    fn old_replies_count_as_finished_and_later_posts_belong_to_their_job() {
        let mut s = watching();
        let msgs = vec![
            msg("1000.300000", DOT, "first"),
            msg("1100.000000", DOT, "after the follow-up"),
        ];
        // 20 s after the first reply: finished at once. The second comes
        // after the next job's post (1050), so it is that job's.
        let out = sort_replies(&mut s, msgs, DOT, Some("1050.000000"), false, 1_020_300);
        assert_eq!(out.replies.len(), 1);
        assert_eq!(out.replies[0].text, "first");
    }

    #[test]
    fn states_round_trip_and_tolerate_missing_fields() {
        let s = watching();
        let back: RelayState = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(back, s);
        let minimal: RelayState =
            serde_json::from_str(r#"{"kind":"slack","stage":"posting"}"#).unwrap();
        assert_eq!(minimal.stage, Stage::Posting);
        assert!(minimal.post.is_none());
    }
}

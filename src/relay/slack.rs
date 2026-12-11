//! Slack transport for relays: `chat.postMessage` with the app's bot token
//! to post, `conversations.replies` to read the post's thread.
//!
//! Why a bot token in a channel: an agent that is itself a Slack app (an
//! OpenAI Dot, for one) gets a message posted by another app's bot in a
//! channel it is a member of, mentioning it, as a new message. A DM to it,
//! or a post made with a user token (`xoxp-`) through the API, is marked as
//! posted by an app, and such agents do not pick those up. See
//! `docs/slack-relay.md`.
//!
//! The token is only ever in a sensitive `Authorization` header; error
//! text built from Slack's replies goes through
//! [`redact_credentials`](crate::config::redact_credentials).

use std::time::Duration;

use async_trait::async_trait;
use reqwest::StatusCode;
use reqwest::header::{AUTHORIZATION, HeaderValue, RETRY_AFTER};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Incoming, Transport, TransportError};
use crate::config::{SlackRelayConfig, credential_header, redact_credentials};

/// One request to Slack, connect to answer.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(15);
/// A post told to wait at most this long waits and tries once more;
/// longer, the job's retry back-off takes over.
const POST_RETRY_AFTER_MAX_SECS: u64 = 30;
/// Pages of a thread read per look (200 messages each).
const MAX_PAGES: usize = 5;

pub struct Slack {
    http: reqwest::Client,
    base: String,
    channel: String,
    /// `Bearer <token>`, sensitive. `None`: the variable was not set; every
    /// call then fails with `missing`.
    auth: Option<HeaderValue>,
    /// Only for redacting error text.
    token: Option<String>,
    /// Why there is no token (the variable's name), for the error.
    missing: String,
}

impl Slack {
    pub fn new(cfg: &SlackRelayConfig, token: Option<String>) -> anyhow::Result<Self> {
        let auth = match &token {
            Some(t) => Some(
                credential_header(&format!("Bearer {t}"))
                    .ok_or_else(|| anyhow::anyhow!("{} is not a valid token", cfg.token_env))?,
            ),
            None => None,
        };
        Ok(Self {
            http: reqwest::Client::builder()
                .timeout(REQUEST_TIMEOUT)
                .user_agent(concat!("ringmaster/", env!("CARGO_PKG_VERSION")))
                // The token must not follow a redirect to another host.
                .redirect(reqwest::redirect::Policy::none())
                .build()?,
            base: cfg.api_base_url.trim_end_matches('/').to_string(),
            channel: cfg.channel.clone(),
            auth,
            token,
            missing: format!(
                "{} is not set (the Slack bot token, xoxb-...)",
                cfg.token_env
            ),
        })
    }

    fn redact(&self, text: &str) -> String {
        redact_credentials(text, self.token.as_deref())
    }

    /// Send one request and read Slack's envelope: `ok`, or its `error`.
    async fn call(&self, req: reqwest::RequestBuilder) -> Result<Value, TransportError> {
        let Some(auth) = &self.auth else {
            return Err(TransportError::Permanent {
                kind: "auth",
                message: self.missing.clone(),
            });
        };
        let resp = req
            .header(AUTHORIZATION, auth.clone())
            .send()
            .await
            .map_err(|e| TransportError::Transient {
                kind: "network",
                message: self.redact(&format!("cannot reach Slack: {e}")),
            })?;
        let status = resp.status();
        if status == StatusCode::TOO_MANY_REQUESTS {
            return Err(TransportError::RateLimited {
                retry_after: retry_after(resp.headers().get(RETRY_AFTER)),
            });
        }
        let text = resp.text().await.unwrap_or_default();
        if status.is_server_error() || status == StatusCode::REQUEST_TIMEOUT {
            return Err(TransportError::Transient {
                kind: "server",
                message: format!("Slack returned {status}"),
            });
        }
        let body: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(_) if status.is_success() => {
                return Err(TransportError::Transient {
                    kind: "server",
                    message: "Slack sent a reply that is not JSON".into(),
                });
            }
            Err(_) => {
                let text: String = text.chars().take(200).collect();
                return Err(TransportError::Permanent {
                    kind: "http",
                    message: self.redact(&format!("Slack returned {status}: {text}")),
                });
            }
        };
        if body.get("ok").and_then(Value::as_bool) == Some(true) {
            return Ok(body);
        }
        let code = body
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("unknown_error");
        let needed = body.get("needed").and_then(Value::as_str);
        Err(classify(code, needed, |s| self.redact(s)))
    }
}

/// Seconds from a `Retry-After` header (Slack sends whole seconds).
fn retry_after(h: Option<&HeaderValue>) -> Option<u64> {
    h?.to_str().ok()?.trim().parse().ok()
}

/// What a Slack `error` code means for Ringmaster, with a hint for the
/// codes a setup gets wrong.
fn classify(code: &str, needed: Option<&str>, redact: impl Fn(&str) -> String) -> TransportError {
    let code = redact(code);
    let transient = |kind| TransportError::Transient {
        kind,
        message: format!("Slack error {code}"),
    };
    let permanent = |kind, hint: &str| TransportError::Permanent {
        kind,
        message: format!("Slack error {code}: {hint}"),
    };
    match code.as_str() {
        "ratelimited" => TransportError::RateLimited { retry_after: None },
        "internal_error" | "fatal_error" | "service_unavailable" | "request_timeout" => {
            transient("server")
        }
        "invalid_auth" | "not_authed" | "token_revoked" | "token_expired" | "account_inactive" => {
            permanent(
                "auth",
                "the bot token was refused; check the token and that the app is still installed",
            )
        }
        "not_allowed_token_type" => {
            permanent("auth", "use the app's bot token (xoxb-), not a user token")
        }
        "missing_scope" => permanent(
            "scope",
            &format!(
                "the app lacks the scope {}; add it under OAuth & Permissions and reinstall the app",
                needed.map(&redact).unwrap_or_else(|| "it needs".into())
            ),
        ),
        "channel_not_found" => permanent(
            "channel",
            "check relay.channel (an id like C0123456789); a private channel must have the app's bot as a member",
        ),
        "not_in_channel" => permanent(
            "channel",
            "add the app's bot to the channel (/invite @<app name> in the channel)",
        ),
        "is_archived" => permanent("channel", "the channel is archived"),
        "thread_not_found" => permanent("channel", "the post's thread is gone (deleted?)"),
        "msg_too_long" => permanent("other", "the message is too long for Slack"),
        _ => permanent("other", "see Slack's API documentation for this error"),
    }
}

#[derive(Debug, Deserialize)]
struct Message {
    #[serde(default)]
    ts: String,
    #[serde(default)]
    user: Option<String>,
    #[serde(default)]
    bot_profile: Option<Value>,
    #[serde(default)]
    subtype: Option<String>,
    #[serde(default)]
    text: String,
    #[serde(default)]
    edited: Option<Value>,
    #[serde(default)]
    files: Vec<Value>,
    #[serde(default)]
    attachments: Vec<Value>,
    #[serde(default)]
    blocks: Vec<Value>,
}

impl Message {
    /// Who wrote it: the member id in `user` (an app posting with its bot
    /// token has its bot user's member id there), else a `user_id` in its
    /// `bot_profile`, should Slack send one.
    fn author(&self) -> Option<String> {
        self.user.clone().or_else(|| {
            self.bot_profile
                .as_ref()
                .and_then(|b| b.get("user_id"))
                .and_then(Value::as_str)
                .map(str::to_string)
        })
    }

    fn incoming(self) -> Option<Incoming> {
        if self.ts.is_empty() || self.subtype.as_deref() == Some("tombstone") {
            return None;
        }
        let edited_ts = self
            .edited
            .as_ref()
            .and_then(|e| e.get("ts"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let mut text = if self.text.trim().is_empty() {
            blocks_text(&self.blocks)
        } else {
            self.text.clone()
        };
        let extras = self.files.len() + self.attachments.len();
        if extras > 0 {
            text = format!("{}\n(+{extras} attachment(s); see Slack)", text.trim_end());
        }
        Some(Incoming {
            author: self.author(),
            ts: self.ts,
            edited_ts,
            text: super::plain_text(&text),
        })
    }
}

/// The text of `rich_text` and `section` blocks, for a message whose `text`
/// is empty.
fn blocks_text(blocks: &[Value]) -> String {
    fn walk(v: &Value, out: &mut String) {
        match v {
            Value::Object(m) => {
                if let Some(Value::String(t)) = m.get("text") {
                    out.push_str(t);
                } else if let Some(t) = m.get("text") {
                    walk(t, out);
                }
                if let Some(e) = m.get("elements") {
                    walk(e, out);
                }
            }
            Value::Array(a) => {
                for x in a {
                    walk(x, out);
                }
                out.push('\n');
            }
            _ => {}
        }
    }
    let mut out = String::new();
    for b in blocks {
        walk(b, &mut out);
    }
    out.trim().to_string()
}

#[async_trait]
impl Transport for Slack {
    async fn post(&self, text: &str, thread: Option<&str>) -> Result<String, TransportError> {
        let mut body = json!({
            "channel": self.channel,
            "text": text,
            "unfurl_links": false,
            "unfurl_media": false,
        });
        if let Some(t) = thread {
            body["thread_ts"] = json!(t);
        }
        let url = format!("{}/chat.postMessage", self.base);
        let mut waited = false;
        loop {
            let req = self.http.post(&url).json(&body);
            match self.call(req).await {
                Ok(v) => {
                    return v
                        .get("ts")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .ok_or(TransportError::Transient {
                            kind: "server",
                            message: "Slack accepted the post but sent no ts".into(),
                        });
                }
                // Once, for a short wait (chat.postMessage allows about one
                // message a second per channel).
                Err(TransportError::RateLimited { retry_after })
                    if !waited && retry_after.unwrap_or(1) <= POST_RETRY_AFTER_MAX_SECS =>
                {
                    waited = true;
                    tokio::time::sleep(Duration::from_secs(retry_after.unwrap_or(1).max(1))).await;
                }
                Err(e) => return Err(e),
            }
        }
    }

    async fn replies(&self, thread: &str, oldest: &str) -> Result<Vec<Incoming>, TransportError> {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_PAGES {
            let mut url = url::Url::parse(&format!("{}/conversations.replies", self.base))
                .map_err(|e| TransportError::Permanent {
                    kind: "other",
                    message: format!("bad Slack API URL: {e}"),
                })?;
            {
                let mut q = url.query_pairs_mut();
                q.append_pair("channel", &self.channel)
                    .append_pair("ts", thread)
                    .append_pair("oldest", oldest)
                    .append_pair("inclusive", "false")
                    .append_pair("limit", "200");
                if let Some(c) = &cursor {
                    q.append_pair("cursor", c);
                }
            }
            let v = self.call(self.http.get(url)).await?;
            let messages: Vec<Message> = v
                .get("messages")
                .cloned()
                .map(serde_json::from_value)
                .transpose()
                .map_err(|e| TransportError::Transient {
                    kind: "server",
                    message: format!("unexpected conversations.replies reply: {e}"),
                })?
                .unwrap_or_default();
            out.extend(messages.into_iter().filter_map(Message::incoming));
            cursor = v
                .pointer("/response_metadata/next_cursor")
                .and_then(Value::as_str)
                .filter(|c| !c.is_empty())
                .map(str::to_string);
            let more = v.get("has_more").and_then(Value::as_bool) == Some(true);
            if cursor.is_none() || !more {
                break;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_are_classified_with_hints() {
        let id = |s: &str| s.to_string();
        assert!(matches!(
            classify("not_in_channel", None, id),
            TransportError::Permanent { kind: "channel", ref message } if message.contains("/invite")
        ));
        assert!(matches!(
            classify("missing_scope", Some("groups:history"), id),
            TransportError::Permanent { kind: "scope", ref message } if message.contains("groups:history")
        ));
        assert!(matches!(
            classify("invalid_auth", None, id),
            TransportError::Permanent { kind: "auth", .. }
        ));
        assert!(matches!(
            classify("internal_error", None, id),
            TransportError::Transient { kind: "server", .. }
        ));
        assert!(matches!(
            classify("ratelimited", None, id),
            TransportError::RateLimited { retry_after: None }
        ));
        assert!(matches!(
            classify("something_new", None, id),
            TransportError::Permanent { kind: "other", .. }
        ));
    }

    #[tokio::test]
    async fn without_a_token_nothing_is_sent_and_the_variable_is_named() {
        let cfg = SlackRelayConfig {
            channel: "C0123456789".into(),
            mention: "U0123456789".into(),
            token_env: "SLACK_BOT_TOKEN".into(),
            await_reply_secs: 300,
            confirm: false,
            alert_after_unanswered: 3,
            // Never contacted: there is no token to send.
            api_base_url: "http://192.0.2.1/api".into(),
        };
        let slack = Slack::new(&cfg, None).unwrap();
        let e = slack.post("hello", None).await.unwrap_err();
        assert!(
            matches!(&e, TransportError::Permanent { kind: "auth", message } if message.contains("SLACK_BOT_TOKEN is not set")),
            "{e:?}"
        );
    }

    #[test]
    fn retry_after_reads_whole_seconds() {
        assert_eq!(retry_after(Some(&HeaderValue::from_static("7"))), Some(7));
        assert_eq!(retry_after(Some(&HeaderValue::from_static("soon"))), None);
        assert_eq!(retry_after(None), None);
    }

    #[test]
    fn authors_come_from_user_or_the_bot_profile() {
        let m: Message = serde_json::from_value(json!({
            "ts": "1.2", "user": "U0123456789", "bot_id": "B1", "text": "hi"
        }))
        .unwrap();
        assert_eq!(m.author().as_deref(), Some("U0123456789"));
        let m: Message = serde_json::from_value(json!({
            "ts": "1.2", "bot_id": "B1", "bot_profile": {"id": "B1", "user_id": "U0123456789"},
            "subtype": "bot_message", "text": "hi"
        }))
        .unwrap();
        assert_eq!(m.author().as_deref(), Some("U0123456789"));
        let m: Message =
            serde_json::from_value(json!({"ts": "1.2", "bot_id": "B1", "text": "hi"})).unwrap();
        assert_eq!(m.author(), None);
    }

    #[test]
    fn empty_text_falls_back_to_blocks_and_counts_files() {
        let m: Message = serde_json::from_value(json!({
            "ts": "1.2", "user": "U1", "text": "",
            "blocks": [{"type": "rich_text", "elements": [{"type": "rich_text_section",
                "elements": [{"type": "text", "text": "From blocks"}]}]}],
            "files": [{"id": "F1"}]
        }))
        .unwrap();
        let i = m.incoming().unwrap();
        assert!(i.text.starts_with("From blocks"), "{}", i.text);
        assert!(
            i.text.ends_with("(+1 attachment(s); see Slack)"),
            "{}",
            i.text
        );
    }
}

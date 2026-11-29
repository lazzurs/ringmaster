//! Spoken replies (`[reply.speech]`): after a job ends with a final reply,
//! Ringmaster itself may also say it through Home Assistant's text-to-speech,
//! on top of the ntfy notification (which is always sent, first).
//!
//! This is not a tool call the model makes: the action, the TTS entity and
//! the media player come from the config, the message is the model's reply
//! (never Ringmaster's notes, a confirmation request or an error), and it
//! runs through the same MCP client as the agent's tools, so it needs no
//! approval and bypasses `[[tool_policies]]`. Everything about it degrades
//! quietly: a presence state that cannot be read, a Home Assistant that is
//! down or slow, or a tool that is missing means the reply is not spoken,
//! with a warning in the log. It never fails or retries a job, and the whole
//! attempt is bounded by `reply.speech.timeout_secs`.

use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::config::{Config, SpeechConfig};
use crate::tools::{ToolBackend, ToolError};

/// What happened to a reply that could have been spoken; the label is the
/// `outcome` of `ringmaster_spoken_replies_total` and the audit row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Spoken {
    /// Home Assistant accepted the action.
    Spoken { chars: usize, shortened: bool },
    /// Not spoken, by the rules (`reason`: `profile`, `quiet_hours`,
    /// `late`, `empty`, `away`).
    Skipped(&'static str),
    /// Not spoken because something did not work (`reason`: `presence`,
    /// `unavailable`, `error`, `timeout`); logged as a warning.
    Failed(&'static str, String),
}

impl Spoken {
    pub fn outcome(&self) -> &'static str {
        match self {
            Spoken::Spoken { .. } => "spoken",
            Spoken::Skipped(_) => "skipped",
            Spoken::Failed(..) => "failed",
        }
    }

    pub fn reason(&self) -> Option<&'static str> {
        match self {
            Spoken::Spoken { .. } => None,
            Spoken::Skipped(r) | Spoken::Failed(r, _) => Some(r),
        }
    }
}

/// The Home Assistant MCP tools used; a server exposing several LLM APIs
/// prefixes them (`homeassistant__call_action`), which is matched too.
const ACTION_TOOL: &str = "call_action";
const TEMPLATE_TOOL: &str = "render_template";

/// Text appended when a reply was cut for speaking.
pub const SHORTENED_NOTE: &str = "The rest is on your phone.";

/// A reply to speak: who it is for and when it was asked.
pub struct Reply<'a> {
    pub profile: &'a str,
    /// The model's reply, already free of authorisation codes.
    pub text: &'a str,
    /// When the recording was made (Unix seconds).
    pub origin: i64,
    /// Now (Unix seconds).
    pub now: i64,
}

/// Speak `reply` if `[reply.speech]` says so. Never fails; bounded by
/// `reply.speech.timeout_secs`.
pub async fn speak(config: &Config, tools: &dyn ToolBackend, reply: Reply<'_>) -> Spoken {
    let s = &config.reply.speech;
    if !s.profiles.iter().any(|p| p == reply.profile) {
        return Spoken::Skipped("profile");
    }
    if reply.now - reply.origin > s.max_delay_secs as i64 {
        return Spoken::Skipped("late");
    }
    if in_quiet_hours(config, reply.now) {
        return Spoken::Skipped("quiet_hours");
    }
    let (message, shortened) = prepare(reply.text, s.max_chars);
    if message.is_empty() {
        return Spoken::Skipped("empty");
    }
    let limit = Duration::from_secs(s.timeout_secs);
    match tokio::time::timeout(limit, say(s, tools, &message)).await {
        Ok(Ok(true)) => Spoken::Spoken {
            chars: message.chars().count(),
            shortened,
        },
        Ok(Ok(false)) => Spoken::Skipped("away"),
        Ok(Err(f)) => f,
        Err(_) => Spoken::Failed(
            "timeout",
            format!(
                "no answer within {}s (reply.speech.timeout_secs)",
                limit.as_secs()
            ),
        ),
    }
}

/// Check presence (if configured), then speak. `Ok(false)`: not at home.
async fn say(s: &SpeechConfig, tools: &dyn ToolBackend, message: &str) -> Result<bool, Spoken> {
    let listed = tools
        .list_tools(std::slice::from_ref(&s.server))
        .await
        .map_err(|e| match e {
            ToolError::Unreachable(..) => Spoken::Failed("unavailable", e.to_string()),
            ToolError::Other(m) => Spoken::Failed("error", m),
        })?;
    let names: Vec<&str> = listed.iter().map(|t| t.name.as_str()).collect();
    if let Some(entity) = &s.when_entity {
        let tool = resolve(&names, TEMPLATE_TOOL).ok_or_else(|| {
            Spoken::Failed(
                "presence",
                format!("server {:?} has no {TEMPLATE_TOOL} tool", s.server),
            )
        })?;
        // `entity` is a validated entity id (letters, digits, `_`, one
        // `.`), so the template is fixed.
        let mut args = Map::new();
        args.insert(
            "template".into(),
            Value::String(format!("{{{{ states('{entity}') }}}}")),
        );
        let out = tools
            .call_tool(&s.server, tool, args)
            .await
            .map_err(|e| Spoken::Failed("presence", e.to_string()))?;
        if out.is_error {
            return Err(Spoken::Failed(
                "presence",
                format!(
                    "{TEMPLATE_TOOL} failed: {}",
                    crate::agent::truncate(&out.text, 200)
                ),
            ));
        }
        let state = out
            .structured
            .as_ref()
            .and_then(state_of)
            .or_else(|| state_from_text(&out.text))
            .ok_or_else(|| {
                Spoken::Failed("presence", format!("could not read the state of {entity}"))
            })?;
        if !state.trim().eq_ignore_ascii_case(s.when_state.trim()) {
            tracing::debug!(entity = %entity, "not speaking the reply: presence state does not match");
            return Ok(false);
        }
    }
    let tool = resolve(&names, ACTION_TOOL).ok_or_else(|| {
        Spoken::Failed(
            "error",
            format!("server {:?} has no {ACTION_TOOL} tool", s.server),
        )
    })?;
    let args = json!({
        "action": s.action,
        "target": { "entity_id": s.tts_entity },
        "data": { "media_player_entity_id": s.media_player, "message": message },
    });
    let Value::Object(args) = args else {
        unreachable!("a JSON object literal");
    };
    let out = tools
        .call_tool(&s.server, tool, args)
        .await
        .map_err(|e| match e {
            ToolError::Unreachable(..) => Spoken::Failed("unavailable", e.to_string()),
            ToolError::Other(m) => Spoken::Failed("error", m),
        })?;
    if out.is_error {
        return Err(Spoken::Failed(
            "error",
            format!(
                "{} failed: {}",
                s.action,
                crate::agent::truncate(&out.text, 200)
            ),
        ));
    }
    Ok(true)
}

/// The server's name for `tool`: exactly it, or the one name ending in
/// `__<tool>` (Home Assistant prefixes tools with the LLM API's id when it
/// exposes more than one).
fn resolve<'a>(names: &[&'a str], tool: &str) -> Option<&'a str> {
    if let Some(n) = names.iter().find(|n| **n == tool) {
        return Some(n);
    }
    let suffix = format!("__{tool}");
    let mut found = names.iter().filter(|n| n.ends_with(&suffix));
    match (found.next(), found.next()) {
        (Some(n), None) => Some(n),
        _ => None,
    }
}

/// A rendered state from a tool result's JSON: a string, a number or a
/// bool, or an object's `result`.
fn state_of(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        Value::Object(o) => o.get("result").and_then(state_of),
        _ => None,
    }
}

/// A rendered state from a tool result's text: JSON (see [`state_of`]) or
/// the plain text.
fn state_from_text(text: &str) -> Option<String> {
    let t = text.trim();
    if t.is_empty() {
        return None;
    }
    match serde_json::from_str::<Value>(t) {
        Ok(v) => state_of(&v),
        Err(_) => Some(t.to_string()),
    }
}

/// Whether `now` (Unix seconds) falls in `reply.speech.quiet_hours`, in
/// `agent.timezone`.
fn in_quiet_hours(config: &Config, now: i64) -> bool {
    let Some((start, end)) = config.reply.speech.quiet_window() else {
        return false;
    };
    let tz = jiff::tz::TimeZone::get(&config.agent.timezone).unwrap_or(jiff::tz::TimeZone::UTC);
    let Ok(t) = jiff::Timestamp::from_second(now) else {
        return false;
    };
    let local = t.to_zoned_datetime(tz);
    let minute = local.hour() as u16 * 60 + local.minute() as u16;
    if start < end {
        (start..end).contains(&minute)
    } else {
        minute >= start || minute < end
    }
}

/// The reply as something to say: links and markdown removed, lines joined
/// into sentences, at most `max_chars` (cut at a sentence end, else a word,
/// then [`SHORTENED_NOTE`]). Returns the text and whether it was cut.
pub fn prepare(text: &str, max_chars: usize) -> (String, bool) {
    let mut sentences = Vec::new();
    for line in text.lines() {
        let words: Vec<&str> = line.split_whitespace().filter(|w| !is_link(w)).collect();
        let line = words.join(" ");
        let line = strip_marker(&line).replace(['*', '`'], "");
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let ends = line.ends_with(['.', '!', '?', ':', ';', ',']);
        sentences.push(if ends {
            line.to_string()
        } else {
            format!("{line}.")
        });
    }
    let all = sentences.join(" ");
    if all.chars().count() <= max_chars {
        return (all, false);
    }
    let cut: String = all.chars().take(max_chars).collect();
    // The last sentence end, unless that leaves too little.
    let sentence_end = cut
        .char_indices()
        .filter(|(i, c)| {
            matches!(c, '.' | '!' | '?')
                && cut[i + c.len_utf8()..]
                    .chars()
                    .next()
                    .is_none_or(char::is_whitespace)
        })
        .map(|(i, c)| i + c.len_utf8())
        .next_back()
        .filter(|&i| cut[..i].chars().count() >= max_chars / 3);
    let short = match sentence_end {
        Some(i) => cut[..i].to_string(),
        None => {
            let at = cut.rfind(char::is_whitespace).unwrap_or(cut.len());
            format!("{}...", cut[..at].trim_end_matches([',', ';', ':', ' ']))
        }
    };
    (format!("{short} {SHORTENED_NOTE}"), true)
}

/// A line without its markdown heading or list marker ("# ", "- ", "* ",
/// "> ", "1. " stay as they are: numbers are worth saying).
fn strip_marker(line: &str) -> &str {
    let line = line.trim_start_matches('#').trim_start();
    for m in ["- ", "* ", "> ", "\u{2022} "] {
        if let Some(rest) = line.strip_prefix(m) {
            return rest;
        }
    }
    line
}

fn is_link(word: &str) -> bool {
    let w = word.trim_start_matches(['(', '<', '[', '"', '\'']);
    let lower = w.to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://") || lower.starts_with("www.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_plain_replies_are_spoken_as_they_are() {
        assert_eq!(
            prepare("The kitchen light is on.", 300),
            ("The kitchen light is on.".to_string(), false)
        );
        assert_eq!(prepare("Done", 300), ("Done.".to_string(), false));
        assert_eq!(prepare("  \n ", 300), (String::new(), false));
    }

    #[test]
    fn links_and_markdown_are_not_spoken() {
        let (t, _) = prepare(
            "**Added** `milk` to Shopping.\nSee https://cloud.example/deck/1 for details\n- eggs\n# Note",
            300,
        );
        assert_eq!(t, "Added milk to Shopping. See for details. eggs. Note.");
        assert!(!t.contains("http"));
        let (t, _) = prepare("Open (https://ring.test/confirm/abc) now.", 300);
        assert_eq!(t, "Open now.");
        // A leading minus is not a list marker.
        assert_eq!(prepare("-3 degrees outside", 300).0, "-3 degrees outside.");
    }

    #[test]
    fn long_replies_are_cut_at_a_sentence_and_say_so() {
        let text = "The heating is set to twenty degrees. The hall light is on. \
                    The garage door is closed and the porch light is off.";
        let (t, cut) = prepare(text, 70);
        assert!(cut);
        assert_eq!(
            t,
            format!("The heating is set to twenty degrees. The hall light is on. {SHORTENED_NOTE}")
        );
        // No sentence end early enough: cut at a word.
        let words = "one two three four five six seven eight nine ten eleven twelve";
        let (t, cut) = prepare(words, 40);
        assert!(cut);
        assert_eq!(
            t,
            format!("one two three four five six seven eight... {SHORTENED_NOTE}")
        );
        // Multi-byte text is cut on character boundaries.
        let (t, cut) = prepare(&"\u{e9}t\u{e9} ".repeat(40), 41);
        assert!(cut && t.ends_with(SHORTENED_NOTE));
    }

    #[test]
    fn tools_are_found_with_or_without_the_api_prefix() {
        assert_eq!(
            resolve(&["GetLiveContext", "call_action"], "call_action"),
            Some("call_action")
        );
        assert_eq!(
            resolve(
                &["assist__HassTurnOn", "homeassistant__call_action"],
                "call_action"
            ),
            Some("homeassistant__call_action")
        );
        // Ambiguous or absent: none.
        assert_eq!(
            resolve(&["a__call_action", "b__call_action"], "call_action"),
            None
        );
        assert_eq!(resolve(&["recall_action"], "call_action"), None);
    }

    #[test]
    fn states_are_read_from_plain_or_json_results() {
        assert_eq!(state_from_text("home"), Some("home".into()));
        assert_eq!(state_from_text("\"not_home\"\n"), Some("not_home".into()));
        assert_eq!(
            state_from_text("{\"result\": \"home\"}"),
            Some("home".into())
        );
        assert_eq!(state_from_text("{\"success\": true}"), None);
        assert_eq!(state_from_text("  "), None);
        assert_eq!(state_of(&json!({"result": 3})), Some("3".into()));
    }

    fn config(extra: &str) -> Config {
        Config::from_toml(&format!(
            "[agent]\ntimezone = \"Europe/Lisbon\"\n\
             [profiles.command]\ntriggers = [\"t\"]\nsystem_prompt = \"x\"\n\
             [reply.speech]\nenabled = true\ntts_entity = \"tts.example\"\n\
             media_player = \"media_player.kitchen\"\n{extra}"
        ))
        .unwrap()
    }

    fn at(local: &str) -> i64 {
        local
            .parse::<jiff::civil::DateTime>()
            .unwrap()
            .in_tz("Europe/Lisbon")
            .unwrap()
            .timestamp()
            .as_second()
    }

    #[test]
    fn quiet_hours_cross_midnight_in_the_agent_timezone() {
        let c = config("quiet_hours = \"22:30-07:30\"\n");
        // Summer time: Lisbon is UTC+1.
        assert!(in_quiet_hours(&c, at("2026-07-01T23:00")));
        assert!(in_quiet_hours(&c, at("2026-07-01T07:29")));
        assert!(!in_quiet_hours(&c, at("2026-07-01T07:30")));
        assert!(!in_quiet_hours(&c, at("2026-07-01T22:29")));
        assert!(in_quiet_hours(&c, at("2026-07-01T22:30")));
        let day = config("quiet_hours = \"09:00-17:00\"\n");
        assert!(in_quiet_hours(&day, at("2026-01-05T12:00")));
        assert!(!in_quiet_hours(&day, at("2026-01-05T17:00")));
        assert!(!in_quiet_hours(&config(""), at("2026-07-01T23:00")));
    }

    /// A backend that must not be used.
    struct NoTools;

    #[async_trait::async_trait]
    impl ToolBackend for NoTools {
        async fn list_tools(
            &self,
            _: &[String],
        ) -> Result<Vec<crate::tools::DiscoveredTool>, ToolError> {
            panic!("Home Assistant was asked");
        }
        async fn call_tool(
            &self,
            _: &str,
            _: &str,
            _: Map<String, Value>,
        ) -> Result<crate::tools::ToolOutput, ToolError> {
            panic!("Home Assistant was asked");
        }
        fn server_names(&self) -> Vec<String> {
            vec![]
        }
    }

    #[tokio::test]
    async fn the_rules_are_checked_before_home_assistant_is_asked() {
        let c = config(
            "max_delay_secs = 60
",
        );
        let now = at("2026-07-01T12:00");
        let reply = |profile, text, origin| Reply {
            profile,
            text,
            origin,
            now,
        };
        let skip = |r| Spoken::Skipped(r);
        assert_eq!(
            speak(&c, &NoTools, reply("capture", "Noted.", now)).await,
            skip("profile")
        );
        // A reply long after the recording (a retry, a late approval).
        assert_eq!(
            speak(&c, &NoTools, reply("command", "Done.", now - 61)).await,
            skip("late")
        );
        assert_eq!(
            speak(&c, &NoTools, reply("command", "https://x.test/a", now)).await,
            skip("empty")
        );
    }

    #[test]
    fn speech_config_is_checked() {
        let bad = |extra: &str, needle: &str| {
            let e = Config::from_toml(&format!(
                "[profiles.command]\ntriggers = [\"t\"]\nsystem_prompt = \"x\"\n[reply.speech]\nenabled = true\n{extra}"
            ))
            .unwrap_err();
            assert!(format!("{e:#}").contains(needle), "{extra}: {e:#}");
        };
        let ok = "tts_entity = \"tts.example\"\nmedia_player = \"media_player.kitchen\"\n";
        bad("media_player = \"media_player.kitchen\"\n", "tts_entity");
        bad(
            "tts_entity = \"media_player.kitchen\"\nmedia_player = \"media_player.kitchen\"\n",
            "must be a tts.* entity",
        );
        bad(
            &format!("{ok}when_entity = \"person.me') }}}}{{{{ x\"\n"),
            "when_entity",
        );
        bad(&format!("{ok}quiet_hours = \"22:30\"\n"), "quiet_hours");
        bad(
            &format!("{ok}quiet_hours = \"25:00-07:00\"\n"),
            "quiet_hours",
        );
        bad(
            &format!("{ok}quiet_hours = \"07:00-07:00\"\n"),
            "quiet_hours",
        );
        bad(
            &format!("{ok}profiles = [\"nope\"]\n"),
            "no profile \"nope\"",
        );
        bad(&format!("{ok}action = \"speak\"\n"), "reply.speech.action");
        bad(&format!("{ok}max_chars = 5\n"), "max_chars");
        bad(&format!("{ok}timeout_secs = 0\n"), "timeout_secs");
        // Off: nothing is checked.
        Config::from_toml("[reply.speech]\nenabled = false\n").unwrap();
        // A server that is not configured is a warning, not an error.
        let c = config("");
        assert!(
            c.mcp_warnings
                .iter()
                .any(|w| w.contains("reply.speech.server \"homeassistant\"")),
            "{:?}",
            c.mcp_warnings
        );
    }
}

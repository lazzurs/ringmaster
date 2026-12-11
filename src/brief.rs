//! Briefs (`[[briefs]]`): a profile run with a fixed prompt at a set time,
//! with no recording, whose reply goes to ntfy (and is spoken under the
//! `[reply.speech]` rules, if the brief's profile is listed there).
//!
//! A brief runs with nobody there, from text in the config, so it must
//! never change anything and never ask anyone:
//!
//! - It is offered only tools that are read-only: marked so by their
//!   server (MCP `readOnlyHint`) or listed in the brief's `read_tools`, on
//!   top of the profile's `tools` globs, and whose `[[tool_policies]]` can
//!   be `allow` (`Policies::may_allow`). Ringmaster's own `ringmaster/*`
//!   schedule tools are never offered.
//! - Every call is checked again with its arguments: anything but `allow`
//!   (`confirm`, `ask`, `code`, `deny`) is refused with an error result for
//!   the model. A brief never parks for Approve/Deny, is never judged by the
//!   classifier or judge, and carries no authorisation code.
//! - Its reply opens no follow-up window and is not a reply a recording can
//!   answer.
//!
//! Nothing waits on a timer. The worker loop works out each brief's latest
//! time on every pass (and wakes for the next one) and queues its job like
//! any other (`Db::fire_brief`); the `brief_runs` table allows one scheduled
//! run per brief and local day, so a restart never sends a brief twice. A
//! run missed by more than `max_late_secs` (Ringmaster was down) is skipped,
//! not sent late. `ringmaster brief run <name>` asks the running service for
//! a run now through the same database.

use std::time::Duration;

use anyhow::{Context, Result, bail};
use jiff::civil::{Date, Time, Weekday};
use jiff::tz::TimeZone;
use jiff::{Timestamp, ZonedDateTime as Zoned};

use crate::config::{BriefConfig, Config, MAX_BRIEF_LATE_SECS};
use crate::db::Db;
use crate::policy::{Policies, ToolFilter};
use crate::tools::DiscoveredTool;

/// The `transcript_source` of a brief's job.
pub const SOURCE: &str = "brief";

/// Longest prompt a brief may have.
pub const MAX_PROMPT_CHARS: usize = 4000;

/// The trigger (gesture) of a brief's job: `brief:<name>`.
pub fn trigger(name: &str) -> String {
    format!("brief:{name}")
}

/// A checked `[[briefs]]` entry.
#[derive(Debug, Clone)]
pub struct Brief {
    pub name: String,
    /// Local time in `agent.timezone`.
    pub time: Time,
    /// Empty: every day.
    pub days: Vec<Weekday>,
    pub profile: String,
    pub prompt: String,
    read_tools: ToolFilter,
    pub read_tools_globs: Vec<String>,
    pub max_late_secs: i64,
    pub enabled: bool,
}

impl Brief {
    /// Check an entry against the rest of the config. An error disables this
    /// brief only (`Config::prune_briefs`).
    pub fn new(b: &BriefConfig, config: &Config) -> Result<Self> {
        if b.name.is_empty()
            || b.name.len() > 40
            || !b
                .name
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
        {
            bail!("name must be 1 to 40 lowercase letters, digits, '-' or '_'");
        }
        let time = crate::schedule::clock_time(&b.schedule).with_context(|| {
            format!("schedule {:?} is not a time such as \"07:30\"", b.schedule)
        })?;
        let days = b
            .days
            .iter()
            .map(|d| parse_day(d).with_context(|| format!("unknown day {d:?} (use mon ... sun)")))
            .collect::<Result<Vec<_>>>()?;
        let Some(profile) = config.profiles.get(&b.profile) else {
            bail!("no profile {:?}", b.profile);
        };
        if profile.require.is_some() {
            bail!(
                "profile {:?} has `require` (a capture); a brief cannot use it",
                b.profile
            );
        }
        if profile.is_relay() {
            bail!(
                "profile {:?} is a relay (it runs no model); a brief cannot use it",
                b.profile
            );
        }
        let prompt = b.prompt.trim();
        if prompt.is_empty() {
            bail!("prompt is empty");
        }
        if prompt.chars().count() > MAX_PROMPT_CHARS {
            bail!("prompt is longer than {MAX_PROMPT_CHARS} characters");
        }
        if !(60..=MAX_BRIEF_LATE_SECS).contains(&b.max_late_secs) {
            bail!("max_late_secs must be between 60 and {MAX_BRIEF_LATE_SECS}");
        }
        let read_tools = ToolFilter::new(&b.read_tools).context("read_tools")?;
        let profile_tools = ToolFilter::new(&profile.tools).context("profile tools")?;
        let codes: Vec<String> = config.auth_codes.codes.keys().cloned().collect();
        let policies = Policies::with_codes(&config.tool_policies, &codes)?;
        for t in &b.read_tools {
            if t.split('/').next() == Some(crate::schedule::SERVER) {
                bail!("read_tools {t:?}: Ringmaster's own tools are never offered to a brief");
            }
            // A tool named in full can be checked now; globs are checked per
            // tool when the brief runs.
            if t.contains(['*', '?', '[', '{']) {
                continue;
            }
            if !profile_tools.allows(t) {
                bail!(
                    "read_tools {t:?} is not in profile {:?}'s tools, so it is never offered",
                    b.profile
                );
            }
            if !policies.may_allow(t) {
                bail!(
                    "read_tools {t:?} has no `allow` rule in [[tool_policies]]; a brief may only \
                     use tools that run without approval"
                );
            }
        }
        Ok(Self {
            name: b.name.clone(),
            time,
            days,
            profile: b.profile.clone(),
            prompt: prompt.to_string(),
            read_tools,
            read_tools_globs: b.read_tools.clone(),
            max_late_secs: b.max_late_secs as i64,
            enabled: b.enabled,
        })
    }

    pub fn runs_on(&self, d: Date) -> bool {
        self.days.is_empty() || self.days.contains(&d.weekday())
    }

    /// The moment of its time on local date `d`. A time the clocks skip
    /// (spring forward) moves on by the gap; a time they repeat (fall back)
    /// is the first one.
    fn at(&self, d: Date, tz: &TimeZone) -> Option<Timestamp> {
        tz.to_zoned_datetime(d.to_datetime(self.time))
            .ok()
            .map(|z| z.timestamp())
    }

    /// Its latest time at or before `now` (within the last week): the local
    /// date it is for and the moment, in Unix seconds.
    pub fn last_due(&self, now: &Zoned) -> Option<(Date, i64)> {
        let tz = now.time_zone();
        let mut d = now.date();
        for _ in 0..8 {
            if self.runs_on(d)
                && let Some(at) = self.at(d, tz)
                && at <= now.timestamp()
            {
                return Some((d, at.as_second()));
            }
            d = d.yesterday().ok()?;
        }
        None
    }

    /// Its next time after `now`, in Unix seconds.
    pub fn next_due(&self, now: &Zoned) -> Option<i64> {
        let tz = now.time_zone();
        let mut d = now.date();
        for _ in 0..8 {
            if self.runs_on(d)
                && let Some(at) = self.at(d, tz)
                && at > now.timestamp()
            {
                return Some(at.as_second());
            }
            d = d.tomorrow().ok()?;
        }
        None
    }

    /// Whether the brief may be offered a discovered tool: read-only (by
    /// its server's hint or `read_tools`), never Ringmaster's own, and some
    /// call of it can be `allow`. The profile's `tools` globs are checked
    /// separately, as for any job.
    pub fn permits(&self, tool: &DiscoveredTool, policies: &Policies) -> bool {
        let q = tool.qualified();
        tool.server != crate::schedule::SERVER
            && (tool.read_only || self.read_tools.allows(&q))
            && policies.may_allow(&q)
    }

    /// `"07:30 on mon, tue"` / `"07:30 every day"`.
    pub fn describe(&self) -> String {
        let time = self.time.strftime("%H:%M");
        if self.days.is_empty() {
            format!("{time} every day")
        } else {
            let days: Vec<&str> = self.days.iter().map(|d| day_name(*d)).collect();
            format!("{time} on {}", days.join(", "))
        }
    }
}

/// The `brief_runs.day` of local date `d`.
pub fn day_key(d: Date) -> String {
    d.to_string()
}

/// "mon" or "monday" (any case).
fn parse_day(s: &str) -> Option<Weekday> {
    let s = s.trim().to_ascii_lowercase();
    [
        ("monday", Weekday::Monday),
        ("tuesday", Weekday::Tuesday),
        ("wednesday", Weekday::Wednesday),
        ("thursday", Weekday::Thursday),
        ("friday", Weekday::Friday),
        ("saturday", Weekday::Saturday),
        ("sunday", Weekday::Sunday),
    ]
    .into_iter()
    .find(|(full, _)| s == *full || s == full[..3])
    .map(|(_, d)| d)
}

fn day_name(d: Weekday) -> &'static str {
    match d {
        Weekday::Monday => "mon",
        Weekday::Tuesday => "tue",
        Weekday::Wednesday => "wed",
        Weekday::Thursday => "thu",
        Weekday::Friday => "fri",
        Weekday::Saturday => "sat",
        Weekday::Sunday => "sun",
    }
}

/// What `ringmaster brief run` got.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Requested {
    /// The service queued the run as this job; the reply goes to ntfy.
    Queued { job: i64 },
    /// The service would not run it (`refused` or `expired`), and why.
    Refused(String),
    /// The service did not pick it up in time (not running?); the request
    /// was withdrawn so it does not run by surprise later.
    NotPickedUp,
}

/// `ringmaster brief run <name>`: ask the running service, through its
/// database (`server.data_dir`), for a run of a brief now, and wait up to
/// `wait` for it to be queued. No network, no new endpoint: whoever can run
/// this can already read and write the service's data. The service checks
/// the brief against its own config; the job then runs like a scheduled
/// one (read-only, reply to ntfy). Manual runs do not count towards the
/// once-a-day limit of scheduled runs.
pub async fn request(config: &Config, name: &str, wait: Duration) -> Result<Requested> {
    if config.brief(name).is_none() {
        let known: Vec<&str> = config
            .valid_briefs
            .iter()
            .map(|b| b.name.as_str())
            .collect();
        bail!(
            "no usable brief {name:?} in this config (briefs: {})",
            if known.is_empty() {
                "none".to_string()
            } else {
                known.join(", ")
            }
        );
    }
    let path = config.server.data_dir.join("ringmaster.db");
    if !path.exists() {
        bail!(
            "no database at {}: run this where the service runs (same config and data_dir)",
            path.display()
        );
    }
    let db = Db::open(&path)?;
    request_on(&db, config, name, wait).await
}

/// [`request`] through an open database.
pub async fn request_on(db: &Db, config: &Config, name: &str, wait: Duration) -> Result<Requested> {
    if config.brief(name).is_none() {
        bail!("no usable brief {name:?} in this config");
    }
    let tz = crate::schedule::zone(&config.agent.timezone);
    let now = Timestamp::now();
    let day = day_key(now.to_zoned_datetime(tz).date());
    let id = db.request_brief(name, &day, now.as_second()).await?;
    let deadline = tokio::time::Instant::now() + wait;
    loop {
        if let Some(r) = db.get_brief_run(id).await? {
            match r.status.as_str() {
                "queued" => {
                    return Ok(Requested::Queued {
                        job: r.job_id.unwrap_or_default(),
                    });
                }
                "requested" => {}
                _ => return Ok(Requested::Refused(r.note.unwrap_or(r.status))),
            }
        }
        if tokio::time::Instant::now() >= deadline {
            break;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    let note = format!("not picked up by the service within {} s", wait.as_secs());
    if db
        .close_brief_request(id, "withdrawn", &note, crate::db::now())
        .await?
    {
        return Ok(Requested::NotPickedUp);
    }
    // Picked up just now.
    match db.get_brief_run(id).await? {
        Some(r) if r.status == "queued" => Ok(Requested::Queued {
            job: r.job_id.unwrap_or_default(),
        }),
        Some(r) => Ok(Requested::Refused(r.note.unwrap_or(r.status))),
        None => Ok(Requested::NotPickedUp),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROFILES: &str = r#"
[agent]
timezone = "Europe/Paris"

[[tool_policies]]
match = "calendar/list_*"
policy = "allow"

[[tool_policies]]
match = "tasks/add_task"
policy = "allow"

[[tool_policies]]
match = "tasks/*"
policy = "confirm"

[profiles.brief]
triggers = []
tools = ["calendar/*", "tasks/*"]
system_prompt = "Brief."

[profiles.capture]
triggers = ["c"]
tools = ["tasks/*"]
system_prompt = "Capture."

[profiles.capture.require]
tool = "tasks/add_task"
"#;

    fn config(briefs: &str) -> Config {
        Config::from_toml(&format!("{PROFILES}\n{briefs}")).unwrap()
    }

    /// A `[[briefs]]` entry: the defaults below, with the keys of `extra`
    /// (one `key = value` per line) added or replacing them.
    fn brief(extra: &str) -> String {
        let mut lines = vec![
            "name = \"morning\"".to_string(),
            "schedule = \"07:30\"".to_string(),
            "profile = \"brief\"".to_string(),
            "prompt = \"Summarise today.\"".to_string(),
        ];
        for l in extra.lines().filter(|l| !l.trim().is_empty()) {
            let key = l.split(" =").next().unwrap();
            lines.retain(|d| !d.starts_with(&format!("{key} =")));
            lines.push(l.to_string());
        }
        format!("[[briefs]]\n{}\n", lines.join("\n"))
    }

    fn zoned(s: &str) -> Zoned {
        s.parse().unwrap()
    }

    fn local(ts: i64) -> String {
        Timestamp::from_second(ts)
            .unwrap()
            .to_zoned_datetime(TimeZone::get("Europe/Paris").unwrap())
            .strftime("%a %Y-%m-%d %H:%M")
            .to_string()
    }

    #[test]
    fn good_briefs_are_kept_and_bad_ones_dropped_with_a_warning() {
        let c = config(&brief(
            "days = [\"mon\", \"Tuesday\", \"WED\", \"thu\", \"fri\"]\nread_tools = [\"calendar/list_events\"]",
        ));
        assert!(c.mcp_warnings.is_empty(), "{:?}", c.mcp_warnings);
        let b = c.brief("morning").unwrap();
        assert_eq!(b.describe(), "07:30 on mon, tue, wed, thu, fri");
        assert_eq!(b.max_late_secs, 3600);
        assert!(b.enabled);
        for (bad, why) in [
            ("schedule = \"25:00\"", "not a time"),
            ("days = [\"someday\"]", "unknown day"),
            ("days = [\"mondays\"]", "unknown day"),
            ("profile = \"missing\"", "no profile"),
            ("profile = \"capture\"", "require"),
            ("prompt = \"  \"", "empty"),
            ("max_late_secs = 10", "max_late_secs"),
            ("name = \"Morning Brief\"", "name"),
            (
                "read_tools = [\"ringmaster/list_scheduled\"]",
                "never offered",
            ),
            // Not in the profile's tools.
            ("read_tools = [\"web/search\"]", "not in profile"),
            // Its policy is never `allow`: the brief cannot use it.
            ("read_tools = [\"tasks/list_tasks\"]", "no `allow` rule"),
        ] {
            let c = config(&brief(bad));
            assert!(c.valid_briefs.is_empty(), "{bad} was accepted");
            assert_eq!(c.mcp_warnings.len(), 1, "{bad}: {:?}", c.mcp_warnings);
            assert!(
                c.mcp_warnings[0].contains(why),
                "{bad}: {}",
                c.mcp_warnings[0]
            );
        }
        // Duplicates: the first one is used.
        let c = config(&format!("{}{}", brief(""), brief("schedule = \"08:00\"")));
        assert_eq!(c.valid_briefs.len(), 1);
        assert_eq!(c.brief("morning").unwrap().describe(), "07:30 every day");
        assert!(c.mcp_warnings[0].contains("duplicate"));
        // Unknown keys are a config error, as everywhere.
        assert!(Config::from_toml(&format!("{PROFILES}\n{}", brief("when = 1"))).is_err());
    }

    #[test]
    fn weekdays_only_and_never_at_the_weekend() {
        let c = config(&brief(
            "days = [\"mon\", \"tue\", \"wed\", \"thu\", \"fri\"]",
        ));
        let b = c.brief("morning").unwrap();
        // Monday 30 November 2026, 08:00: today's brief was at 07:30.
        let mon = zoned("2026-11-30T08:00:00[Europe/Paris]");
        let (day, due) = b.last_due(&mon).unwrap();
        assert_eq!(day_key(day), "2026-11-30");
        assert_eq!(local(due), "Mon 2026-11-30 07:30");
        assert_eq!(local(b.next_due(&mon).unwrap()), "Tue 2026-12-01 07:30");
        // Monday before 07:30: the last one was Friday's.
        let early = zoned("2026-11-30T07:29:59[Europe/Paris]");
        assert_eq!(local(b.last_due(&early).unwrap().1), "Fri 2026-11-27 07:30");
        assert_eq!(local(b.next_due(&early).unwrap()), "Mon 2026-11-30 07:30");
        // Exactly on time counts.
        let on_time = zoned("2026-11-30T07:30:00[Europe/Paris]");
        assert_eq!(
            local(b.last_due(&on_time).unwrap().1),
            "Mon 2026-11-30 07:30"
        );
        // Saturday: Friday's is the last, Monday's the next.
        let sat = zoned("2026-12-05T09:00:00[Europe/Paris]");
        assert_eq!(day_key(b.last_due(&sat).unwrap().0), "2026-12-04");
        assert_eq!(local(b.next_due(&sat).unwrap()), "Mon 2026-12-07 07:30");
        // Every day without `days`.
        let c = config(&brief(""));
        let every = c.brief("morning").unwrap();
        assert_eq!(day_key(every.last_due(&sat).unwrap().0), "2026-12-05");
    }

    #[test]
    fn times_follow_the_zone_across_daylight_saving() {
        let c = config(&brief("schedule = \"02:30\""));
        let b = c.brief("morning").unwrap();
        // 29 March 2026: Paris skips 02:00-03:00. The brief still runs that
        // day, once, at 03:30 local.
        let spring = zoned("2026-03-29T12:00:00[Europe/Paris]");
        let (day, due) = b.last_due(&spring).unwrap();
        assert_eq!(day_key(day), "2026-03-29");
        assert_eq!(local(due), "Sun 2026-03-29 03:30");
        // 25 October 2026: 02:30 happens twice; the brief is the first one.
        let autumn = zoned("2026-10-25T12:00:00[Europe/Paris]");
        let (day, due) = b.last_due(&autumn).unwrap();
        assert_eq!(day_key(day), "2026-10-25");
        assert_eq!(
            Timestamp::from_second(due).unwrap().to_string(),
            "2026-10-25T00:30:00Z"
        );
        // A 07:30 brief is 07:30 local on both sides of the change.
        let c = config(&brief(""));
        let b = c.brief("morning").unwrap();
        let before = b
            .last_due(&zoned("2026-10-24T12:00:00[Europe/Paris]"))
            .unwrap();
        let after = b
            .last_due(&zoned("2026-10-26T12:00:00[Europe/Paris]"))
            .unwrap();
        assert_eq!(local(before.1), "Sat 2026-10-24 07:30");
        assert_eq!(local(after.1), "Mon 2026-10-26 07:30");
        assert_eq!(after.1 - before.1, 2 * 86_400 + 3600);
    }

    #[test]
    fn only_read_only_tools_that_can_be_allowed_are_offered() {
        let c = config(&brief("read_tools = [\"calendar/list_*\"]"));
        let b = c.brief("morning").unwrap();
        let policies = Policies::new(&c.tool_policies).unwrap();
        let tool = |server: &str, name: &str, read_only: bool| DiscoveredTool {
            server: server.into(),
            name: name.into(),
            description: String::new(),
            input_schema: Default::default(),
            read_only,
        };
        // Listed in read_tools, policy allow.
        assert!(b.permits(&tool("calendar", "list_events", false), &policies));
        // Allowed, but it writes: neither hinted nor listed.
        assert!(!b.permits(&tool("tasks", "add_task", false), &policies));
        // Hinted read-only, but `confirm`: a brief cannot ask.
        assert!(!b.permits(&tool("tasks", "list_tasks", true), &policies));
        // Hinted read-only and allowed.
        assert!(b.permits(&tool("calendar", "list_more", true), &policies));
        // Never Ringmaster's own tools.
        let rules = [crate::config::ToolPolicyRule::new(
            "ringmaster/*",
            crate::policy::Policy::Allow,
        )];
        let all = Policies::new(&rules).unwrap();
        assert!(!b.permits(&tool("ringmaster", "list_scheduled", true), &all));
    }
}

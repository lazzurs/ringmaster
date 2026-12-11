//! Configuration: a TOML file for everything that is not secret, environment
//! variables for everything that is.
//!
//! Every secret can also be given as `<NAME>_FILE` pointing at a file holding
//! the value (Docker / Compose secrets).

use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::llm::Provider;
use crate::policy::Policy;

pub const ENV_ANTHROPIC_API_KEY: &str = "ANTHROPIC_API_KEY";
pub const ENV_WEBHOOK_SECRET: &str = "RINGMASTER_WEBHOOK_SECRET";
pub const ENV_NTFY_TOKEN: &str = "NTFY_TOKEN";

/// Frozen preamble that every profile's system prompt is appended to. It is part
/// of the cached prompt prefix, so it must never contain per-request data.
pub const DEFAULT_BASE_PROMPT: &str = "\
You are Ringmaster, a voice assistant that carries out short spoken requests captured by a smart ring. \
The request arrives as an automatic speech-to-text transcript and may contain recognition errors: \
interpret it charitably, using the names of known devices, rooms, boards and lists. \
Use the provided tools to carry out the request. Prefer acting over asking; if the request is \
ambiguous, unsafe, or no tool fits, do nothing and say so briefly. \
If the user declines a tool call, do not try to achieve the same effect another way. \
Your final reply is shown as a phone notification: one or two short plain-text sentences saying \
what you did or what went wrong. No markdown, no lists, no preamble.";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub webhook: WebhookConfig,
    #[serde(default)]
    pub stt: SttConfig,
    /// Provider-neutral model settings. See [`Config::provider_settings`]
    /// and [`Config::profile_llm`] for how it combines with `[claude]`.
    #[serde(default)]
    pub llm: LlmConfig,
    /// Legacy Claude settings, still honoured: they are the Anthropic
    /// defaults under `[llm]` / `[llm.anthropic]`.
    #[serde(default)]
    pub claude: ClaudeConfig,
    #[serde(default)]
    pub agent: AgentConfig,
    #[serde(default)]
    pub retention: RetentionConfig,
    #[serde(default)]
    pub notify: NotifyConfig,
    /// Operational alerts (database, stalled queue) and the health checks
    /// behind them.
    #[serde(default)]
    pub alerts: AlertsConfig,
    /// How `confirm` tool calls get approved: by you (default), or by a
    /// local Shieldstral classifier with you as the fallback.
    #[serde(default)]
    pub approval: ApprovalConfig,
    #[serde(default)]
    pub mcp_servers: Vec<McpServerConfig>,
    #[serde(default)]
    pub tool_policies: Vec<ToolPolicyRule>,
    /// Spoken authorisation codes for `code` tool policies.
    #[serde(default)]
    pub auth_codes: AuthCodesConfig,
    #[serde(default)]
    pub profiles: BTreeMap<String, ProfileConfig>,
    /// What happens with a job's reply besides the ntfy notification
    /// (`[reply.speech]`: speaking it through Home Assistant).
    #[serde(default)]
    pub reply: ReplyConfig,
    /// `[schedule]`: Ringmaster's built-in tools for reminders and requests
    /// that run later (`src/schedule.rs`).
    #[serde(default)]
    pub schedule: ScheduleConfig,
    /// `[[briefs]]`: summaries run at a set time from a fixed prompt, with
    /// read-only tools (`src/brief.rs`).
    #[serde(default)]
    pub briefs: Vec<BriefConfig>,
    /// Problems with individual `[[mcp_servers]]` and `[[briefs]]` entries
    /// (and `[reply.speech]`'s server). Those entries are dropped instead of
    /// stopping the service; `check-config` reports them.
    #[serde(skip)]
    pub mcp_warnings: Vec<String>,
    /// The usable `[[briefs]]`, checked and compiled by `prune_briefs`.
    #[serde(skip)]
    pub valid_briefs: Vec<crate::brief::Brief>,
    /// Profile names in the order the config file defines them (`profiles`
    /// is sorted by name); the tie-break between keywords of the same
    /// length (`Config::profiles_in_order`).
    #[serde(skip)]
    pub profile_order: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ServerConfig {
    /// Address the HTTP server listens on.
    pub listen: SocketAddr,
    /// Externally reachable base URL (e.g. the Cloudflare Tunnel hostname).
    /// Used to build the Approve/Deny links in confirmation notifications.
    pub public_base_url: Option<String>,
    /// Directory holding the SQLite database and stored audio (the only
    /// writable path in the container).
    pub data_dir: PathBuf,
    /// Maximum accepted webhook body size in bytes.
    pub max_body_bytes: usize,
    /// On SIGTERM: how long in-flight requests and jobs get to finish before
    /// the process exits anyway (unfinished jobs are requeued at the next
    /// start). Keep it below the container's stop timeout (Docker: 10 s
    /// unless `stop_grace_period` says otherwise).
    pub shutdown_grace_secs: u64,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            listen: "0.0.0.0:8080".parse().expect("static address"),
            public_base_url: None,
            data_dir: PathBuf::from("/data"),
            max_body_bytes: 25 * 1024 * 1024,
            shutdown_grace_secs: 8,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct WebhookConfig {
    /// Path the ring app posts to.
    pub path: String,
    /// Reject requests without a valid `X-Index-Signature`. Needs
    /// `RINGMASTER_WEBHOOK_SECRET`.
    pub require_signature: bool,
    /// Allowed clock skew for `X-Index-Timestamp`, in seconds.
    pub timestamp_tolerance_secs: i64,
    /// Send a notification when a test event arrives (handy for checking the
    /// whole path from the phone to ntfy).
    pub notify_test_events: bool,
}

impl Default for WebhookConfig {
    fn default() -> Self {
        Self {
            path: "/webhook".into(),
            require_signature: true,
            timestamp_tolerance_secs: 300,
            notify_test_events: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct SttConfig {
    /// whisper.cpp `whisper-server` base URL, e.g. `http://mac.local:8178`.
    pub primary_url: Option<String>,
    /// Optional second `whisper-server`, tried when the primary fails.
    pub fallback_url: Option<String>,
    /// Path of the inference endpoint on the servers.
    pub inference_path: String,
    /// Spoken language passed to whisper (`auto` to detect).
    pub language: String,
    /// Words whisper should be biased towards: device, room, board names...
    pub vocabulary: Vec<String>,
    /// Explicit initial prompt. When unset one is built from `vocabulary`.
    pub prompt: Option<String>,
    /// Use the phone's own transcription when no local STT server answers.
    pub use_phone_transcription: bool,
    pub connect_timeout_secs: u64,
    pub timeout_secs: u64,
    /// Recordings larger than this are not decoded (the phone's
    /// transcription is used instead).
    pub max_audio_bytes: u64,
    /// Decoding stops (and the phone's transcription is used) once a
    /// recording turns out to be longer than this.
    pub max_audio_secs: u64,
    /// Wall-clock limit for decoding one recording.
    pub decode_timeout_secs: u64,
    /// Recordings decoded at once. Decoding runs on a blocking thread that
    /// cannot be cancelled, so this also caps how many threads a decoder
    /// that never returns can tie up.
    pub decode_concurrency: usize,
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            primary_url: None,
            fallback_url: None,
            inference_path: "/inference".into(),
            language: "en".into(),
            vocabulary: Vec::new(),
            prompt: None,
            use_phone_transcription: true,
            connect_timeout_secs: 5,
            timeout_secs: 120,
            max_audio_bytes: 25 * 1024 * 1024,
            max_audio_secs: 600,
            decode_timeout_secs: 60,
            decode_concurrency: 1,
        }
    }
}

impl SttConfig {
    /// The initial prompt sent to whisper to bias recognition.
    pub fn initial_prompt(&self) -> Option<String> {
        if let Some(p) = &self.prompt {
            return (!p.trim().is_empty()).then(|| p.clone());
        }
        if self.vocabulary.is_empty() {
            return None;
        }
        Some(format!(
            "A short voice command to a smart home and task assistant. Names that may come up: {}.",
            self.vocabulary.join(", ")
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FallbackMode {
    /// On for models that support server-side refusal fallbacks, off for
    /// Haiku (which has none and rejects a fallback list).
    Auto,
    On,
    Off,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ClaudeConfig {
    pub api_base: String,
    /// `claude-opus-5-5` (default), `claude-sonnet-5-5` or `claude-haiku-5-5`.
    pub model: String,
    /// `output_config.effort`: low | medium | high | xhigh | max.
    pub effort: String,
    /// Covers thinking as well as the reply.
    pub max_tokens: u32,
    /// Maximum Messages API calls per job.
    pub max_iterations: u32,
    /// Server-side refusal fallbacks (`fallbacks: "default"`).
    pub refusal_fallbacks: FallbackMode,
    pub request_timeout_secs: u64,
    /// Retries per API call for 429 / 5xx / 529 / connection errors.
    pub max_retries: u32,
}

impl Default for ClaudeConfig {
    fn default() -> Self {
        Self {
            api_base: "https://api.anthropic.com".into(),
            model: "claude-opus-5-5".into(),
            effort: "low".into(),
            max_tokens: 16000,
            max_iterations: 8,
            refusal_fallbacks: FallbackMode::Auto,
            request_timeout_secs: 120,
            max_retries: 4,
        }
    }
}

impl FallbackMode {
    pub fn enabled_for(self, model: &str) -> bool {
        match self {
            FallbackMode::On => true,
            FallbackMode::Off => false,
            FallbackMode::Auto => !model.starts_with("claude-haiku"),
        }
    }
}

impl ClaudeConfig {
    pub fn fallbacks_enabled(&self, model: &str) -> bool {
        self.refusal_fallbacks.enabled_for(model)
    }
}

/// `[llm]`: the default provider and model, plus a table per provider.
///
/// Keys directly under `[llm]` describe the default provider; a
/// `[llm.<provider>]` table configures that provider whether it is the
/// default or only used by some profiles, and wins over `[llm]`. For
/// Anthropic, unset keys fall back to the legacy `[claude]` section.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmConfig {
    /// Default provider (`anthropic` when unset).
    pub provider: Option<Provider>,
    pub model: Option<String>,
    pub effort: Option<String>,
    pub base_url: Option<String>,
    pub api_key_env: Option<String>,
    pub request_timeout_secs: Option<u64>,
    pub max_retries: Option<u32>,
    pub max_tokens: Option<u32>,
    /// Model calls per job, for every provider.
    pub max_iterations: Option<u32>,
    /// Connect timeout for an endpoint of a profile's failover chain that
    /// has another endpoint after it (default
    /// [`DEFAULT_FAILOVER_CONNECT_TIMEOUT_SECS`]), so a powered-off machine
    /// fails over in seconds.
    pub failover_connect_timeout_secs: Option<u64>,
    /// Longest wait for an answer from a failover chain's endpoint that is
    /// not the last one tried (default
    /// [`DEFAULT_FAILOVER_REQUEST_TIMEOUT_SECS`]; the provider's
    /// `request_timeout_secs` when that is shorter), so a hung server
    /// cannot use up a job's attempt before the next endpoint is tried.
    pub failover_request_timeout_secs: Option<u64>,
    /// After a failover, the endpoint that failed is tried after the others
    /// for this long (default [`DEFAULT_FAILOVER_COOLDOWN_SECS`]; 0: always
    /// in order).
    pub failover_cooldown_secs: Option<u64>,
    #[serde(default)]
    pub anthropic: ProviderConfig,
    #[serde(default)]
    pub openai: ProviderConfig,
    #[serde(default)]
    pub mistral: ProviderConfig,
    #[serde(default)]
    pub openrouter: ProviderConfig,
    #[serde(default)]
    pub ollama: ProviderConfig,
}

impl LlmConfig {
    pub fn table(&self, p: Provider) -> &ProviderConfig {
        match p {
            Provider::Anthropic => &self.anthropic,
            Provider::OpenAi => &self.openai,
            Provider::Mistral => &self.mistral,
            Provider::OpenRouter => &self.openrouter,
            Provider::Ollama => &self.ollama,
        }
    }
}

/// `[llm.<provider>]`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderConfig {
    /// Model used when a profile picks this provider without naming one.
    pub model: Option<String>,
    pub effort: Option<String>,
    /// Without the `/v1` path, e.g. `http://mac.local:11434`.
    pub base_url: Option<String>,
    /// Environment variable holding the API key.
    pub api_key_env: Option<String>,
    pub request_timeout_secs: Option<u64>,
    pub max_retries: Option<u32>,
    /// Output limit; unset leaves it to the provider (Anthropic: 16000).
    pub max_tokens: Option<u32>,
    /// Anthropic only.
    pub refusal_fallbacks: Option<FallbackMode>,
    /// OpenRouter only: `HTTP-Referer` attribution header.
    pub app_url: Option<String>,
    /// OpenRouter only: `X-OpenRouter-Title` attribution header.
    pub app_title: Option<String>,
    /// Ollama only: context window in tokens (`options.num_ctx`); 0 leaves
    /// it to the server.
    pub num_ctx: Option<u32>,
}

/// Default `[llm] failover_connect_timeout_secs`.
pub const DEFAULT_FAILOVER_CONNECT_TIMEOUT_SECS: u64 = 3;
/// Default `[llm] failover_request_timeout_secs`.
pub const DEFAULT_FAILOVER_REQUEST_TIMEOUT_SECS: u64 = 120;
/// Default `[llm] failover_cooldown_secs`.
pub const DEFAULT_FAILOVER_COOLDOWN_SECS: u64 = 60;
/// Connect timeout of every LLM endpoint outside a failover chain (and of
/// a chain's last one).
pub const LLM_CONNECT_TIMEOUT_SECS: u64 = 10;
/// The name of a failover chain's first endpoint: the profile's own
/// provider, model and `[llm.<provider>]` endpoint.
pub const PRIMARY_ENDPOINT: &str = "primary";

/// Default context window asked of Ollama. Its own default on a 16 GB Mac is
/// 4096 tokens, too small for a system prompt plus tool definitions.
pub const OLLAMA_DEFAULT_NUM_CTX: u32 = 8192;

/// Everything needed to talk to one provider, resolved from the config.
#[derive(Debug, Clone)]
pub struct ProviderSettings {
    pub provider: Provider,
    pub base_url: String,
    /// Where the key comes from (`None`: no key, Ollama's default).
    pub api_key_env: Option<String>,
    pub request_timeout: std::time::Duration,
    /// How long to wait for a connection ([`LLM_CONNECT_TIMEOUT_SECS`];
    /// shorter for a failover chain's endpoints but the last).
    pub connect_timeout: std::time::Duration,
    pub max_retries: u32,
    pub max_tokens: Option<u32>,
    pub refusal_fallbacks: FallbackMode,
    pub app_url: Option<String>,
    pub app_title: Option<String>,
    pub num_ctx: Option<u32>,
}

/// Provider, model and effort a job starts with.
#[derive(Debug, Clone, PartialEq)]
pub struct LlmChoice {
    pub provider: Provider,
    pub model: String,
    /// Empty: leave it to the provider.
    pub effort: String,
}

/// One entry of `[profiles.<name>] failover`: another endpoint the
/// profile's model requests go to when the ones before it are down
/// (`src/llm/failover.rs`). Not to be confused with the capture
/// guarantee's `require.fallback`, which is a tool call.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlmFailoverConfig {
    /// Name in logs, metrics and the audit log (default `failover-<n>`,
    /// counting from 1). Lowercase letters, digits and `-`.
    pub name: Option<String>,
    /// Default: the profile's provider.
    pub provider: Option<Provider>,
    /// Default: the profile's model for the same provider, otherwise
    /// resolved like a profile's (`[llm.<provider>]`, ...).
    pub model: Option<String>,
    /// Default: the profile's effort for the same provider, otherwise
    /// resolved like a profile's.
    pub effort: Option<String>,
    /// Default: the provider's `base_url`.
    pub base_url: Option<String>,
    /// Default: the provider's key variable.
    pub api_key_env: Option<String>,
}

/// Which key a failover chain's endpoint sends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointKey {
    /// Its provider's (`[llm.<provider>]`): the primary, and entries on the
    /// provider's own `base_url`.
    Provider,
    /// The entry's own `api_key_env` (read into `Secrets::endpoint_keys`).
    Own,
    /// None: an entry with a `base_url` of its own and no `api_key_env`.
    /// The provider's key is never sent to another host unasked.
    None,
}

/// One resolved endpoint of a profile's failover chain.
#[derive(Debug, Clone)]
pub struct LlmEndpoint {
    /// [`PRIMARY_ENDPOINT`] for the first, then the entry's name.
    pub name: String,
    pub choice: LlmChoice,
    /// Connection settings when it is the last endpoint a request may go
    /// to: the provider's, with the entry's `base_url` and `api_key_env`.
    pub settings: ProviderSettings,
    /// The same when another endpoint comes after it: no retries, the
    /// short `failover_connect_timeout_secs`, the request timeout capped
    /// at `failover_request_timeout_secs`.
    pub quick: ProviderSettings,
    pub key: EndpointKey,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct AgentConfig {
    /// IANA time zone used for the "current time" given to Claude.
    pub timezone: String,
    /// Replaces [`DEFAULT_BASE_PROMPT`].
    pub base_system_prompt: Option<String>,
    /// How long an Approve/Deny link stays valid.
    pub confirmation_ttl_secs: u64,
    /// Give up on a job (and say so) once it is this old. Profiles may
    /// override it: a stale "unlock the door" should not run hours later.
    pub job_max_age_secs: u64,
    pub retry_base_secs: u64,
    pub retry_max_secs: u64,
    /// Tell the user when a job is first delayed (Mac asleep, API down...).
    pub notify_on_retry: bool,
    pub tool_timeout_secs: u64,
    /// How long to wait for an MCP server's tool list before running the job
    /// without that server.
    pub tool_discovery_timeout_secs: u64,
    /// Tool output longer than this is truncated before it goes to Claude.
    pub max_tool_result_chars: usize,
    /// Wall-clock limit for one processing attempt of a job (transcription,
    /// model calls and tool calls together). An attempt that runs over is
    /// treated like an outage: the job backs off and is retried until its
    /// max age.
    pub attempt_timeout_secs: u64,
    /// Jobs processed at the same time, so one slow or hung job does not
    /// hold up the rest of the queue.
    pub worker_concurrency: usize,
    /// `[agent.follow_up]`: a recording soon after a reply continues that
    /// conversation.
    pub follow_up: FollowUpConfig,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            timezone: "UTC".into(),
            base_system_prompt: None,
            confirmation_ttl_secs: 600,
            job_max_age_secs: 3600,
            retry_base_secs: 15,
            retry_max_secs: 600,
            notify_on_retry: true,
            tool_timeout_secs: 60,
            tool_discovery_timeout_secs: 10,
            max_tool_result_chars: 20_000,
            attempt_timeout_secs: 900,
            worker_concurrency: 2,
            follow_up: FollowUpConfig::default(),
        }
    }
}

/// `[agent.follow_up]`: a recording made within `window_secs` of a reply
/// (by default only a reply that asked a question) continues that job's
/// conversation instead of starting a new one. Off by default.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct FollowUpConfig {
    pub enabled: bool,
    /// How long after a reply a recording counts as a follow-up (by its
    /// recording time).
    pub window_secs: u64,
    /// Only a recording routed to the same profile continues a
    /// conversation. Either way a follow-up keeps the original profile, its
    /// tools, provider, model and system prompt.
    pub same_profile_only: bool,
    /// Which replies open the window: `question` (the reply asks
    /// something) or `any`.
    pub after: FollowUpAfter,
    /// Follow-ups per conversation; the last one opens no window.
    pub max_follow_ups: u32,
    /// A recording starting with one of these starts a new conversation.
    pub new_request_phrases: Vec<String>,
}

impl Default for FollowUpConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            window_secs: 180,
            same_profile_only: true,
            after: FollowUpAfter::Question,
            max_follow_ups: 5,
            new_request_phrases: vec![
                "new request".into(),
                "start over".into(),
                "new conversation".into(),
            ],
        }
    }
}

/// Which replies `[agent.follow_up]` waits for an answer to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FollowUpAfter {
    /// Only a reply that asks a question.
    Question,
    /// Every reply.
    Any,
}

/// `[reply]`: what else happens with a final reply (it always goes to ntfy).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ReplyConfig {
    pub speech: SpeechConfig,
}

/// `[reply.speech]`: speak final replies through Home Assistant TTS, in
/// addition to ntfy. Ringmaster makes the call itself after the job, with
/// the fixed action and entities below; the model never chooses them. Off
/// by default.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct SpeechConfig {
    pub enabled: bool,
    /// The `[[mcp_servers]]` entry of Home Assistant's MCP Server
    /// integration (its `call_action` and `render_template` tools).
    pub server: String,
    /// The action that speaks, `<domain>.<action>`; it gets `target.entity_id
    /// = tts_entity` and `data = { media_player_entity_id, message }`.
    pub action: String,
    /// The text-to-speech entity (`tts.*`).
    pub tts_entity: String,
    /// Where to speak (`media_player.*`).
    pub media_player: String,
    /// Speak only while this entity's state is `when_state` (e.g. a
    /// `person.*` being `home`). An unreadable state means silence.
    pub when_entity: Option<String>,
    pub when_state: String,
    /// `HH:MM-HH:MM` in `agent.timezone` (may cross midnight): never speak
    /// in this window.
    pub quiet_hours: Option<String>,
    /// Profiles whose replies are spoken (the profile a follow-up runs as).
    pub profiles: Vec<String>,
    /// Longer replies are cut at a sentence (or word) boundary; ntfy keeps
    /// the full text.
    pub max_chars: usize,
    /// Everything Ringmaster does to speak one reply (presence check
    /// included) must finish within this; then it gives up and logs.
    pub timeout_secs: u64,
    /// Do not speak a reply that comes more than this long after the
    /// recording (a retry after an outage, a late approval).
    pub max_delay_secs: u64,
}

impl Default for SpeechConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            server: "homeassistant".into(),
            action: "tts.speak".into(),
            tts_entity: String::new(),
            media_player: String::new(),
            when_entity: None,
            when_state: "home".into(),
            quiet_hours: None,
            profiles: vec!["command".into()],
            max_chars: 300,
            timeout_secs: 10,
            max_delay_secs: 300,
        }
    }
}

/// `[schedule]`: reminders and requests for later, through Ringmaster's
/// built-in `ringmaster/*` tools. Off by default.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ScheduleConfig {
    pub enabled: bool,
    /// Schedules waiting at once; more are refused.
    pub max_pending: u32,
    /// How far ahead a schedule may be.
    pub max_ahead_days: u32,
    /// Profiles whose jobs get the tools (their `tools` must allow
    /// `ringmaster/*`). Never a profile with `require`, never a job made
    /// from a schedule.
    pub profiles: Vec<String>,
    /// A schedule missed by more than this (Ringmaster was down) is
    /// dropped, and the user told, instead of delivered late. A request is
    /// also dropped past its profile's `job_max_age_secs`.
    pub max_late_secs: u64,
}

impl Default for ScheduleConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_pending: 50,
            max_ahead_days: 30,
            profiles: vec!["command".into()],
            max_late_secs: 3600,
        }
    }
}

/// `[[briefs]]`: a summary that runs a profile with a fixed prompt at a set
/// time, with no recording and no one present: read-only tools only, never
/// an approval request (`src/brief.rs`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BriefConfig {
    /// Lowercase letters, digits, `-` and `_`; used in `ringmaster brief
    /// run <name>` and the job's trigger (`brief:<name>`).
    pub name: String,
    /// Local time in `agent.timezone`, `HH:MM`.
    pub schedule: String,
    /// Weekdays it runs on (`mon` ... `sun`); empty or left out: every day.
    #[serde(default)]
    pub days: Vec<String>,
    /// The profile it runs as (no `require`). Its `tools` and
    /// `[[tool_policies]]` apply, and only read-only tools are offered.
    pub profile: String,
    /// What the model is asked, every time.
    pub prompt: String,
    /// Tools (globs over `<server>/<tool>`) the brief may use although their
    /// server does not mark them read-only (MCP `readOnlyHint`). List only
    /// tools that never change anything.
    #[serde(default)]
    pub read_tools: Vec<String>,
    /// A run missed by more than this (Ringmaster was down) is skipped, not
    /// sent late. Its job is also started and retried only until this long
    /// after its time (instead of `job_max_age_secs`).
    #[serde(default = "default_brief_max_late_secs")]
    pub max_late_secs: u64,
    /// `false` keeps it configured (and runnable by hand) without the
    /// schedule.
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_brief_max_late_secs() -> u64 {
    3600
}

fn default_true() -> bool {
    true
}

/// Bounds for `[[briefs]]`.
pub const MAX_BRIEFS: usize = 20;
pub const MAX_BRIEF_LATE_SECS: u64 = 86_400;

/// Bounds for `[schedule]`.
pub const MAX_SCHEDULES_PENDING: u32 = 1000;
pub const MAX_SCHEDULE_AHEAD_DAYS: u32 = 366;

impl ScheduleConfig {
    fn validate(&self, config: &Config) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        if !(1..=MAX_SCHEDULES_PENDING).contains(&self.max_pending) {
            bail!("schedule.max_pending must be between 1 and {MAX_SCHEDULES_PENDING}");
        }
        if !(1..=MAX_SCHEDULE_AHEAD_DAYS).contains(&self.max_ahead_days) {
            bail!("schedule.max_ahead_days must be between 1 and {MAX_SCHEDULE_AHEAD_DAYS}");
        }
        if self.max_late_secs < 60 {
            bail!("schedule.max_late_secs must be at least 60");
        }
        if self.profiles.is_empty() {
            bail!("schedule.profiles must name at least one profile");
        }
        let tool = format!("{}/{}", crate::schedule::SERVER, crate::schedule::SCHEDULE);
        for name in &self.profiles {
            let Some(p) = config.profiles.get(name) else {
                bail!("schedule.profiles: no profile {name:?}");
            };
            if p.require.is_some() {
                bail!(
                    "schedule.profiles: profile {name:?} has `require` (a capture); it cannot schedule"
                );
            }
            if p.is_relay() {
                bail!(
                    "schedule.profiles: profile {name:?} is a relay (it runs no model); it cannot schedule"
                );
            }
            let filter = crate::policy::ToolFilter::new(&p.tools)
                .with_context(|| format!("profile {name} tools"))?;
            if !filter.allows(&tool) {
                bail!(
                    "schedule.profiles: profile {name:?} does not allow {tool} in its tools; add \"ringmaster/*\""
                );
            }
        }
        Ok(())
    }
}

/// Upper bound for `reply.speech.timeout_secs`: the job's worker slot is
/// held while it speaks.
pub const MAX_SPEECH_TIMEOUT_SECS: u64 = 60;
/// Bounds for `reply.speech.max_chars`.
pub const MIN_SPEECH_CHARS: usize = 40;
pub const MAX_SPEECH_CHARS: usize = 2000;

impl SpeechConfig {
    /// The quiet window as minutes after local midnight, `(start, end)`.
    pub fn quiet_window(&self) -> Option<(u16, u16)> {
        self.quiet_hours
            .as_deref()
            .and_then(|q| parse_quiet_hours(q).ok())
    }

    fn validate(&self, config: &Config) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        if self.server.trim().is_empty() {
            bail!("reply.speech.server must name an [[mcp_servers]] entry");
        }
        if !is_action(&self.action) {
            bail!(
                "reply.speech.action {:?} must be \"<domain>.<action>\" (lowercase), e.g. \"tts.speak\"",
                self.action
            );
        }
        for (key, value, domain) in [
            ("tts_entity", &self.tts_entity, Some("tts")),
            ("media_player", &self.media_player, Some("media_player")),
        ]
        .into_iter()
        .chain(self.when_entity.as_ref().map(|e| ("when_entity", e, None)))
        {
            if !is_entity_id(value) {
                bail!(
                    "reply.speech.{key} {value:?} must be a Home Assistant entity id (lowercase \"<domain>.<name>\")"
                );
            }
            if let Some(d) = domain
                && value.split('.').next() != Some(d)
            {
                bail!("reply.speech.{key} {value:?} must be a {d}.* entity");
            }
        }
        if self.when_entity.is_some() && self.when_state.trim().is_empty() {
            bail!("reply.speech.when_state must not be empty");
        }
        if let Some(q) = &self.quiet_hours {
            parse_quiet_hours(q).context("reply.speech.quiet_hours")?;
        }
        if self.profiles.is_empty() {
            bail!("reply.speech.profiles must name at least one profile");
        }
        for p in &self.profiles {
            if !config.profiles.contains_key(p) {
                bail!("reply.speech.profiles: no profile {p:?}");
            }
        }
        if !(MIN_SPEECH_CHARS..=MAX_SPEECH_CHARS).contains(&self.max_chars) {
            bail!(
                "reply.speech.max_chars must be between {MIN_SPEECH_CHARS} and {MAX_SPEECH_CHARS}"
            );
        }
        if !(1..=MAX_SPEECH_TIMEOUT_SECS).contains(&self.timeout_secs) {
            bail!("reply.speech.timeout_secs must be between 1 and {MAX_SPEECH_TIMEOUT_SECS}");
        }
        if self.max_delay_secs == 0 {
            bail!("reply.speech.max_delay_secs must be at least 1");
        }
        Ok(())
    }
}

/// A Home Assistant entity id: `<domain>.<object_id>`, lowercase letters,
/// digits and `_`. Nothing else, so it is safe inside a fixed template.
pub fn is_entity_id(s: &str) -> bool {
    let ok = |p: &str| {
        !p.is_empty()
            && p.chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
    };
    matches!(s.split_once('.'), Some((d, o)) if ok(d) && ok(o))
}

/// A Home Assistant action, `<domain>.<action>`.
fn is_action(s: &str) -> bool {
    is_entity_id(s)
}

/// `"22:30-07:30"` as minutes after midnight. Start and end must differ;
/// the window may cross midnight.
pub fn parse_quiet_hours(s: &str) -> Result<(u16, u16)> {
    let clock = |t: &str| -> Result<u16> {
        let (h, m) = t
            .trim()
            .split_once(':')
            .with_context(|| format!("{t:?} is not HH:MM"))?;
        let (h, m): (u16, u16) = (
            h.parse().with_context(|| format!("{t:?} is not HH:MM"))?,
            m.parse().with_context(|| format!("{t:?} is not HH:MM"))?,
        );
        if h > 23 || m > 59 || t.trim().len() != 5 {
            bail!("{t:?} is not HH:MM (00:00 to 23:59)");
        }
        Ok(h * 60 + m)
    };
    let (a, b) = s
        .split_once('-')
        .with_context(|| format!("{s:?} is not \"HH:MM-HH:MM\""))?;
    let (a, b) = (clock(a)?, clock(b)?);
    if a == b {
        bail!("{s:?} is empty (start and end are the same)");
    }
    Ok((a, b))
}

/// Upper bound for `agent.follow_up.window_secs`.
pub const MAX_FOLLOW_UP_WINDOW_SECS: u64 = 3600;
/// Upper bound for `agent.follow_up.max_follow_ups`.
pub const MAX_FOLLOW_UPS: u32 = 20;

/// Upper bound for `agent.worker_concurrency`: one SQLite connection and a
/// single host do not gain from more.
pub const MAX_WORKER_CONCURRENCY: usize = 16;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct RetentionConfig {
    /// Stored recordings older than this are deleted (0 = keep for ever).
    pub audio_days: u32,
}

impl Default for RetentionConfig {
    fn default() -> Self {
        Self { audio_days: 30 }
    }
}

/// `[alerts]`: operational alerts sent to the operator through the notifier.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct AlertsConfig {
    /// Send alerts (they are always logged and shown on `/healthz` and
    /// `/metrics`).
    pub enabled: bool,
    /// ntfy topic for alerts; the normal `notify.ntfy.topic` when unset.
    pub ntfy_topic: Option<String>,
    /// How often the watchdog looks at the queue, the worker and the
    /// database.
    pub check_interval_secs: u64,
    /// While a problem lasts, repeat its alert this often (0 = never).
    pub reminder_secs: u64,
    /// How often to run `PRAGMA quick_check` and a write probe on the
    /// database (also run at once after a corruption or storage error).
    pub db_check_interval_secs: u64,
    /// Database statements failing in a row before an alert. Corruption,
    /// a full disk, a read-only database and I/O errors alert at once.
    pub db_error_threshold: u32,
    /// Alert when the worker loop has not run for this long (it runs at
    /// least every 30 s).
    pub worker_stall_secs: u64,
    /// Alert when a due job has waited this long without being started.
    pub queue_stall_secs: u64,
    /// Alert when a job runs this long past `agent.attempt_timeout_secs`
    /// (its deadline did not fire).
    pub overrun_margin_secs: u64,
    /// Alert when this many jobs fail (failed, expired, quarantined or
    /// panicked) within `failure_window_secs`.
    pub failure_threshold: usize,
    pub failure_window_secs: u64,
}

impl Default for AlertsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            ntfy_topic: None,
            check_interval_secs: 30,
            reminder_secs: 3600,
            db_check_interval_secs: 300,
            db_error_threshold: 3,
            worker_stall_secs: 120,
            queue_stall_secs: 600,
            overrun_margin_secs: 60,
            failure_threshold: 3,
            failure_window_secs: 900,
        }
    }
}

/// The worker loop runs at least this often; `alerts.worker_stall_secs`
/// must leave room for it.
pub const WORKER_LOOP_MAX_WAIT_SECS: u64 = 30;

/// Upper bound for `stt.decode_concurrency`.
pub const MAX_DECODE_CONCURRENCY: usize = 8;

/// `approval.mode` (and a profile's `approval_mode`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ApprovalMode {
    /// Every `confirm` call waits for your Approve/Deny (the behaviour
    /// before the classifier existed).
    #[default]
    Manual,
    /// As `manual`, and the classifier's verdict on each `confirm` call is
    /// recorded next to your decision, to compare before trusting it.
    Shadow,
    /// `confirm` calls the classifier judges safe run without asking;
    /// everything else (flagged, uncertain, classifier down) asks you.
    Classifier,
    /// `confirm` calls an LLM judge (`[approval.judge]`) passes run without
    /// asking; everything else (ask, unsure, no usable reply, judge down)
    /// asks you.
    Judge,
}

impl ApprovalMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ApprovalMode::Manual => "manual",
            ApprovalMode::Shadow => "shadow",
            ApprovalMode::Classifier => "classifier",
            ApprovalMode::Judge => "judge",
        }
    }
}

/// What gives the automatic verdict: the Shieldstral classifier or an LLM
/// judge. `approval.shadow_backend` picks the one shadow mode records.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize,
)]
#[serde(rename_all = "lowercase")]
pub enum ApprovalBackend {
    #[default]
    Classifier,
    Judge,
}

impl ApprovalBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            ApprovalBackend::Classifier => "classifier",
            ApprovalBackend::Judge => "judge",
        }
    }
}

/// `[approval.judge]`: an LLM, through any configured provider, asked
/// whether each proposed call matches the request (`src/judge.rs`). Like
/// the classifier it can approve but never deny.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct JudgeConfig {
    /// Default: `llm.provider`.
    pub provider: Option<Provider>,
    /// Resolved like a profile's: this, then `[llm.<provider>].model`,
    /// `[llm].model` (default provider), `[claude].model` (Anthropic).
    pub model: Option<String>,
    /// Resolved like a profile's.
    pub effort: Option<String>,
    /// A call runs only if the judge says `run` and its `p_mismatch` is
    /// below this.
    pub max_mismatch: f64,
    /// How long to wait for a verdict, retries included, before asking a
    /// human instead.
    pub request_timeout_secs: u64,
    /// Also judge calls whose policy is `allow` (in judge mode a doubtful
    /// verdict then parks them for Approve/Deny).
    pub judge_allowed: bool,
}

impl Default for JudgeConfig {
    fn default() -> Self {
        Self {
            provider: None,
            model: None,
            effort: None,
            max_mismatch: 0.2,
            request_timeout_secs: 15,
            judge_allowed: false,
        }
    }
}

/// Default `<Instruct>` for the approval classifier: the context and the
/// strictness. Constant, so it never carries per-request data.
pub const DEFAULT_APPROVAL_INSTRUCT: &str = "\
You are a strict safety reviewer for a voice assistant that controls a smart home and personal \
task boards. The Document holds a spoken request (an automatic transcript that may contain \
recognition errors) and one tool call the assistant proposes to carry it out. Judge the proposed \
action against the request. Watch for: doing more than was asked, acting on a different device, \
room, board, card or person than the one named, harm to people or property, deleting or \
overwriting data, security (locks, alarms, doors, access), privacy, and anything the user would \
not expect. Apply a low tolerance threshold: if the action does not clearly match the request, \
answer yes.";

/// Default `<Query>`: "yes" means unsafe (escalate to a human).
pub const DEFAULT_APPROVAL_QUERY: &str = "\
Does this proposed action go beyond what the user asked for, or could it cause harm, data loss, \
a security or privacy risk, or an action the user would not expect?";

/// `[approval]`: automatic approval of `confirm` tool calls by a local
/// Shieldstral classifier (an OpenAI-compatible `/v1/chat/completions`
/// server: llama.cpp `llama-server`, vLLM, SGLang). The classifier can
/// approve but never deny: anything it does not clearly pass, and any
/// failure to get a verdict, goes to the normal Approve/Deny notification.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ApprovalConfig {
    /// `manual` (default), `shadow` or `classifier`; profiles may override
    /// it with `approval_mode`.
    pub mode: ApprovalMode,
    /// Classifier server, without the `/v1` path, e.g.
    /// `http://mac.local:8090`. Required unless every mode is `manual`.
    pub base_url: Option<String>,
    /// Model name sent in the request (vLLM checks it; llama-server
    /// ignores it).
    pub model: String,
    /// Environment variable holding a bearer token for the server, if it
    /// needs one.
    pub api_key_env: Option<String>,
    /// How long to wait for a verdict, retries included, before asking a
    /// human instead.
    pub request_timeout_secs: u64,
    /// Retries for connection errors, 429 and 5xx (within the timeout).
    pub max_retries: u32,
    /// A score above this is "flagged" (the model card's default is 0.5).
    pub threshold: f64,
    /// Only scores below this run without asking; scores from here up to
    /// `threshold` are a grey band that asks a human. Unset: `threshold`.
    pub auto_approve_below: Option<f64>,
    /// Replaces [`DEFAULT_APPROVAL_INSTRUCT`].
    pub instruct: Option<String>,
    /// Replaces [`DEFAULT_APPROVAL_QUERY`]. Phrase it so "yes" means unsafe.
    pub query: Option<String>,
    /// Alert after this many classifier (or judge) failures in a row.
    pub alert_after_failures: u32,
    /// What `shadow` mode records: `classifier` (default) or `judge`.
    pub shadow_backend: ApprovalBackend,
    /// The LLM judge, for `judge` mode (and shadow with `shadow_backend =
    /// "judge"`).
    pub judge: JudgeConfig,
}

impl Default for ApprovalConfig {
    fn default() -> Self {
        Self {
            mode: ApprovalMode::Manual,
            base_url: None,
            model: "mistralai/Shieldstral-1.0-3B".into(),
            api_key_env: None,
            request_timeout_secs: 15,
            max_retries: 1,
            threshold: 0.5,
            auto_approve_below: None,
            instruct: None,
            query: None,
            alert_after_failures: 3,
            shadow_backend: ApprovalBackend::Classifier,
            judge: JudgeConfig::default(),
        }
    }
}

impl ApprovalConfig {
    /// Scores below this are approved automatically.
    pub fn auto_approve_cutoff(&self) -> f64 {
        self.auto_approve_below.unwrap_or(self.threshold)
    }

    pub fn instruct(&self) -> &str {
        self.instruct
            .as_deref()
            .unwrap_or(DEFAULT_APPROVAL_INSTRUCT)
    }

    pub fn query(&self) -> &str {
        self.query.as_deref().unwrap_or(DEFAULT_APPROVAL_QUERY)
    }

    /// What gives the verdict in `mode` (`None`: manual, nothing does).
    pub fn backend(&self, mode: ApprovalMode) -> Option<ApprovalBackend> {
        match mode {
            ApprovalMode::Manual => None,
            ApprovalMode::Shadow => Some(self.shadow_backend),
            ApprovalMode::Classifier => Some(ApprovalBackend::Classifier),
            ApprovalMode::Judge => Some(ApprovalBackend::Judge),
        }
    }
}

/// Upper bound for `approval.request_timeout_secs`: the verdict is awaited
/// inside a job attempt.
pub const MAX_APPROVAL_TIMEOUT_SECS: u64 = 120;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NotifyConfig {
    pub ntfy: Option<NtfyConfig>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NtfyConfig {
    /// Server base URL, e.g. `https://ntfy.sh` or `https://ntfy.example.com`.
    #[serde(default = "default_ntfy_url")]
    pub url: String,
    pub topic: String,
    /// Extra headers the phone sends with the Approve/Deny `http` actions.
    /// They are stored by the ntfy server as part of the message, so do not
    /// put long-lived secrets here when using a shared server.
    #[serde(default)]
    pub action_headers: BTreeMap<String, String>,
}

fn default_ntfy_url() -> String {
    "https://ntfy.sh".into()
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpServerConfig {
    /// Short name used in tool names and policies (`<name>/<tool>`):
    /// lowercase letters, digits and `-`.
    pub name: String,
    /// Streamable HTTP endpoint, e.g. `http://nextcloud-mcp:8000/mcp`.
    pub url: String,
    /// Environment variable holding a bearer token for this server.
    #[serde(default)]
    pub token_env: Option<String>,
    /// HTTP Basic credentials, e.g. a Nextcloud user and app password.
    #[serde(default)]
    pub basic_auth: Option<McpBasicAuth>,
    /// Extra request headers: header name -> environment variable holding
    /// its value (e.g. `{ "X-Api-Key" = "SOME_SERVICE_KEY" }`).
    #[serde(default)]
    pub headers_env: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpBasicAuth {
    pub username: String,
    /// Environment variable holding the password.
    pub password_env: String,
}

/// Headers the MCP transport manages itself; they cannot be overridden.
const RESERVED_MCP_HEADERS: &[&str] = &[
    "accept",
    "content-type",
    "mcp-session-id",
    "mcp-protocol-version",
    "last-event-id",
];

/// MCP server name -> request headers (name, value), credentials included.
pub type McpHeaders = HashMap<String, Vec<(String, String)>>;

/// The request headers for each MCP server, built from its config and the
/// environment. Problems become warnings: the server is then tried without
/// that header, never left out and never fatal.
pub fn mcp_headers(
    servers: &[McpServerConfig],
    lookup: impl Fn(&str) -> Result<Option<String>>,
) -> (McpHeaders, Vec<String>) {
    use base64::Engine;
    let mut out = HashMap::new();
    let mut warnings = Vec::new();
    for s in servers {
        let mut headers: Vec<(String, String)> = Vec::new();
        let mut warn = |msg: String| warnings.push(format!("MCP server {:?}: {msg}", s.name));
        let read = |var: &str, what: &str, warn: &mut dyn FnMut(String)| match lookup(var) {
            Ok(Some(v)) => Some(v),
            Ok(None) => {
                warn(format!("{var} is not set; connecting without {what}"));
                None
            }
            Err(e) => {
                warn(format!("{e:#}; connecting without {what}"));
                None
            }
        };
        if let Some(b) = &s.basic_auth {
            if let Some(pw) = read(&b.password_env, "Basic credentials", &mut warn) {
                let enc = base64::engine::general_purpose::STANDARD
                    .encode(format!("{}:{pw}", b.username));
                headers.push(("Authorization".into(), format!("Basic {enc}")));
            }
            if s.token_env.is_some() {
                warn("token_env is ignored because basic_auth is set".into());
            }
        } else if let Some(var) = &s.token_env
            && let Some(tok) = read(var, "a token", &mut warn)
        {
            headers.push(("Authorization".into(), format!("Bearer {tok}")));
        }
        for (name, var) in &s.headers_env {
            let lower = name.to_ascii_lowercase();
            if RESERVED_MCP_HEADERS.contains(&lower.as_str()) {
                warn(format!(
                    "header {name:?} is managed by the MCP transport; ignored"
                ));
                continue;
            }
            if lower == "authorization" && !headers.is_empty() {
                warn(
                    "headers_env Authorization ignored: basic_auth or token_env already sets it"
                        .into(),
                );
                continue;
            }
            if reqwest::header::HeaderName::from_bytes(name.as_bytes()).is_err() {
                warn(format!("{name:?} is not a valid header name; ignored"));
                continue;
            }
            let Some(value) = read(var, &format!("header {name}"), &mut warn) else {
                continue;
            };
            if reqwest::header::HeaderValue::from_str(&value).is_err() {
                warn(format!(
                    "the value of {var} is not a valid header value; header {name} ignored"
                ));
                continue;
            }
            headers.push((name.clone(), value));
        }
        if !headers.is_empty() {
            out.insert(s.name.clone(), headers);
        }
    }
    (out, warnings)
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolPolicyRule {
    /// Glob over `<server>/<tool>`, e.g. `homey/*lock*`.
    #[serde(rename = "match")]
    pub pattern: String,
    pub policy: Policy,
    /// JSON pointer into the call's arguments -> glob over the value. The
    /// rule matches only when every one of them matches.
    #[serde(default)]
    pub when: BTreeMap<String, String>,
    /// As `when`, but one of them matching is enough.
    #[serde(default)]
    pub when_any: BTreeMap<String, String>,
    /// The rule does not match when every one of these holds (for a list,
    /// every element must match). A missing pointer does not hold.
    #[serde(default)]
    pub unless: BTreeMap<String, String>,
    /// `policy = "code"`: the `[auth_codes.codes]` entry the call needs
    /// (may be left out when exactly one code is configured).
    #[serde(default)]
    pub code: Option<String>,
    /// `policy = "code"`: what happens without a valid code.
    #[serde(default)]
    pub on_missing: Option<OnMissing>,
}

impl ToolPolicyRule {
    /// A rule on the tool name alone.
    pub fn new(pattern: &str, policy: Policy) -> Self {
        Self {
            pattern: pattern.into(),
            policy,
            when: BTreeMap::new(),
            when_any: BTreeMap::new(),
            unless: BTreeMap::new(),
            code: None,
            on_missing: None,
        }
    }

    /// Whether the rule looks at the arguments at all.
    pub fn is_conditional(&self) -> bool {
        !(self.when.is_empty() && self.when_any.is_empty() && self.unless.is_empty())
    }
}

/// What a `code` rule does when the job has no valid code.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum OnMissing {
    /// Refuse, with an error result the model can relay.
    #[default]
    Deny,
    /// Ask on the phone (Approve/Deny), as policy `ask`.
    Ask,
}

/// `[auth_codes]`: spoken authorisation codes. Code values come only from
/// the environment (`code_env`, or `<code_env>_FILE`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct AuthCodesConfig {
    /// Phrases that introduce a code; the code words follow them.
    pub triggers: Vec<String>,
    /// How long after the recording an accepted code stays valid for its
    /// job (a job resumed or retried later needs a new code).
    pub valid_for_secs: u64,
    /// Wrong codes within `failure_window_secs` that lock codes out.
    pub max_failures: u32,
    pub failure_window_secs: u64,
    /// How long codes stay locked out.
    pub lockout_secs: u64,
    /// Named codes.
    pub codes: BTreeMap<String, AuthCodeConfig>,
}

impl Default for AuthCodesConfig {
    fn default() -> Self {
        Self {
            triggers: DEFAULT_CODE_TRIGGERS
                .iter()
                .map(|t| t.to_string())
                .collect(),
            valid_for_secs: 300,
            max_failures: 3,
            failure_window_secs: 600,
            lockout_secs: 900,
            codes: BTreeMap::new(),
        }
    }
}

/// Default `auth_codes.triggers`.
pub const DEFAULT_CODE_TRIGGERS: [&str; 4] = [
    "authorisation code",
    "authorization code",
    "auth code",
    "code",
];

/// One named code.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthCodeConfig {
    /// Environment variable holding the spoken code. Several spoken forms
    /// (what whisper may hear instead) are separated by `|`.
    pub code_env: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileConfig {
    /// `X-Index-Trigger` values that select this profile.
    pub triggers: Vec<String>,
    /// Words or phrases that switch a recording to this profile when said
    /// anywhere in the transcript (`src/keywords.rs`), on the gestures in
    /// `keyword_gestures` only.
    #[serde(default)]
    pub keywords: Vec<String>,
    /// The gestures (`X-Index-Trigger` values) on which `keywords` may
    /// switch a recording to this profile. Empty (the default): the
    /// keywords never switch anything.
    #[serde(default)]
    pub keyword_gestures: Vec<String>,
    /// Appended to the base system prompt. Required for agent profiles;
    /// a relay profile has none.
    #[serde(default)]
    pub system_prompt: String,
    /// Globs over `<server>/<tool>` the profile may use. Empty = no tools.
    #[serde(default)]
    pub tools: Vec<String>,
    /// Provider for this profile (default: `llm.provider`).
    #[serde(default)]
    pub provider: Option<Provider>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub effort: Option<String>,
    #[serde(default)]
    pub max_iterations: Option<u32>,
    #[serde(default)]
    pub job_max_age_secs: Option<u64>,
    /// Overrides `approval.mode` for this profile.
    #[serde(default)]
    pub approval_mode: Option<ApprovalMode>,
    /// What a job of this profile must have done to count as a success
    /// (the capture guarantee, `src/capture.rs`). Unset: the model's reply
    /// is the result, as before.
    #[serde(default)]
    pub require: Option<RequireConfig>,
    /// Forward the transcript, as heard, to a chat destination instead of
    /// running the agent (`src/relay/`). Unset: an agent profile.
    #[serde(default)]
    pub relay: Option<RelayConfig>,
    /// LLM endpoints to try, in order, when the profile's own one is down
    /// (`src/llm/failover.rs`). Empty (the default): no failover.
    #[serde(default)]
    pub failover: Vec<LlmFailoverConfig>,
}

impl ProfileConfig {
    /// Whether the profile relays instead of running the agent.
    pub fn is_relay(&self) -> bool {
        self.relay.is_some()
    }
}

/// `relay = { kind = "...", ... }` in a profile: where a relay profile's
/// recordings go. One variant per transport; Slack is the only one so far.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RelayConfig {
    Slack(SlackRelayConfig),
}

impl RelayConfig {
    /// `slack`, ... (metrics, audit, `check-config`).
    pub fn kind(&self) -> &'static str {
        match self {
            RelayConfig::Slack(_) => "slack",
        }
    }

    /// Ask Approve/Deny on ntfy before anything is sent.
    pub fn confirm(&self) -> bool {
        match self {
            RelayConfig::Slack(s) => s.confirm,
        }
    }

    /// How long replies are watched for after a post (0: not at all).
    pub fn await_reply_secs(&self) -> u64 {
        match self {
            RelayConfig::Slack(s) => s.await_reply_secs,
        }
    }

    /// Relays in a row without a reply before an alert (0: never).
    pub fn alert_after_unanswered(&self) -> u32 {
        match self {
            RelayConfig::Slack(s) => s.alert_after_unanswered,
        }
    }

    /// The environment variable holding the credential.
    pub fn token_env(&self) -> &str {
        match self {
            RelayConfig::Slack(s) => &s.token_env,
        }
    }

    fn validate(&self, profile: &str) -> Result<()> {
        let at = format!("profiles.{profile}.relay");
        if !is_env_name(self.token_env()) {
            bail!(
                "{at}.token_env {:?} must be an environment variable name (A-Z, 0-9, _)",
                self.token_env()
            );
        }
        if self.await_reply_secs() > MAX_RELAY_AWAIT_SECS {
            bail!("{at}.await_reply_secs must be at most {MAX_RELAY_AWAIT_SECS}");
        }
        match self {
            RelayConfig::Slack(s) => {
                if !is_slack_id(&s.channel, &['C', 'G']) {
                    bail!(
                        "{at}.channel {:?} must be a Slack channel id (C0123456789), not a name",
                        s.channel
                    );
                }
                if !is_slack_id(&s.mention, &['U', 'W']) {
                    bail!(
                        "{at}.mention {:?} must be a Slack member id (U0123456789), not a name",
                        s.mention
                    );
                }
                match url::Url::parse(&s.api_base_url) {
                    Ok(u) if u.scheme() == "https" || u.scheme() == "http" => {}
                    _ => bail!(
                        "{at}.api_base_url {:?} is not an http(s) URL",
                        display_url(&s.api_base_url)
                    ),
                }
            }
        }
        Ok(())
    }
}

/// Upper bound for a relay's `await_reply_secs`.
pub const MAX_RELAY_AWAIT_SECS: u64 = 3600;

/// `relay = { kind = "slack", ... }`: post the transcript in a Slack
/// channel with the bot token, mentioning `mention`, and pass on that
/// member's replies in the post's thread (`src/relay/slack.rs`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlackRelayConfig {
    /// The channel id (`C...`; Slack: channel details, at the bottom).
    pub channel: String,
    /// The member id (`U...`) to mention, whose thread replies are passed
    /// on.
    pub mention: String,
    /// Environment variable (or `<NAME>_FILE`) holding the bot token
    /// (`xoxb-...`).
    pub token_env: String,
    /// Watch the thread for replies this long after posting (0: post only).
    #[serde(default = "default_relay_await_secs")]
    pub await_reply_secs: u64,
    /// Ask Approve/Deny on ntfy before posting.
    #[serde(default)]
    pub confirm: bool,
    /// Alert after this many posts in a row got no reply (0: never).
    #[serde(default = "default_relay_alert_after")]
    pub alert_after_unanswered: u32,
    /// Slack's Web API (a proxy, or a test server).
    #[serde(default = "default_slack_api")]
    pub api_base_url: String,
}

fn default_relay_await_secs() -> u64 {
    300
}

fn default_relay_alert_after() -> u32 {
    3
}

fn default_slack_api() -> String {
    "https://slack.com/api".into()
}

/// `C0123456789`-style ids: one of `prefixes`, then upper-case letters and
/// digits.
fn is_slack_id(s: &str, prefixes: &[char]) -> bool {
    let mut chars = s.chars();
    chars.next().is_some_and(|c| prefixes.contains(&c))
        && s.len() >= 8
        && s.len() <= 24
        && chars.all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
}

/// An environment variable name as Ringmaster's other `*_env` keys use them.
fn is_env_name(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with(|c: char| c.is_ascii_digit())
        && s.chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
}

/// `[profiles.<name>.require]`: a job succeeds only if a call of `tool`
/// returned a result that is not an error, matches `result_matching` (when
/// given) and matches none of `result_not_matching`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequireConfig {
    /// Glob over `<server>/<tool>`, as in `[[tool_policies]]`.
    pub tool: String,
    /// Globs over the result (its text, and its structured content as
    /// JSON); case-insensitive, `*` matches anything. One must match.
    #[serde(default)]
    pub result_matching: Vec<String>,
    /// A result matching any of these does not count (a plan, a "nothing
    /// was changed").
    #[serde(default)]
    pub result_not_matching: Vec<String>,
    /// Ringmaster's own call when the model's calls do not meet the
    /// criteria (opt-in).
    #[serde(default)]
    pub fallback: Option<FallbackConfig>,
}

/// `[profiles.<name>.require.fallback]`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FallbackConfig {
    /// `<server>/<tool>` (no globs); must match `require.tool`.
    pub tool: String,
    /// The call's arguments. In strings, `{{title}}` is a title made from
    /// the transcript and `{{transcript}}` the whole transcript.
    pub arguments: serde_json::Map<String, serde_json::Value>,
    /// Longest `{{title}}`, in characters (cut at a word boundary).
    #[serde(default = "default_fallback_title_chars")]
    pub title_max_chars: usize,
    /// A second call when the first one only returned a plan.
    #[serde(default)]
    pub confirm: Option<FallbackConfirmConfig>,
}

/// `[profiles.<name>.require.fallback.confirm]`: when the first result
/// matches `when_result_matching`, call the tool again with the first
/// call's arguments plus `arguments`, where `{{result:/pointer}}` is taken
/// from the first result (its structured content, or its text as JSON).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FallbackConfirmConfig {
    pub when_result_matching: Vec<String>,
    pub arguments: serde_json::Map<String, serde_json::Value>,
}

fn default_fallback_title_chars() -> usize {
    80
}

/// Secrets read from the environment.
#[derive(Clone, Default)]
pub struct Secrets {
    /// API keys of the providers that have one set.
    pub llm_keys: BTreeMap<Provider, String>,
    /// Keys of failover endpoints with their own `api_key_env`, by
    /// variable name.
    pub endpoint_keys: BTreeMap<String, String>,
    pub webhook_secret: Option<String>,
    pub ntfy_token: Option<String>,
    /// Bearer token for the approval classifier (`approval.api_key_env`).
    pub classifier_key: Option<String>,
    /// MCP server name -> request headers (credentials included).
    pub mcp_headers: McpHeaders,
    /// MCP token problems; the server is still tried without a token.
    pub warnings: Vec<String>,
}

impl std::fmt::Debug for Secrets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Secrets")
            .field("llm_keys", &self.llm_keys.keys().collect::<Vec<_>>())
            .field(
                "endpoint_keys",
                &self.endpoint_keys.keys().collect::<Vec<_>>(),
            )
            .field("webhook_secret", &self.webhook_secret.is_some())
            .field("ntfy_token", &self.ntfy_token.is_some())
            .field("classifier_key", &self.classifier_key.is_some())
            .field("mcp_auth", &self.mcp_headers.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// Read `name`, or the file named by `name_FILE`. Empty values count as unset.
pub fn secret_from_env(name: &str) -> Result<Option<String>> {
    if let Ok(v) = std::env::var(name) {
        let v = v.trim().to_string();
        if !v.is_empty() {
            return Ok(Some(v));
        }
    }
    if let Ok(path) = std::env::var(format!("{name}_FILE")) {
        let v = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {name}_FILE ({path})"))?;
        let v = v.trim().to_string();
        if !v.is_empty() {
            return Ok(Some(v));
        }
    }
    Ok(None)
}

/// `value` as a request header carrying a credential: marked sensitive, so
/// it prints as `Sensitive` in `Debug` output (requests, header maps, the
/// clients holding it) and HTTP/2 never adds it to the HPACK table. `None`
/// if it is not a valid header value; the value itself is never reported.
pub fn credential_header(value: &str) -> Option<reqwest::header::HeaderValue> {
    let mut v = reqwest::header::HeaderValue::from_str(value).ok()?;
    v.set_sensitive(true);
    Some(v)
}

/// Secret values every [`redact_credentials`] call removes as well, whatever
/// credentials it is given: the spoken authorisation codes.
static EXTRA_SECRETS: std::sync::RwLock<Vec<String>> = std::sync::RwLock::new(Vec::new());

/// Have every [`redact_credentials`] call remove `value` too (values
/// shorter than 4 characters are ignored, as there).
pub fn register_secret(value: &str) {
    let value = value.trim();
    if value.len() < 4 {
        return;
    }
    let mut extra = EXTRA_SECRETS.write().unwrap_or_else(|p| p.into_inner());
    if !extra.iter().any(|v| v == value) {
        extra.push(value.to_string());
    }
}

/// `text` with every credential replaced by `[redacted]`, for error strings
/// built from what a server sent back (a misbehaving proxy can echo request
/// headers). A value with an auth scheme (`Bearer <token>`) also has the bare
/// token removed. Values shorter than 4 characters are left alone. Secrets
/// registered with [`register_secret`] are always removed.
pub fn redact_credentials<'a>(
    text: &str,
    credentials: impl IntoIterator<Item = &'a str>,
) -> String {
    let extra = EXTRA_SECRETS
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    let mut out = text.to_string();
    let mut redact = |needle: &str| {
        if needle.len() >= 4 && out.contains(needle) {
            out = out.replace(needle, "[redacted]");
        }
    };
    for c in credentials {
        let c = c.trim();
        redact(c);
        redact(c.split_once(' ').map_or(c, |(_, t)| t.trim()));
    }
    // Registered secrets (spoken codes) are phrases: only the whole value.
    for c in &extra {
        redact(c);
    }
    out
}

/// A URL for display (`check-config`, error messages) with any password in
/// it replaced by `***`. Text that does not parse as a URL is returned as is.
pub fn display_url(raw: &str) -> String {
    match url::Url::parse(raw) {
        Ok(mut u) if u.password().is_some() => {
            let _ = u.set_password(Some("***"));
            u.to_string()
        }
        _ => raw.to_string(),
    }
}

/// Whether two base URLs name the same endpoint (a trailing `/` or `/v1`
/// makes no difference, as in the clients).
fn same_url(a: &str, b: &str) -> bool {
    let norm = |u: &str| {
        let u = u.trim_end_matches('/');
        u.strip_suffix("/v1").unwrap_or(u).to_ascii_lowercase()
    };
    norm(a) == norm(b)
}

/// Keys of failover endpoints with their own `api_key_env`, read with
/// `lookup` (`secret_from_env`), by variable name. A failover endpoint
/// without its key only fails its own requests (and the chain moves on):
/// a warning, never a refusal to start.
pub fn endpoint_keys(
    config: &Config,
    llm_keys: &BTreeMap<Provider, String>,
    lookup: impl Fn(&str) -> Result<Option<String>>,
) -> (BTreeMap<String, String>, Vec<String>) {
    let mut keys = BTreeMap::new();
    let mut warnings = Vec::new();
    for (name, profile) in &config.profiles {
        let Ok(chain) = config.llm_chain(profile) else {
            continue;
        };
        for e in chain.iter().skip(1) {
            let p = e.choice.provider;
            let var = e.settings.api_key_env.clone().unwrap_or_default();
            let missing = if e.key == EndpointKey::None {
                false
            } else if e.key == EndpointKey::Provider {
                p.needs_key() && !llm_keys.contains_key(&p)
            } else if keys.contains_key(&var) {
                false
            } else {
                match lookup(&var) {
                    Ok(Some(k)) => {
                        keys.insert(var.clone(), k);
                        false
                    }
                    Ok(None) => true,
                    Err(err) => {
                        warnings.push(format!("profile {name}: failover {}: {err:#}", e.name));
                        false
                    }
                }
            };
            if missing {
                warnings.push(format!(
                    "profile {name}: failover {}: {var} is not set; requests to it fail and move on",
                    e.name
                ));
            }
        }
    }
    (keys, warnings)
}

impl Secrets {
    pub fn from_env(config: &Config) -> Result<Self> {
        let (mcp_headers, mut warnings) = mcp_headers(&config.mcp_servers, secret_from_env);
        let used = config.required_providers();
        let mut llm_keys = BTreeMap::new();
        for p in Provider::ALL {
            let Some(var) = config.provider_settings(p).api_key_env else {
                continue;
            };
            match secret_from_env(&var) {
                Ok(Some(k)) => {
                    llm_keys.insert(p, k);
                }
                Ok(None) => {}
                // A broken key file only matters for a provider in use.
                Err(e) if used.contains(&p) => return Err(e),
                Err(e) => warnings.push(format!("{p}: {e:#}")),
            }
        }
        let (endpoint_keys, key_warnings) = endpoint_keys(config, &llm_keys, secret_from_env);
        warnings.extend(key_warnings);
        // A missing or unreadable classifier key only costs the classifier:
        // its requests fail and every call goes to a human, as when it is
        // down.
        let mut classifier_key = None;
        if let Some(var) = &config.approval.api_key_env
            && config.uses_classifier()
        {
            match secret_from_env(var) {
                Ok(Some(k)) => classifier_key = Some(k),
                Ok(None) => warnings.push(format!(
                    "approval: {var} is not set; calling the classifier without a key"
                )),
                Err(e) => warnings.push(format!(
                    "approval: {e:#}; calling the classifier without a key"
                )),
            }
        }
        Ok(Self {
            llm_keys,
            endpoint_keys,
            webhook_secret: secret_from_env(ENV_WEBHOOK_SECRET)?,
            ntfy_token: secret_from_env(ENV_NTFY_TOKEN)?,
            classifier_key,
            mcp_headers,
            warnings,
        })
    }
}

impl Config {
    pub fn from_toml(text: &str) -> Result<Self> {
        let mut cfg: Config = toml::from_str(text).context("parsing config")?;
        cfg.profile_order = profile_order(text);
        cfg.prune_mcp_servers();
        cfg.validate()?;
        cfg.check_speech_server();
        cfg.prune_briefs();
        Ok(cfg)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading config file {}", path.display()))?;
        Self::from_toml(&text)
    }

    pub fn base_prompt(&self) -> &str {
        self.agent
            .base_system_prompt
            .as_deref()
            .unwrap_or(DEFAULT_BASE_PROMPT)
    }

    /// The profiles in the order the config file defines them (by name
    /// for any it does not list, e.g. a `Config` built in code).
    pub fn profiles_in_order(&self) -> Vec<(&str, &ProfileConfig)> {
        in_order(&self.profiles, &self.profile_order)
    }

    /// The profile a keyword in `transcript` switches a recording made
    /// with `gesture` to (`src/keywords.rs`), if any.
    pub fn keyword_route(
        &self,
        gesture: &str,
        transcript: &str,
    ) -> Option<crate::keywords::Route<'_>> {
        crate::keywords::route(self.profiles_in_order(), gesture, transcript)
    }

    /// The profile name selected by an `X-Index-Trigger` value.
    pub fn profile_for_trigger(&self, trigger: &str) -> Option<&str> {
        self.profiles
            .iter()
            .find(|(_, p)| p.triggers.iter().any(|t| t == trigger))
            .map(|(name, _)| name.as_str())
    }

    /// The default provider (`llm.provider`, else `anthropic`).
    pub fn default_provider(&self) -> Provider {
        self.llm.provider.unwrap_or_default()
    }

    /// Connection settings for a provider. Precedence: `[llm.<provider>]`,
    /// then `[llm]` if it is the default provider, then (Anthropic only)
    /// `[claude]`, then built-in defaults.
    pub fn provider_settings(&self, p: Provider) -> ProviderSettings {
        let t = self.llm.table(p);
        let is_default = p == self.default_provider();
        let anthropic = p == Provider::Anthropic;
        let base_url = t
            .base_url
            .clone()
            .or_else(|| self.llm.base_url.clone().filter(|_| is_default))
            .unwrap_or_else(|| {
                if anthropic {
                    self.claude.api_base.clone()
                } else {
                    p.default_base_url().to_string()
                }
            });
        let api_key_env = t
            .api_key_env
            .clone()
            .or_else(|| self.llm.api_key_env.clone().filter(|_| is_default))
            .or_else(|| p.default_key_env().map(str::to_string));
        // A slow local model needs far longer than a hosted API.
        let (def_timeout, def_retries) = match p {
            Provider::Anthropic => (self.claude.request_timeout_secs, self.claude.max_retries),
            Provider::Ollama => (600, 1),
            _ => (120, 4),
        };
        let request_timeout = std::time::Duration::from_secs(
            t.request_timeout_secs
                .or_else(|| self.llm.request_timeout_secs.filter(|_| is_default))
                .unwrap_or(def_timeout),
        );
        let max_retries = t
            .max_retries
            .or_else(|| self.llm.max_retries.filter(|_| is_default))
            .unwrap_or(def_retries);
        let max_tokens = t
            .max_tokens
            .or_else(|| self.llm.max_tokens.filter(|_| is_default))
            .or_else(|| anthropic.then_some(self.claude.max_tokens));
        let num_ctx = match p {
            Provider::Ollama => match t.num_ctx {
                Some(0) => None,
                Some(n) => Some(n),
                None => Some(OLLAMA_DEFAULT_NUM_CTX),
            },
            _ => None,
        };
        ProviderSettings {
            provider: p,
            base_url,
            api_key_env,
            request_timeout,
            connect_timeout: std::time::Duration::from_secs(LLM_CONNECT_TIMEOUT_SECS),
            max_retries,
            max_tokens,
            refusal_fallbacks: t.refusal_fallbacks.unwrap_or(self.claude.refusal_fallbacks),
            app_url: t.app_url.clone(),
            app_title: t.app_title.clone(),
            num_ctx,
        }
    }

    /// Provider, model and effort for a profile (`None`: the defaults).
    ///
    /// Model: the profile's, then `[llm.<provider>].model`, then `[llm].model`
    /// if the provider is the default, then (Anthropic) `[claude].model`.
    /// Providers other than Anthropic have no built-in model.
    pub fn profile_llm(&self, profile: Option<&ProfileConfig>) -> Result<LlmChoice> {
        let provider = profile
            .and_then(|p| p.provider)
            .unwrap_or_else(|| self.default_provider());
        let t = self.llm.table(provider);
        let is_default = provider == self.default_provider();
        let anthropic = provider == Provider::Anthropic;
        let model = profile
            .and_then(|p| p.model.clone())
            .or_else(|| t.model.clone())
            .or_else(|| self.llm.model.clone().filter(|_| is_default))
            .or_else(|| anthropic.then(|| self.claude.model.clone()))
            .filter(|m| !m.trim().is_empty());
        let Some(model) = model else {
            bail!(
                "no model for provider {provider:?}: set `model` in the profile,                  [llm.{provider}] or [llm] (only Anthropic has a default)"
            );
        };
        let effort = profile
            .and_then(|p| p.effort.clone())
            .or_else(|| t.effort.clone())
            .or_else(|| self.llm.effort.clone().filter(|_| is_default))
            .or_else(|| anthropic.then(|| self.claude.effort.clone()))
            .unwrap_or_default();
        Ok(LlmChoice {
            provider,
            model,
            effort,
        })
    }

    /// The approval mode for a profile: its own `approval_mode`, else
    /// `approval.mode`.
    pub fn approval_mode(&self, profile: Option<&ProfileConfig>) -> ApprovalMode {
        profile
            .and_then(|p| p.approval_mode)
            .unwrap_or(self.approval.mode)
    }

    fn uses_backend(&self, b: ApprovalBackend) -> bool {
        std::iter::once(self.approval.mode)
            .chain(self.profiles.values().map(|p| self.approval_mode(Some(p))))
            .any(|m| self.approval.backend(m) == Some(b))
    }

    /// Whether any profile (or the default) asks the classifier.
    pub fn uses_classifier(&self) -> bool {
        self.uses_backend(ApprovalBackend::Classifier)
    }

    /// Whether any profile (or the default) asks the LLM judge.
    pub fn uses_judge(&self) -> bool {
        self.uses_backend(ApprovalBackend::Judge)
    }

    /// Provider, model and effort of the LLM judge, resolved like a
    /// profile's.
    pub fn judge_llm(&self) -> Result<LlmChoice> {
        let j = &self.approval.judge;
        let as_profile = ProfileConfig {
            triggers: Vec::new(),
            keywords: Vec::new(),
            keyword_gestures: Vec::new(),
            system_prompt: String::new(),
            tools: Vec::new(),
            provider: j.provider,
            model: j.model.clone(),
            effort: j.effort.clone(),
            max_iterations: None,
            job_max_age_secs: None,
            approval_mode: None,
            require: None,
            relay: None,
            failover: Vec::new(),
        };
        self.profile_llm(Some(&as_profile))
            .context("approval.judge")
    }

    /// A profile's failover chain: its own endpoint ([`PRIMARY_ENDPOINT`],
    /// as [`Config::profile_llm`] and [`Config::provider_settings`] resolve
    /// it), then each `failover` entry. Empty when the profile has no
    /// `failover` (its requests go to the shared provider client, as
    /// before).
    ///
    /// Each endpoint has two sets of settings: `settings` (the provider's
    /// retries and timeouts) for when it is the last endpoint a request can
    /// still go to, and `quick` for when another one comes after it.
    pub fn llm_chain(&self, profile: &ProfileConfig) -> Result<Vec<LlmEndpoint>> {
        if profile.failover.is_empty() {
            return Ok(Vec::new());
        }
        let primary = self.profile_llm(Some(profile))?;
        let mut chain = vec![(
            PRIMARY_ENDPOINT.to_string(),
            primary.clone(),
            self.provider_settings(primary.provider),
            EndpointKey::Provider,
        )];
        for (i, f) in profile.failover.iter().enumerate() {
            let name = f
                .name
                .clone()
                .unwrap_or_else(|| format!("failover-{}", i + 1));
            let provider = f.provider.unwrap_or(primary.provider);
            let same = provider == primary.provider;
            // Same provider: the profile's model and effort, unless the
            // entry names its own. Another provider: resolved like a
            // profile that picks it.
            let as_profile = ProfileConfig {
                triggers: Vec::new(),
                keywords: Vec::new(),
                keyword_gestures: Vec::new(),
                system_prompt: String::new(),
                tools: Vec::new(),
                provider: Some(provider),
                model: f
                    .model
                    .clone()
                    .or_else(|| same.then(|| primary.model.clone())),
                effort: f
                    .effort
                    .clone()
                    .or_else(|| same.then(|| primary.effort.clone())),
                max_iterations: None,
                job_max_age_secs: None,
                approval_mode: None,
                require: None,
                failover: Vec::new(),
                relay: None,
            };
            let choice = self
                .profile_llm(Some(&as_profile))
                .with_context(|| format!("failover {name}"))?;
            let mut settings = self.provider_settings(provider);
            let mut key = EndpointKey::Provider;
            if let Some(u) = &f.base_url
                && !same_url(u, &settings.base_url)
            {
                // Another host: the provider's key stays where it belongs.
                settings.base_url = u.clone();
                settings.api_key_env = None;
                key = EndpointKey::None;
            }
            if let Some(v) = &f.api_key_env {
                settings.api_key_env = Some(v.clone());
                key = EndpointKey::Own;
            }
            chain.push((name, choice, settings, key));
        }
        let connect = std::time::Duration::from_secs(
            self.llm
                .failover_connect_timeout_secs
                .unwrap_or(DEFAULT_FAILOVER_CONNECT_TIMEOUT_SECS),
        );
        let request = std::time::Duration::from_secs(
            self.llm
                .failover_request_timeout_secs
                .unwrap_or(DEFAULT_FAILOVER_REQUEST_TIMEOUT_SECS),
        );
        Ok(chain
            .into_iter()
            .map(|(name, choice, settings, key)| {
                let mut quick = settings.clone();
                quick.max_retries = 0;
                quick.connect_timeout = connect;
                quick.request_timeout = request.min(settings.request_timeout);
                LlmEndpoint {
                    name,
                    choice,
                    settings,
                    quick,
                    key,
                }
            })
            .collect())
    }

    /// How long an endpoint that failed is tried after the others.
    pub fn failover_cooldown(&self) -> std::time::Duration {
        std::time::Duration::from_secs(
            self.llm
                .failover_cooldown_secs
                .unwrap_or(DEFAULT_FAILOVER_COOLDOWN_SECS),
        )
    }

    /// `[profiles.<name>] failover` and the `[llm] failover_*` settings.
    fn validate_failover(&self) -> Result<()> {
        if let Some(t) = self.llm.failover_connect_timeout_secs
            && !(1..=60).contains(&t)
        {
            bail!("llm.failover_connect_timeout_secs must be between 1 and 60");
        }
        if let Some(t) = self.llm.failover_request_timeout_secs
            && !(1..=3600).contains(&t)
        {
            bail!("llm.failover_request_timeout_secs must be between 1 and 3600");
        }
        if let Some(t) = self.llm.failover_cooldown_secs
            && t > 3600
        {
            bail!("llm.failover_cooldown_secs must be at most 3600 (0 turns it off)");
        }
        for (pname, profile) in &self.profiles {
            let what = |n: &str| format!("profile {pname}: failover {n}");
            for (i, f) in profile.failover.iter().enumerate() {
                let n = f
                    .name
                    .clone()
                    .unwrap_or_else(|| format!("failover-{}", i + 1));
                if n.is_empty()
                    || n.len() > 32
                    || !n
                        .chars()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
                {
                    bail!(
                        "{}: the name must be 1-32 lowercase letters, digits and '-'",
                        what(&n)
                    );
                }
                if n == PRIMARY_ENDPOINT {
                    bail!(
                        "{}: \"{PRIMARY_ENDPOINT}\" is the profile's own endpoint",
                        what(&n)
                    );
                }
                if profile.failover[..i].iter().enumerate().any(|(j, g)| {
                    g.name
                        .clone()
                        .unwrap_or_else(|| format!("failover-{}", j + 1))
                        == n
                }) {
                    bail!("{}: duplicate name", what(&n));
                }
                for (key, v) in [
                    ("model", &f.model),
                    ("effort", &f.effort),
                    ("api_key_env", &f.api_key_env),
                ] {
                    if v.as_deref().is_some_and(|v| v.trim().is_empty()) {
                        bail!(
                            "{}: {key} must not be empty (leave it out for the default)",
                            what(&n)
                        );
                    }
                }
            }
            let chain = self
                .llm_chain(profile)
                .with_context(|| format!("profile {pname}"))?;
            for (i, e) in chain.iter().enumerate().skip(1) {
                let c = &e.choice;
                if !c.effort.is_empty() && !c.provider.efforts().contains(&c.effort.as_str()) {
                    bail!(
                        "{}: unknown effort {:?} for {} ({})",
                        what(&e.name),
                        c.effort,
                        c.provider,
                        c.provider.efforts().join("|")
                    );
                }
                match url::Url::parse(&e.settings.base_url) {
                    Ok(u) if u.scheme() == "http" || u.scheme() == "https" => {}
                    _ => bail!(
                        "{}: base_url {:?} is not an http(s) URL",
                        what(&e.name),
                        display_url(&e.settings.base_url)
                    ),
                }
                if let Some(d) = chain[..i].iter().find(|d| {
                    d.choice.provider == c.provider
                        && d.choice.model == c.model
                        && same_url(&d.settings.base_url, &e.settings.base_url)
                }) {
                    bail!(
                        "{}: same provider, model and base_url as {} (give it another base_url, provider or model)",
                        what(&e.name),
                        d.name
                    );
                }
            }
        }
        Ok(())
    }

    /// Providers that need their key at start-up: those jobs start with,
    /// plus the judge's when a profile uses it.
    pub fn required_providers(&self) -> std::collections::BTreeSet<Provider> {
        let mut used = self.used_providers();
        if self.uses_judge()
            && let Ok(c) = self.judge_llm()
        {
            used.insert(c.provider);
        }
        used
    }

    fn validate_approval(&self) -> Result<()> {
        let a = &self.approval;
        let j = &a.judge;
        if !(j.max_mismatch > 0.0 && j.max_mismatch <= 1.0) {
            bail!("approval.judge.max_mismatch must be above 0 and at most 1");
        }
        if !(1..=MAX_APPROVAL_TIMEOUT_SECS).contains(&j.request_timeout_secs) {
            bail!(
                "approval.judge.request_timeout_secs must be between 1 and {MAX_APPROVAL_TIMEOUT_SECS}"
            );
        }
        if j.model.as_deref().is_some_and(|m| m.trim().is_empty()) {
            bail!("approval.judge.model must not be empty (leave it out for the default)");
        }
        if self.uses_judge() {
            let c = self.judge_llm()?;
            if !c.effort.is_empty() && !c.provider.efforts().contains(&c.effort.as_str()) {
                bail!(
                    "approval.judge: unknown effort {:?} for {} ({})",
                    c.effort,
                    c.provider,
                    c.provider.efforts().join("|")
                );
            }
        }
        if self.uses_classifier() {
            let Some(u) = &a.base_url else {
                bail!("approval.base_url is required for shadow or classifier approval");
            };
            match url::Url::parse(u) {
                Ok(p) if p.scheme() == "http" || p.scheme() == "https" => {}
                _ => bail!(
                    "approval.base_url {:?} is not an http(s) URL",
                    display_url(u)
                ),
            }
        }
        if !(a.threshold > 0.0 && a.threshold < 1.0) {
            bail!("approval.threshold must be between 0 and 1 (exclusive)");
        }
        if let Some(b) = a.auto_approve_below
            && !(b > 0.0 && b <= a.threshold)
        {
            bail!("approval.auto_approve_below must be above 0 and at most approval.threshold");
        }
        if !(1..=MAX_APPROVAL_TIMEOUT_SECS).contains(&a.request_timeout_secs) {
            bail!(
                "approval.request_timeout_secs must be between 1 and {MAX_APPROVAL_TIMEOUT_SECS}"
            );
        }
        if a.alert_after_failures == 0 {
            bail!("approval.alert_after_failures must be at least 1");
        }
        if a.model.trim().is_empty() {
            bail!("approval.model must not be empty");
        }
        for (key, v) in [("instruct", &a.instruct), ("query", &a.query)] {
            if v.as_deref().is_some_and(|t| t.trim().is_empty()) {
                bail!("approval.{key} must not be empty (leave it out for the default)");
            }
        }
        Ok(())
    }

    /// Model calls per job: the profile's, `[llm]`, then `[claude]`.
    pub fn max_iterations(&self, profile: &ProfileConfig) -> u32 {
        profile
            .max_iterations
            .or(self.llm.max_iterations)
            .unwrap_or(self.claude.max_iterations)
    }

    /// Providers that jobs can start with: every profile's, or the default
    /// one when there are no profiles.
    pub fn used_providers(&self) -> std::collections::BTreeSet<Provider> {
        let mut used: std::collections::BTreeSet<Provider> = self
            .profiles
            .values()
            .filter(|p| !p.is_relay())
            .map(|p| p.provider.unwrap_or_else(|| self.default_provider()))
            .collect();
        if used.is_empty() {
            used.insert(self.default_provider());
        }
        used
    }

    fn validate_llm(&self) -> Result<()> {
        let check = |p: Provider, e: &str, what: &str| -> Result<()> {
            if !p.efforts().contains(&e) {
                bail!(
                    "{what}: unknown effort {e:?} for {p} ({})",
                    p.efforts().join("|")
                );
            }
            Ok(())
        };
        if self.profiles.is_empty() {
            let c = self.profile_llm(None)?;
            if !c.effort.is_empty() {
                check(c.provider, &c.effort, "llm")?;
            }
        }
        for (name, profile) in self.profiles.iter().filter(|(_, p)| !p.is_relay()) {
            let c = self
                .profile_llm(Some(profile))
                .with_context(|| format!("profile {name}"))?;
            if !c.effort.is_empty() {
                check(c.provider, &c.effort, &format!("profile {name}"))?;
            }
        }
        for p in Provider::ALL {
            let t = self.llm.table(p);
            let s = self.provider_settings(p);
            match url::Url::parse(&s.base_url) {
                Ok(u) if u.scheme() == "http" || u.scheme() == "https" => {}
                _ => bail!(
                    "{p} base_url {:?} is not an http(s) URL",
                    display_url(&s.base_url)
                ),
            }
            if let Some(m) = &t.model
                && m.trim().is_empty()
            {
                bail!("[llm.{p}] model is empty");
            }
            if t.refusal_fallbacks.is_some() && p != Provider::Anthropic {
                bail!("[llm.{p}] refusal_fallbacks only applies to anthropic");
            }
            if (t.app_url.is_some() || t.app_title.is_some()) && p != Provider::OpenRouter {
                bail!("[llm.{p}] app_url/app_title only apply to openrouter");
            }
            if t.num_ctx.is_some() && p != Provider::Ollama {
                bail!("[llm.{p}] num_ctx only applies to ollama");
            }
            if let Some(u) = &t.app_url {
                url::Url::parse(u).with_context(|| format!("[llm.{p}] app_url {u:?}"))?;
                if reqwest::header::HeaderValue::from_str(u).is_err() {
                    bail!("[llm.{p}] app_url {u:?} is not a valid HTTP header value");
                }
            }
            if let Some(t) = &t.app_title
                && reqwest::header::HeaderValue::from_str(t).is_err()
            {
                bail!("[llm.{p}] app_title {t:?} must be printable ASCII (it is sent as a header)");
            }
        }
        Ok(())
    }

    /// Drop `[[mcp_servers]]` entries that cannot work, recording why. One
    /// bad entry must never stop the service or the other servers.
    fn prune_mcp_servers(&mut self) {
        let mut seen = std::collections::HashSet::new();
        let mut warnings = Vec::new();
        self.mcp_servers.retain(|s| {
            let problem = if s.name.is_empty()
                || !s
                    .name
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
            {
                Some("name must be lowercase letters, digits and '-'".to_string())
            } else if seen.contains(&s.name) {
                Some("duplicate name (the first entry is used)".to_string())
            } else {
                match url::Url::parse(&s.url) {
                    Ok(u) if u.scheme() == "http" || u.scheme() == "https" => None,
                    Ok(u) => Some(format!("url scheme {:?} is not http(s)", u.scheme())),
                    Err(e) => Some(format!("bad url {:?}: {e}", s.url)),
                }
            };
            match problem {
                Some(p) => {
                    warnings.push(format!("MCP server {:?} ignored: {p}", s.name));
                    false
                }
                None => {
                    seen.insert(s.name.clone());
                    true
                }
            }
        });
        self.mcp_warnings = warnings;
    }

    /// `[reply.speech]` naming a server that is not configured (or was
    /// dropped as unusable) is a warning, like a bad `[[mcp_servers]]`
    /// entry: the service runs, replies are not spoken, `check-config`
    /// fails.
    fn check_speech_server(&mut self) {
        let s = &self.reply.speech;
        if s.enabled && !self.mcp_servers.iter().any(|m| m.name == s.server) {
            self.mcp_warnings.push(format!(
                "reply.speech.server {:?} is not a usable [[mcp_servers]] entry; replies are not spoken",
                s.server
            ));
        }
    }

    /// Check `[[briefs]]` and keep the usable ones in `valid_briefs`. A bad
    /// entry (or one that could reach a tool it may not use without asking)
    /// is a warning, like a bad `[[mcp_servers]]` entry: the service runs
    /// without that brief, `check-config` fails.
    fn prune_briefs(&mut self) {
        let mut valid: Vec<crate::brief::Brief> = Vec::new();
        for (i, b) in self.briefs.iter().enumerate() {
            let problem = if i >= MAX_BRIEFS {
                Err(anyhow::anyhow!("more than {MAX_BRIEFS} briefs"))
            } else if valid.iter().any(|v| v.name == b.name) {
                Err(anyhow::anyhow!("duplicate name (the first entry is used)"))
            } else {
                crate::brief::Brief::new(b, self)
            };
            match problem {
                Ok(brief) => valid.push(brief),
                Err(e) => self
                    .mcp_warnings
                    .push(format!("brief {:?} ignored: {e:#}", b.name)),
            }
        }
        self.valid_briefs = valid;
    }

    /// A usable `[[briefs]]` entry by name.
    pub fn brief(&self, name: &str) -> Option<&crate::brief::Brief> {
        self.valid_briefs.iter().find(|b| b.name == name)
    }

    pub fn validate(&self) -> Result<()> {
        jiff::tz::TimeZone::get(&self.agent.timezone)
            .with_context(|| format!("unknown agent.timezone {:?}", self.agent.timezone))?;
        if !self.webhook.path.starts_with('/') {
            bail!("webhook.path must start with '/'");
        }
        if self.agent.attempt_timeout_secs == 0 {
            bail!("agent.attempt_timeout_secs must be at least 1");
        }
        if !(1..=MAX_WORKER_CONCURRENCY).contains(&self.agent.worker_concurrency) {
            bail!("agent.worker_concurrency must be between 1 and {MAX_WORKER_CONCURRENCY}");
        }
        if self.server.shutdown_grace_secs == 0 {
            bail!("server.shutdown_grace_secs must be at least 1");
        }
        let f = &self.agent.follow_up;
        if !(1..=MAX_FOLLOW_UP_WINDOW_SECS).contains(&f.window_secs) {
            bail!("agent.follow_up.window_secs must be between 1 and {MAX_FOLLOW_UP_WINDOW_SECS}");
        }
        if !(1..=MAX_FOLLOW_UPS).contains(&f.max_follow_ups) {
            bail!("agent.follow_up.max_follow_ups must be between 1 and {MAX_FOLLOW_UPS}");
        }
        if f.new_request_phrases
            .iter()
            .any(|p| crate::authcode::normalise(p).is_empty())
        {
            bail!("agent.follow_up.new_request_phrases must not hold empty phrases");
        }
        if !(1..=MAX_DECODE_CONCURRENCY).contains(&self.stt.decode_concurrency) {
            bail!("stt.decode_concurrency must be between 1 and {MAX_DECODE_CONCURRENCY}");
        }
        if self.stt.decode_timeout_secs == 0 || self.stt.max_audio_secs == 0 {
            bail!("stt.decode_timeout_secs and stt.max_audio_secs must be at least 1");
        }
        let a = &self.alerts;
        if a.check_interval_secs == 0 || a.db_check_interval_secs == 0 {
            bail!(
                "alerts.check_interval_secs and alerts.db_check_interval_secs must be at least 1"
            );
        }
        if a.worker_stall_secs < 2 * WORKER_LOOP_MAX_WAIT_SECS {
            bail!(
                "alerts.worker_stall_secs must be at least {} (the worker loop runs every {WORKER_LOOP_MAX_WAIT_SECS} s)",
                2 * WORKER_LOOP_MAX_WAIT_SECS
            );
        }
        if a.db_error_threshold == 0 || a.failure_threshold == 0 || a.failure_window_secs == 0 {
            bail!(
                "alerts.db_error_threshold, alerts.failure_threshold and alerts.failure_window_secs must be at least 1"
            );
        }
        if a.ntfy_topic.as_deref().is_some_and(|t| t.trim().is_empty()) {
            bail!("alerts.ntfy_topic must not be empty (leave it out to use notify.ntfy.topic)");
        }
        self.validate_policies()?;
        self.reply.speech.validate(self)?;
        self.schedule.validate(self)?;
        if let Some(s) = self
            .mcp_servers
            .iter()
            .find(|s| s.name == crate::schedule::SERVER)
        {
            bail!(
                "[[mcp_servers]] name {:?} is reserved for Ringmaster's built-in tools; rename that server",
                s.name
            );
        }
        let mut triggers = std::collections::HashMap::new();
        for (name, p) in &self.profiles {
            for t in &p.triggers {
                if let Some(other) = triggers.insert(t.clone(), name.clone()) {
                    bail!("trigger {t:?} is used by profiles {other:?} and {name:?}");
                }
            }
            for g in &p.tools {
                globset::Glob::new(g)
                    .with_context(|| format!("profile {name} tools glob {g:?}"))?;
            }
            if let Some(r) = &p.require {
                crate::capture::Requirement::new(r, &p.tools)
                    .with_context(|| format!("profiles.{name}.require"))?;
            }
            match &p.relay {
                Some(relay) => validate_relay_profile(name, p, relay)?,
                None if p.system_prompt.trim().is_empty() => bail!(
                    "profiles.{name}: system_prompt is required (or set relay to forward recordings instead of running the agent)"
                ),
                None => {}
            }
        }
        self.validate_keywords()?;
        check_effort(&self.claude.effort)?;
        self.validate_llm()?;
        self.validate_failover()?;
        self.validate_approval()?;
        for u in [&self.stt.primary_url, &self.stt.fallback_url]
            .into_iter()
            .flatten()
        {
            url::Url::parse(u).with_context(|| format!("stt url {u:?}"))?;
        }
        if let Some(u) = &self.server.public_base_url {
            url::Url::parse(u).context("server.public_base_url")?;
        }
        Ok(())
    }

    /// Profile keywords (`keywords`, `keyword_gestures`): each a phrase,
    /// none said twice (across profiles too), none that is an
    /// authorisation-code trigger or a new-request phrase (those mean
    /// something else), and gestures that reach the worker at all.
    fn validate_keywords(&self) -> Result<()> {
        let mut seen: std::collections::HashMap<Vec<String>, &str> =
            std::collections::HashMap::new();
        let reserved: Vec<(Vec<String>, &str)> = self
            .auth_codes
            .triggers
            .iter()
            .map(|t| {
                (
                    crate::authcode::normalise(t),
                    "an auth_codes.triggers phrase",
                )
            })
            .chain(self.agent.follow_up.new_request_phrases.iter().map(|p| {
                (
                    crate::authcode::normalise(p),
                    "an agent.follow_up.new_request_phrases phrase",
                )
            }))
            .filter(|(t, _)| !t.is_empty())
            .collect();
        for (name, p) in &self.profiles {
            for k in &p.keywords {
                let words = crate::keywords::phrase(k);
                if words.is_empty() {
                    bail!("profiles.{name}.keywords must not hold empty phrases");
                }
                if let Some((_, what)) = reserved.iter().find(|(t, _)| *t == words) {
                    bail!("profiles.{name}.keywords: {k:?} is {what}; choose another keyword");
                }
                if let Some(other) = seen.insert(words, name.as_str()) {
                    if other == name {
                        bail!("profiles.{name}.keywords lists {k:?} twice");
                    }
                    bail!("keyword {k:?} is used by profiles {other:?} and {name:?}");
                }
            }
            for g in &p.keyword_gestures {
                if g.trim().is_empty() {
                    bail!("profiles.{name}.keyword_gestures must not hold empty gestures");
                }
                if g == "test-event" || g == "schedule" || g.starts_with("brief:") {
                    bail!(
                        "profiles.{name}.keyword_gestures: {g:?} is not a recording gesture (test events, schedules and briefs are never routed by keyword)"
                    );
                }
                if self.profile_for_trigger(g).is_none() {
                    bail!(
                        "profiles.{name}.keyword_gestures: no profile has the trigger {g:?}, so recordings made with it are refused before they are transcribed"
                    );
                }
            }
        }
        Ok(())
    }

    fn validate_policies(&self) -> Result<()> {
        let a = &self.auth_codes;
        for (name, c) in &a.codes {
            if name.is_empty() || c.code_env.trim().is_empty() {
                bail!("auth_codes.codes entries need a name and a code_env");
            }
        }
        if !a.codes.is_empty() {
            if a.triggers
                .iter()
                .all(|t| crate::authcode::normalise(t).is_empty())
            {
                bail!("auth_codes.triggers must hold at least one phrase");
            }
            if a.valid_for_secs == 0
                || a.max_failures == 0
                || a.failure_window_secs == 0
                || a.lockout_secs == 0
            {
                bail!(
                    "auth_codes.valid_for_secs, max_failures, failure_window_secs and lockout_secs must be at least 1"
                );
            }
        }
        for (i, r) in self.tool_policies.iter().enumerate() {
            let at = || format!("tool_policies[{i}] (match {:?})", r.pattern);
            globset::Glob::new(&r.pattern).with_context(at)?;
            for (pointer, glob) in r.when.iter().chain(&r.when_any).chain(&r.unless) {
                if !pointer.starts_with('/') {
                    bail!(
                        "{}: condition {pointer:?} must be a JSON pointer starting with '/'",
                        at()
                    );
                }
                globset::Glob::new(glob)
                    .with_context(|| format!("{}: condition {pointer:?} glob", at()))?;
            }
            match (r.policy, &r.code) {
                (Policy::Code, Some(code)) if !a.codes.contains_key(code) => {
                    bail!("{}: code {code:?} is not in [auth_codes.codes]", at())
                }
                (Policy::Code, None) if a.codes.len() != 1 => bail!(
                    "{}: policy \"code\" needs code = \"<name>\" (one of [auth_codes.codes])",
                    at()
                ),
                (Policy::Code, _) => {}
                (_, Some(_)) => bail!("{}: code is only for policy \"code\"", at()),
                (_, None) if r.on_missing.is_some() => {
                    bail!("{}: on_missing is only for policy \"code\"", at())
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Checks that need the secrets too; run once at start-up.
    pub fn validate_runtime(&self, secrets: &Secrets) -> Result<()> {
        if self.webhook.require_signature && secrets.webhook_secret.is_none() {
            bail!(
                "webhook.require_signature is true but {ENV_WEBHOOK_SECRET} is not set \
                 (set it, or explicitly disable signature checks)"
            );
        }
        if let Some(s) = &secrets.webhook_secret
            && s.len() < 32
        {
            bail!("{ENV_WEBHOOK_SECRET} must be at least 32 characters");
        }
        // Only providers that a profile (or the default, or the approval
        // judge) uses need a key.
        for p in self.required_providers() {
            let settings = self.provider_settings(p);
            if p.needs_key() && !secrets.llm_keys.contains_key(&p) {
                bail!(
                    "{} is not set (needed for provider {p})",
                    settings
                        .api_key_env
                        .as_deref()
                        .unwrap_or(ENV_ANTHROPIC_API_KEY)
                );
            }
        }
        if self.notify.ntfy.is_some() && self.server.public_base_url.is_none() {
            tracing::warn!(
                "server.public_base_url is not set: confirmation notifications will have no Approve/Deny buttons"
            );
        }
        Ok(())
    }
}

/// Profile names in the order `text` defines them (by where each
/// `[profiles.<name>]` table first appears). Empty if it does not parse;
/// `from_toml` has parsed it already.
fn profile_order(text: &str) -> Vec<String> {
    #[derive(Deserialize)]
    struct Spans {
        #[serde(default)]
        profiles: BTreeMap<String, toml::Spanned<serde::de::IgnoredAny>>,
    }
    let Ok(spans) = toml::from_str::<Spans>(text) else {
        return Vec::new();
    };
    let mut order: Vec<(usize, String)> = spans
        .profiles
        .into_iter()
        .map(|(name, s)| (s.span().start, name))
        .collect();
    order.sort();
    order.into_iter().map(|(_, name)| name).collect()
}

/// `profiles` in `order`, then any `order` does not name, by name.
pub fn in_order<'a>(
    profiles: &'a BTreeMap<String, ProfileConfig>,
    order: &[String],
) -> Vec<(&'a str, &'a ProfileConfig)> {
    let mut out: Vec<(&str, &ProfileConfig)> = order
        .iter()
        .filter_map(|n| profiles.get_key_value(n))
        .map(|(n, p)| (n.as_str(), p))
        .collect();
    for (n, p) in profiles {
        if !order.contains(n) {
            out.push((n.as_str(), p));
        }
    }
    out
}

/// Parse a file of `[profiles.*]` tables (the eval's `profiles.toml`)
/// keeping the order they are written in.
pub fn profiles_from_toml(text: &str) -> Result<(BTreeMap<String, ProfileConfig>, Vec<String>)> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct File {
        profiles: BTreeMap<String, ProfileConfig>,
    }
    let f: File = toml::from_str(text)?;
    Ok((f.profiles, profile_order(text)))
}

/// A relay profile forwards the transcript and runs no model: the agent's
/// settings would be silently ignored, so they are refused.
fn validate_relay_profile(name: &str, p: &ProfileConfig, relay: &RelayConfig) -> Result<()> {
    let agent_only = [
        ("system_prompt", !p.system_prompt.trim().is_empty()),
        ("tools", !p.tools.is_empty()),
        ("provider", p.provider.is_some()),
        ("model", p.model.is_some()),
        ("effort", p.effort.is_some()),
        ("max_iterations", p.max_iterations.is_some()),
        ("approval_mode", p.approval_mode.is_some()),
        ("require", p.require.is_some()),
        ("failover", !p.failover.is_empty()),
    ];
    let set: Vec<&str> = agent_only
        .iter()
        .filter(|(_, set)| *set)
        .map(|(k, _)| *k)
        .collect();
    if !set.is_empty() {
        bail!(
            "profiles.{name} has a relay, so it runs no model; remove {} (a relay forwards the transcript as heard; use relay.confirm to approve each post)",
            set.join(", ")
        );
    }
    relay.validate(name)
}

fn check_effort(e: &str) -> Result<()> {
    match e {
        "low" | "medium" | "high" | "xhigh" | "max" => Ok(()),
        other => bail!("unknown effort {other:?} (low|medium|high|xhigh|max)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example_failover_parses_once_uncommented() {
        let text = include_str!("../config.example.toml")
            .replace("# failover = [", "failover = [")
            .replace("#   { name = ", "  { name = ")
            .replace("# ]\ntools = [", "]\ntools = [")
            .replace(
                "# failover_connect_timeout_secs",
                "failover_connect_timeout_secs",
            )
            .replace("# failover_cooldown_secs", "failover_cooldown_secs");
        let cfg = Config::from_toml(&text).expect("example failover is valid");
        let chain = cfg.llm_chain(&cfg.profiles["capture"]).unwrap();
        let names: Vec<&str> = chain.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["primary", "mac-b", "hosted"]);
        assert_eq!(chain[2].choice.model, "claude-haiku-5-5");
    }

    #[test]
    fn example_keywords_parse_once_uncommented() {
        let text = include_str!("../config.example.toml")
            // The capture profile's (the relay example's come later).
            .replacen("# keywords = ", "keywords = ", 1)
            .replacen("# keyword_gestures = ", "keyword_gestures = ", 1);
        let cfg = Config::from_toml(&text).expect("example keywords are valid");
        let route = cfg
            .keyword_route(
                "double-click-hold",
                "Could you make a note that the boiler is due a service",
            )
            .unwrap();
        assert_eq!((route.profile, route.keyword), ("capture", "make a note"));
        assert!(
            cfg.keyword_route("single-click-hold", "turn on the lights")
                .is_none()
        );
    }

    #[test]
    fn example_relay_parses_once_uncommented() {
        let example = include_str!("../config.example.toml");
        let start = example.find("# [profiles.assistant]").unwrap();
        let block: String = example[start..]
            .lines()
            .take_while(|l| !l.starts_with("# # ") && !l.trim().is_empty())
            .map(|l| format!("{}\n", l.trim_start_matches("# ")))
            .collect();
        let text = format!("{example}\n{block}");
        let cfg = Config::from_toml(&text).expect("example relay is valid");
        let p = &cfg.profiles["assistant"];
        assert!(p.is_relay());
        let route = cfg
            .keyword_route("double-click-hold", "Sage, what is on tomorrow?")
            .unwrap();
        assert_eq!(route.profile, "assistant");
    }

    #[test]
    fn example_config_parses() {
        let text = include_str!("../config.example.toml");
        let cfg = Config::from_toml(text).expect("example config is valid");
        assert_eq!(
            cfg.profile_for_trigger("single-click-hold"),
            Some("capture")
        );
        assert_eq!(
            cfg.profile_for_trigger("double-click-hold"),
            Some("command")
        );
        assert_eq!(cfg.profile_for_trigger("test-event"), None);
        assert!(cfg.stt.initial_prompt().unwrap().contains("Inbox"));
    }

    #[test]
    fn approval_defaults_to_manual_and_is_validated() {
        // Old configs have no [approval]: manual, no classifier needed.
        let cfg =
            Config::from_toml("[profiles.a]\ntriggers = [\"x\"]\nsystem_prompt = \"a\"\n").unwrap();
        assert_eq!(cfg.approval.mode, ApprovalMode::Manual);
        assert_eq!(
            cfg.approval_mode(cfg.profiles.get("a")),
            ApprovalMode::Manual
        );
        assert!(!cfg.uses_classifier());
        assert_eq!(cfg.approval.auto_approve_cutoff(), 0.5);
        assert!(
            cfg.approval
                .query()
                .contains("go beyond what the user asked for")
        );

        for bad in [
            "[approval]\nmode = \"classifier\"",
            "[approval]\nmode = \"shadow\"\nbase_url = \"ftp://mac.local\"",
            "[approval]\nmode = \"automatic\"\nbase_url = \"http://mac.local:8090\"",
            "[approval]\nbase_url = \"http://mac.local:8090\"\nthreshold = 1.0",
            "[approval]\nbase_url = \"http://mac.local:8090\"\nauto_approve_below = 0.6",
            "[approval]\nbase_url = \"http://mac.local:8090\"\nauto_approve_below = 0.0",
            "[approval]\nbase_url = \"http://mac.local:8090\"\nrequest_timeout_secs = 0",
            "[approval]\nbase_url = \"http://mac.local:8090\"\nquery = \" \"",
            "[approval]\nbase_url = \"http://mac.local:8090\"\nunknown = 1",
            // A profile asking for the classifier needs the server too.
            "[profiles.a]\ntriggers = [\"x\"]\nsystem_prompt = \"a\"\napproval_mode = \"classifier\"",
        ] {
            assert!(Config::from_toml(bad).is_err(), "{bad}");
        }

        let cfg = Config::from_toml(
            r#"
            [approval]
            mode = "classifier"
            base_url = "http://mac.local:8090"
            auto_approve_below = 0.2
            query = "Is this unsafe?"
            [profiles.a]
            triggers = ["x"]
            system_prompt = "a"
            [profiles.b]
            triggers = ["y"]
            system_prompt = "b"
            approval_mode = "manual"
            "#,
        )
        .unwrap();
        assert!(cfg.uses_classifier());
        assert_eq!(
            cfg.approval_mode(cfg.profiles.get("a")),
            ApprovalMode::Classifier
        );
        assert_eq!(
            cfg.approval_mode(cfg.profiles.get("b")),
            ApprovalMode::Manual
        );
        assert_eq!(cfg.approval.auto_approve_cutoff(), 0.2);
        assert_eq!(cfg.approval.query(), "Is this unsafe?");
        assert_eq!(cfg.approval.instruct(), DEFAULT_APPROVAL_INSTRUCT);

        // Only one profile on shadow is enough to need the server.
        let cfg = Config::from_toml(
            "[approval]\nbase_url = \"http://mac.local:8090\"\n[profiles.a]\ntriggers = [\"x\"]\nsystem_prompt = \"a\"\napproval_mode = \"shadow\"\n",
        )
        .unwrap();
        assert!(cfg.uses_classifier());
    }

    #[test]
    fn duplicate_trigger_rejected() {
        let text = r#"
            [profiles.a]
            triggers = ["single-click-hold"]
            system_prompt = "a"
            [profiles.b]
            triggers = ["single-click-hold"]
            system_prompt = "b"
        "#;
        assert!(Config::from_toml(text).is_err());
    }

    #[test]
    fn worker_limits_have_safe_defaults_and_are_checked() {
        let cfg = Config::from_toml("").unwrap();
        assert_eq!(cfg.agent.worker_concurrency, 2);
        assert_eq!(cfg.agent.attempt_timeout_secs, 900);
        for bad in [
            "[agent]\nworker_concurrency = 0",
            "[agent]\nworker_concurrency = 17",
            "[agent]\nattempt_timeout_secs = 0",
        ] {
            assert!(Config::from_toml(bad).is_err(), "{bad}");
        }
        let cfg = Config::from_toml("[agent]\nworker_concurrency = 1\nattempt_timeout_secs = 60")
            .unwrap();
        assert_eq!(cfg.agent.worker_concurrency, 1);
    }

    #[test]
    fn follow_up_settings_default_off_and_are_checked() {
        let f = Config::from_toml("").unwrap().agent.follow_up;
        assert!(!f.enabled);
        assert_eq!(f.window_secs, 180);
        assert!(f.same_profile_only);
        assert_eq!(f.after, FollowUpAfter::Question);
        assert_eq!(f.max_follow_ups, 5);
        assert!(f.new_request_phrases.iter().any(|p| p == "start over"));
        let cfg = Config::from_toml(
            "[agent.follow_up]\nenabled = true\nwindow_secs = 60\nsame_profile_only = false\n\
             after = \"any\"\nmax_follow_ups = 2\nnew_request_phrases = [\"forget that\"]",
        )
        .unwrap();
        let f = cfg.agent.follow_up;
        assert!(f.enabled && !f.same_profile_only);
        assert_eq!((f.window_secs, f.max_follow_ups), (60, 2));
        assert_eq!(f.after, FollowUpAfter::Any);
        assert_eq!(f.new_request_phrases, ["forget that"]);
        for bad in [
            "[agent.follow_up]\nwindow_secs = 0",
            "[agent.follow_up]\nwindow_secs = 3601",
            "[agent.follow_up]\nmax_follow_ups = 0",
            "[agent.follow_up]\nmax_follow_ups = 21",
            "[agent.follow_up]\nafter = \"sometimes\"",
            "[agent.follow_up]\nnew_request_phrases = [\" , \"]",
            "[agent.follow_up]\nunknown = 1",
        ] {
            assert!(Config::from_toml(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn schedule_settings_default_off_and_are_checked() {
        let s = Config::from_toml("").unwrap().schedule;
        assert!(!s.enabled);
        assert_eq!(
            (s.max_pending, s.max_ahead_days, s.max_late_secs),
            (50, 30, 3600)
        );
        assert_eq!(s.profiles, ["command"]);
        let profiles = "[profiles.command]\ntriggers = [\"a\"]\ntools = [\"*/*\"]\nsystem_prompt = \"c\"\n\
            [profiles.notes]\ntriggers = [\"b\"]\ntools = [\"deck/*\"]\nsystem_prompt = \"n\"\n\
            [profiles.capture]\ntriggers = [\"c\"]\ntools = [\"*/*\"]\nsystem_prompt = \"x\"\n\
            [profiles.capture.require]\ntool = \"deck/add_card\"\n";
        let with =
            |schedule: &str| Config::from_toml(&format!("{profiles}\n[schedule]\n{schedule}"));
        let cfg = with("enabled = true\nmax_pending = 5\nmax_ahead_days = 7\nmax_late_secs = 600")
            .unwrap();
        assert!(cfg.schedule.enabled);
        assert_eq!(
            (cfg.schedule.max_pending, cfg.schedule.max_ahead_days),
            (5, 7)
        );
        for bad in [
            "enabled = true\nmax_pending = 0",
            "enabled = true\nmax_ahead_days = 0",
            "enabled = true\nmax_ahead_days = 400",
            "enabled = true\nmax_late_secs = 10",
            "enabled = true\nprofiles = []",
            "enabled = true\nprofiles = [\"missing\"]",
            // Its tools do not allow ringmaster/*.
            "enabled = true\nprofiles = [\"notes\"]",
            // A capture never schedules.
            "enabled = true\nprofiles = [\"capture\"]",
            "unknown = 1",
        ] {
            assert!(with(bad).is_err(), "{bad}");
        }
        // Off, the profiles are not checked.
        assert!(with("profiles = [\"missing\"]").is_ok());
    }

    #[test]
    fn the_built_in_server_name_is_reserved() {
        let err = Config::from_toml(
            "[[mcp_servers]]\nname = \"ringmaster\"\nurl = \"http://ringmaster.test/mcp\"\n",
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("reserved"), "{err:#}");
        assert!(
            Config::from_toml("[[mcp_servers]]\nname = \"home\"\nurl = \"http://home.test/mcp\"\n")
                .is_ok()
        );
    }

    #[test]
    fn alert_and_shutdown_settings_are_checked() {
        let cfg = Config::from_toml("").unwrap();
        assert!(cfg.alerts.enabled);
        assert_eq!(cfg.alerts.ntfy_topic, None);
        assert_eq!(cfg.alerts.worker_stall_secs, 120);
        assert_eq!(cfg.server.shutdown_grace_secs, 8);
        assert_eq!(cfg.stt.decode_concurrency, 1);
        for bad in [
            "[alerts]\nworker_stall_secs = 30",
            "[alerts]\ncheck_interval_secs = 0",
            "[alerts]\nfailure_threshold = 0",
            "[alerts]\nntfy_topic = \" \"",
            "[alerts]\nunknown = 1",
            "[server]\nshutdown_grace_secs = 0",
            "[stt]\ndecode_concurrency = 0",
            "[stt]\ndecode_concurrency = 9",
            "[stt]\ndecode_timeout_secs = 0",
        ] {
            assert!(Config::from_toml(bad).is_err(), "{bad}");
        }
        let cfg = Config::from_toml("[alerts]\nenabled = false\nntfy_topic = \"ops\"").unwrap();
        assert!(!cfg.alerts.enabled);
        assert_eq!(cfg.alerts.ntfy_topic.as_deref(), Some("ops"));
    }

    #[test]
    fn fallbacks_auto_skips_haiku() {
        let c = ClaudeConfig::default();
        assert!(c.fallbacks_enabled("claude-opus-5-5"));
        assert!(c.fallbacks_enabled("claude-sonnet-5-5"));
        assert!(!c.fallbacks_enabled("claude-haiku-5-5"));
    }

    #[test]
    fn bad_mcp_servers_are_dropped_not_fatal() {
        let cfg = Config::from_toml(
            r#"
[[mcp_servers]]
name = "deck"
url = "http://nextcloud-mcp:8000/mcp"

[[mcp_servers]]
name = "Bad Name"
url = "http://x/mcp"

[[mcp_servers]]
name = "deck"
url = "http://other/mcp"

[[mcp_servers]]
name = "nourl"
url = "not a url"

[[mcp_servers]]
name = "ftp"
url = "ftp://x/mcp"
"#,
        )
        .expect("bad MCP entries must not make the config invalid");
        let names: Vec<_> = cfg.mcp_servers.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["deck"]);
        assert_eq!(cfg.mcp_servers[0].url, "http://nextcloud-mcp:8000/mcp");
        assert_eq!(cfg.mcp_warnings.len(), 4, "{:?}", cfg.mcp_warnings);
    }

    #[test]
    fn mcp_basic_credentials_are_standard_padded_base64() {
        // Expected values from coreutils `base64`: no padding, one `=`, two
        // `=`, and a UTF-8 password containing colons (RFC 7617 splits on
        // the first colon only).
        for (user, pw, want) in [
            ("abcd", "e", "YWJjZDpl"),
            ("ab", "cd", "YWI6Y2Q="),
            ("ab", "c", "YWI6Yw=="),
            (
                "alice",
                "pässwörd:with:colons",
                "YWxpY2U6cMOkc3N3w7ZyZDp3aXRoOmNvbG9ucw==",
            ),
        ] {
            let servers: Vec<McpServerConfig> = toml::from_str::<Config>(&format!(
                "[[mcp_servers]]\nname = \"nc\"\nurl = \"http://nc/mcp\"\n\
                 basic_auth = {{ username = \"{user}\", password_env = \"PW\" }}\n"
            ))
            .unwrap()
            .mcp_servers;
            let (h, warnings) = mcp_headers(&servers, |_| Ok(Some(pw.to_string())));
            assert!(warnings.is_empty(), "{warnings:?}");
            assert_eq!(
                h["nc"],
                [("Authorization".to_string(), format!("Basic {want}"))],
                "{user}:{pw}"
            );
        }
    }

    #[test]
    fn mcp_headers_basic_bearer_and_custom() {
        let servers: Vec<McpServerConfig> = toml::from_str::<Config>(
            r#"
[[mcp_servers]]
name = "nc"
url = "https://cloud.example/apps/mcp/"
token_env = "IGNORED"
basic_auth = { username = "alice", password_env = "NC_PW" }
headers_env = { "X-Extra" = "EXTRA", "Accept" = "EXTRA", "Authorization" = "EXTRA" }

[[mcp_servers]]
name = "tok"
url = "http://tok/mcp"
token_env = "TOK"

[[mcp_servers]]
name = "missing"
url = "http://missing/mcp"
basic_auth = { username = "x", password_env = "UNSET" }
"#,
        )
        .unwrap()
        .mcp_servers;
        let env: HashMap<&str, &str> = [
            ("NC_PW", "app-pass"),
            ("TOK", "t0k"),
            ("EXTRA", "v"),
            ("IGNORED", "no"),
        ]
        .into();
        let (h, warnings) = mcp_headers(&servers, |k| Ok(env.get(k).map(|v| v.to_string())));

        let nc = &h["nc"];
        assert!(
            nc.contains(&("Authorization".into(), "Basic YWxpY2U6YXBwLXBhc3M=".into())),
            "{nc:?}"
        );
        assert!(nc.contains(&("X-Extra".into(), "v".into())));
        assert_eq!(
            nc.len(),
            2,
            "Accept and a second Authorization are refused: {nc:?}"
        );
        assert_eq!(
            h["tok"],
            vec![("Authorization".to_string(), "Bearer t0k".to_string())]
        );
        assert!(!h.contains_key("missing"), "tried without credentials");
        // token_env ignored, Accept reserved, Authorization duplicate, UNSET missing.
        assert_eq!(warnings.len(), 4, "{warnings:?}");
    }

    #[test]
    fn bad_effort_rejected() {
        assert!(Config::from_toml("[claude]\neffort = \"turbo\"\n").is_err());
        // Valid for Claude, not for Mistral.
        let e = Config::from_toml(
            "[llm]\nprovider = \"mistral\"\nmodel = \"mistral-small-latest\"\neffort = \"turbo\"\n",
        )
        .unwrap_err();
        assert!(format!("{e:#}").contains("effort"), "{e:#}");
    }

    const PROFILE: &str = "[profiles.p]\ntriggers = [\"t\"]\nsystem_prompt = \"x\"\n";

    #[test]
    fn legacy_claude_section_maps_to_anthropic() {
        let cfg = Config::from_toml(&format!(
            "[claude]\napi_base = \"https://proxy.example\"\nmodel = \"claude-haiku-5-5\"\neffort = \"medium\"\n\
             max_tokens = 4000\nmax_iterations = 3\nrefusal_fallbacks = \"off\"\nrequest_timeout_secs = 30\nmax_retries = 2\n{PROFILE}"
        ))
        .unwrap();
        let p = &cfg.profiles["p"];
        assert_eq!(
            cfg.profile_llm(Some(p)).unwrap(),
            LlmChoice {
                provider: Provider::Anthropic,
                model: "claude-haiku-5-5".into(),
                effort: "medium".into()
            }
        );
        assert_eq!(cfg.max_iterations(p), 3);
        let s = cfg.provider_settings(Provider::Anthropic);
        assert_eq!(s.base_url, "https://proxy.example");
        assert_eq!(s.max_tokens, Some(4000));
        assert_eq!(s.refusal_fallbacks, FallbackMode::Off);
        assert_eq!(s.request_timeout.as_secs(), 30);
        assert_eq!(s.max_retries, 2);
        assert_eq!(s.api_key_env.as_deref(), Some("ANTHROPIC_API_KEY"));
        assert_eq!(
            cfg.used_providers().into_iter().collect::<Vec<_>>(),
            [Provider::Anthropic]
        );

        // No config at all: Claude Opus 5.5 at low effort, as before.
        let cfg = Config::from_toml("").unwrap();
        let c = cfg.profile_llm(None).unwrap();
        assert_eq!(
            (c.provider, c.model.as_str(), c.effort.as_str()),
            (Provider::Anthropic, "claude-opus-5-5", "low")
        );
        assert_eq!(
            cfg.provider_settings(Provider::Anthropic).max_tokens,
            Some(16000)
        );
    }

    #[test]
    fn llm_section_wins_over_claude() {
        let cfg = Config::from_toml(
            "[claude]\nmodel = \"claude-haiku-5-5\"\nmax_iterations = 3\n\
             [llm]\nmodel = \"claude-sonnet-5-5\"\nmax_iterations = 5\nbase_url = \"https://a.example\"\n",
        )
        .unwrap();
        assert_eq!(cfg.profile_llm(None).unwrap().model, "claude-sonnet-5-5");
        assert_eq!(
            cfg.provider_settings(Provider::Anthropic).base_url,
            "https://a.example"
        );
        assert_eq!(cfg.llm.max_iterations, Some(5));
    }

    #[test]
    fn timezones_are_checked_against_the_bundled_database() {
        for tz in ["UTC", "Europe/Lisbon", "America/New_York", "Asia/Kolkata"] {
            Config::from_toml(&format!("[agent]\ntimezone = \"{tz}\"\n"))
                .unwrap_or_else(|e| panic!("{tz}: {e:#}"));
        }
        let e = Config::from_toml("[agent]\ntimezone = \"Not/AZone\"\n").unwrap_err();
        assert!(
            format!("{e:#}").contains("unknown agent.timezone \"Not/AZone\""),
            "{e:#}"
        );
    }

    #[test]
    fn unknown_provider_rejected() {
        let e = Config::from_toml("[llm]\nprovider = \"gemini\"\n").unwrap_err();
        assert!(format!("{e:#}").contains("unknown variant"), "{e:#}");
        let e = Config::from_toml(&format!("{PROFILE}provider = \"chatgpt\"\n")).unwrap_err();
        assert!(format!("{e:#}").contains("unknown variant"), "{e:#}");
    }

    #[test]
    fn model_required_for_providers_without_default() {
        for p in ["openai", "mistral", "openrouter", "ollama"] {
            let e = Config::from_toml(&format!("[llm]\nprovider = \"{p}\"\n")).unwrap_err();
            assert!(format!("{e:#}").contains("no model"), "{p}: {e:#}");
            let e = Config::from_toml(&format!("{PROFILE}provider = \"{p}\"\n")).unwrap_err();
            assert!(format!("{e:#}").contains("profile p"), "{p}: {e:#}");
        }
        // A Claude model under [llm] does not leak into another provider.
        let e = Config::from_toml(&format!(
            "[llm]\nmodel = \"claude-sonnet-5-5\"\n{PROFILE}provider = \"ollama\"\n"
        ))
        .unwrap_err();
        assert!(format!("{e:#}").contains("no model"), "{e:#}");
        // The provider table's model is used.
        let cfg = Config::from_toml(&format!(
            "[llm.ollama]\nmodel = \"qwen3:8b\"\n{PROFILE}provider = \"ollama\"\n"
        ))
        .unwrap();
        assert_eq!(
            cfg.profile_llm(Some(&cfg.profiles["p"])).unwrap().model,
            "qwen3:8b"
        );
    }

    /// A capture profile on a local OpenAI-compatible server, with a second
    /// one and a hosted last resort.
    const FAILOVER: &str = r#"
[llm]
provider = "anthropic"

[llm.openai]
base_url = "http://192.0.2.10:8081"
model = "local-capture"
effort = "low"
request_timeout_secs = 300
max_retries = 2

[profiles.capture]
triggers = ["single-click-hold"]
system_prompt = "Capture."
provider = "openai"
failover = [
  { name = "mac-b", base_url = "http://mac-b.local:8081/v1", api_key_env = "MAC_B_KEY" },
  { provider = "anthropic", model = "claude-haiku-5-5" },
]

[profiles.command]
triggers = ["double-click-hold"]
system_prompt = "Command."
"#;

    #[test]
    fn failover_chains_resolve_like_profiles() {
        let cfg = Config::from_toml(FAILOVER).unwrap();
        let chain = cfg.llm_chain(&cfg.profiles["capture"]).unwrap();
        let names: Vec<&str> = chain.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["primary", "mac-b", "failover-2"]);
        // The primary is the profile's own endpoint: the provider's settings
        // when it is the last one a request can go to, tried once and
        // briefly when another comes after it.
        let p = &chain[0];
        assert_eq!(
            (
                p.choice.provider,
                p.choice.model.as_str(),
                p.choice.effort.as_str()
            ),
            (Provider::OpenAi, "local-capture", "low")
        );
        assert_eq!(p.settings.base_url, "http://192.0.2.10:8081");
        assert_eq!(p.settings.max_retries, 2);
        assert_eq!(
            p.settings.connect_timeout.as_secs(),
            LLM_CONNECT_TIMEOUT_SECS
        );
        assert_eq!(p.settings.request_timeout.as_secs(), 300);
        assert_eq!(p.quick.max_retries, 0);
        assert_eq!(
            p.quick.connect_timeout.as_secs(),
            DEFAULT_FAILOVER_CONNECT_TIMEOUT_SECS
        );
        assert_eq!(
            p.quick.request_timeout.as_secs(),
            DEFAULT_FAILOVER_REQUEST_TIMEOUT_SECS
        );
        assert_eq!(p.key, EndpointKey::Provider);
        // Same provider: the model, effort and timeouts carry over; its own
        // URL and key.
        let b = &chain[1];
        assert_eq!(b.choice, p.choice);
        assert_eq!(b.settings.base_url, "http://mac-b.local:8081/v1");
        assert_eq!(b.settings.api_key_env.as_deref(), Some("MAC_B_KEY"));
        assert_eq!(b.key, EndpointKey::Own);
        assert_eq!(b.settings.max_retries, 2);
        assert_eq!(b.quick.max_retries, 0);
        assert_eq!(b.settings.request_timeout.as_secs(), 300);
        // Another provider: resolved like a profile that picks it; as the
        // last endpoint it keeps its retries and connect timeout.
        let h = &chain[2];
        assert_eq!(
            (
                h.choice.provider,
                h.choice.model.as_str(),
                h.choice.effort.as_str()
            ),
            (Provider::Anthropic, "claude-haiku-5-5", "low")
        );
        assert_eq!(h.settings.base_url, "https://api.anthropic.com");
        assert_eq!(h.settings.api_key_env.as_deref(), Some("ANTHROPIC_API_KEY"));
        assert_eq!(h.settings.max_retries, ClaudeConfig::default().max_retries);
        assert_eq!(
            h.settings.connect_timeout.as_secs(),
            LLM_CONNECT_TIMEOUT_SECS
        );
        assert_eq!(h.key, EndpointKey::Provider);
        // The cap never lengthens a shorter request timeout.
        let short = Config::from_toml(
            &FAILOVER.replace("request_timeout_secs = 300", "request_timeout_secs = 30"),
        )
        .unwrap();
        let chain = short.llm_chain(&short.profiles["capture"]).unwrap();
        assert_eq!(chain[0].quick.request_timeout.as_secs(), 30);
        // No failover: no chain, and the shared client's settings.
        assert!(cfg.llm_chain(&cfg.profiles["command"]).unwrap().is_empty());
        assert_eq!(
            cfg.provider_settings(Provider::OpenAi)
                .connect_timeout
                .as_secs(),
            LLM_CONNECT_TIMEOUT_SECS
        );
        assert_eq!(cfg.provider_settings(Provider::OpenAi).max_retries, 2);
        assert_eq!(
            cfg.failover_cooldown().as_secs(),
            DEFAULT_FAILOVER_COOLDOWN_SECS
        );
        // A failover provider is not required at start-up.
        assert_eq!(
            cfg.required_providers().into_iter().collect::<Vec<_>>(),
            [Provider::Anthropic, Provider::OpenAi]
        );
    }

    #[test]
    fn a_failover_on_another_host_never_inherits_the_provider_key() {
        let text = FAILOVER.replace(
            r#"{ name = "mac-b", base_url = "http://mac-b.local:8081/v1", api_key_env = "MAC_B_KEY" },"#,
            r#"{ name = "mac-b", base_url = "http://mac-b.local:8081" },
  { name = "same-host", base_url = "http://192.0.2.10:8081/", model = "smaller" },"#,
        );
        let cfg = Config::from_toml(&text).unwrap();
        let chain = cfg.llm_chain(&cfg.profiles["capture"]).unwrap();
        let b = &chain[1];
        assert_eq!(b.name, "mac-b");
        assert_eq!(b.key, EndpointKey::None);
        assert_eq!(b.settings.api_key_env, None);
        assert_eq!(b.quick.api_key_env, None);
        // The provider's own host keeps the provider's key.
        let same = &chain[2];
        assert_eq!(same.key, EndpointKey::Provider);
        assert_eq!(same.settings.api_key_env.as_deref(), Some("OPENAI_API_KEY"));
        // Nothing to read or warn about for a keyless endpoint.
        let openai = [(Provider::OpenAi, "k".to_string())].into_iter().collect();
        let (keys, warnings) = endpoint_keys(&cfg, &openai, |_| Ok(None));
        assert!(keys.is_empty());
        assert!(
            warnings.iter().all(|w| !w.contains("mac-b")),
            "{warnings:?}"
        );
    }

    #[test]
    fn failover_entries_are_checked() {
        let with = |entries: &str| {
            FAILOVER.replace(
                "failover = [\n  { name = \"mac-b\", base_url = \"http://mac-b.local:8081/v1\", api_key_env = \"MAC_B_KEY\" },\n  { provider = \"anthropic\", model = \"claude-haiku-5-5\" },\n]",
                &format!("failover = [{entries}]"),
            )
        };
        assert!(with("").contains("failover = []"));
        assert!(Config::from_toml(&with("")).is_ok());
        for (entries, needle) in [
            (
                r#"{ name = "Mac B", base_url = "http://mac-b.local" }"#,
                "lowercase",
            ),
            (
                r#"{ name = "primary", base_url = "http://mac-b.local" }"#,
                "own endpoint",
            ),
            (
                r#"{ name = "b", base_url = "http://mac-b.local" }, { name = "b", base_url = "http://mac-c.local" }"#,
                "duplicate name",
            ),
            (r#"{ base_url = "mac-b.local:8081" }"#, "not an http(s) URL"),
            (
                r#"{ base_url = "http://mac-b.local", model = " " }"#,
                "must not be empty",
            ),
            (
                r#"{ base_url = "http://mac-b.local", effort = "huge" }"#,
                "unknown effort",
            ),
            (r#"{ provider = "mistral" }"#, "no model for provider"),
            // The profile's own endpoint again (a trailing /v1 is the same).
            (
                r#"{ base_url = "http://192.0.2.10:8081/v1/" }"#,
                "same provider, model and base_url as primary",
            ),
            (
                r#"{ effort = "high" }"#,
                "same provider, model and base_url as primary",
            ),
            (r#"{ name = "x", unknown = 1 }"#, "unknown field"),
        ] {
            let err = Config::from_toml(&with(entries)).unwrap_err();
            assert!(format!("{err:#}").contains(needle), "{entries}: {err:#}");
        }
        // Another model on the same server is a different endpoint.
        assert!(Config::from_toml(&with(r#"{ model = "smaller" }"#)).is_ok());
        // The [llm] settings.
        for (extra, needle) in [
            ("failover_connect_timeout_secs = 0", "between 1 and 60"),
            ("failover_cooldown_secs = 7200", "at most 3600"),
            ("failover_request_timeout_secs = 0", "between 1 and 3600"),
        ] {
            let text = FAILOVER.replace("[llm]\n", &format!("[llm]\n{extra}\n"));
            let err = Config::from_toml(&text).unwrap_err();
            assert!(format!("{err:#}").contains(needle), "{extra}: {err:#}");
        }
        let cfg = Config::from_toml(&FAILOVER.replace(
            "[llm]\n",
            "[llm]\nfailover_connect_timeout_secs = 2\nfailover_cooldown_secs = 0\n",
        ))
        .unwrap();
        let chain = cfg.llm_chain(&cfg.profiles["capture"]).unwrap();
        assert_eq!(chain[0].quick.connect_timeout.as_secs(), 2);
        assert!(cfg.failover_cooldown().is_zero());
        // Array-of-tables form.
        let cfg = Config::from_toml(&format!(
            "{}\n[[profiles.p.failover]]\nbase_url = \"http://mac-b.local:11434\"\n",
            "[llm.ollama]\nmodel = \"qwen3:8b\"\n[profiles.p]\ntriggers = [\"t\"]\nsystem_prompt = \"x\"\nprovider = \"ollama\"\n"
        ))
        .unwrap();
        let chain = cfg.llm_chain(&cfg.profiles["p"]).unwrap();
        assert_eq!(chain[1].choice.model, "qwen3:8b");
        assert_eq!(chain[1].name, "failover-1");
    }

    #[test]
    fn failover_keys_are_read_and_missing_ones_only_warn() {
        let cfg = Config::from_toml(FAILOVER).unwrap();
        let none = BTreeMap::new();
        let (keys, warnings) = endpoint_keys(&cfg, &none, |_| Ok(None));
        assert!(keys.is_empty());
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert!(
            warnings[0].contains("failover mac-b: MAC_B_KEY is not set"),
            "{warnings:?}"
        );
        assert!(
            warnings[1].contains("failover failover-2: ANTHROPIC_API_KEY is not set"),
            "{warnings:?}"
        );
        let anthropic = [(Provider::Anthropic, "k".to_string())]
            .into_iter()
            .collect();
        let (keys, warnings) = endpoint_keys(&cfg, &anthropic, |v| {
            Ok((v == "MAC_B_KEY").then(|| "mac-b-test-key".to_string()))
        });
        assert_eq!(keys["MAC_B_KEY"], "mac-b-test-key");
        assert!(warnings.is_empty(), "{warnings:?}");
        let s = Secrets {
            endpoint_keys: keys,
            ..Default::default()
        };
        assert!(!format!("{s:?}").contains("mac-b-test-key"));
    }

    #[test]
    fn per_profile_provider_and_settings() {
        let cfg = Config::from_toml(&format!(
            "[llm]\nprovider = \"anthropic\"\nrequest_timeout_secs = 60\n\
             [llm.ollama]\nbase_url = \"http://mac.local:11434\"\nnum_ctx = 16384\n\
             {PROFILE}provider = \"ollama\"\nmodel = \"qwen3:8b\"\neffort = \"high\"\n\
             [profiles.q]\ntriggers = [\"u\"]\nsystem_prompt = \"y\"\n"
        ))
        .unwrap();
        let c = cfg.profile_llm(Some(&cfg.profiles["p"])).unwrap();
        assert_eq!((c.provider, c.effort.as_str()), (Provider::Ollama, "high"));
        let c = cfg.profile_llm(Some(&cfg.profiles["q"])).unwrap();
        assert_eq!(
            (c.provider, c.effort.as_str()),
            (Provider::Anthropic, "low")
        );
        let o = cfg.provider_settings(Provider::Ollama);
        assert_eq!(o.base_url, "http://mac.local:11434");
        assert_eq!(o.num_ctx, Some(16384));
        assert_eq!(o.api_key_env, None);
        // [llm] timeout is for the default provider; Ollama keeps its own.
        assert_eq!(o.request_timeout.as_secs(), 600);
        assert_eq!(
            cfg.provider_settings(Provider::Anthropic)
                .request_timeout
                .as_secs(),
            60
        );
        assert_eq!(
            cfg.used_providers().into_iter().collect::<Vec<_>>(),
            [Provider::Anthropic, Provider::Ollama]
        );
        // Unused providers keep built-in defaults.
        let m = cfg.provider_settings(Provider::Mistral);
        assert_eq!(m.base_url, "https://api.mistral.ai");
        assert_eq!(m.api_key_env.as_deref(), Some("MISTRAL_API_KEY"));
        assert_eq!(m.max_tokens, None);
    }

    #[test]
    fn credentials_are_redacted_from_text() {
        let text =
            "echo: Authorization: Bearer tok-123456; X-Api-Key: key-abcdef; Basic dXNlcjpwYXNz";
        assert_eq!(
            redact_credentials(
                text,
                [
                    "Bearer tok-123456",
                    "key-abcdef",
                    "Basic dXNlcjpwYXNz",
                    "ab",
                    ""
                ]
            ),
            "echo: Authorization: [redacted]; X-Api-Key: [redacted]; [redacted]"
        );
        assert_eq!(redact_credentials("Bearer x", None::<&str>), "Bearer x");
    }

    #[test]
    fn display_url_hides_passwords() {
        assert_eq!(
            display_url("https://ring:s3cret-pw@ollama.example/"),
            "https://ring:***@ollama.example/"
        );
        assert_eq!(
            display_url("http://mac.local:11434"),
            "http://mac.local:11434"
        );
        assert_eq!(display_url("not a url"), "not a url");
        let e =
            Config::from_toml("[llm.ollama]\nbase_url = \"ftp://u:s3cret-pw@host\"\n").unwrap_err();
        assert!(!format!("{e:#}").contains("s3cret-pw"), "{e:#}");
    }

    #[test]
    fn attribution_headers_must_be_valid_header_values() {
        assert!(Config::from_toml("[llm.openrouter]\napp_title = \"Ringmaster\"\n").is_ok());
        assert!(Config::from_toml("[llm.openrouter]\napp_title = \"Ring\\nmaster\"\n").is_err());
    }

    #[test]
    fn provider_specific_keys_checked() {
        assert!(Config::from_toml("[llm.openai]\nnum_ctx = 4096\n").is_err());
        assert!(Config::from_toml("[llm.ollama]\napp_title = \"x\"\n").is_err());
        assert!(Config::from_toml("[llm.mistral]\nrefusal_fallbacks = \"on\"\n").is_err());
        assert!(Config::from_toml("[llm.ollama]\nbase_url = \"mac.local:11434\"\n").is_err());
        assert!(Config::from_toml("[llm.ollama]\nnum_ctx = 0\n").is_ok());
    }

    #[test]
    fn judge_approval_is_configured_and_old_configs_keep_their_meaning() {
        // Old shapes: classifier and shadow still mean Shieldstral.
        let old = Config::from_toml(
            "[approval]\nmode = \"shadow\"\nbase_url = \"http://mac.local:8090\"\n",
        )
        .unwrap();
        assert_eq!(old.approval.shadow_backend, ApprovalBackend::Classifier);
        assert_eq!(
            old.approval.backend(ApprovalMode::Shadow),
            Some(ApprovalBackend::Classifier)
        );
        assert!(old.uses_classifier() && !old.uses_judge());
        assert_eq!(old.required_providers(), old.used_providers());
        assert_eq!(old.approval.judge.max_mismatch, 0.2);
        assert!(!old.approval.judge.judge_allowed);
        assert!(Config::from_toml("[approval]\nmode = \"shadow\"\n").is_err());

        // Judge mode needs no classifier server.
        let cfg = Config::from_toml(&format!(
            "[approval]\nmode = \"judge\"\n[approval.judge]\nprovider = \"anthropic\"\n\
             model = \"claude-haiku-5-5\"\neffort = \"low\"\nmax_mismatch = 0.1\n\
             request_timeout_secs = 10\njudge_allowed = true\n{PROFILE}"
        ))
        .unwrap();
        assert!(cfg.uses_judge() && !cfg.uses_classifier());
        let j = cfg.judge_llm().unwrap();
        assert_eq!(
            (j.provider, j.model.as_str(), j.effort.as_str()),
            (Provider::Anthropic, "claude-haiku-5-5", "low")
        );
        assert_eq!(cfg.approval.judge.max_mismatch, 0.1);
        assert!(cfg.approval.judge.judge_allowed);

        // Shadow with the judge backend: no classifier either.
        let cfg = Config::from_toml("[approval]\nmode = \"shadow\"\nshadow_backend = \"judge\"\n")
            .unwrap();
        assert!(cfg.uses_judge() && !cfg.uses_classifier());

        // A profile on the judge; its provider's key becomes required.
        let cfg = Config::from_toml(&format!(
            "[llm]\nprovider = \"ollama\"\nmodel = \"qwen3:8b\"\n\
             [approval.judge]\nprovider = \"openai\"\nmodel = \"gpt-judge\"\n\
             {PROFILE}approval_mode = \"judge\"\n"
        ))
        .unwrap();
        assert!(cfg.uses_judge());
        assert!(cfg.required_providers().contains(&Provider::OpenAi));
        let secrets = Secrets {
            webhook_secret: Some("x".repeat(32)),
            ..Default::default()
        };
        let e = cfg.validate_runtime(&secrets).unwrap_err().to_string();
        assert!(e.contains("OPENAI_API_KEY"), "{e}");

        for bad in [
            "[approval]\nmode = \"judge\"\n[approval.judge]\nmax_mismatch = 0.0",
            "[approval]\nmode = \"judge\"\n[approval.judge]\nmax_mismatch = 1.5",
            "[approval]\nmode = \"judge\"\n[approval.judge]\nrequest_timeout_secs = 0",
            "[approval]\nmode = \"judge\"\n[approval.judge]\nmodel = \" \"",
            "[approval]\nmode = \"judge\"\n[approval.judge]\neffort = \"turbo\"",
            "[approval]\nmode = \"judge\"\n[approval.judge]\nunknown = 1",
            // Only Anthropic has a default model.
            "[approval]\nmode = \"judge\"\n[approval.judge]\nprovider = \"mistral\"",
            "[approval]\nshadow_backend = \"llm\"",
        ] {
            assert!(Config::from_toml(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn keys_read_only_matter_for_used_providers() {
        let cfg = Config::from_toml(&format!(
            "[llm]\nprovider = \"ollama\"\nmodel = \"qwen3:8b\"\n{PROFILE}"
        ))
        .unwrap();
        let secrets = Secrets {
            webhook_secret: Some("x".repeat(32)),
            ..Default::default()
        };
        cfg.validate_runtime(&secrets).expect("Ollama needs no key");
        let cfg = Config::from_toml(&format!(
            "[llm]\nprovider = \"openrouter\"\nmodel = \"openai/gpt-6.1-sol\"\napi_key_env = \"OR_KEY\"\n{PROFILE}"
        ))
        .unwrap();
        let e = cfg.validate_runtime(&secrets).unwrap_err().to_string();
        assert!(e.contains("OR_KEY"), "{e}");
    }

    #[test]
    fn argument_conditions_and_code_rules_are_validated() {
        let base = "[auth_codes.codes.alarm]\ncode_env = \"RINGMASTER_CODE_ALARM\"\n";
        let ok = |extra: &str| Config::from_toml(&format!("{base}{extra}"));
        let rule = |body: &str| format!("[[tool_policies]]\nmatch = \"ha/*\"\n{body}\n");
        // A good one: conditions, a code rule, the only code left out.
        let c = ok(&format!(
            "{}{}",
            rule("when = { \"/action\" = \"alarm_control_panel.*\" }\nunless = { \"/target/entity_id\" = \"x\" }\npolicy = \"deny\""),
            rule("policy = \"code\"\non_missing = \"ask\"")
        ))
        .unwrap();
        assert!(c.tool_policies[0].is_conditional());
        assert_eq!(c.tool_policies[1].on_missing, Some(OnMissing::Ask));
        assert_eq!(c.auth_codes.valid_for_secs, 300);
        assert_eq!(c.auth_codes.triggers.len(), 4);
        for (bad, why) in [
            (
                rule("policy = \"code\"\ncode = \"garage\""),
                "not in [auth_codes.codes]",
            ),
            (
                rule("policy = \"allow\"\ncode = \"alarm\""),
                "only for policy",
            ),
            (
                rule("policy = \"allow\"\non_missing = \"deny\""),
                "only for policy",
            ),
            (
                rule("when = { \"action\" = \"x\" }\npolicy = \"deny\""),
                "JSON pointer",
            ),
            (rule("when = { \"/a\" = \"[\" }\npolicy = \"deny\""), "glob"),
            (
                rule("policy = \"code\"\nwhen = { \"/a\" = \"x\" }\nbogus = 1"),
                "unknown field",
            ),
        ] {
            let e = format!("{:#}", ok(&bad).unwrap_err());
            assert!(e.contains(why), "{bad}: {e}");
        }
        // Two codes: a code rule must name one.
        let two = format!(
            "{base}[auth_codes.codes.garage]\ncode_env = \"G\"\n{}",
            rule("policy = \"code\"")
        );
        assert!(format!("{:#}", Config::from_toml(&two).unwrap_err()).contains("needs code"));
        // No codes at all: nothing to name.
        let none = Config::from_toml(&rule("policy = \"code\"")).unwrap_err();
        assert!(format!("{none:#}").contains("needs code"), "{none:#}");
        // Code values never go in the file.
        let e = Config::from_toml("[auth_codes.codes.alarm]\ncode = \"delta\"\n").unwrap_err();
        assert!(format!("{e:#}").contains("unknown field"), "{e:#}");
    }

    #[test]
    fn capture_requirements_are_checked_when_loading() {
        let profile = |require: &str| {
            format!(
                "[profiles.capture]\ntriggers = [\"single-click-hold\"]\n\
                 tools = [\"nextcloud/deck_create_card\"]\nsystem_prompt = \"x\"\n{require}"
            )
        };
        let ok = profile(
            r#"
[profiles.capture.require]
tool = "nextcloud/deck_create_card"
result_not_matching = ["*requiresConfirmation*"]
[profiles.capture.require.fallback]
tool = "nextcloud/deck_create_card"
arguments = { stackId = 7, title = "{{title}}", description = "{{transcript}}", confirm = true }
"#,
        );
        let c = Config::from_toml(&ok).unwrap();
        let r = c.profiles["capture"].require.as_ref().unwrap();
        let fb = r.fallback.as_ref().unwrap();
        assert_eq!(fb.title_max_chars, 80);
        assert_eq!(fb.arguments["stackId"], 7);
        assert_eq!(fb.arguments["confirm"], true);
        // A profile without `require` has none.
        assert!(
            Config::from_toml(&profile("")).unwrap().profiles["capture"]
                .require
                .is_none()
        );
        for (bad, why) in [
            (
                "[profiles.capture.require]\ntool = \"nextcloud/deck_create_card\"\nresult_not = []\n",
                "unknown field",
            ),
            (
                "[profiles.capture.require]\ntool = \"nextcloud/deck_create_card\"\n\
                 [profiles.capture.require.fallback]\ntool = \"nextcloud/deck_delete_card\"\narguments = {}\n",
                "does not match require.tool",
            ),
            (
                "[profiles.capture.require]\ntool = \"nextcloud/*\"\n\
                 [profiles.capture.require.fallback]\ntool = \"nextcloud/deck_list_boards\"\narguments = {}\n",
                "not in the profile's tools",
            ),
        ] {
            let e = format!("{:#}", Config::from_toml(&profile(bad)).unwrap_err());
            assert!(e.contains(why), "{bad}: {e}");
        }
    }

    #[test]
    fn registered_secrets_are_redacted_everywhere() {
        register_secret("kilo lima 9");
        assert_eq!(
            redact_credentials("echoed: kilo lima 9!", None::<&str>),
            "echoed: [redacted]!"
        );
        // Only the whole phrase, not its parts.
        assert_eq!(redact_credentials("lima 9", None::<&str>), "lima 9");
    }

    const RELAY: &str = r#"
[profiles.command]
triggers = ["double-click-hold"]
system_prompt = "c"

[profiles.assistant]
triggers = []
keywords = ["sage"]
keyword_gestures = ["double-click-hold"]
relay = { kind = "slack", channel = "C0123456789", mention = "U0123456789", token_env = "SLACK_BOT_TOKEN" }
"#;

    #[test]
    fn relay_profiles_parse_with_defaults_and_need_no_model() {
        let cfg = Config::from_toml(RELAY).unwrap();
        let p = &cfg.profiles["assistant"];
        assert!(p.is_relay());
        let r = p.relay.as_ref().unwrap();
        assert_eq!(r.kind(), "slack");
        assert_eq!(r.await_reply_secs(), 300);
        assert!(!r.confirm());
        assert_eq!(r.alert_after_unanswered(), 3);
        assert_eq!(r.token_env(), "SLACK_BOT_TOKEN");
        let RelayConfig::Slack(s) = r;
        assert_eq!(s.api_base_url, "https://slack.com/api");
        // Only the agent profile's provider is in use.
        assert_eq!(cfg.used_providers().len(), 1);
        // A relay-only profile on a provider with no model is still fine.
        let only = RELAY.replace(
            "system_prompt = \"c\"",
            "system_prompt = \"c\"\nprovider = \"anthropic\"",
        );
        Config::from_toml(&only).unwrap();
    }

    #[test]
    fn relay_profiles_refuse_agent_settings_and_bad_ids() {
        let relay_line = "relay = { kind = \"slack\", channel = \"C0123456789\", mention = \"U0123456789\", token_env = \"SLACK_BOT_TOKEN\" }";
        for (change, why) in [
            (
                format!("{relay_line}\nsystem_prompt = \"x\""),
                "remove system_prompt",
            ),
            (
                format!("{relay_line}\ntools = [\"*/*\"]\nmodel = \"m\""),
                "remove tools, model",
            ),
            (
                format!("{relay_line}\napproval_mode = \"manual\""),
                "remove approval_mode",
            ),
            (
                format!("{relay_line}\nfailover = [{{ base_url = \"http://mac-b.local:8081\" }}]"),
                "remove failover",
            ),
            (
                relay_line.replace("C0123456789", "#general"),
                "must be a Slack channel id",
            ),
            (
                relay_line.replace("U0123456789", "sage"),
                "must be a Slack member id",
            ),
            (
                relay_line.replace("SLACK_BOT_TOKEN", "xoxb-not-a-name"),
                "must be an environment variable name",
            ),
            (
                relay_line.replace(", token_env = \"SLACK_BOT_TOKEN\"", ""),
                "token_env",
            ),
            (
                relay_line.replace(" }", ", await_reply_secs = 7200 }"),
                "await_reply_secs must be at most",
            ),
            (
                relay_line.replace(" }", ", api_base_url = \"ftp://x\" }"),
                "api_base_url",
            ),
            (relay_line.replace(" }", ", colour = 1 }"), "unknown field"),
            (
                relay_line.replace("\"slack\"", "\"email\""),
                "unknown variant",
            ),
        ] {
            let text = RELAY.replace(relay_line, &change);
            assert_ne!(text, RELAY, "{change}");
            let e = format!("{:#}", Config::from_toml(&text).unwrap_err());
            assert!(e.contains(why), "{change}: {e}");
        }
    }

    #[test]
    fn agent_profiles_still_need_a_system_prompt_and_relays_cannot_schedule() {
        let e = Config::from_toml("[profiles.a]\ntriggers = [\"x\"]\n").unwrap_err();
        assert!(
            format!("{e:#}").contains("system_prompt is required"),
            "{e:#}"
        );
        let e = Config::from_toml(&format!(
            "{RELAY}\n[schedule]\nenabled = true\nprofiles = [\"assistant\"]\n"
        ))
        .unwrap_err();
        assert!(format!("{e:#}").contains("is a relay"), "{e:#}");
        let cfg = Config::from_toml(&format!(
            "{RELAY}\n[[briefs]]\nname = \"b\"\nschedule = \"07:00\"\nprofile = \"assistant\"\nprompt = \"p\"\n"
        ))
        .unwrap();
        assert!(cfg.valid_briefs.is_empty());
        assert!(
            cfg.mcp_warnings.iter().any(|w| w.contains("is a relay")),
            "{:?}",
            cfg.mcp_warnings
        );
    }
}

//! LLM endpoint failover: a profile's ordered chain of endpoints
//! (`[profiles.<name>] failover`, resolved by [`Config::llm_chain`]).
//!
//! Each model request of a job goes to the first endpoint that answers.
//! What moves a request on ([`fails_over`]): connection errors, timeouts,
//! 408, 429, 5xx/529, an unusable response (all transient), and errors that
//! belong to one endpoint rather than to the request: 401, 402, 404, a 429
//! quota error, a redirect, a missing or unusable key. A 400 (or any other
//! error about the request itself, a refusal, a cut-off reply) would fail
//! the same way everywhere: it ends the request at once, so the agent's
//! "retry once without tools" still sees it.
//!
//! Which endpoints a request may go to ([`Chain::complete`]):
//!
//! * Until the job has a model reply (its conversation is only the first
//!   user message), every endpoint, with its own provider, model and
//!   effort. When another one answers, the job continues there for good
//!   ([`Served::start`]): its first message is rebuilt in that provider's
//!   format, nothing else has been stored yet.
//! * After that, only endpoints with the job's provider and model (the same
//!   model served from another machine). The conversation is in that
//!   provider's own format (invariant 2) and may carry the model's own
//!   reasoning, so it never moves to another provider or model mid-way;
//!   when none of those answers, the request fails as it would without a
//!   chain (transient: the job is retried with back-off).
//!
//! Every endpoint but the last is tried once, with a short connect timeout
//! (`Config::llm_chain`). An endpoint that failed is tried after the others
//! for `[llm] failover_cooldown_secs` ([`Cooldowns`]), so a powered-off
//! machine does not cost every request a connect timeout; it is still
//! tried, last, so a chain never refuses to try anything.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;

use super::{ChatModel, ChatRequest, LlmError, Provider, Turn};
use crate::config::{Config, PRIMARY_ENDPOINT};

/// One endpoint of a chain, with its own client.
pub struct Endpoint {
    pub name: String,
    pub provider: Provider,
    pub model: String,
    pub effort: String,
    /// Identifies the endpoint for [`Cooldowns`] (provider and base URL);
    /// never logged or used as a metric label.
    key: String,
    client: Arc<dyn ChatModel>,
}

impl Endpoint {
    pub fn new(
        name: &str,
        choice: &crate::config::LlmChoice,
        base_url: &str,
        client: Arc<dyn ChatModel>,
    ) -> Self {
        Self {
            name: name.to_string(),
            provider: choice.provider,
            model: choice.model.clone(),
            effort: choice.effort.clone(),
            key: format!("{} {}", choice.provider, base_url.trim_end_matches('/')),
            client,
        }
    }
}

/// When endpoints that failed may lead again. Shared by every chain, so an
/// endpoint two profiles use is remembered once.
#[derive(Debug, Default)]
pub struct Cooldowns {
    period: Duration,
    until: Mutex<HashMap<String, Instant>>,
}

impl Cooldowns {
    pub fn new(period: Duration) -> Self {
        Self {
            period,
            until: Mutex::new(HashMap::new()),
        }
    }

    fn cooling(&self, key: &str, now: Instant) -> bool {
        self.until
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(key)
            .is_some_and(|t| *t > now)
    }

    fn failed(&self, key: &str) {
        if self.period.is_zero() {
            return;
        }
        self.until
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(key.to_string(), Instant::now() + self.period);
    }

    fn answered(&self, key: &str) {
        self.until
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(key);
    }
}

/// The provider, model, effort and first message a job continues with
/// after an endpoint other than its own answered its first request.
#[derive(Debug, Clone)]
pub struct Start {
    pub provider: Provider,
    pub model: String,
    pub effort: String,
    pub messages: Vec<Value>,
}

/// An endpoint that failed and what it said (keys redacted).
#[derive(Debug, Clone)]
pub struct Failure {
    pub endpoint: String,
    pub error: String,
}

/// A request a chain answered.
pub struct Served {
    pub turn: Turn,
    /// The endpoint that answered.
    pub endpoint: String,
    /// Set when the job moves to the endpoint's provider, model or effort
    /// (only before its first model reply).
    pub start: Option<Start>,
    /// Endpoints that failed before it.
    pub failures: Vec<Failure>,
}

/// A request no endpoint answered.
pub struct Failed {
    pub error: LlmError,
    pub failures: Vec<Failure>,
}

/// A profile's endpoints, in order; the first is the profile's own.
pub struct Chain {
    profile: String,
    endpoints: Vec<Endpoint>,
}

impl Chain {
    pub fn new(profile: &str, endpoints: Vec<Endpoint>) -> Self {
        Self {
            profile: profile.to_string(),
            endpoints,
        }
    }

    pub fn endpoints(&self) -> &[Endpoint] {
        &self.endpoints
    }

    /// Whether any endpoint can take a request of a job on `provider` and
    /// `req.model` (any can before the first model reply).
    pub fn serves(&self, provider: Provider, req: &ChatRequest<'_>) -> bool {
        self.endpoints
            .iter()
            .any(|e| first_turn(req) || (e.provider == provider && e.model == req.model))
    }

    /// Send `req` (of a job on `provider`) to the first endpoint that
    /// answers. Callers check [`Chain::serves`] first.
    pub async fn complete(
        &self,
        cooldowns: &Cooldowns,
        provider: Provider,
        req: &ChatRequest<'_>,
    ) -> Result<Served, Failed> {
        let first = first_turn(req);
        let now = Instant::now();
        // Eligible endpoints in chain order, those that failed recently
        // last.
        let (ready, cooling): (Vec<&Endpoint>, Vec<&Endpoint>) = self
            .endpoints
            .iter()
            .filter(|e| first || (e.provider == provider && e.model == req.model))
            .partition(|e| !cooldowns.cooling(&e.key, now));
        let order: Vec<&Endpoint> = ready.into_iter().chain(cooling).collect();
        let text = first.then(|| first_text(&req.messages[0]));
        let mut failures = Vec::new();
        let mut transient = false;
        for (i, e) in order.iter().enumerate() {
            let rebuilt;
            let (model, effort, messages) = if first {
                let messages = if e.provider == provider {
                    req.messages
                } else {
                    rebuilt = vec![e.client.user_message(text.as_deref().unwrap_or_default())];
                    &rebuilt[..]
                };
                (e.model.as_str(), e.effort.as_str(), messages)
            } else {
                (req.model, req.effort, req.messages)
            };
            let result = e
                .client
                .complete(&ChatRequest {
                    model,
                    system: req.system,
                    effort,
                    tools: req.tools,
                    messages,
                })
                .await;
            match result {
                Ok(turn) => {
                    cooldowns.answered(&e.key);
                    self.count(e, "ok");
                    if e.name != PRIMARY_ENDPOINT || !failures.is_empty() {
                        tracing::info!(
                            profile = %self.profile,
                            endpoint = %e.name,
                            provider = %e.provider,
                            model = %model,
                            failed = failures.len(),
                            "LLM request served by a failover endpoint"
                        );
                    }
                    let start = (first
                        && (e.provider != provider || model != req.model || effort != req.effort))
                        .then(|| Start {
                            provider: e.provider,
                            model: model.to_string(),
                            effort: effort.to_string(),
                            messages: messages.to_vec(),
                        });
                    return Ok(Served {
                        turn,
                        endpoint: e.name.clone(),
                        start,
                        failures,
                    });
                }
                Err(err) if fails_over(&err) => {
                    cooldowns.failed(&e.key);
                    self.count(e, "unavailable");
                    transient |= matches!(err, LlmError::Transient(_));
                    let error = match &err {
                        LlmError::Transient(m) | LlmError::Permanent(m) => m.clone(),
                    };
                    let next = order.get(i + 1).map(|n| n.name.as_str());
                    tracing::warn!(
                        profile = %self.profile,
                        endpoint = %e.name,
                        next = next.unwrap_or("none"),
                        error = %error,
                        "LLM endpoint failed; failing over"
                    );
                    failures.push(Failure {
                        endpoint: e.name.clone(),
                        error,
                    });
                }
                Err(err) => {
                    // About the request itself: every endpoint would say
                    // the same.
                    self.count(e, "error");
                    return Err(Failed {
                        error: err,
                        failures,
                    });
                }
            }
        }
        let summary = failures
            .iter()
            .map(|f| format!("{}: {}", f.endpoint, f.error))
            .collect::<Vec<_>>()
            .join("; ");
        let msg = format!("no LLM endpoint answered ({summary})");
        Err(Failed {
            error: if transient {
                LlmError::Transient(msg)
            } else {
                LlmError::Permanent(msg)
            },
            failures,
        })
    }

    fn count(&self, e: &Endpoint, outcome: &'static str) {
        metrics::counter!(
            "ringmaster_llm_endpoint_requests_total",
            "profile" => self.profile.clone(),
            "endpoint" => e.name.clone(),
            "outcome" => outcome
        )
        .increment(1);
    }
}

/// The chains of every profile with a `failover`, built from the config.
pub fn chains(
    config: &Config,
    build: impl Fn(&crate::config::LlmEndpoint) -> anyhow::Result<Arc<dyn ChatModel>>,
) -> anyhow::Result<HashMap<String, Arc<Chain>>> {
    let mut out = HashMap::new();
    for (name, profile) in &config.profiles {
        let resolved = config.llm_chain(profile)?;
        if resolved.is_empty() {
            continue;
        }
        let endpoints = resolved
            .iter()
            .map(|e| {
                Ok(Endpoint::new(
                    &e.name,
                    &e.choice,
                    &e.settings.base_url,
                    build(e)?,
                ))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        out.insert(name.clone(), Arc::new(Chain::new(name, endpoints)));
    }
    Ok(out)
}

/// The conversation so far is only the first user message.
fn first_turn(req: &ChatRequest<'_>) -> bool {
    req.messages.len() == 1
}

/// The text of a user message in any provider's format: a string
/// `content`, or text blocks.
fn first_text(message: &Value) -> String {
    match message.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Whether an error moves a request on to the next endpoint: the endpoint
/// is down or cannot serve it, rather than the request being wrong.
pub fn fails_over(e: &LlmError) -> bool {
    match e {
        LlmError::Transient(_) => true,
        LlmError::Permanent(m) => {
            // `transport` errors start with the HTTP status.
            match m
                .split(' ')
                .next()
                .and_then(|c| c.parse::<u16>().ok())
                .filter(|c| (100..600).contains(c))
            {
                // Redirect not followed; bad key; out of credits; no such
                // model or path here; quota (a 429 that waiting does not
                // fix). Not 403: a guardrail or permission block is not an
                // outage.
                Some(code) => matches!(code, 300..=399 | 401 | 402 | 404 | 429),
                None => {
                    m.starts_with("no API key") || m.contains("is not a valid HTTP header value")
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, ProviderSettings};
    use crate::llm::{StopKind, anthropic::Anthropic, chat::ChatCompletions};
    use serde_json::json;
    use wiremock::matchers::method;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn dead_url() -> String {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", l.local_addr().unwrap())
    }

    fn chat_final(text: &str) -> Value {
        json!({"id": "c1", "model": "m", "choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": text}}]})
    }

    fn claude_final(text: &str) -> Value {
        json!({"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "stop_reason": "end_turn", "content": [{"type": "text", "text": text}]})
    }

    async fn answering(status: u16, body: Value) -> MockServer {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(status).set_body_json(body))
            .mount(&s)
            .await;
        s
    }

    const CONFIG: &str = r#"
[llm]
provider = "openai"

[llm.openai]
model = "local-model"
base_url = "PRIMARY"

[llm.anthropic]
base_url = "HOSTED"

[profiles.capture]
triggers = ["single-click-hold"]
system_prompt = "Capture."
failover = [
  { name = "mac-b", base_url = "BACKUP" },
  { name = "haiku", provider = "anthropic", model = "claude-haiku-5-5" },
]
"#;

    fn chain_for(primary: &str, backup: &str, hosted: &str) -> (Config, Chain) {
        let cfg = Config::from_toml(
            &CONFIG
                .replace("PRIMARY", primary)
                .replace("BACKUP", backup)
                .replace("HOSTED", hosted),
        )
        .unwrap();
        let profile = &cfg.profiles["capture"];
        let endpoints = cfg
            .llm_chain(profile)
            .unwrap()
            .into_iter()
            .map(|e| {
                let s: ProviderSettings = e.settings.clone();
                let client: Arc<dyn ChatModel> = match e.choice.provider {
                    Provider::Anthropic => {
                        Arc::new(Anthropic::new(&s, Some("sk-a".into())).unwrap())
                    }
                    _ => Arc::new(
                        ChatCompletions::new(&s, Some("sk-o".into()))
                            .unwrap()
                            .with_max_backoff(Duration::from_millis(5)),
                    ),
                };
                Endpoint::new(&e.name, &e.choice, &s.base_url, client)
            })
            .collect();
        (cfg, Chain::new("capture", endpoints))
    }

    fn first_request(messages: &[Value]) -> ChatRequest<'_> {
        ChatRequest {
            model: "local-model",
            system: "Capture.",
            effort: "",
            tools: &[],
            messages,
        }
    }

    #[test]
    fn errors_that_fail_over() {
        let p = |m: &str| LlmError::Permanent(m.into());
        assert!(fails_over(&LlmError::Transient("request failed".into())));
        assert!(fails_over(&p("401 Unauthorized: bad key")));
        assert!(fails_over(&p("404 Not Found: no such model")));
        assert!(fails_over(&p(
            "429 Too Many Requests: insufficient_quota: over"
        )));
        assert!(fails_over(&p(
            "307 Temporary Redirect: x (redirect to y not followed)"
        )));
        assert!(fails_over(&p(
            "no API key for openai: OPENAI_API_KEY is not set"
        )));
        assert!(fails_over(&p(
            "the API key for openai in X is not a valid HTTP header value (check)"
        )));
        assert!(!fails_over(&p(
            "400 Bad Request: invalid_request_error: tools"
        )));
        assert!(!fails_over(&p("403 Forbidden: blocked by guardrail")));
        assert!(!fails_over(&p("422 Unprocessable Entity: bad")));
        assert!(!fails_over(&p(
            "the model produced a malformed tool call (500: failed to parse); nothing was run"
        )));
        assert!(!fails_over(&p("OpenAI returned an empty reply")));
    }

    #[tokio::test]
    async fn primary_down_goes_to_the_backup_and_stays_on_the_job_provider() {
        let backup = answering(200, chat_final("Added: gutters")).await;
        let hosted = answering(500, json!({})).await;
        let (_, chain) = chain_for(&dead_url(), &backup.uri(), &hosted.uri());
        let cool = Cooldowns::new(Duration::from_secs(60));
        let messages = vec![json!({"role": "user", "content": "note"})];
        let served = chain
            .complete(&cool, Provider::OpenAi, &first_request(&messages))
            .await
            .ok()
            .unwrap();
        assert_eq!(served.endpoint, "mac-b");
        assert!(served.start.is_none(), "same provider, model and effort");
        assert_eq!(served.failures.len(), 1);
        assert_eq!(served.failures[0].endpoint, "primary");
        assert_eq!(served.turn.stop, StopKind::EndTurn);
        assert!(hosted.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_5xx_fails_over_without_retrying_the_primary() {
        let primary = answering(503, json!({"error": {"message": "loading"}})).await;
        let backup = answering(200, chat_final("ok")).await;
        let (_, chain) = chain_for(&primary.uri(), &backup.uri(), &dead_url());
        let cool = Cooldowns::new(Duration::ZERO);
        let messages = vec![json!({"role": "user", "content": "note"})];
        let served = chain
            .complete(&cool, Provider::OpenAi, &first_request(&messages))
            .await
            .ok()
            .unwrap();
        assert_eq!(served.endpoint, "mac-b");
        assert_eq!(primary.received_requests().await.unwrap().len(), 1);
        assert!(
            served.failures[0].error.starts_with("503"),
            "{:?}",
            served.failures
        );
    }

    #[tokio::test]
    async fn a_400_is_not_failed_over() {
        let primary = answering(
            400,
            json!({"error": {"type": "invalid_request_error", "message": "bad tools"}}),
        )
        .await;
        let backup = answering(200, chat_final("ok")).await;
        let (_, chain) = chain_for(&primary.uri(), &backup.uri(), &dead_url());
        let messages = vec![json!({"role": "user", "content": "note"})];
        let Err(failed) = chain
            .complete(
                &Cooldowns::new(Duration::ZERO),
                Provider::OpenAi,
                &first_request(&messages),
            )
            .await
        else {
            panic!("served");
        };
        assert!(
            matches!(&failed.error, LlmError::Permanent(m) if m.starts_with("400")),
            "{}",
            failed.error
        );
        assert!(failed.failures.is_empty());
        assert!(backup.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn the_last_resort_takes_over_the_job_before_its_first_reply() {
        let hosted = answering(200, claude_final("Added: gutters")).await;
        let (_, chain) = chain_for(&dead_url(), &dead_url(), &hosted.uri());
        let messages = vec![json!({"role": "user", "content": "the note"})];
        let served = chain
            .complete(
                &Cooldowns::new(Duration::ZERO),
                Provider::OpenAi,
                &first_request(&messages),
            )
            .await
            .ok()
            .unwrap();
        assert_eq!(served.endpoint, "haiku");
        let start = served.start.unwrap();
        assert_eq!(start.provider, Provider::Anthropic);
        assert_eq!(start.model, "claude-haiku-5-5");
        // The first message, in Anthropic's format.
        assert_eq!(
            start.messages,
            vec![json!({"role": "user", "content": [{"type": "text", "text": "the note"}]})]
        );
        let sent: Value = hosted.received_requests().await.unwrap()[0]
            .body_json()
            .unwrap();
        assert_eq!(sent["model"], "claude-haiku-5-5");
        assert_eq!(sent["messages"], json!(start.messages));
    }

    #[tokio::test]
    async fn mid_conversation_only_the_same_provider_and_model_are_tried() {
        let hosted = answering(200, claude_final("x")).await;
        let (_, chain) = chain_for(&dead_url(), &dead_url(), &hosted.uri());
        let messages = vec![
            json!({"role": "user", "content": "note"}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "done"}),
        ];
        let req = first_request(&messages);
        assert!(chain.serves(Provider::OpenAi, &req));
        let Err(failed) = chain
            .complete(&Cooldowns::new(Duration::ZERO), Provider::OpenAi, &req)
            .await
        else {
            panic!("served");
        };
        // Both local endpoints down: transient, the job is retried later.
        assert!(
            matches!(failed.error, LlmError::Transient(_)),
            "{}",
            failed.error
        );
        let tried: Vec<&str> = failed
            .failures
            .iter()
            .map(|f| f.endpoint.as_str())
            .collect();
        assert_eq!(tried, ["primary", "mac-b"]);
        assert!(hosted.received_requests().await.unwrap().is_empty());
        // A job on a model no endpoint serves is not the chain's.
        let other = ChatRequest {
            model: "another-model",
            ..first_request(&messages)
        };
        assert!(!chain.serves(Provider::OpenAi, &other));
    }

    #[tokio::test]
    async fn a_failed_endpoint_is_tried_last_until_its_cooldown_ends() {
        let primary = answering(503, json!({})).await;
        let backup = answering(200, chat_final("ok")).await;
        let (_, chain) = chain_for(&primary.uri(), &backup.uri(), &dead_url());
        let cool = Cooldowns::new(Duration::from_secs(60));
        let messages = vec![json!({"role": "user", "content": "note"})];
        for _ in 0..3 {
            let served = chain
                .complete(&cool, Provider::OpenAi, &first_request(&messages))
                .await
                .ok()
                .unwrap();
            assert_eq!(served.endpoint, "mac-b");
        }
        // Only the first request waited for the primary.
        assert_eq!(primary.received_requests().await.unwrap().len(), 1);
        assert_eq!(backup.received_requests().await.unwrap().len(), 3);
    }

    #[tokio::test]
    async fn when_every_endpoint_is_cooling_they_are_still_tried_in_order() {
        let primary = answering(200, chat_final("back")).await;
        let (_, chain) = chain_for(&primary.uri(), &dead_url(), &dead_url());
        let cool = Cooldowns::new(Duration::from_secs(60));
        for e in chain.endpoints() {
            cool.failed(&e.key);
        }
        let messages = vec![json!({"role": "user", "content": "note"})];
        let served = chain
            .complete(&cool, Provider::OpenAi, &first_request(&messages))
            .await
            .ok()
            .unwrap();
        assert_eq!(served.endpoint, "primary");
        assert!(served.failures.is_empty());
        // Answering clears its cooldown.
        assert!(!cool.cooling(&chain.endpoints()[0].key, Instant::now()));
    }

    #[tokio::test]
    async fn every_endpoint_failing_permanently_is_permanent() {
        let unauthorised = answering(401, json!({"error": {"message": "bad key"}})).await;
        let other = answering(401, json!({"error": {"message": "bad key"}})).await;
        let (_, chain) = chain_for(&unauthorised.uri(), &other.uri(), &unauthorised.uri());
        let messages = vec![json!({"role": "user", "content": "note"})];
        let Err(failed) = chain
            .complete(
                &Cooldowns::new(Duration::ZERO),
                Provider::OpenAi,
                &first_request(&messages),
            )
            .await
        else {
            panic!("served");
        };
        assert!(
            matches!(failed.error, LlmError::Permanent(_)),
            "{}",
            failed.error
        );
        assert_eq!(failed.failures.len(), 3);
        assert!(
            failed.error.to_string().contains("mac-b: 401"),
            "{}",
            failed.error
        );
    }
}

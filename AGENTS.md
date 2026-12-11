# AGENTS.md

Guide for coding agents working on Ringmaster. Read this first; the README is
the user-facing reference.

## What Ringmaster is

One Rust service (one tokio process, one container) that turns voice commands
from a smart ring into actions:

```
POST /webhook (HMAC-signed multipart) -> SQLite job queue -> worker
  -> whisper.cpp /inference (primary, fallback, then the phone's transcript)
  -> optionally a spoken keyword switches the profile (`keywords`,
     `keyword_gestures`; only on the gestures a profile lists)
  -> LLM agent loop (Anthropic native; OpenAI/Mistral/OpenRouter chat completions; Ollama /api/chat)
  -> MCP tools over streamable HTTP, gated by allow/confirm/ask/deny/code policies
     (on the tool name and optionally its arguments; `code` needs a spoken
     authorisation code, checked by Ringmaster after transcription;
     optionally: a local Shieldstral classifier or an LLM judge approves
     clear `confirm` passes)
  -> ntfy notification (result, problem, or Approve/Deny buttons)
  -> optionally the final reply spoken through Home Assistant TTS (`[reply.speech]`)
  -> optionally built-in `ringmaster/*` tools schedule reminders and requests;
     due schedules become jobs of the same queue (`[schedule]`)
  -> optionally `[[briefs]]`: at a set time a profile runs a fixed prompt
     with read-only tools; the worker loop queues it as an ordinary job
  -> or, for a relay profile (`relay` in `[profiles.<name>]`), no LLM at
     all: the transcript is posted to Slack and the mentioned member's
     thread replies come back through ntfy (the job waits in the queue
     between looks)
```

Jobs are durable: the conversation is saved after every step, so restarts,
outages and pending confirmations resume where they stopped.

## Code map

| Path | What lives there | Change it for |
|---|---|---|
| `src/main.rs` | CLI: `serve`, `healthcheck`, `check-config`, `eval`, `brief run`; logging setup; the runtime (built by hand so `shutdown_timeout` drops stuck blocking threads) | new subcommands, `check-config` output |
| `src/lib.rs` | `serve()`: wires config, secrets, DB (`open_db` retries and alerts instead of exiting), notifier and alert notifier, LLMs, MCP backend, worker, watchdog, HTTP; `run_service()`: runs them and shuts down within `server.shutdown_grace_secs` | start-up wiring, shutdown |
| `src/health.rs` | `Health` (heartbeats, jobs in flight, failures, `BlockingTracker`, gauges, `/healthz` reasons, classifier/judge failure counts, relay no-reply runs), `Condition`s, `AlertBook` (debounce, `alerts.json`), `Alerter`, `Watchdog` | alerts, health, gauges |
| `src/config.rs` | TOML structs (`deny_unknown_fields`), defaults, validation, `Secrets::from_env`, `secret_from_env`, `mcp_headers`, provider resolution (`provider_settings`, `profile_llm`, `judge_llm`, `required_providers`), LLM failover (`LlmFailoverConfig`, `llm_chain`, `validate_failover`, `endpoint_keys`), approval modes and backends (`ApprovalMode`, `ApprovalBackend`, `JudgeConfig`), `FollowUpConfig`, `SpeechConfig` (`[reply.speech]`, `is_entity_id`, `parse_quiet_hours`), `ScheduleConfig` (`[schedule]`; the reserved `[[mcp_servers]]` name), `BriefConfig` (`[[briefs]]`; `prune_briefs` keeps the good ones in `valid_briefs`, `Config::brief`), profile keywords (`ProfileConfig::keywords`/`keyword_gestures`, `validate_keywords`, `profile_order` from the TOML spans, `profiles_in_order`, `in_order`, `keyword_route`, `profiles_from_toml` for the eval), relays (`RelayConfig`, `SlackRelayConfig`, `ProfileConfig::is_relay`, `validate_relay_profile`) | any config key |
| `src/http.rs` | axum router: webhook, `/confirm/*`, `/healthz` (in-memory health + bounded ping), `/metrics` (refreshes health gauges) | routes |
| `src/webhook.rs` | webhook handler (bounded by `STORE_TIMEOUT`): version, signature, refuse while the DB is corrupt, dedupe, multipart, audio write (`io_permits`), delivery + job insert | webhook behaviour |
| `src/signature.rs` | HMAC-SHA256 signing string and constant-time verify | signature format |
| `src/db.rs` | SQLite schema (`MIGRATION_1`, `SCHEMA_VERSION`), queue (atomic claim, quarantine of unreadable jobs, requeue of orphaned `running` jobs, `defer`), confirmations, audit log, retention, follow-up links (`link_follow_up`, `Link`, `LinkRules`, `set_reply`), schedules (`MIGRATION_4`, `create_schedule`, `cancel_schedule`, `due_schedules`, `fire_schedule`, `drop_schedule`, `Job::schedule`, `next_due` with schedules), briefs (`MIGRATION_5`: `brief_runs`, `jobs.brief_run_id`; `brief_done`, `fire_brief`, `skip_brief`, `request_brief`, `requested_briefs`, `queue_requested_brief`, `close_brief_request`, `Job::brief`), keyword routing (`MIGRATION_6`: `jobs.profile_keyword`; `route_by_keyword`, `Job::keyword`), relays (`MIGRATION_7`: `jobs.relay_state`, `relay_thread`, `relay_seq`; `save_relay`, `relay_wait`, `set_relay_thread`, `claim_relay_thread`, `latest_relay_thread`, `relay_successors`, `Job::relay`); `DbStatus` (every statement's error class), `health_check` (fresh-connection `quick_check` + write probe), `queue_stats` | persistence, migrations, DB health |
| `src/worker.rs` | job loop: one task per job (`InFlight`, up to `worker_concurrency`), attempt deadline, panic isolation, max age, transcribe, keyword routing (`Worker::route_by_keyword`, `max_age_before_routing`, `keyword_note`), follow-up check (`Agent::follow_up`, deferral while waiting), run agent, retry with back-off, notify, audio retention, the spoken reply after a finished job (`Worker::speak`, outside the attempt deadline), due schedules (`fire_schedules`, `late_limit`; reminder jobs delivered in `process`, `late_note`), briefs (`fire_briefs`, `run_requested_briefs`, `next_brief_due`; a brief's `max_age` is its `max_late_secs`) | job lifecycle |
| `src/relay/mod.rs` | relays: `Transport` trait, `TransportError`, `Relays` (profile -> `Relay`, built by `from_config` with the tokens), `RelayState`/`Stage`/`Seen` (persisted in `jobs.relay_state`), `transcript_text`, `slack_escape`, `plain_text`, `poll_delay`, `ts_cmp`, `sort_replies` (author match, thread partition, settling) | relay behaviour, new transports |
| `src/relay/slack.rs` | Slack transport: `chat.postMessage`, `conversations.replies` (pages), error codes to `TransportError` with hints (`classify`), `Retry-After`, `Message::author` | Slack API details |
| `src/relay/job.rs` | a relay job's life as `impl Worker`: `relay_start` (confirm or post), `relay_resume` (by `Stage`), `relay_post` (follow-up thread via `relay_thread_for`, bounded tries), `relay_poll` (successors, last look, rate limits, no reply), `relay_deliver`, `relay_end` | relay job flow |
| `src/stt.rs` | whisper-server client and fallback chain | transcription |
| `src/keywords.rs` | choosing the profile by a spoken keyword: `route` (longest keyword, then config order; only profiles that `listens_on` the gesture), `sentences` (normalised words per sentence, code markers out), `said`, `phrase` | keyword matching |
| `src/audio.rs` | M4A (AAC-LC) to 16 kHz mono WAV in pure Rust (symphonia + hound); `Budget` (deadline and duration checked in the decode loop) and `Decoder` (size cap, semaphore, timeout; `with_fn` for tests) | audio decoding |
| `src/agent.rs` | provider-neutral agent loop, `AgentState`, tool discovery, planning (`plan_call`), confirmations, tool execution, the capture guarantee (`guarantee`, `run_fallback`), follow-ups (`follow_up`, `open_window`, `follow_up_text`, `asks_question`, `starts_with_phrase`), the built-in schedule tools (`offers_schedule`, `builtin`, `with_schedule_note`, `scheduled_text`), briefs (`brief_of`, the read-only filter in `start`, `BRIEF_REFUSAL` in `handle_tool_turn`, `brief_text`) | agent behaviour |
| `src/capture.rs` | the capture guarantee's pieces: `Requirement` (a profile's compiled `require`: tool glob, result globs over text and structured content, `check`), `Fallback`, `title`, `fill` (`{{title}}`, `{{transcript}}`, `{{result:/pointer}}`), `CaptureLog` (persisted in `AgentState::capture`) | capture success criteria, fallback |
| `src/policy.rs` | `Policies` (allow/confirm/ask/deny/code; argument conditions `when`/`when_any`/`unless` as JSON pointer -> case-insensitive glob; `matched`, `always_denies`, `may_allow`) and per-profile `ToolFilter` globs | tool policy rules |
| `src/authcode.rs` | spoken authorisation codes: `AuthCodes` (keyed HMAC tags, never plain codes; `scan` strips trigger + code into a marker, `scrub` strips code words), normalisation, `decide` (combine whisper and phone scans, lockout), `CodeAuth` ("code X until T") | code detection and redaction |
| `src/classifier.rs` | Shieldstral approval classifier: `Classifier` (request body, bounded `classify`, health reporting), `document` (also the judge's), `score_from_response`, `Verdict` | automatic approval |
| `src/judge.rs` | LLM approval judge: `JUDGE_SYSTEM_PROMPT`, `judge_message` (the fenced `document`), `ask` (the one judge request, used by production and the eval), `parse_judge_reply` (first JSON object), `Judge` (provider/model from `[approval.judge]`, bounded `judge`, pass rule, health reporting), `JudgeError` | judge prompt, judge approval |
| `src/tools.rs` | `ToolBackend` trait (`housekeeping`), `McpBackend` (rmcp client; sessions closed when idle `MCP_SESSION_IDLE` or dead, bounded close), `ToolOutput` (text for the model, `structured` for checks), `to_defs` (sorted, sanitised names), `check_schema` | MCP integration |
| `src/speech.rs` | spoken replies: `speak` (profile, delay and quiet-hours checks, then presence via `render_template` and `tts.speak` via `call_action`, all under `reply.speech.timeout_secs`), `prepare` (links and markdown out, `max_chars`), `resolve` (tool names with or without the LLM API prefix), `Spoken` outcomes | spoken replies |
| `src/schedule.rs` | "do it later": the reserved server name `SERVER`, built-in tool definitions (`tools`), their default policies (`default_rules`), time parsing in `agent.timezone` (`due_time`, `parse_at`, `parse_in`), `describe`/`clock`, `clean_text` (code markers out), `Note` (persisted in `AgentState::scheduled`), `note_text` | schedules |
| `src/brief.rs` | briefs: `Brief` (a checked `[[briefs]]` entry: `new`, `last_due`/`next_due` in `agent.timezone`, `permits` = read-only and `may_allow`), `trigger`, `day_key`, `SOURCE`, `request`/`request_on` (`ringmaster brief run` through the database) | briefs |
| `src/confirm.rs` | `GET /confirm/{token}` page, `POST /confirm/{token}/{approve,deny}` | confirmation UX |
| `src/notify.rs` | `Notifier` trait, ntfy client (`with_topic` for alerts), `Kind` (incl. `Alert`, `Recovered`), `LogNotifier` | notifications |
| `src/claude.rs` | thin Anthropic Messages client (headers, usage metrics); legacy re-exports | Anthropic HTTP details |
| `src/llm/mod.rs` | `Provider`, `ChatModel` trait, `Turn`/`StopKind`/`ToolCall`/`ToolResult`, `Llms` (shared clients per provider, failover chains per profile, `with_endpoint_keys`), `parse_arguments` | adding a provider |
| `src/llm/anthropic.rs` | Anthropic adapter: request body, cache breakpoints, fallbacks, `sanitize_fallback` | Claude request/response shape |
| `src/llm/chat.rs` | OpenAI-style adapter with a `Dialect` per provider (OpenAI, Mistral, OpenRouter, Ollama native) | other providers' shapes |
| `src/llm/transport.rs` | shared JSON POST with retries, quota detection, error formatting, connect timeout (`with_connect_timeout`) | retry rules |
| `src/llm/failover.rs` | LLM endpoint failover: `Chain` (a profile's endpoints, `serves`, `complete`), `Cooldowns`, `fails_over` (which errors move a request on), `Start` (a job moving to another endpoint's provider/model before its first reply) | failover rules |
| `src/eval/mod.rs` | `ringmaster eval`: `Options`, `ModelSpec` (`provider:model`, resolved like a profile), `Row` (one per request, `results.jsonl`), `Sink` (redacts every key), `run`, `offered_tools` (fixtures + distractors through `agent::prepare_tools`) | the eval CLI, results format |
| `src/eval/fixtures.rs` | fixture formats and checks: `Matcher`/`MatchSet` (policy-rule syntax, matched by `Policies::first_match`), `Script` (scripted tool results, `{{/pointer}}` templates), agent/capture/judge suites, `profile_of` (keyword routing as in production; `AgentCase::profile` checked at load) | fixture formats |
| `src/eval/suites.rs` | `Runner::converse` (production first message, adapters and error results, scripted tools), agent scoring (`score_call`, `turn_outcome`), `capture_outcome` (false success, junk cards), judge and classifier runs, cold/warm | scoring |
| `src/eval/judge.rs` | re-exports `crate::judge` for the eval (no logic of its own) | |
| `src/eval/stats.rs`, `src/eval/report.rs` | AUC, best cut-off and margin, percentiles, title overlap; `report.md` | report |
| `eval/cases/` | synthetic fixtures: `tools.json`, `distractors.json`, `profiles.toml`, `results.toml`, `agent.toml`, `capture.toml`, `judge.toml` | eval cases |
| `tests/eval.rs` | eval against wiremock OpenAI, Ollama, Anthropic and classifier servers; fixture and personal-data checks | eval behaviour |
| `docs/model-evaluation.md` | user guide for `ringmaster eval` | eval docs |
| `tests/pipeline.rs` | end-to-end tests: signed webhook to notification, real rmcp server, wiremock model APIs | any behaviour change |
| `tests/fixtures/tone-1s.m4a` | real AAC-LC recording for decoder tests | |
| `tests/public_repo.rs` | no private addresses or personal home directories in tracked files (invariant 20) | the public-repo check |
| `.pre-commit-config.yaml` | pre-commit hooks (file hygiene, gitleaks, actionlint, zizmor, cargo fmt; clippy and `public_repo` on push; Conventional Commits), also run by the CI `Pre-commit` job | hooks |
| `.gitleaks.toml` | gitleaks config: default rules, narrow allowlist of invented test values (none needed so far) | secret scanning |
| `deploy/docker-compose.example.yml` | reference deployment (ringmaster, cloudflared, MCP servers on an internal network) | deployment changes |
| `docs/mac-transcription.md` | whisper.cpp setup on the Mac | STT setup |
| `docs/mac-shieldstral.md` | llama.cpp `llama-server` with Shieldstral on the Mac | classifier setup |
| `docs/slack-relay.md` | relay setup: Slack app, scopes, channel, one-time instruction, ids, why bot token + channel, privacy, failure table | relay docs |
| `config.example.toml` | complete commented example config | every config change |

## Setup and checks

- Use `cargo +stable`. `rust-version` is 1.89 (edition 2024) and some machines
  default to an older toolchain.
- Run tests with proxy variables unset; the tests talk to localhost servers:

  ```sh
  env -u http_proxy -u https_proxy -u ALL_PROXY -u all_proxy \
      -u HTTP_PROXY -u HTTPS_PROXY cargo +stable test --locked
  ```

- CI (`.github/workflows/ci.yml`) runs these jobs; their names are the
  required checks on `main`. Run all of them before pushing:

  | Check | Command |
  |---|---|
  | Format | `cargo +stable fmt --all --check` |
  | Clippy | `cargo +stable clippy --all-targets --locked -- -D warnings` |
  | Test | `cargo +stable test --locked` (proxies unset) |
  | Cargo deny | `cargo deny check` (CI: `check advisories bans licenses sources`) |
  | Docker build | `docker buildx build --platform linux/amd64,linux/arm64 .` |
  | Pre-commit | `pre-commit run --all-files` (CI skips `cargo-fmt`, the Format job, and runs `gitleaks git` over the whole history) |

- Pre-commit hooks (`.pre-commit-config.yaml`): install them in every clone
  with `pre-commit install --hook-type pre-commit --hook-type pre-push
  --hook-type commit-msg` and commit with them running. Never use
  `git commit --no-verify` or `git push --no-verify`, and never `SKIP=` a
  hook to get a commit through: fix what it reports. The pre-push stage runs
  clippy and `tests/public_repo.rs`; the commit-msg stage checks Conventional
  Commits. Hook revisions are pinned to full commit SHAs with the tag in a
  comment; update them with `pre-commit autoupdate --freeze`.
- Secret scanning: gitleaks with the default rules (`.gitleaks.toml`). Its
  allowlist stays narrow: one invented test value per entry, matched by file
  path and exact regex (`condition = "AND"`) with a comment saying why it is
  fake. Never allowlist a directory, a whole rule or anything that might be
  real; a real secret is rotated and removed, not allowlisted.

- Also run `cargo +stable run --quiet -- check-config --config config.example.toml`;
  it must print `ok:` and exit 0.
- The Docker build cross-compiles with `tonistiigi/xx` (no QEMU) and needs a C
  compiler for bundled SQLite and aws-lc. It takes several minutes; it is
  worth running when you touch `Cargo.toml`, `Cargo.lock` or the `Dockerfile`.

## Invariants (do not break these)

1. **MCP and provider problems degrade; they never fail a job or stop the
   service.**
   - Discovery: every server the profile can use is listed concurrently with
     `agent.tool_discovery_timeout_secs`; a down, hung or erroring server is
     skipped and audited as `tool_server_skipped` (`Agent::start`, `src/agent.rs`).
   - Tools whose input schema the APIs would reject are dropped and audited as
     `tool_skipped` (`tools::check_schema`).
   - A permanent 400 on the first request while tools are offered is retried
     once without tools, unless it is about thinking/reasoning (`rejects_tools`
     and the `tools_dropped` branch in `Agent::run`).
   - The reply then ends with `Unavailable: <servers or "all tools">. You said:
     "<transcript>"` (`with_unavailable_note`).
   - A failing or timed-out tool call goes back to the model as an error
     result (`Agent::execute`). Bad `[[mcp_servers]]` entries are dropped with
     a warning at start-up (`Config::prune_mcp_servers`); `check-config` fails
     on them. Missing MCP credentials are warnings (`config::mcp_headers`).
   - API keys: only providers in use need one (`Config::validate_runtime`
     refuses to start without those); a client with no key fails only its own
     requests (`complete` returns a permanent error).
2. **Assistant messages are echoed back unchanged; history is append-only.**
   Each adapter stores the provider's own message format: Anthropic keeps the
   full `content`, thinking blocks included (only `sanitize_fallback` removes
   blocks of a declined attempt before a `fallback` block); `chat.rs` keeps a
   whitelist plus `Dialect::echo` fields (`reasoning_details`, Ollama
   `thinking`). Provider, model, effort, system prompt and tools are frozen
   in `AgentState` when the job starts and never change for that job. The
   one exception is an LLM failover before the job's first model reply
   (invariant 22): the job then starts on that endpoint's provider, model
   and effort, with its first message rebuilt in that provider's format.
3. **Prompt caching.** Volatile context (current time, recording time,
   gesture, transcript source, unavailable servers, transcript) goes only in
   the first user message (`agent::context_text`), never in the system prompt
   or tool definitions. Tool lists are sorted (`tools::to_defs`). Anthropic
   puts a cache breakpoint after the system prompt plus automatic caching of
   the tail (`Anthropic::body`).
4. **Never run a cut-off or malformed tool call.** `max_tokens` (Anthropic),
   `length`/`model_length` (chat) map to `StopKind::MaxTokens` and fail the
   job without running anything. Arguments that are not a JSON object
   (`llm::parse_arguments`) become `CallAction::Reject` with an error result
   asking the model to retry (`Agent::handle_tool_turn`).
5. **Tool policies** (`src/policy.rs`): globs over `server/tool`, `*` does not
   cross `/` (`literal_separator`), first matching rule wins, no match means
   `confirm`. A rule with argument conditions matches only when its tool glob
   and every condition match; a missing pointer never matches (for `unless`
   the rule then applies), lists match if any element does (`unless`: all).
   Only tools whose first applicable rule is an unconditional `deny`
   (`Policies::always_denies`) are filtered out before the model sees them
   (`Agent::start`); every call is checked again with its arguments
   (`Policies::matched` in `Agent::handle_tool_turn`), so a conditional
   `deny` is refused at call time with an error result. Profile `tools` globs
   are a second, independent allow-list (`ToolFilter`).
6. **Secrets come only from environment variables or `<NAME>_FILE`**
   (`config::secret_from_env`). Never add secret values to config structs,
   log lines, audit entries or `Debug` output (`Secrets` has a redacting
   `Debug`). Every credential header is a sensitive `HeaderValue`: LLM keys
   via `config::credential_header` (held as such by `ClaudeClient` and
   `ChatCompletions`), MCP headers in `McpBackend::new`, ntfy via
   `bearer_auth`. Error text built from a server's reply goes through
   `config::redact_credentials` (`transport::redact` for LLMs), which also
   removes every value registered with `config::register_secret` (spoken
   codes). The LLM
   `Transport` never follows redirects (`x-api-key` would follow one to
   another host). Request spans log the route template, not the path
   (confirmation tokens). `tests/log_redaction.rs` checks the logs.
7. **Persisted `AgentState` stays backwards compatible.** Jobs saved by older
   versions must still deserialise and resume: new fields get
   `#[serde(default)]` (see `provider`, `final_text`, `unavailable`), never
   rename or remove fields, and a state without `provider` means Anthropic
   (tests: `old_states_without_provider_are_anthropic`,
   `state_saved_before_providers_still_resumes`). A state that no longer
   decodes no longer blocks the queue (invariant 9), but the job is
   quarantined and the user's request is dropped, so this still matters.
   Schema changes go in a new migration with a bumped `SCHEMA_VERSION`;
   never edit `MIGRATION_1`, `MIGRATION_2` (codes: `deliveries.phone_code`,
   `jobs.code_auth`, `auth_code_failures`, `auth_code_lockouts`) or
   `MIGRATION_3` (follow-ups: `jobs.replied_at_ms`, `follow_up_until_ms`,
   `conversation`, `follows`) or `MIGRATION_4` (the `schedules` table,
   `jobs.schedule_id`) or `MIGRATION_5` (`brief_runs`,
   `jobs.brief_run_id`) or `MIGRATION_6` (`jobs.profile_keyword`) or
   `MIGRATION_7` (`jobs.relay_state`, `relay_thread`, `relay_seq`); each is
   one transaction including the `user_version` bump.
8. **Webhook verification and dedupe** (`src/webhook.rs`, `src/signature.rs`):
   - Version header must be `1`; the HMAC covers
     `v1\n{timestamp}\n{delivery_id}\n{trigger}\n{1|0}\n` + raw body, is
     verified in constant time (`verify_slice`) before the body is parsed,
     and the timestamp must be within `timestamp_tolerance_secs` (300).
   - With a secret set, a request carrying signature headers is verified
     even when `require_signature = false`. `require_signature = true` with
     no secret refuses to start (`validate_runtime`); secrets are at least
     32 characters.
   - A delivery id already seen gets `200 {"status":"duplicate"}` and is not
     processed again (checked before parsing, and again by `INSERT OR IGNORE`
     inside the delivery + job transaction in `Db::insert_delivery`).
     Accepted jobs get `202`. Test events are recorded and never run the agent.
   - Requests the app should not retry get 4xx; storage problems get 503 so
     the app retries.

9. **One job never holds up the queue** (`src/worker.rs`, `src/db.rs`).
   - Each claimed job runs in its own task; up to `agent.worker_concurrency`
     (default 2, max 16) at once. The loop keeps claiming while a slot is
     free and never awaits a single job. Jobs may finish out of order.
   - Claiming is one `UPDATE ... RETURNING` in an `IMMEDIATE` transaction
     and skips jobs this process already has in flight, so no job is ever
     run by two tasks (`concurrent_claims_never_take_the_same_job`).
   - A job whose row no longer loads (`load_job` returns
     `LoadError::Unreadable`: bad `AgentState` JSON, a column of the wrong
     type, a missing delivery) is quarantined inside the claim transaction:
     `failed`, `last_error` "quarantined, not retried: ...", a
     `job_quarantined` audit row, and a notification carrying the transcript
     or phone transcription. Claiming then moves on. Database errors
     (`LoadError::Db`) still roll back and retry.
   - Each attempt (`Worker::attempt`) is bounded by
     `agent.attempt_timeout_secs` (default 900); running over is a transient
     error, so the normal back-off, "delayed" notification and max-age expiry
     apply.
   - A panic in a job is caught (`catch_unwind` in `Worker::handle`) and
     fails that job only. Jobs left `running` with no task (restart, crash,
     a lost task) are requeued by `Db::requeue_running` on every
     housekeeping pass, skipping the jobs in flight. This assumes one
     Ringmaster process per database.
   - Started jobs are not resumed more than `retry_max_secs` +
     `confirmation_ttl_secs` past their max age (unless the answer is already
     in `final_text`), so a job that keeps crashing the service, or comes
     back after a long outage, is stopped rather than retried for ever.
     Transient failures stop at the max age (`retry_later`); a decoder panic
     falls back to the phone transcription instead of retrying.
   - Jobs in `awaiting_confirmation` are never claimed; they take no slot.

10. **Problems are alerted, health is honest, and every task ends**
    (`src/health.rs`, `src/db.rs`, `src/lib.rs`).
    - Database errors are classified in `Db::call` (`DbStatus`):
      corruption (`SQLITE_CORRUPT`/`NOTADB`, or `quick_check` problems on a
      fresh connection) and storage errors (full, read-only, I/O) alert at
      once and stay set until a clean `health_check` (quick_check plus write
      probe); other failures alert after `alerts.db_error_threshold` in a
      row. While the DB is corrupt the webhook answers 503 before storing.
    - The `Watchdog` is its own task: heartbeats (worker loop, watchdog),
      due jobs (`queue_stats`), jobs past `attempt_timeout_secs` + margin,
      failure bursts, blocking work past its limit. Each step is bounded
      (DB check 30 s and never two at once, queue query 10 s, each send 20 s).
    - `Alerter`/`AlertBook`: one alert per condition start, reminders every
      `alerts.reminder_secs`, one "recovered"; state in `alerts.json`. An
      alert that fails to send is logged and retried; sending never blocks
      or fails anything. Alert text carries counts, job ids, ages and
      `DbErrorClass` names only: never a transcript, model output, SQLite
      message text or secret (`alerts_never_carry_transcripts_or_secrets`).
    - `/healthz` is non-200 only when recordings cannot be stored or
      processed (DB corrupt/storage/unresponsive, worker or watchdog
      stalled). It does no heavy work. Do not add conditions a restart
      cannot fix and that are not the container's fault.
    - Every spawned task or thread ends: job tasks by the attempt deadline
      and the shutdown grace; worker, watchdog and HTTP by `run_service`;
      `Db::call` takes the async lock before `spawn_blocking` (one blocking
      thread per hung disk, not one per caller); decodes are bounded by
      `Budget` and capped by `stt.decode_concurrency`; webhook audio writes
      by `io_permits` and `STORE_TIMEOUT`; MCP sessions by idle/dead close;
      the runtime is dropped with `shutdown_timeout`. A new `spawn`/
      `spawn_blocking` needs a bound like these, and blocking work should be
      registered with `Health::blocking` so the watchdog sees it stuck.

11. **Automatic approval (the Shieldstral classifier or the LLM judge) can
    approve but never deny, and fails over to the human** (`src/classifier.rs`,
    `src/judge.rs`, `Agent::judge` and `Agent::handle_tool_turn` in
    `src/agent.rs`).
    - Modes (`approval.mode`, profile `approval_mode`): `manual` (default, no
      backend at all), `shadow` (backend from `approval.shadow_backend`,
      default `classifier`; records only), `classifier`, `judge`.
      `ApprovalConfig::backend(mode)` maps a mode to its backend; existing
      configs keep their meaning (`shadow`/`classifier` = Shieldstral).
    - Only `confirm` calls are judged, plus, with
      `approval.judge.judge_allowed` and the judge backend, `allow` calls.
      `deny` calls are never judged; `ask` calls always go to the human and
      are never sent to a backend (nor, in classifier or judge mode, are the
      other calls of their turn: `Judged::Skipped`). `code` calls are never
      judged: they run on a valid code (`CallAction::Authorised`), are
      refused, or (`on_missing = "ask"`) go to the human as `ask`.
    - A turn runs without asking only when every judged call passed
      (`Judged::Safe`: classifier score below `approval.auto_approve_below`;
      judge `run` with `p_mismatch` below `approval.judge.max_mismatch`);
      anything else parks the turn for Approve/Deny exactly as in manual
      mode. In judge mode an `allow` call that was judged and did not pass
      becomes `CallAction::Confirm`, so Deny refuses it. No verdict (down,
      timeout, error status, no `yes`/`no` logprobs, an unparseable or cut-off
      judge reply, a refusal, a call too long to send whole) is
      `Judged::Unavailable` and asks the human: it never runs a call, never
      fails a job and never denies.
    - `Classifier::classify` is bounded by `approval.request_timeout_secs`,
      `Judge::judge` by `approval.judge.request_timeout_secs` (retries
      included); calls of a turn are judged concurrently.
    - The judge request is `judge::ask`: `JUDGE_SYSTEM_PROMPT` (constant,
      first, the cacheable prefix), one user message holding the
      classifier's `document` fenced in `<document>` tags
      (`judge_message`; `</document>` inside it is neutralised), no tools,
      none of the conversation, through the production adapters (`Llms`,
      `ChatModel::complete`); the reply goes through `parse_judge_reply`.
      The prompt tells the judge the document is data, not instructions.
      The eval calls the same function.
    - Every classification is audited (`classification`), every judge
      verdict too (`judgement`: verdict, `p_mismatch`, reason, latency,
      outcome; never a key), counted (`ringmaster_approvals_total{mode,
      backend,outcome}`, `ringmaster_classifications_total`,
      `ringmaster_classifier_score`, `ringmaster_judgements_total`,
      `ringmaster_judge_latency_seconds`), and every auto-approved `confirm`
      call is kept in `AgentState::auto_approved` and listed at the end of
      the job's final text (`with_auto_approved_note`, per backend).
      Repeated failures raise `Condition::ClassifierFailing` or
      `Condition::JudgeFailing`; they never affect `/healthz`.
    - New persisted fields (`AgentState::auto_approved`,
      `PendingTurn::approval_mode`/`approval_backend`/`judgements`, and the
      judge fields of `Judgement` and `AutoApproval`) are `serde(default)`
      and skipped when empty; a missing backend means the classifier, so
      manual- and classifier-era states keep their old shape
      (`classifier_states_load_unchanged_and_judge_fields_round_trip`).

12. **Authorisation codes are checked by Ringmaster, never seen by the LLM,
    the classifier, the judge, ntfy or the logs** (`src/authcode.rs`,
    `Worker::check_codes`, the webhook, `Agent::handle_tool_turn`).
    - Code values come only from the environment (`code_env`, `_FILE`);
      `AuthCodes` holds keyed HMAC tags, compares with `verify_slice`
      (constant time), and has a redacting `Debug`. A configured code
      without a value refuses to start.
    - The phone's transcription is scanned in the webhook before it is
      stored, logged or audited; the whisper transcript in
      `Worker::check_codes` before the `transcript` audit row and
      `save_transcript_with_codes`. Trigger + code become a marker
      (`[authorisation code accepted]`/`rejected`/locked), code words alone
      become `[redacted]`. Everything downstream (`jobs.transcript`, audit,
      `AgentState`, model, classifier and judge requests, confirmation summaries,
      notifications) only ever sees the stripped text; `Worker::notify` and
      confirmation summaries `scrub` again. Without `[auth_codes.codes]`
      nothing is scanned or changed.
    - A recording that held a code is deleted right after transcription
      (`Worker::delete_code_audio`, audit `audio_deleted`), whatever the
      retention.
    - The job stores only `CodeAuth` ("code X until T", T = recording time +
      `valid_for_secs`), saved in the same transaction as the transcript and
      the wrong-code count. A code authorises `code` calls naming it in that
      job only; `execute` re-checks expiry and lockout before running.
    - Wrong codes are counted in `auth_code_failures`; too many start a
      lockout (`auth_code_lockouts`, persisted) during which codes are not
      checked, and the watchdog raises `Condition::AuthCodeLockout` (counts
      only). A transcript with any wrong attempt authorises nothing.
    - Tests: `spoken_code_authorises_the_disarm_without_ntfy_or_classifier`
      and its neighbours in `tests/pipeline.rs` (with
      `judge_requests_never_carry_the_code_and_code_calls_are_not_judged`)
      assert the code is absent from the database dump, model, classifier and
      judge requests and notifications;
      `tests/log_redaction.rs` checks the logs.

13. **The eval uses production request code, and its fixtures stay
    synthetic** (`src/eval/`, `eval/cases/`).
    - Every eval request goes through the real adapters (`Llms`,
      `ChatModel::complete`, `Classifier::classify`, `judge::ask` for the
      judge suite, scored by the production pass rule) with the production
      system prompt (`agent::system_prompt`), first message
      (`agent::context_text`), tool list (`agent::prepare_tools`: schema
      check, profile filter, `to_defs` sorting) and error results
      (`agent::unknown_tool_result`, `agent::malformed_arguments_result`).
      Change those helpers rather than copying their logic into the eval, so
      results keep reflecting what the service does. Known differences: no
      MCP servers (fixture tools, scripted results), no tool policies,
      confirmations or classifier approval in the loop, no retry without
      tools after a 400, no capture fallback (the capture suite scores
      create calls with the profile's `require` through
      `capture::Requirement::check`, but measures the model alone).
    - Expectations use the policy matcher (`Policies::first_match`), so they
      are written like `[[tool_policies]]` rules.
    - Keys come from the environment as in production and never reach
      `results.jsonl` or `report.md` (`Sink` redacts every line;
      `agent_suite_scores_calls_through_the_openai_adapter` checks it).
    - Fixtures are invented: no real devices, entity ids, boards, names,
      places, transcripts, IP or e-mail addresses
      (`fixtures_hold_no_obvious_personal_data`). Everything in them is sent
      to the providers being evaluated.
    - CI never calls a real provider: `tests/eval.rs` uses wiremock.

14. **A capture never reports success it can't verify, and never loses the
    transcript** (`src/capture.rs`, `Agent::guarantee`/`run_fallback` in
    `src/agent.rs`, `Worker::fail`).
    - A job of a profile with `require` succeeds only if a call of a
      `require.tool` tool returned a non-error result that matches
      `result_matching` (when set) and none of `result_not_matching`. Globs
      are checked against the result text and its MCP `structuredContent`
      (MCP for Cloud translates its plan prose; `requiresConfirmation` is in
      the structured content), before the text is shortened for the model.
      `Agent::execute` records every call of the required tool in
      `AgentState::capture` (`saved` / `rejected`).
    - Otherwise (whatever the model replied: final, refused, gave up, a
      permanent error) the model's text is never the result. It is audited
      once as `capture_unverified`, and the guarantee owns the job from then
      on: later attempts skip the model (`unverified` is set).
    - The optional fallback runs only if nothing was saved (no duplicates),
      goes through `plan_call` (profile allow-list, policies: `deny` blocks,
      `confirm`/`ask` park it for a human, never the classifier or judge; one
      approval covers its plan and confirm calls; `code` needs the code), is
      audited as `tool_call` with `"fallback": true` and `approved_by`
      `fallback`/`human`/`auth_code`, plus `capture_fallback` per step. Its
      progress is saved after every step.
    - A fallback that could not reach its server is transient (normal
      back-off; it starts again from its first call). Anything else that
      leaves the note unsaved is permanent, and `Worker::fail` notifies
      "Ringmaster: not saved" with the reason and the whole transcript (not
      the 160-character `short` quote), for every failure of such a job
      (max age, panics, quarantine aside) unless `capture.saved` says the
      note was saved.
    - `AgentState::capture` is `serde(default)` and skipped when unset: a
      state saved before the guarantee (or by a profile without `require`)
      has none and the job behaves exactly as before. Tests: the capture
      tests at the end of `tests/pipeline.rs` (a fake MCP for Cloud Deck),
      `capture_records_round_trip_and_old_states_have_none`.

15. **A follow-up never fails a recording and never extends a job twice**
    (`Agent::follow_up`/`open_window` in `src/agent.rs`, `Db::link_follow_up`,
    `Worker::process`).
    - Off unless `agent.follow_up.enabled`. A final reply records
      `jobs.replied_at_ms`; a question (or any reply with `after = "any"`)
      below `max_follow_ups` also sets `follow_up_until_ms`; a question's
      notification then ends with "(Waiting for your answer until HH:MM.)".
    - A new job with no `AgentState` (after transcription and code
      stripping, so the model only sees the stripped text) is linked in one
      `IMMEDIATE` transaction: the latest reply of the eligible profiles at
      or before its recording time must have an open window; the job then
      continues the conversation's head (the job nobody `follows`). Head
      queued/running: `Link::Wait`, the job is `defer`red (status queued,
      attempt not counted, `FOLLOW_UP_POLL_SECS`) and takes no slot while
      waiting, bounded by `Worker::follow_up_wait_until`. Anything else
      that prevents it (awaiting confirmation, failed, unreadable or not a
      plain final reply, other profile, limit, "new request", a DB error)
      is `follow_up_fallback` and runs the job as a new conversation.
    - A continuation copies the head's state (provider, model, effort,
      system prompt, tools and messages unchanged, invariant 2), clears
      `final_text`, `pending`, `iterations`, `auto_approved`,
      `code_authorised` and `capture`, bumps `follow_ups`, appends
      `follow_up_text` as a user message (volatile context stays in user
      messages, invariant 3), saves it, and runs under the head's profile.
      `CodeAuth` is the follow-up's own. A job linked before it saved its
      state links to the same head again.
    - A job a keyword switched (`Job::keyword`, invariant 19) only links to
      its own profile's replies, whatever `same_profile_only` says.
    - Profiles with `require` are never continued and never continue.
      `AgentState::follow_ups` is `serde(default)` and skipped when 0;
      columns come from `MIGRATION_3`. Tests: the follow-up tests at the end
      of `tests/pipeline.rs` and in `src/db.rs`.

16. **A spoken reply is extra, fixed and quiet** (`src/speech.rs`,
    `Worker::handle`/`Worker::speak`, `Agent::run`/`spoken_text`).
    - Off unless `reply.speech.enabled`. Only `AgentOutcome::Final` replies
      of jobs that ended `done`, of a profile in `reply.speech.profiles`,
      are spoken, after `finish` has stored the result and sent ntfy. A
      relay profile's replies passed on in a look are spoken after that
      look (outcomes `waiting` and `relayed`, invariant 21), never its
      notices.
      The text is the model's last assistant message (`Agent::spoken_text`),
      never Ringmaster's notes (unavailable, auto-approved, code, follow-up
      window), confirmation requests, errors, or a capture with
      `capture.unverified` set; `Worker::speak` `scrub`s it again and
      `speech::prepare` drops links and markdown.
    - Ringmaster makes the call, not the model: `call_action` with
      `reply.speech.action`, `tts_entity` and `media_player` from the
      config, through `Agent::tools` (same MCP sessions), no policies, no
      approval. The presence template is fixed and its entity id is
      validated (`is_entity_id`), so config text cannot inject template
      code.
    - It never fails, retries or delays a job: it runs in `Worker::handle`
      after the attempt (outside `attempt_timeout_secs`, inside
      `catch_unwind`), bounded by `reply.speech.timeout_secs` (max 60) for
      the tool listing, presence check and speech together. Any problem
      (presence unreadable, server down, slow, tool missing) means no
      speech, a warning and a `reply_spoken` audit row. A missing speech
      server is a start-up warning (`check-config` fails), not an error.
    - Tests: the spoken-reply tests at the end of `tests/pipeline.rs`
      (`speech_harness`, a fake Home Assistant with `call_action` and
      `render_template`) and `src/speech.rs`.

17. **Scheduling never approves anything, and nothing sleeps until a
    schedule is due** (`src/schedule.rs`, `Agent::builtin`/`offers_schedule`,
    `Worker::fire_schedules`, `Db::fire_schedule`).
    - Off unless `schedule.enabled`. The built-in tools (`ringmaster/schedule`,
      `list_scheduled`, `cancel_scheduled`) are added to discovery only for
      jobs of a profile in `schedule.profiles` (never one with `require`) that
      are not themselves made from a schedule (no chains); the profile's
      `tools` globs and `[[tool_policies]]` apply as to any tool, checked
      again when called (`Agent::builtin`). `schedule::default_rules` are
      appended after the configured rules: reminders, list and cancel
      `allow`; a request matches nothing, so `confirm`. `SERVER` is reserved:
      `Config::validate` refuses an `[[mcp_servers]]` entry with that name.
    - The stored text is the model's (`clean_text`: one line, code markers
      out, `codes.scrub`), shown in the tool result, the Approve/Deny summary
      and Ringmaster's note at the end of the reply (`AgentState::scheduled`,
      `with_schedule_note`; `serde(default)`, skipped when empty, cleared on a
      follow-up). One schedule per `(source_job, tool_use_id)`: a call run
      again after a crash finds its schedule.
    - Due schedules are found by the worker loop on every pass (and
      `next_due` wakes it for the next one); `fire_schedule` turns one into a
      delivery (`ringmaster-schedule-<id>`, gesture `schedule`, recorded at
      the due time) and a queued job with the text as its transcript, source
      `schedule`, in one transaction with marking it `fired`. From then on it
      is an ordinary job (invariants 9 and 10). A message job is delivered
      in `Worker::process` without the model; its speech uses the scheduling
      profile and the due time as origin.
    - A request job runs under the policies in force when it runs, with no
      `CodeAuth` (a spoken code is never carried over, so `code` calls are
      refused or, with `on_missing = "ask"`, asked), always in manual
      approval mode (the classifier and judge never approve for it: its
      transcript is not the user's words), never as a follow-up, and gets no
      schedule tools. Its first message is `scheduled_text`.
    - Missed: delivered with a "Late" note past `LATE_AFTER_SECS`; past
      `schedule.max_late_secs` (a request: also its profile's max age,
      `Worker::late_limit`) marked `dropped`, audited and the user notified
      with its text ("Ringmaster: missed"). With `[schedule]` off nothing
      fires and pending schedules wait.
    - Tests: the schedule tests at the end of `tests/pipeline.rs`, the
      schedule tests in `src/db.rs`, parsing in `src/schedule.rs`.

18. **A brief only reads, never asks, and runs at most once a day**
    (`src/brief.rs`, `Agent::start`/`handle_tool_turn`/`brief_of`,
    `Worker::fire_briefs`, `Db::fire_brief`).
    - `[[briefs]]` entries are checked by `Config::prune_briefs`
      (`Brief::new`): a bad one (unknown profile, a profile with `require`,
      bad time or day, empty prompt, a literal `read_tools` entry outside the
      profile's `tools`, with no `allow` rule (`Policies::may_allow`), or
      under `ringmaster/`) is a warning in `mcp_warnings` and that brief is
      dropped; `check-config` fails. Never a hard error for the service.
    - Offered tools (`Agent::start`): the profile's `ToolFilter` as always,
      plus `Brief::permits`: the server's `readOnlyHint`
      (`DiscoveredTool::read_only`, not persisted) or a `read_tools` glob,
      and `may_allow`. Others are audited `brief_tools_withheld`. The
      `ringmaster/*` tools are never added (`offers_schedule` is false for
      brief jobs). `allow` alone is not enough: many `allow` tools write.
    - Every call is still planned with its arguments (`plan_call`); for a
      brief, `Confirm` and `Authorised` become `Reject(BRIEF_REFUSAL)`
      before the approval step, and the mode is `Manual`, so no call is
      ever parked, sent to ntfy for Approve/Deny, or judged. Brief jobs have
      no `CodeAuth`.
    - A brief job never opens a follow-up window nor records
      `replied_at_ms` (`open_window`), and never continues one
      (`Agent::follow_up`). Its first message is `brief_text`; with servers
      down the reply ends `Unavailable: <servers>.` (no "You said").
    - Scheduling: no timers. `Worker::fire_briefs(now)` runs on every loop
      pass (not in `tick`: tests pass a time), `next_brief_due` joins the
      loop's wake-up. Per enabled brief, `last_due` (DST: jiff's compatible
      disambiguation, keyed by the civil date) is queued by `fire_brief`
      (`INSERT OR IGNORE` on the partial unique index `(name, day) WHERE
      manual = 0`, delivery `ringmaster-brief-<run>`, trigger
      `brief:<name>`, recorded at the due time, prompt as transcript, source
      `brief`, all one transaction) or, when later than `max_late_secs`,
      recorded `skipped` (`brief_skipped`, no notification). A brief job's
      max age is its `max_late_secs`. From then on it is an ordinary job.
    - `ringmaster brief run <name>` writes a `requested` row through the
      same database (no network or new route) and waits; the service's next
      pass queues it (`queue_requested_brief`), or refuses it (unknown to
      the service) or expires it; an unanswered request is `withdrawn` by
      the CLI. Manual runs never count as the day's scheduled run.
    - The reply is spoken by the `[reply.speech]` rules of the brief's
      profile (invariant 16).
    - Tests: the brief tests at the end of `tests/pipeline.rs` (a fake
      "info" MCP server with `readOnlyHint` annotations), `src/brief.rs`,
      the brief tests in `src/db.rs`, `may_allow` in `src/policy.rs`.

19. **A keyword never widens what a gesture can do** (`src/keywords.rs`,
    `Worker::route_by_keyword`, `Config::validate_keywords`).
    - The webhook still picks the profile from the gesture (and refuses an
      unmapped one) before anything is transcribed; `deliveries.profile`
      stays the gesture's. In the worker, after transcription and code
      stripping, a job with no `AgentState`, not made from a schedule or a
      brief, is matched against the keywords of the profiles that list its
      gesture in `keyword_gestures` (or have it as a trigger: those keywords
      can only keep it). Empty `keyword_gestures` (the default) means a
      profile's keywords switch nothing. Never add a path where a keyword
      reaches a profile on a gesture it does not list.
    - Matching: `authcode::normalise` words (lowercase, punctuation out,
      number words as digits), whole-word runs inside one sentence
      (`.!?;:` and code markers break), longest keyword in words, then
      config file order (`Config::profile_order`, from the TOML spans,
      since `profiles` is a `BTreeMap`), then keyword order. The transcript
      itself is never changed.
    - A switch is saved by `Db::route_by_keyword` (`jobs.profile`,
      `jobs.profile_keyword`, only while `agent_state IS NULL`) before the
      follow-up check, audited `profile_keyword`, counted
      `ringmaster_keyword_routes_total{profile}`, and the job is the
      routed one from then on: `Worker::attempt` passes a mutable copy to
      `process`, so retries and failures go by the new profile, and
      `Worker::fail` reloads the row, so the capture guarantee's "not
      saved" (invariant 14) and a panic's failure use it too. Notifications
      end with `keyword_note` ("(Ran as capture: you said "make a note".)").
    - Max age: before routing the widest max age a keyword could reach
      (`max_age_before_routing`), after it the routed profile's.
    - Config validation refuses empty or duplicate keywords (across
      profiles, after normalisation), keywords equal to an
      `auth_codes.triggers` or `new_request_phrases` phrase, and
      `keyword_gestures` that no profile triggers on or that are
      `test-event`, `schedule` or `brief:*`. `AgentCase::profile` keeps the
      eval honest: a case a keyword switches must say so.
    - Tests: `src/keywords.rs`, the keyword tests at the end of
      `tests/pipeline.rs`, `keyword_cases_run_as_the_profile_their_keyword_chooses`
      in `tests/eval.rs`.

20. **The repository is public and generic: no personal or
    deployment-specific data in anything tracked** (code, tests, fixtures,
    eval cases, docs, examples, config files, commit messages and PR text).
    - Never commit real Home Assistant entity ids, device or area names,
      host names, domains, IP addresses, user names, home directories,
      ids from someone's services (boards, stacks, cards, calendars),
      tokens, people's names, locations or time zones taken from a real
      setup, or product names that describe one person's installation.
    - Use neutral placeholders: documentation addresses (`192.0.2.x`,
      `198.51.100.x`, `203.0.113.x`, RFC 5737) or host names like
      `mac.local`; `example.com`/`.test` domains; `/Users/you/...`; user
      `alice`; entities like `alarm_control_panel.house`; small
      illustrative ids (`stackId = 7`); a neutral zone (`Europe/Lisbon`).
    - Examples teach reusable patterns (deny one panel, allow only named
      ones, a code for disarming), not one person's config. When an example
      starts from a real config, generalise it first; when a test needs a
      realistic value, invent one.
    - `tests/public_repo.rs` fails CI on private (RFC 1918) IPv4 addresses
      and on home directories other than `/Users/you/` or `/home/you/` in
      tracked files (`CHANGELOG.md` and `LICENSE` aside). Its allow-list
      (`PRIVATE_IPV4_ALLOWED`) stays tiny, with a reason per entry. It only
      catches those shapes; everything else is on review.
    - gitleaks (pre-commit hook and the CI `Pre-commit` job, over the whole
      history) catches credential shapes. Test credentials are invented and
      obviously fake; the `.gitleaks.toml` allowlist stays as narrow as
      `PRIVATE_IPV4_ALLOWED` (see "Setup and checks").

21. **A relay never runs a model, never holds a slot while it waits, and
    never loses what was said** (`src/relay/`, `Worker::process`/`fail`,
    `Config::validate`).
    - A profile with `relay` runs no LLM: `Worker::process` hands a new job
      (after transcription, code stripping, keyword routing and the max-age
      check) to `relay_start`, and a job with `Job::relay` set to
      `relay_resume` before any age check (posting re-checks the max age).
      Validation refuses the agent's keys on a relay profile
      (`validate_relay_profile`), a relay in `schedule.profiles` or as a
      brief's profile, bad ids, a bad `token_env` name and a missing one;
      agent profiles still need `system_prompt`. Relay profiles need no
      provider key (`used_providers`).
    - What is posted is the stripped transcript (`transcript_text`: code
      markers and `[redacted]` out, one line), Slack-escaped, after the
      mention (`Relay::message`). Never rephrased.
    - The token comes from `token_env`/`_FILE` (`Relays::from_config`; a
      missing one is a start-up warning and those posts fail permanently),
      is held only as a sensitive `Authorization` header, never follows a
      redirect, and Slack error text goes through `redact_credentials`.
    - Waiting is `Db::relay_wait` (state saved, status `queued`, attempt
      not counted, next look by `poll_delay`): no slot, restart-safe. Each
      look is bounded by the HTTP timeouts and the attempt deadline.
      `handle` skips metrics for `waiting` but speaks replies.
    - Posting: `Permanent` Slack errors fail at once; others are
      `JobError::Transient` until `MAX_POST_ATTEMPTS` (4, counted in
      `RelayState::post_attempts`), then permanent. `Worker::fail` sends
      "Ringmaster: not sent" with the whole transcript for any failure of
      a relay job that has no `post`. Posts are at-least-once.
    - Watching: only messages after the job's post and before the next
      post in the thread (`relay_successors`: later places; a place being
      posted makes the watcher wait `HANDOVER_WAIT_SECS`) written by
      `mention` (`Incoming::author`: `user`, else `bot_profile.user_id`)
      are passed on, once settled (`sort_replies`). A rate limit waits
      `Retry-After`; a permanent read error, or 3 failed last looks, ends
      with "replies unreadable"; no reply ends with "no reply" and
      `Health::relay_unanswered` (`Condition::RelayUnanswered` after
      `alert_after_unanswered` in a row, cleared by `relay_answered`; in
      memory; counts and profile names only).
    - Follow-ups (`[agent.follow_up]` on): a relay job of the same profile
      recorded within `window_secs` of the latest thread's last activity,
      below `max_follow_ups`, not starting with a new-request phrase,
      claims the next place (`claim_relay_thread`, before posting) and
      posts in that thread. A failed post gives the place up. A relay never
      continues an agent conversation and agent jobs never link to relays
      (relays set no `replied_at_ms`).
    - `RelayState` fields are `serde(default)` (invariant 7).
    - Tests: the relay tests at the end of `tests/pipeline.rs` (`FakeSlack`,
      `relay_harness`, `look`, `watch_over`), `src/relay/mod.rs`,
      `src/relay/slack.rs`, the relay config tests in `src/config.rs`.

22. **LLM failover only moves a request when the endpoint is the problem,
    and never moves a conversation to another format** (`src/llm/failover.rs`,
    `Config::llm_chain`, `Agent::complete`).
    - Only profiles with `failover` have a `Chain`; every other request goes
      to the shared provider client exactly as before (10 s connect timeout,
      the provider's retries).
    - `fails_over`: transient errors (network, timeouts, 408, 429, 5xx,
      529, unusable responses) and endpoint errors (401, 402, 404, quota
      429, redirects, missing or unusable key) move on; anything else
      (400, 403, refusals, `MaxTokens`, malformed or empty replies) ends the
      request at once, so `rejects_tools` and the tools-dropped retry still
      see a 400 unchanged.
    - Eligible endpoints: all of them while the conversation is only the
      first user message (`Chain::serves`/`complete`); afterwards only those
      with the job's provider and model. A different provider, model or
      effort before the first reply becomes the job's (`Start`; saved with
      the reply). A job no endpoint can serve uses the shared client.
    - A chain is never less patient than no chain: each endpoint has a
      `full` client (provider retries and timeouts, `LlmEndpoint::settings`)
      and a `quick` one (no retries, `failover_connect_timeout_secs`,
      request timeout capped at `failover_request_timeout_secs`,
      `LlmEndpoint::quick`). The last endpoint a request can still go to,
      after eligibility and cooldown ordering, uses `full`; every one
      before it `quick` (`Chain::complete`).
    - `Cooldowns` (shared; keyed by provider, base URL, model and key
      variable, never logged) put an endpoint that failed last for
      `failover_cooldown_secs`; it is never skipped. All failed: transient
      if any failure was transient. A request error from a later endpoint
      after a transient failure is transient too (no tools dropped, no
      permanent failure on a fallback's verdict).
    - Keys (`EndpointKey`): the primary and entries on the provider's own
      `base_url` send the provider's key; an entry with its own `base_url`
      sends none unless it sets `api_key_env` (a provider key never goes to
      another host unasked; `check-config` warns).
    - Each failed endpoint is audited (`llm_failover`), the answering one
      is in the response audit (`endpoint`), counted in
      `ringmaster_llm_endpoint_requests_total{profile,endpoint,outcome}`
      (names, never URLs). Keys: per-entry `api_key_env` read by
      `config::endpoint_keys` into `Secrets::endpoint_keys` (redacting
      `Debug`); a missing one is a warning, never a refusal to start, and
      the clients hold keys as sensitive headers like any other.
    - Tests: `src/llm/failover.rs`, the failover tests in `src/config.rs`,
      the `failover_*` tests at the end of `tests/pipeline.rs`.

Other behaviour to keep: `GET /confirm/*` never changes state; confirmation
tokens are 256-bit, stored hashed (`hash_token`), single use, and expire after
`confirmation_ttl_secs` (no answer counts as deny). Jobs older than
`job_max_age_secs` are not started. Tool calls are at-least-once.

## Testing conventions

- Mock every external API with `wiremock`. Never call a real provider: there
  are no API keys in CI or locally.
- End-to-end tests go in `tests/pipeline.rs`. Use `harness(turns, whisper_text)`
  or `harness_with(turns, whisper_text, |home| servers)`; `harness_config`
  takes a whole config and `config_with(llm)` swaps the `[claude]` section for
  another provider. The live MCP server is a real rmcp server (`start_mcp`,
  server name `home`).
- Approval judge requests (any provider) are answered by `h.judge`, a
  `JudgeScript` mounted first on the same server and matched on the judge
  prompt: add replies with `judge_rule(&h, needle, reply)` (first rule whose
  needle is in the body; `judge_says`/`judge_text` build Anthropic replies)
  and read requests with `judge_seen(&h)`, so concurrent judge calls get the
  right answer whatever their order. `judge_config` builds a judge-mode
  config.
- Script model replies with `ScriptedClaude` (one mock for every provider's
  path) using `tool_use_turn`/`final_turn` (Anthropic), `chat_tool_turn`/
  `chat_final` (OpenAI-style) or `ollama_tool_turn`/`ollama_final`. Script an
  API error with `{"__status": 400, "__body": {...}}`. Inspect request bodies
  via `claude_seen` and paths/headers via `meta(&h)`.
- Drive the flow with `signed_request`, `send`, `tick` and `run_command`.
  `tick` processes every job due when it starts (concurrently, up to
  `worker_concurrency`) and waits for all of them; retries scheduled during
  the tick wait for the next one. Script order is per request, so tests that
  depend on which job gets which turn set `worker_concurrency = 1`
  (`config_agent`), or match on the request body
  (`hang_requests_containing`). `queue_command` queues a job with a phone
  transcription; `harness_full` wraps the tool backend (see
  `PanickingTools`).
- Briefs: `tick` does not fire briefs; call `h.worker.fire_briefs(t)` and
  then `tick`. `brief_slot(ago)` gives the local time and weekday of a brief
  that has just been due, `brief_harness` adds a fake "info" MCP server with
  `readOnlyHint` annotations.
- Health and alerts: the harness has `health` and a `watchdog` that sends
  to the same recorder. Call `h.watchdog.check(t)` with an explicit time
  (move heartbeats with `h.health.beat_worker`) instead of sleeping; read
  alerts with `alerts(&h)`, gauges with `gauges(&h)` (a local Prometheus
  recorder, so parallel tests do not share values) and `/healthz` with
  `healthz(&h)`. `harness_decoder` swaps in a misbehaving decoder;
  `set_read_only` makes the database file read-only.
- **wiremock pooling gotcha:** a dropped `MockServer` goes back to a pool and
  is handed to tests running at the same time, so it is not "unreachable".
  For a dead endpoint, bind `std::net::TcpListener` to `127.0.0.1:0`, take
  the port and drop the listener, as `dead_server()` in `tests/pipeline.rs`
  and `unreachable_server_is_transient` in `src/stt.rs` do.
- Relays: `relay_harness(relay_extra, agent, extra)` starts a `FakeSlack`
  (a stateful wiremock responder: `posts`, `reads`, `reply`, `fail_next`)
  and a relay profile `assistant` chosen by "sage" on the command gesture;
  the harness gives every relay the invented `SLACK_TOKEN`. Drive looks
  with `look(h, id)` (makes the job due, ticks) and end a watch with
  `watch_over`. A fresh reply needs two looks (settling).
- Unit tests live next to the code in `#[cfg(test)] mod tests`.
- New behaviour needs a test that fails without the change.

## Docs to update with any user-visible change

- README: the configuration reference table, the secrets table, provider
  notes, endpoints, metrics and audit kinds as relevant.
- `config.example.toml`: commented examples of new keys. It must still pass
  `check-config`.
- `deploy/docker-compose.example.yml`: new environment variables, secrets,
  volumes or services.
- `docs/mac-transcription.md` for anything about the whisper-server contract,
  `docs/mac-shieldstral.md` for the classifier server contract.
- `docs/model-evaluation.md` for anything about `ringmaster eval`, its
  fixtures or its report.

## Contributing and releases

- Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`, ...). PR titles
  become the squash commit, so they must follow the convention too.
- `main` is protected: squash merges only, required checks Format, Clippy,
  Test, Cargo deny, Docker build and Pre-commit. Branch, open a PR, wait for
  green.
- release-please (`.github/workflows/release.yml`, `release-please-config.json`)
  keeps a release PR open. Merging it tags `vX.Y.Z`, creates the GitHub release
  and pushes `ghcr.io/lazzurs/ringmaster:X.Y.Z`, `X.Y` and `latest` for
  linux/amd64 and linux/arm64 with SBOM and provenance.
- Release PR CI: without a `RELEASE_PLEASE_TOKEN` secret, release-please
  opens its PR with `GITHUB_TOKEN`, which starts no workflows. The "Run CI on
  the release PR" step dispatches `ci.yml` on the release branch, but those
  `workflow_dispatch` runs are not linked to the PR and do not satisfy branch
  protection. A human closing and reopening the release PR triggers the
  normal `pull_request` CI. Adding `RELEASE_PLEASE_TOKEN` (fine-grained PAT or
  GitHub App token with contents + pull-requests write) fixes it for good.
- Before 1.0 (`bump-minor-pre-major`, `bump-patch-for-minor-pre-major`), `feat`
  bumps the patch version and breaking changes bump the minor.
- Do not edit `CHANGELOG.md` or `.release-please-manifest.json` by hand.
- Do not add dependencies lightly. Each one must pass `cargo deny` (licences,
  advisories, bans, sources); the licence allow list in `deny.toml` is
  limited to GPL-3.0-compatible licences. The runtime image is distroless
  (glibc, no shell), so a dependency that needs other shared libraries at run
  time will not work there; C code must build under the `Dockerfile`'s
  cross-compiling builder.

## Licence

GPL-3.0-or-later (`LICENSE`, `Cargo.toml`). Copyright (C) 2026 Rob Lazzurs.

## Security notes

- The only public surface is `POST /webhook` and `/confirm/*`. In the
  reference deployment, the tunnel routes only `^/(webhook|confirm/.*)$`;
  `/metrics` and `/healthz` stay private. Do not add public routes without
  updating the deployment docs.
- The transcript is untrusted input; profiles and policies are the safety
  boundary, not the prompt.
- MCP servers stay on a private network; Ringmaster is the only MCP client and
  runs every tool call itself.
- The container runs as uid 65532 with a read-only root filesystem; `/data`
  is the only writable path.

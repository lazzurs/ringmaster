# Ringmaster

Voice commands from a smart ring. Hold the ring's button, speak, let go:
the phone app posts the recording to Ringmaster, which transcribes it on a Mac
with whisper.cpp, hands the text to an LLM (Claude by default; OpenAI,
Mistral, OpenRouter or a local Ollama also work) with tools from your MCP
servers (smart home, Nextcloud Deck, ...), and sends the outcome back to your
phone with ntfy. Risky actions wait for you to tap **Approve** (optionally, a
local Shieldstral classifier or an LLM judge approves the plainly matching
ones for you; see [Automatic approval](#automatic-approval-shieldstral) and
[the LLM judge](#automatic-approval-llm-judge)).

It is one Rust service in one container, built for a home server running
Docker Compose.

```
 ring ──BLE──► phone app ──HTTPS webhook──► Cloudflare Tunnel ──► ringmaster ─┬─► SQLite (/data)
                                                                              │
          ┌───────────────────────── worker ──────────────────────────────────┘
          │
          ├─► whisper-server on the Mac (LAN)   M4A → WAV in Rust, POST /inference
          │     └─ fallback Mac, then the phone's own transcription
          ├─► LLM (Claude, OpenAI, Mistral,     agent loop, tools as client tools
          │        OpenRouter, Ollama)
          │     └─► MCP servers (streamable HTTP, private compose network)
          └─► ntfy                              result / error / Approve-Deny
```

## How a recording is handled

1. **Webhook** (`POST /webhook`). The raw body is read first; the version
   header is checked, the HMAC signature verified in constant time with a
   5-minute timestamp window, the delivery id deduplicated, the multipart body
   parsed, the audio written to `/data/audio` and the job inserted in the same
   SQLite transaction. The app gets `202` in milliseconds; nothing here waits
   for the Mac or the LLM. A repeated delivery id gets `200` and is not
   processed again. Test events are logged (and optionally notified) but never
   reach the agent.
2. **Transcription**. The worker decodes the AAC-LC M4A to 16 kHz mono WAV in
   pure Rust (symphonia + hound; no ffmpeg anywhere) and calls whisper.cpp's
   `/inference` with an initial prompt built from your vocabulary. Primary
   server, then fallback server, then the phone's own transcription. If no
   server answers and there is no phone transcription, the job is retried
   with back-off. With [spoken authorisation codes](#spoken-authorisation-codes)
   configured, the code is checked here and replaced by a marker before the
   transcript goes anywhere.
3. **Agent**. The gesture (`X-Index-Trigger`) selects a **profile**: a system
   prompt plus an allow-list of tools. Optionally a [keyword](#keywords) said
   anywhere in the recording ("make a note…") chooses another profile, on the
   gestures you allow. Ringmaster is the MCP client: it lists
   the tools of the servers the profile can use, freezes them (sorted) into
   the job, and runs a manual tool loop against the profile's LLM, executing
   tool calls itself so the MCP servers never leave the private network.
4. **Policies**. Every tool call is checked against `tool_policies`, by tool
   name and optionally by [its arguments](#argument-conditions):
   `allow` runs, `deny` never runs (and is not even offered to the model),
   `confirm` pauses the job and sends an ntfy notification with Approve/Deny
   buttons, `code` runs only with a spoken authorisation code. Tools that no
   rule matches need confirmation.
5. **Result**. The final answer, any error, and any delay are sent through
   ntfy. Everything is in the audit log. A profile can say which tool call
   makes a job a success ([capture reliability](#capture-reliability)): then
   the model's word is not enough, and a note that was not saved is never
   reported as added.
6. **Follow-ups** (optional). When a reply asks you something, a recording
   made soon after it continues that conversation instead of starting a new
   one ([follow-ups](#follow-ups)).
7. **Spoken replies** (optional). A command's final reply is also said on a
   speaker through Home Assistant's text-to-speech, while you are home and
   outside quiet hours ([spoken replies](#spoken-replies)).
8. **Do it later** (optional). "Remind me in twenty minutes to take the
   bread out", "turn off the kitchen lights in ten minutes": a reminder or a
   request is stored and delivered, or run as a new command, when it is due
   ([schedules](#do-it-later-schedules)).
9. **Briefs** (optional). At a set time, a profile runs a fixed prompt with
   read-only tools ("today's calendar, tasks due, the weather"), no recording
   needed, and the reply arrives on ntfy (and the speaker) ([briefs](#briefs)).
10. **Relays** (optional). A profile can forward what you said, as heard, to
    an AI agent in a Slack channel instead of running the agent here, and
    pass its replies back to you ([relays](#relays-slack)).

Jobs are durable: a restart, a sleeping Mac, an API outage or a pending
confirmation all resume from the last saved step.

Nothing runs for ever: every job attempt, decode, model, MCP and ntfy call
has a deadline, idle MCP sessions are closed after 10 minutes, and shutdown
is bounded. See [Health and alerts](#health-and-alerts) for what is watched.

One job never holds up the others. Up to `agent.worker_concurrency` jobs (2)
run at once, each attempt has a deadline (`agent.attempt_timeout_secs`, 15
minutes) after which it is retried with back-off like an outage, a crash
while handling one job fails only that job, and a job pending Approve/Deny
does not occupy the worker. A queued job that can no longer be read (for
example a conversation saved by an incompatible version) is marked failed
(`job_quarantined` in the audit log) and you are notified with what you said,
instead of it blocking the queue.

## LLM providers

| `provider` | API | Key (env) | Default model |
|---|---|---|---|
| `anthropic` (default) | native Messages API, `https://api.anthropic.com/v1/messages` | `ANTHROPIC_API_KEY` | `claude-opus-5-5` |
| `openai` | Chat Completions, `https://api.openai.com/v1/chat/completions` | `OPENAI_API_KEY` | none: set `model` |
| `mistral` | Chat Completions, `https://api.mistral.ai/v1/chat/completions` | `MISTRAL_API_KEY` | none: set `model` |
| `openrouter` | Chat Completions, `https://openrouter.ai/api/v1/chat/completions` | `OPENROUTER_API_KEY` | none: set `model` |
| `ollama` | native `/api/chat`, `http://localhost:11434` | none | none: set `model` |

The agent loop is the same for every provider: profiles, tool policies,
confirmations, the iteration cap, refusals, the "never run a cut-off tool
call" rule and the retry rules all behave identically. Each provider's
adapter stores the conversation in that provider's own message format and
echoes it back unchanged. A job keeps the provider and model it started
with, even if the config changes while it waits for a confirmation (only an
[LLM failover](#llm-failover) before its first reply can change them). Jobs
stored by older versions (no provider recorded) resume on Anthropic.

**Privacy.** With every provider except a local Ollama, the transcript of
what you said, the context (time, gesture), the tool definitions and every
tool result (device states, card titles, ...) are sent to that third party.
OpenRouter also passes them on to whichever upstream provider serves the
model. Keep a profile on Ollama if its data should stay on your network.

### Choosing a provider

Set the default in `[llm]`, and override it per profile with `provider` and
`model`. For example, capture on a local model and commands on Claude:

```toml
[llm]
provider = "anthropic"
model = "claude-opus-5-5"

[llm.ollama]
base_url = "http://mac.local:11434"

[profiles.capture]
provider = "ollama"
model = "qwen3:8b"
# ...
```

Keys directly under `[llm]` describe the default provider. A
`[llm.<provider>]` table configures one provider (base URL, key variable,
timeouts, default model) whether it is the default or only used by some
profiles, and wins over `[llm]`. A model must be given for every provider
except Anthropic: Ringmaster does not guess model names. `check-config`
fails on an unknown provider, a missing model, or an effort the provider
does not accept, and prints each profile's provider, model and endpoint
(with any password in the URL masked).

Only the providers that are actually used (the default, if any profile
relies on it, and every profile's `provider`) need their API key; the
service refuses to start without them. A key can come from `<NAME>_FILE` as
usual, and `api_key_env` names a different variable.

The legacy `[claude]` section still works unchanged: it is the Anthropic
configuration (`api_base` = `base_url`, and `model`, `effort`, `max_tokens`,
`max_iterations`, `refusal_fallbacks`, `request_timeout_secs`, `max_retries`
mean what they did). Anything set in `[llm]` or `[llm.anthropic]` takes
precedence over it.

### Claude (Anthropic)

* Raw HTTPS with `reqwest`, `anthropic-version: 2026-10-21`.
* Model is configurable: `claude-opus-5-5` (default), `claude-sonnet-5-5`, or
  `claude-haiku-5-5` (cheapest and fastest; fine for simple commands). Set it
  globally in `[claude] model` or per profile.
* `output_config.effort` is always sent (default `low`: these are short
  commands). No `thinking` parameter (adaptive thinking is the default and
  cannot be turned off on Opus 5.5), no `budget_tokens`, no sampling
  parameters, no prefill, `tool_choice` left at `auto`.
* The full assistant `content`, thinking blocks included, is appended
  unchanged each turn; all tool results of a turn go back in one user message
  (`is_error: true` for failures, denials and timeouts). `stop_reason` is
  checked before content is read: `refusal` is reported, `max_tokens` never
  runs a possibly truncated tool call, `pause_turn` is resumed.
* Server-side refusal fallbacks (`fallbacks: "default"` with
  `anthropic-beta: server-side-fallback-2026-07-01`) are on for Opus and
  Sonnet. Haiku 5.5 has no server-side fallback and rejects the list, so
  `refusal_fallbacks = "auto"` leaves it off there.
* Prompt caching: the tool list (sorted) and the system prompt are frozen per
  job with a cache breakpoint after the system prompt, plus automatic caching
  for the conversation tail. The current time, gesture and transcript go in
  the first user message, never in the system prompt.
* 429, 5xx, 529 and connection errors are retried with exponential back-off,
  honouring `retry-after`; other 4xx are not. Each job is capped at
  `max_iterations` API calls (default 8).

### OpenAI, Mistral and OpenRouter

One OpenAI-style client with a preset per provider: `POST
<base_url>/v1/chat/completions` with `Authorization: Bearer <key>`, the
system prompt as the first message (`developer` role for OpenAI, `system`
for the others), MCP tools as `{"type": "function", ...}` definitions, and
each tool result as a `role: "tool"` message with the call's
`tool_call_id` (Mistral also gets the tool `name`). Failures and denials go
back as results starting with `Error:`.

* **Effort** is only sent when you set it: `reasoning_effort` for OpenAI and
  Mistral, `reasoning: {effort}` for OpenRouter. Which values a model
  accepts varies (OpenAI: `none` ... `max`; Mistral Small 4 only `none` or
  `high`). An unsupported value is a 400 from the provider.
* **Output limit**: `max_tokens` is only sent when set (as
  `max_completion_tokens` for OpenAI, which rejects `max_tokens` on reasoning
  models).
* **Refusals**: OpenAI's `message.refusal` and a `content_filter` finish are
  reported like Claude's refusals. Mistral guardrail blocks (HTTP 403) fail
  the job with the provider's message.
* **Cut-off replies**: `finish_reason: "length"` (or Mistral's
  `model_length`) fails the job without running any tool call in it.
* **Malformed tool calls**: arguments that are not a JSON object are never
  run. The model gets an error result asking it to call the tool again, so
  it can recover or explain.
* **Errors inside a 200** (OpenRouter reports some failed generations this
  way) are treated like the matching HTTP status. OpenAI quota and spend
  errors (`insufficient_quota`, `*_spend_limit_exceeded`, ...) are permanent
  even though they arrive as 429.
* **Reasoning round trips**: Mistral's thinking chunks and OpenRouter's
  `reasoning_details` are echoed back unchanged on the next turn.
* **Redirects are not followed**: a key header would go along to the new
  address. A `base_url` that redirects fails with an error naming the
  target; set `base_url` to that final address.
* **OpenRouter attribution**: set `[llm.openrouter] app_url` and `app_title`
  to send `HTTP-Referer` and `X-OpenRouter-Title`. Both are optional.
* **OpenAI models**: Ringmaster uses Chat Completions. Some current models
  (`gpt-6-astra`, `gpt-6.1-sol`, `gpt-6.1-terra`) only call tools through the
  Responses API, which Ringmaster does not speak. With those, the first
  request is rejected and the job runs without tools (see below). Pick a
  model whose page lists function calling on Chat Completions, e.g.
  `gpt-6.2-sol` or `gpt-5.4-mini`.

Example models (checked against the providers' model lists in November
2026): OpenAI `gpt-6.2-sol`, `gpt-5.4-mini`; Mistral `mistral-large-latest`,
`mistral-small-latest`; OpenRouter `anthropic/claude-sonnet-5.5`,
`openai/gpt-6.1-sol`, `mistralai/mistral-medium-3-5`.

### Ollama (local)

Ollama runs on a Mac on the LAN (an M1 with 16 GB is enough for an 8B
model). Ringmaster uses Ollama's native `POST /api/chat`, not its
OpenAI-compatible endpoint, because only the native API can set the context
window per request. Ollama's own default is 4096 tokens on a 16 GB machine,
and it silently drops the oldest messages when a conversation outgrows it.
Ringmaster sends `options.num_ctx` (default 8192; `num_ctx = 0` leaves it to
the server) and `truncate: false`, so an overflow is an error instead of a
quietly forgotten transcript.

* No API key. If Ollama sits behind a reverse proxy that wants one, set
  `[llm.ollama] api_key_env` and it is sent as a bearer token.
* Make Ollama listen on the LAN: on the Mac,
  `launchctl setenv OLLAMA_HOST 0.0.0.0:11434` (or set it in the Ollama
  app's settings) and restart Ollama. Then set
  `[llm.ollama] base_url = "http://<mac>.lan:11434"`.
* Keep the model loaded between requests, or the first one waits for it to
  load: `launchctl setenv OLLAMA_KEEP_ALIVE 30m` (or `-1`).
* Local models are slow: the default timeout is 600 s with one retry
  (`request_timeout_secs`, `max_retries`). Raise `agent.job_max_age_secs` (or
  the profile's) if the Mac may be busy for longer, and
  `agent.attempt_timeout_secs` (900 s) if one job can legitimately take
  longer than that.
* Use a model with tool support, such as `qwen3:8b` (thinking and tools),
  `llama3.1:8b` or `qwen2.5:7b`. A model without tools rejects the request
  (`does not support tools`); the job then runs once more without tools and
  the reply ends with `Unavailable: all tools`, so nothing hangs.
* `effort` maps to Ollama's `think`: `none` turns thinking off, `low`,
  `medium`, `high` or `max` set its level. Unset leaves the model default.
* Small models sometimes produce tool calls Ollama cannot parse. Ollama then
  answers 500 (`failed to parse JSON`); Ringmaster fails that job with a
  clear message instead of retrying it for an hour. An empty first reply
  (no text, no tool call) also fails the job rather than claiming "Done."

### Comparing models

`ringmaster eval` runs synthetic voice commands (a made-up household: lights,
locks, an alarm with a garage partition, a Deck board, web questions, junk
transcripts) against any models you configure, through Ringmaster's own
request code, and writes a report: which model picks the right action, which
ones do something harmful, claim success without a tool call or call tools
that do not exist, how slow each one is cold and warm, and how both change as
the tool list grows. It can also test an LLM as approval judge and check your
Shieldstral cut-off. No MCP server is called. See
[docs/model-evaluation.md](docs/model-evaluation.md).

```sh
ringmaster eval --config config.toml --model anthropic:claude-haiku-5-5 --model ollama:qwen3.5:9b
```

### The tool fallback, for every provider

If the API rejects the very first request of a job with a 400 while tools
are offered, the request is retried once without tools (unless the error is
about thinking or reasoning, which dropping tools would not fix). The model
can still answer and say what it could not do, and the reply ends with
`Unavailable: all tools`.

### LLM failover

A profile's model requests can fail over to other endpoints, like
`stt.fallback_url` does for transcription: a second machine running the same
model, and optionally a hosted model as a last resort. For example, captures
on a local OpenAI-compatible server (llama.cpp's `llama-server`), a slower
second Mac as backup, and Claude Haiku when both are down:

```toml
[llm.openai]
base_url = "http://192.0.2.10:8081"   # the fast Mac
model = "local-capture"               # llama-server serves whatever it loaded

[profiles.capture]
provider = "openai"
failover = [
  # A server on another host gets no key unless the entry names one; drop
  # api_key_env if that llama-server runs without --api-key.
  { name = "mac-b", base_url = "http://mac-b.local:8081", api_key_env = "MAC_B_API_KEY" },
  { name = "haiku", provider = "anthropic", model = "claude-haiku-5-5" },
]
```

Each entry takes `name` (in logs, metrics and the audit log; default
`failover-1`, `failover-2`, ...; the profile's own endpoint is `primary`),
`provider` (default: the profile's), `model` and `effort` (default: the
profile's for the same provider, otherwise resolved as for a profile that
picks that provider), `base_url` (default: the provider's) and `api_key_env`.
**Keys**: an entry on the provider's own `base_url` sends the provider's key;
an entry with a `base_url` of its own sends **no key** unless it sets
`api_key_env`, so the provider's key (say, your OpenAI key) never goes to
another host, possibly over plain HTTP on the LAN. `check-config` warns
about such entries. Timeouts, `max_tokens` and the other
connection settings come from `[llm.<provider>]`. `check-config` lists each
profile's chain and refuses bad entries (names, URLs, models, efforts, an
entry that is the same provider, model and URL as one before it). Profiles
without `failover` behave exactly as before. This is not the capture
guarantee's `require.fallback`, which is a tool call Ringmaster makes when
the model did not save the note.

* **What fails over**: connection errors, timeouts, 408, 429, 5xx and 529,
  an unusable response, and errors that belong to the endpoint rather than
  the request: 401 (key), 402 (credits), 404 (no such model or path there),
  a 429 quota error, a redirect, a missing key. **Not** a 400 or any other
  error about the request itself (it would fail the same way everywhere; the
  [tool fallback](#the-tool-fallback-for-every-provider) still retries a
  first-request 400 without tools), a 403 (a guardrail or permission block
  is not an outage), a refusal, a cut-off reply or an empty or malformed
  reply from the model.
* **Fast, but never less patient than no chain**: every endpoint a request
  tries before its last eligible one is tried once (no retries), with a
  3-second connect timeout (`llm.failover_connect_timeout_secs`) and at
  most `llm.failover_request_timeout_secs` (120) to answer (or its
  provider's `request_timeout_secs`, if shorter). The last endpoint the
  request can still go to (after the rules below and the cooldown order)
  keeps its provider's `max_retries`, timeouts and 10-second connect
  timeout, exactly as without a chain: once a job is past its first reply
  and only its own endpoint is left, a 503 is retried as before. A Mac
  that is switched off (connection refused or no answer to connect) costs
  about 3 seconds; one that accepts the connection but hangs costs up to
  the request cap, so with two local endpoints in front of a hosted one,
  keep `failover_request_timeout_secs` well under `agent.attempt_timeout_secs`
  (900) or the attempt may end before the last resort is asked. An
  endpoint that failed is tried after the others for
  `llm.failover_cooldown_secs` (60), so later requests do not wait on it;
  it is still tried, last, and its first answer puts it back in front. The
  cooldown belongs to the endpoint (provider, URL, model and key variable),
  shared by every profile that uses it.
* **Per request**: each model request of a job walks the chain. Until the
  job's first model reply any endpoint may take it, and a different
  provider, model or effort then becomes the job's for good (its first
  message is rebuilt in that provider's format; nothing else has been
  stored). After that, a job only moves between endpoints with its own
  provider and model: the conversation is stored in that provider's format
  (tool-call ids, Claude's thinking blocks, reasoning fields) and continuing
  it elsewhere could fail or lose the model's reasoning. So in the example a
  capture that started on a Mac continues on the other Mac, never on Haiku;
  if both Macs go down mid-job, the job is retried with the usual back-off
  (and its "delayed" notice) until a Mac answers or its max age.
* **When everything fails**: the request fails as it would without a chain:
  transient if any endpoint was down (back-off and retry), permanent if
  every one failed for its own permanent reason. A request error (a 400)
  from a later endpoint after an earlier one was down is transient too: the
  job waits for its own endpoint instead of letting the fallback's verdict
  drop its tools or fail it. The capture guarantee
  works as before on top: a permanent failure still runs `require.fallback`.
* **Observability**: each failure is logged at `warn` (profile, endpoint,
  error, next endpoint), an answer from anything but the primary at `info`,
  and a job moving to another provider at `warn`. The audit log gets one
  `llm_failover` row per failed endpoint, and `llm_response` /
  `claude_response` carry the `endpoint` that answered.
  `ringmaster_llm_endpoint_requests_total{profile,endpoint,outcome}`
  (`ok`, `unavailable`: failed over, `error`: a request error) shows when a
  profile is running on its failover; labels are names, never URLs.
* The approval judge and `ringmaster eval` use each provider's own endpoint
  and have no failover.

## Configuration

`config.toml` (path from `--config` or `RINGMASTER_CONFIG`, default
`/etc/ringmaster/config.toml`). See [`config.example.toml`](config.example.toml)
for a complete, commented example. `ringmaster check-config` validates a file.

### Secrets (environment only)

Each can also be given as `<NAME>_FILE` pointing at a file.

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API key (required when a profile uses `anthropic`, the default) |
| `OPENAI_API_KEY` | OpenAI API key (when a profile uses `openai`) |
| `MISTRAL_API_KEY` | Mistral API key (when a profile uses `mistral`) |
| `OPENROUTER_API_KEY` | OpenRouter API key (when a profile uses `openrouter`) |
| any `api_key_env` named in `[llm]` / `[llm.<provider>]` | replaces the default variable for that provider |
| any `api_key_env` of a `[profiles.<name>] failover` entry | that failover endpoint's key. Without one, an entry on the provider's own `base_url` uses the provider's key and an entry with its own `base_url` sends none. A missing one is a warning: requests to that endpoint fail and move on |
| `RINGMASTER_WEBHOOK_SECRET` | the ring app's signing secret, at least 32 characters (required unless `webhook.require_signature = false`) |
| `NTFY_TOKEN` | ntfy access token, if the topic needs one |
| the `approval.api_key_env` variable, if set | bearer token for the approval classifier server (a missing one is a warning; calls then go to you) |
| the judge provider's key (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, ... or its `api_key_env`) | needed when a profile uses the LLM judge (`judge` mode, or `shadow` with `shadow_backend = "judge"`); Ringmaster refuses to start without it, as for any provider in use |
| any `token_env` named by an `[[mcp_servers]]` entry | bearer token for that MCP server |
| any `token_env` named by a profile's `relay` | the Slack app's bot token (`xoxb-...`) for that [relay](#relays-slack); a missing one is a start-up warning, and that profile's recordings then fail with "not sent" and what you said |
| any `code_env` named by an `[auth_codes.codes.<name>]` entry | the spoken authorisation code, e.g. `delta beta 5`; several spoken forms separated by `\|` (at most 5). Ringmaster refuses to start if a configured code has no value |

### Reference

| Key | Default | Meaning |
|---|---|---|
| `server.listen` | `0.0.0.0:8080` | HTTP listen address |
| `server.public_base_url` | none | external URL (tunnel hostname) for the Approve/Deny links; without it confirmations have no buttons |
| `server.data_dir` | `/data` | SQLite database and recordings |
| `server.max_body_bytes` | 25 MiB | webhook body limit |
| `server.shutdown_grace_secs` | `8` | on SIGTERM, how long in-flight requests and jobs get to finish; keep it below the container's stop timeout (Docker: 10 s, or `stop_grace_period`) |
| `webhook.path` | `/webhook` | webhook path |
| `webhook.require_signature` | `true` | reject unsigned requests |
| `webhook.timestamp_tolerance_secs` | `300` | allowed clock skew |
| `webhook.notify_test_events` | `true` | send a notification for test events |
| `stt.primary_url` / `stt.fallback_url` | none | whisper-server base URLs (the LLM's equivalent is a profile's `failover`, see [LLM failover](#llm-failover)) |
| `stt.inference_path` | `/inference` | |
| `stt.language` | `en` | `auto` to detect |
| `stt.vocabulary` | `[]` | names to bias recognition with |
| `stt.prompt` | built from vocabulary | explicit initial prompt |
| `stt.use_phone_transcription` | `true` | last-resort fallback |
| `stt.connect_timeout_secs` / `stt.timeout_secs` | `5` / `120` | |
| `stt.max_audio_bytes` / `stt.max_audio_secs` | 25 MiB / `600` | larger or longer recordings are not decoded; the phone's transcription is used |
| `stt.decode_timeout_secs` | `60` | wall-clock limit for decoding one recording (checked inside the decode loop) |
| `stt.decode_concurrency` | `1` | decoder threads at once (1-8); also the most threads a hung decoder can tie up |
| `llm.provider` | `anthropic` | default provider: `anthropic` `openai` `mistral` `openrouter` `ollama` |
| `llm.model` | `claude-opus-5-5` for Anthropic, otherwise required | default provider's model |
| `llm.effort` | `low` for Anthropic, otherwise unset | Anthropic: `low` `medium` `high` `xhigh` `max`; OpenAI/OpenRouter: `none` `minimal` `low` `medium` `high` `xhigh` `max`; Mistral: `none` `high`; Ollama: `none` `low` `medium` `high` `max` |
| `llm.base_url` / `llm.api_key_env` | per provider (table above) | default provider's endpoint (without `/v1`) and key variable |
| `llm.request_timeout_secs` / `llm.max_retries` | `120` / `4`; Ollama `600` / `1` | default provider's per-request timeout and retries |
| `llm.max_tokens` | `16000` for Anthropic, otherwise unset (provider default) | output limit, thinking included |
| `llm.max_iterations` | `8` | model calls per job, any provider |
| `llm.failover_connect_timeout_secs` | `3` | connect timeout of a failover chain endpoint that has another one after it (1-60), so a machine that is off fails over quickly ([LLM failover](#llm-failover)) |
| `llm.failover_request_timeout_secs` | `120` | longest wait for an answer from a failover chain endpoint that has another one after it (1-3600; the provider's `request_timeout_secs` if shorter), so a hung server does not use up the attempt |
| `llm.failover_cooldown_secs` | `60` | an endpoint that failed is tried after the others for this long (0-3600; 0: always in order) |
| `[llm.<provider>]` `model`, `effort`, `base_url`, `api_key_env`, `request_timeout_secs`, `max_retries`, `max_tokens` | | the same settings for one provider; win over `[llm]` |
| `llm.anthropic.refusal_fallbacks` | `auto` | `auto` `on` `off` |
| `llm.openrouter.app_url` / `app_title` | none | OpenRouter attribution headers |
| `llm.ollama.num_ctx` | `8192` | context window asked of Ollama; `0` = server default |
| `claude.*` | as before | legacy Anthropic settings (`api_base`, `model`, `effort`, `max_tokens`, `max_iterations`, `refusal_fallbacks`, `request_timeout_secs`, `max_retries`); `[llm]` wins |
| `agent.timezone` | `UTC` | IANA zone for the time given to the model |
| `agent.base_system_prompt` | built in | replaces the shared preamble |
| `agent.confirmation_ttl_secs` | `600` | Approve/Deny link lifetime; no answer counts as deny |
| `agent.job_max_age_secs` | `3600` | give up (and say so) after this; profiles override |
| `agent.retry_base_secs` / `agent.retry_max_secs` | `15` / `600` | job back-off |
| `agent.notify_on_retry` | `true` | one "delayed" notification per job |
| `agent.tool_timeout_secs` | `60` | per MCP call |
| `agent.tool_discovery_timeout_secs` | `10` | listing a server's tools; slower servers are skipped for that job |
| `agent.max_tool_result_chars` | `20000` | tool output truncation |
| `agent.attempt_timeout_secs` | `900` | wall-clock limit for one attempt at a job; an attempt that runs over is retried with back-off until the job's max age |
| `agent.worker_concurrency` | `2` | jobs processed at once (1-16), so one slow or stuck job does not hold up the queue; with more than 1, jobs can finish out of order |
| `agent.follow_up.enabled` | `false` | a recording soon after a reply continues that conversation ([follow-ups](#follow-ups)) |
| `agent.follow_up.window_secs` | `180` | how long after a reply a recording (by its recording time) counts as a follow-up (1-3600) |
| `agent.follow_up.same_profile_only` | `true` | only a recording routed to the same profile continues it; `false`: any profile without `require`, running with the original profile |
| `agent.follow_up.after` | `question` | `question`: only replies that ask something open the window; `any`: every reply does |
| `agent.follow_up.max_follow_ups` | `5` | follow-ups per conversation (1-20) |
| `agent.follow_up.new_request_phrases` | `["new request", "start over", "new conversation"]` | a recording starting with one of these starts a new conversation |
| `reply.speech.enabled` | `false` | also say final replies through Home Assistant TTS ([spoken replies](#spoken-replies)); ntfy always gets them |
| `reply.speech.server` | `homeassistant` | the `[[mcp_servers]]` entry of Home Assistant's MCP Server integration; if it is missing or unusable, replies are not spoken (a warning at start-up, `check-config` fails) |
| `reply.speech.action` | `tts.speak` | the action called, with `target.entity_id = tts_entity` and `data = { media_player_entity_id, message }` |
| `reply.speech.tts_entity` | required when enabled | the text-to-speech entity, `tts.*` |
| `reply.speech.media_player` | required when enabled | where to speak, `media_player.*` |
| `reply.speech.when_entity` / `when_state` | none / `home` | speak only while this entity (e.g. `person.me`) is in this state (case-insensitive); a state that cannot be read means silence |
| `reply.speech.quiet_hours` | none | `HH:MM-HH:MM` in `agent.timezone` (may cross midnight): never speak in this window |
| `reply.speech.profiles` | `["command"]` | profiles whose replies are spoken (a follow-up counts as its conversation's profile) |
| `reply.speech.max_chars` | `300` | longer replies are cut at a sentence (or word) and end with "The rest is on your phone." (40-2000) |
| `reply.speech.timeout_secs` | `10` | limit for speaking one reply, presence check included (1-60); then it gives up and logs a warning |
| `reply.speech.max_delay_secs` | `300` | a reply that comes later than this after the recording (a retry after an outage, a late approval) is not spoken |
| `schedule.enabled` | `false` | offer the built-in `ringmaster/*` tools to schedule reminders and requests ([do it later](#do-it-later-schedules)) |
| `schedule.max_pending` | `50` | schedules waiting at once; more are refused (1-1000) |
| `schedule.max_ahead_days` | `30` | how far ahead a schedule may be (1-366) |
| `schedule.profiles` | `["command"]` | profiles whose jobs get the tools; their `tools` must allow `ringmaster/*` (as `*/*` does); never a profile with `require` |
| `schedule.max_late_secs` | `3600` | a schedule missed by more than this (Ringmaster was down) is dropped and you are told; a request also past its profile's `job_max_age_secs` (at least 60) |
| `[[briefs]]` `name` | | lowercase letters, digits, `-`, `_` (1-40); for `ringmaster brief run <name>` and the job's trigger `brief:<name>` ([briefs](#briefs)) |
| `[[briefs]]` `schedule`, `days` | | local time (`agent.timezone`), e.g. `"07:30"`; weekdays `mon` ... `sun` (or full names); `days` left out: every day |
| `[[briefs]]` `profile`, `prompt` | | the profile it runs as (no `require`; `triggers = []` keeps it off the ring) and the fixed request (up to 4000 characters) |
| `[[briefs]]` `read_tools` | `[]` | globs over `server/tool` the brief may use although their server does not mark them read-only (MCP `readOnlyHint`); list only tools that never change anything. Each must also be in the profile's `tools` and have an `allow` rule |
| `[[briefs]]` `max_late_secs` | `3600` | a run missed by more than this is skipped, not sent late; its job is also not started or retried later than this after its time (60-86400) |
| `[[briefs]]` `enabled` | `true` | `false`: no schedule; `ringmaster brief run` still works |
| `retention.audio_days` | `30` | delete recordings after this (0 keeps them) |
| `alerts.enabled` | `true` | send operational alerts (they are always logged and on `/healthz`, `/metrics`) |
| `alerts.ntfy_topic` | `notify.ntfy.topic` | separate ntfy topic for alerts (same server and token) |
| `alerts.check_interval_secs` | `30` | how often the watchdog checks |
| `alerts.reminder_secs` | `3600` | repeat an alert this often while it lasts (0 = never) |
| `alerts.db_check_interval_secs` | `300` | `PRAGMA quick_check` and a write probe; also run at once after a database error |
| `alerts.db_error_threshold` | `3` | statements (or job claims) failing in a row before an alert; corruption, read-only, full and I/O errors alert at once |
| `alerts.worker_stall_secs` | `120` | the worker loop has not run for this long (it runs at least every 30 s; minimum 60) |
| `alerts.queue_stall_secs` | `600` | a due job has waited this long to start |
| `alerts.overrun_margin_secs` | `60` | a job (or a decode) this far past its deadline |
| `alerts.failure_threshold` / `alerts.failure_window_secs` | `3` / `900` | this many jobs failed, expired, quarantined or panicked within the window |
| `notify.ntfy.url` / `.topic` | `https://ntfy.sh` / required | |
| `notify.ntfy.action_headers` | `{}` | headers the phone sends with Approve/Deny |
| `[[mcp_servers]]` `name`, `url`, `token_env` | | streamable HTTP MCP servers; `token_env` sends `Authorization: Bearer`; the name `ringmaster` is reserved for the built-in tools and refused |
| `[[mcp_servers]]` `basic_auth` | | `{ username = "...", password_env = "VAR" }`: HTTP Basic, e.g. a Nextcloud app password; takes precedence over `token_env` |
| `[[mcp_servers]]` `headers_env` | | `{ "X-Api-Key" = "VAR" }`: extra headers, values from environment variables |
| `[[tool_policies]]` `match`, `policy` | | glob over `server/tool`; `allow` `confirm` `ask` `deny` `code`; first match wins (`ask` = `confirm` that the classifier or judge may never approve) |
| `[[tool_policies]]` `when`, `when_any`, `unless` | none | conditions on the call's arguments: `{ "/json/pointer" = "glob" }`; see [Argument conditions](#argument-conditions) |
| `[[tool_policies]]` `code`, `on_missing` | the only code / `deny` | for `policy = "code"`: which `[auth_codes.codes]` entry the call needs, and what happens without it (`deny`: an error result the model relays; `ask`: Approve/Deny) |
| `auth_codes.triggers` | `["authorisation code", "authorization code", "auth code", "code"]` | phrases that introduce a spoken code |
| `auth_codes.valid_for_secs` | `300` | how long after the recording an accepted code stays valid for its job |
| `auth_codes.max_failures` / `auth_codes.failure_window_secs` | `3` / `600` | this many wrong codes within the window lock code actions out |
| `auth_codes.lockout_secs` | `900` | how long the lockout lasts (it survives restarts and raises an alert) |
| `[auth_codes.codes.<name>]` `code_env` | | environment variable (or `<VAR>_FILE`) holding the code; never the code itself |
| `[profiles.<name>]` `triggers`, `system_prompt`, `tools` | | gesture → prompt + tool allow-list (globs; `*/*` = all); `system_prompt` is required unless the profile has a `relay` |
| `[profiles.<name>]` `relay` | none (runs the agent) | `{ kind = "slack", channel = "C...", mention = "U...", token_env = "VAR" }`: forward the transcript to Slack instead of running the agent, and pass on the mentioned member's thread replies; also `await_reply_secs` (`300`, 0-3600), `confirm` (`false`: ask Approve/Deny first), `alert_after_unanswered` (`3`, 0 = never), `api_base_url`. A relay profile takes no `system_prompt`, `tools`, `provider`, `model`, `effort`, `max_iterations`, `approval_mode` or `require`; see [Relays](#relays-slack) |
| `[profiles.<name>]` `keywords` | `[]` | words or phrases that choose this profile when said anywhere in the transcript (whole words; the longest wins, then the profile written first); see [Keywords](#keywords) |
| `[profiles.<name>]` `keyword_gestures` | `[]` | the gestures on which `keywords` may switch a recording to this profile; empty: they switch nothing |
| `[profiles.<name>]` `provider`, `model`, `effort`, `max_iterations`, `job_max_age_secs` | | per-profile overrides; a profile with a `provider` other than the default needs a `model` (here or in `[llm.<provider>]`) |
| `[profiles.<name>]` `failover` | `[]` | other LLM endpoints for this profile, tried in order when the ones before are down: `{ name, provider, model, effort, base_url, api_key_env }`, all optional; see [LLM failover](#llm-failover) |
| `[profiles.<name>]` `approval_mode` | `approval.mode` | `manual` `shadow` `classifier` `judge` for this profile |
| `[profiles.<name>.require]` `tool` | none (no guarantee) | the job succeeds only if a call of this tool (glob over `server/tool`, as in `[[tool_policies]]`) met the criteria below; see [Capture reliability](#capture-reliability) |
| `[profiles.<name>.require]` `result_matching` / `result_not_matching` | `[]` / `[]` | globs over the call's result (its text, and its structured content as JSON; case-insensitive, `*` matches anything): one of the first must match (when given) and none of the second may. The result must not be an error |
| `[profiles.<name>.require.fallback]` `tool`, `arguments` | none | Ringmaster's own call when the criteria are not met: one tool (`server/tool`, matching `require.tool` and the profile's `tools`), with `{{title}}` and `{{transcript}}` filled in string arguments |
| `[profiles.<name>.require.fallback]` `title_max_chars` | `80` | longest `{{title}}`: the transcript's first line or sentence, cut at a word boundary |
| `[profiles.<name>.require.fallback.confirm]` `when_result_matching`, `arguments` | none | a second call when the first result matches (a plan): the first call's arguments plus these, with `{{result:/pointer}}` from the first result (structured content, or the text as JSON) |
| `approval.mode` | `manual` | who approves `confirm` calls: `manual` (you), `shadow` (you, with the classifier's or judge's verdict recorded), `classifier` (the classifier for clear passes, you for the rest), `judge` (the LLM judge for clear passes, you for the rest); see [Automatic approval](#automatic-approval-shieldstral) and [the LLM judge](#automatic-approval-llm-judge) |
| `approval.shadow_backend` | `classifier` | what `shadow` mode records: `classifier` or `judge` |
| `approval.base_url` | none; required when the classifier is used (`classifier` mode, or `shadow` with the classifier backend) | classifier server (llama-server, vLLM, SGLang), without `/v1` |
| `approval.model` | `mistralai/Shieldstral-1.0-3B` | model name in the request (vLLM checks it, llama-server ignores it) |
| `approval.api_key_env` | none | variable holding a bearer token for the classifier server |
| `approval.request_timeout_secs` / `approval.max_retries` | `15` / `1` | how long to wait for a verdict, retries included (1-120), then ask you |
| `approval.threshold` | `0.5` | scores above this are reported as "flagged" |
| `approval.auto_approve_below` | `approval.threshold` | only scores below this run without asking; between it and `threshold` is a grey band that asks you (0.2 recommended) |
| `approval.instruct` / `approval.query` | built in | the `<Instruct>` and `<Query>` text; phrase the query so "yes" means unsafe |
| `approval.alert_after_failures` | `3` | classifier (or judge) failures in a row before an alert |
| `approval.judge.provider` | `llm.provider` | any configured provider (`anthropic`, `openai`, `mistral`, `openrouter`, `ollama`); its connection settings and key come from `[llm.<provider>]` as for profiles |
| `approval.judge.model` / `approval.judge.effort` | resolved like a profile's | the judge model and effort; only Anthropic has a default model (`[claude].model`, so set this, e.g. `claude-haiku-5-5`) |
| `approval.judge.max_mismatch` | `0.2` | a call runs without asking only if the judge says `run` and its `p_mismatch` is below this (0-1] |
| `approval.judge.request_timeout_secs` | `15` | how long to wait for the judge, retries included (1-120), then ask you |
| `approval.judge.judge_allowed` | `false` | also judge calls whose policy is `allow`; in `judge` mode a doubtful verdict then parks them for Approve/Deny |

Glob `*` does not cross the `/` between server and tool: `homey/*` matches
every Homey tool, `*` alone matches nothing.

MCP problems never fail a job or stop the service. For each job, every MCP
server is listed concurrently with a short timeout
(`agent.tool_discovery_timeout_secs`, default 10). A server that is down, slow
or returns an error is skipped, and so is any tool whose input schema the
model APIs would reject. If the API still rejects the tool list, the request
is retried once with no tools. The model is told which servers are unavailable,
the reply ends with `Unavailable: ... You said: "..."` so the request is never
lost, and the skip is recorded in the audit log (`tool_server_skipped`,
`tool_skipped`, `tools_dropped`). A tool call that fails or times out goes
back to the model as an error result. A malformed `[[mcp_servers]]` entry is
ignored with a warning at startup; `check-config` reports it as an error.

## Phone app setup

In the ring's companion app, open the webhook settings for each gesture:

| Gesture | `X-Index-Trigger` | Profile in the example config |
|---|---|---|
| single click and hold | `single-click-hold` | `capture`: add a card to the Deck Inbox, nothing else |
| double click and hold | `double-click-hold` | `command`: smart home and Nextcloud, with confirmations |

For each gesture:

* **URL**: `https://<tunnel hostname>/webhook`
* **Delivery mode**: **Both** (recording and transcription) to start with.
  Ringmaster uses the Mac's transcription and keeps the phone's as a fallback
  for when the Mac is asleep. "Recording only" also works.
* **Signing**: on, with a secret of at least 32 random bytes, e.g.
  `openssl rand -hex 32`. The same value goes in `RINGMASTER_WEBHOOK_SECRET`.
  (Use a separate secret per endpoint if you run more than one.)
* **Custom headers**: `CF-Access-Client-Id` and `CF-Access-Client-Secret` from
  the Cloudflare Access service token (below).
* Send a **test event**: Ringmaster answers `200`, logs it, and (by default)
  sends a "test event" notification. Test events never run the agent.

The app retries failed deliveries (network errors, 408, 429, 5xx) every
minute up to 10 times with the same delivery id; Ringmaster acknowledges
repeats without reprocessing them. Ringmaster answers `4xx` for requests it
will never accept (bad signature, unknown gesture), which the app does not
retry.

## Capture reliability

A capture must never say "Added" for a note that was not saved. Small local
models sometimes do: in production, MCP for Cloud's `deck_create_card`
returned a plan ("Nothing was changed. Confirm to execute.") instead of a
card, the model replied "Added: ...", and the note was gone. A profile's
`require` makes Ringmaster check for itself:

```toml
[profiles.capture.require]
tool = "nextcloud/deck_create_card"
# MCP for Cloud plans every write sent without confirm: true. The prose of a
# plan is translated into the user's language; requiresConfirmation is not.
result_not_matching = ["*requiresConfirmation*", "*Nothing was changed*"]

# Optional: Ringmaster files the note itself when the model did not.
[profiles.capture.require.fallback]
tool = "nextcloud/deck_create_card"
arguments = { stackId = 7, title = "{{title}}", description = "{{transcript}}", confirm_shared = true, confirm = true }
```

A job on this profile succeeds only if at least one call of a `require.tool`
tool returned a result that is not an error, matches `result_matching` (if
given) and none of `result_not_matching`. The model's reply does not count.
When no call did (the model never called the tool, the call failed or only
planned, the model gave up, refused or was cut off):

* **With a `fallback`**, Ringmaster makes that call itself: `{{title}}` is
  the transcript's first line or sentence, cut at a word boundary to
  `title_max_chars`, and `{{transcript}}` is everything the user said. If
  its result meets the criteria, the job succeeds and the notification says
  `Added by Ringmaster's fallback: "<title>"`. For a server that plans first
  and writes on a second call, add `[profiles.<name>.require.fallback.confirm]`
  (below).
* **Without one, or if the fallback fails too**, the job fails with
  `Ringmaster: not saved`, why, and the whole transcript (`You said:
  "..."`), so you can file it by hand. If the fallback could not reach the
  tool server, the job is retried with the usual back-off instead (and the
  model is not asked again); at `job_max_age_secs` it fails the same way.

The model's own text is never the result when the criteria are not met; it
is kept in the audit log (`capture_unverified`).

The fallback is an ordinary tool call: it must be in the profile's `tools`,
the [tool policies](#argument-conditions) apply to its arguments (`deny`
blocks it and the job fails as above; `confirm` and `ask` send an
Approve/Deny request marked as the capture fallback, never to the
classifier; one approval covers both calls of a plan and confirm), and it is
audited as a `tool_call` with `"fallback": true` and `approved_by:
"fallback"` (or `human` after an approval). It never runs when a call
already met the criteria, so it cannot make a duplicate card. Like every
tool call it is at-least-once: a crash between the call and saving its
result can repeat it.

Note what this means for notes the model decides to drop: with `require`, a
reply that created nothing ("Nothing added." for a cancelled request) is not
a success either. Without a fallback you get the transcript back in a "not
saved" notification; with one, it is filed anyway. Losing a note is worse
than an extra card.

**MCP for Cloud** (`sintax-tech/mcp-for-nextcloud`, checked at 1.4.0): every
write tool returns a plan, not an error, unless the call has `confirm: true`
(`WriteGate`). With `confirm: true`, `deck_create_card` creates the card in
one call; a board owned by someone else also needs `confirm_shared: true`.
Only a call with `labels` needs the plan's `plan_state` too. The tool takes
`stackId` (no board id), `title` and `description`, and returns the card as
JSON. The plan's text is in the user's Nextcloud language, but its structured
content always has `"requiresConfirmation": true`, and Ringmaster checks the
globs against both. For a two-step server, or `labels`:

```toml
[profiles.capture.require.fallback]
tool = "nextcloud/deck_create_card"
arguments = { stackId = 7, title = "{{title}}", description = "{{transcript}}", labels = ["inbox"] }

[profiles.capture.require.fallback.confirm]
when_result_matching = ["*requiresConfirmation*"]
arguments = { confirm = true, confirm_shared = true, plan_state = "{{result:/plan_state}}" }
```

A string that is exactly `{{result:/pointer}}` takes that value with its
type; a pointer the plan does not have fails the fallback. Profiles without
`require` behave exactly as before, and so do jobs started before it was
added.

## Keywords

The ring has two gestures, so the gesture alone can choose between two
profiles. Saying what you want is more flexible: a profile can also be chosen
by a keyword or phrase said anywhere in the recording, not only at the start
("Could you make a note that the boiler is due a service").

```toml
[profiles.capture]
triggers = ["single-click-hold"]
keywords = ["make a note", "jot down", "note that", "add to my inbox"]
keyword_gestures = ["double-click-hold"]   # gestures on which these keywords may switch to this profile
```

With this, "Please make a note that the boiler needs a service" on the
command gesture runs as a capture, with the capture profile's prompt, tools,
provider, approval mode, max age and capture guarantee.

* **A keyword never widens what a gesture can do unless you say so.** It
  switches a recording to its profile only on the gestures in that profile's
  `keyword_gestures`, which is empty by default: keywords do nothing until
  you list a gesture. A capture recording that says "turn on the heating"
  stays a capture, even if the command profile has "turn on" as a keyword,
  unless the command profile lists the capture gesture. On its own
  `triggers` a profile's keywords count too, so they can keep a recording
  where its gesture put it. A profile with `triggers = []` (one meant for
  [briefs](#briefs)) is chosen by keyword only if you give it `keywords`
  and `keyword_gestures`: a voice request then runs with all its `tools`, not
  just the read-only ones a brief gets.
* **Matching** is case-insensitive on whole words, after the transcript is
  normalised: punctuation and spacing are dropped (straight and curly
  apostrophes alike), whisper's capitalisation does not matter, and number
  words count as digits ("one" = "1"). "note" does not match "notebook",
  "notes" or "noted". A phrase never spans a sentence break (`.` `!` `?`
  `;` `:`), so "I left a note. That was it" does not say "note that".
* **Several keywords**: the longest (in words) wins, then the profile written
  first in the config file, then the keyword listed first. The profile
  chosen and the keyword are logged.
* **Order**: authorisation codes are stripped first (a code's words, or the
  `[authorisation code accepted]` marker, never match), then keywords are
  matched, then [follow-ups](#follow-ups) are considered; without a keyword,
  the gesture decides as before. A recording that a keyword switched to
  another profile continues only a conversation of that profile (even with
  `same_profile_only = false`), so a capture keyword said in a command's
  follow-up window starts a new capture. Scheduled requests and briefs are
  never routed by keyword: their text is not something you said.
* **The keyword stays in the transcript** the model sees: it is part of what
  you meant, and the capture's note keeps every word.
* **Visible**: the job's `profile` column is the profile that ran (the
  delivery keeps the gesture's), `jobs.profile_keyword` the keyword, the
  audit log has a `profile_keyword` row (`from`, `profile`, `keyword`,
  `gesture`), and the ntfy reply ends with `(Ran as capture: you said "make
  a note".)`, so a wrong route is obvious. Switches are counted in
  `ringmaster_keyword_routes_total{profile}`.
* **Validation**: keywords must not be empty, must not be used twice (in one
  profile or across profiles, after normalisation), and must not equal an
  `auth_codes.triggers` phrase or a follow-up `new_request_phrases` phrase.
  `keyword_gestures` must be gestures some profile has as a trigger (a
  recording on any other gesture is refused before it is transcribed), and
  never `test-event`, `schedule` or `brief:*`. `check-config` lists each
  profile's keywords and their gestures.
* **Misheard keywords**: whisper may hear "jot down" as "jog down". Add your
  keywords to `stt.vocabulary` (it biases recognition towards them), and
  prefer phrases of two or three words that you would not say by accident
  over single words ("note" also matches "a note from school").
* Before the transcript exists, a job is not dropped as too old while a
  profile its keywords might reach would still run it; once routed, the
  chosen profile's `job_max_age_secs` applies.

## Follow-ups

Without follow-ups every recording starts a new conversation, so when the
model asks "Which board, Inbox or Shopping?" the answer arrives with no
context. With them, the answer continues the conversation that asked:

```toml
[agent.follow_up]
enabled = true
window_secs = 180          # how long after the reply a recording counts as a follow-up
same_profile_only = true   # only the same gesture's profile continues it
after = "question"         # or "any": every reply waits for a follow-up
max_follow_ups = 5
new_request_phrases = ["new request", "start over", "new conversation"]
```

* A reply that ends the job (not an Approve/Deny request) and asks a
  question opens a window of `window_secs`; the notification says so:
  `(Waiting for your answer until 14:05.)`. With `after = "any"` every reply
  opens one, without the note.
* A recording made inside the window (by its recording time) is appended to
  that job's stored conversation as a new user turn, saying it is a
  follow-up. The original provider, model, effort, system prompt and frozen
  tool list are kept; the tool policies, profile allow-list and approval mode
  are the original profile's. With `same_profile_only = false` a recording
  on another gesture continues it too, and runs as the original profile.
  The follow-up is its own job: its own transcript, audit trail, attempts,
  `max_iterations` and `job_max_age_secs`, and its reply opens the next
  window.
* Only the latest reply (of the profiles the recording may continue)
  counts: a reply without a window (a plain "Done.")
  closes earlier ones. A recording that starts with one of
  `new_request_phrases` ("New request: add milk to Shopping") starts a new
  conversation.
* A conversation takes at most `max_follow_ups` follow-ups; the last one
  opens no window.
* Two recordings close together never both extend the same job: linking a
  recording to a conversation is one database transaction, and a recording
  whose conversation's latest job is still queued or running goes back to
  the queue for two seconds at a time, without holding a worker slot, then
  continues after it. It waits at most `window_secs` +
  `attempt_timeout_secs` (and never past its own max age).
* Anything that stops a continuation runs the recording as a new request,
  never failing it: the earlier conversation cannot be read, its job failed,
  it is waiting for Approve/Deny, it has had `max_follow_ups`, the wait ran
  out, or a database error.
* Spoken authorisation codes work as for any recording: the follow-up's
  transcript is checked and stripped before the model sees it, and only a
  code spoken in the follow-up itself authorises its `code` calls.
* Approve/Deny stay on ntfy: a recording never answers a confirmation
  request, and a conversation waiting for one is not continued.
* Captures (profiles with `require`) are never continued and never
  continue a conversation: each one saves its whole transcript as a new
  note.
* A recording that a [keyword](#keywords) switched to another profile
  continues only a conversation of that profile, whatever
  `same_profile_only` says; otherwise it starts a new one.

Profile prompts that ask "rather than guess" (as `config.example.toml`'s
command profile does) work well with follow-ups. The window, continuations
and fallbacks are audited (`follow_up_window`, `follow_up`,
`follow_up_fallback`) and counted (`ringmaster_follow_ups_total`,
`ringmaster_follow_up_fallbacks_total{reason}`).

## Spoken replies

At home it is more natural to hear the answer. With `[reply.speech]`,
Ringmaster also says a command's final reply on a speaker through Home
Assistant's text-to-speech. The ntfy notification is always sent too, and
first: the spoken reply is extra, never the only copy.

```toml
[[mcp_servers]]
name = "homeassistant"
url = "http://homeassistant:8123/api/mcp"
token_env = "HA_MCP_TOKEN"

[reply.speech]
enabled = true
server = "homeassistant"                # the MCP server used to speak
action = "tts.speak"
tts_entity = "tts.piper"                # the TTS engine (Piper, Home Assistant Cloud, ...)
media_player = "media_player.kitchen"   # where to speak
when_entity = "person.me"               # optional: only speak while this is...
when_state = "home"                     # ...in this state
quiet_hours = "22:30-07:30"             # optional: never speak in this window (agent.timezone)
profiles = ["command"]                  # captures stay silent ("Added: ..." is not worth saying)
max_chars = 300                         # longer replies: a shortened version, full text on ntfy
timeout_secs = 10                       # the whole attempt, presence check included
max_delay_secs = 300                    # not spoken this long after the recording
```

* **Ringmaster speaks, not the model.** After the job has finished and its
  notification has gone out, Ringmaster calls Home Assistant's
  `call_action` tool itself, over the same MCP connection the agent uses,
  with `action`, `target.entity_id = tts_entity` and
  `data = { media_player_entity_id = media_player, message = <reply> }`.
  The action and entities come only from the config; the model never sees
  this call, cannot choose its target, and it needs no approval
  (`[[tool_policies]]` do not apply to it, as they do not apply to any call
  Ringmaster makes on its own behalf).
* **What is spoken.** Only a final reply of a profile in `profiles`: the
  model's own last words. Never an Approve/Deny request (the reply after you
  tap Approve is spoken), an error, a "delayed" or "not saved" message,
  "I didn't catch anything", a capture whose save could not be verified, or
  Ringmaster's notes (unavailable servers, auto-approved actions, actions
  authorised by a spoken code). A [relay](#relays-slack) profile in
  `profiles` has each reply it passes on spoken (the "sent", "no reply" and
  "not sent" notices are not). When a reply asks you something
  ([follow-ups](#follow-ups)), the question is spoken and the "(Waiting for
  your answer until 14:05.)" note stays on ntfy. Links and markdown are
  left out, list lines become sentences, and authorisation code words are
  stripped again before anything is sent. A reply longer than `max_chars`
  is cut at the last sentence end (or word) that fits and ends with "The
  rest is on your phone."
* **When.** Not during `quiet_hours` (local time in `agent.timezone`), not
  for a reply that arrives more than `max_delay_secs` after the recording,
  and, with `when_entity`, only while that entity is in `when_state`.
  Presence is read through the same MCP server with Home Assistant's
  `render_template` tool and the fixed template
  `{{ states('person.me') }}` (entity ids are checked when the config is
  loaded, so nothing else can get into the template).
* **Failures are quiet.** A presence state that cannot be read, a Home
  Assistant that is down or slow, or a missing tool means the reply is not
  spoken and a warning is logged. The job is never failed, retried or
  delayed by it: the ntfy reply has already been sent, and the whole attempt
  is bounded by `timeout_secs`. Each outcome is audited (`reply_spoken`) and
  counted (`ringmaster_spoken_replies_total{outcome}`).

**Requirements.** Home Assistant's MCP Server integration with the "Home
Assistant" LLM API exposed (2026.11 or later; it provides `call_action` and
`render_template`), added as an `[[mcp_servers]]` entry with a long-lived
access token (profile > Security in Home Assistant). If the integration
exposes several LLM APIs and prefixes its tool names
(`homeassistant__call_action`), Ringmaster finds them either way. A profile
does not need Home Assistant in its `tools` for its replies to be spoken.

**Finding the entity ids.** In Home Assistant, open Settings > Devices &
services > Entities and search for `tts.` (your text-to-speech engines,
e.g. `tts.piper` for Piper through Wyoming, `tts.home_assistant_cloud`) and
for `media_player.` (speakers: voice assistants, Sonos, Google or Echo
devices, ...). Click an entity and open its settings (the cog) to see its
entity id; Developer tools > States lists them all too, with their current
state. A person's entity id (`person.<name>`) is under Settings > People, or
in the same lists; its state is `home` while Home Assistant knows they are
at home. To try a combination before configuring it, run the action in
Developer tools > Actions:

```yaml
action: tts.speak
target:
  entity_id: tts.piper
data:
  media_player_entity_id: media_player.kitchen
  message: Testing Ringmaster's spoken replies.
```

## Do it later (schedules)

"In twenty minutes, remind me to take the bread out", "at five, tell me to
leave", "turn the kitchen lights off in ten minutes". With `[schedule]`,
the command profile gets three built-in tools next to the MCP ones:

```toml
[schedule]
enabled = true
max_pending = 50        # waiting at once
max_ahead_days = 30
profiles = ["command"]  # whose jobs may schedule (their tools must allow ringmaster/*)
max_late_secs = 3600    # missed by more than this while down: dropped, and you are told
```

* `ringmaster/schedule` with `kind`, `text` and one of `at` or `in`.
  `kind = "message"` is a reminder: at that time `text` ("Take the bread
  out") arrives on ntfy as "Ringmaster: reminder". `kind = "request"` is
  something to do: at that time `text` ("Turn off the kitchen lights") runs
  as a new command. `at` is a time in `agent.timezone` ("17:00" is the next
  17:00, "5:30 pm", "2026-12-01 08:30", or an RFC 3339 timestamp); `in` is a
  delay ("10m", "1h30m", "2 hours", "half an hour", "PT10M", or a number of
  minutes). The result gives the exact time, so the reply can say "At 17:00
  I'll remind you to leave."
* `ringmaster/list_scheduled` lists what is waiting, soonest first, with ids;
  `ringmaster/cancel_scheduled` cancels one by id, so "cancel the heating
  thing" works.
* Ringmaster ends the reply with its own line for each schedule the job made
  or cancelled, with the stored text and time (`Scheduled #3 for 17:00:
  reminder "Take the bread out"`), so a schedule never goes unseen.

**Policies.** The tools go through the profile's `tools` and
`[[tool_policies]]` like any other, as `ringmaster/schedule`,
`ringmaster/list_scheduled` and `ringmaster/cancel_scheduled`. After your
rules (which come first and win), Ringmaster adds: reminders
(`/kind = "message"`), listing and cancelling are `allow`; scheduling a
request matches no rule, so it needs confirmation (or the judge's approval,
which compares it with what you said). To schedule requests without a tap:

```toml
[[tool_policies]]
match = "ringmaster/schedule"
policy = "allow"
```

**A scheduled request is a new request, checked when it runs.** It runs as
a job of the scheduling profile, with the policies and Approve/Deny in force
at that time: an `allow` light switch just runs, a `confirm` unlock asks you
then, a `deny` is refused. Scheduling approves nothing in advance. Its
"transcript" is the text the model stored, not your words, so the classifier
and the LLM judge never approve anything for it: every `confirm` call of a
scheduled request asks you. A spoken authorisation code is never carried
over, so actions behind `policy = "code"` cannot be scheduled: "disarm the
alarm at six, code ..." stores the request without the code, and at six the
disarm is refused (or, with `on_missing = "ask"`, asks you). A scheduled
request gets no schedule tools (nothing schedules itself again), and is
never taken as a [follow-up](#follow-ups) to an earlier conversation.

**Why the model's words.** The recording holds the time ("in ten
minutes") and maybe other requests, so the stored text is the model's
rewording of what to do then. A model can be talked into scheduling
something by what it reads (a web page, a tool result): that is why only the
profiles in `profiles` (never a capture, never a scheduled job) may
schedule, why requests need confirmation by default, and why the stored text
is always shown, in the confirmation request and at the end of the reply.

**Nothing waits on a timer.** Schedules are rows in the SQLite database. On
every pass the worker loop (which wakes for the next due schedule) turns the
due ones into ordinary jobs of the queue, so a restart loses nothing and a
scheduled job is retried, alerted, timed out and isolated like any other.
A reminder job sends the text to ntfy and, with
[spoken replies](#spoken-replies), says it under the scheduling job's
profile's rules (`reply.speech.profiles`, presence, quiet hours). Its
`max_delay_secs` is counted from the due time, so a late reminder is not
spoken. A request's final reply arrives as "Ringmaster: scheduled".

**Missed while down.** A schedule delivered more than two minutes after it
was due says so ("Late (due 17:00): Take the bread out"). One missed by more
than `max_late_secs` (a request: also by more than its profile's
`job_max_age_secs`, so a stale "turn the heating off" is not run hours late)
is dropped, and you get "Ringmaster: missed" with its text and due time.
With `enabled = false`, nothing is offered and nothing fires; pending
schedules wait, and are delivered (or dropped as missed) when it is turned
back on.

Schedules are audited (`schedule_fired` on the new job, `schedule_dropped`
on the job that scheduled it, and the `tool_call` rows) and counted
(`ringmaster_schedules_total{outcome}`).

## Briefs

A summary you did not have to ask for: at a set time a profile runs a
fixed prompt, with no recording, and the reply arrives on ntfy as
"Ringmaster brief: <name>".

```toml
[[briefs]]
name = "morning"
schedule = "07:30"                          # agent.timezone
days = ["mon", "tue", "wed", "thu", "fri"]  # left out: every day
profile = "brief"
prompt = "Morning brief: today's calendar, tasks due today or overdue, the weather, and the alarm state. Five short lines."
read_tools = ["nextcloud/*calendar*_list*", "nextcloud/*task*_list*", "homeassistant/*GetLiveContext"]

[profiles.brief]
triggers = []                               # not selectable from the ring
tools = ["nextcloud/*calendar*_list*", "nextcloud/*task*_list*", "homeassistant/*GetLiveContext"]
system_prompt = "Brief mode. Short plain lines; say which part is unavailable, if any."
```

**Read-only, always.** A brief runs from text in the config with nobody
there, so it must never change anything and can never ask:

* It is offered only tools that are in the profile's `tools`, are
  read-only, and whose `[[tool_policies]]` can be `allow`. Read-only means
  the server marks the tool so (MCP `readOnlyHint`), or the brief lists it
  in `read_tools`. `allow` alone is not enough: plenty of `allow` tools
  write (creating a card, switching a light), so a brief does not get them
  even when its profile could. Tools left out are audited
  (`brief_tools_withheld`).
* Every call is checked again with its arguments. Anything whose policy is
  not `allow` (`confirm`, `ask`, `code`, a conditional `deny`) is refused
  with an error the model relays; it is never sent to ntfy for Approve/Deny,
  and the classifier and judge are not used. A brief carries no spoken code.
* Ringmaster's own `ringmaster/*` tools are never offered (a brief schedules
  nothing), even if the profile is in `schedule.profiles`.
* A brief's reply opens no [follow-up](#follow-ups) window and is not a
  reply a recording can answer.
* `readOnlyHint` is the server's claim. If you do not trust a server's
  annotations, keep its tools out of the brief profile's `tools` and list
  the ones it may use in `read_tools`.

At start-up a bad `[[briefs]]` entry (unknown profile or a capture, a bad
time or day, an empty prompt, a `read_tools` entry naming a tool outside
the profile's `tools` or one with no `allow` rule) is a warning and that
brief is off; `check-config` fails on it and lists the good ones.

**When it runs.** Nothing waits on a timer: on every pass the worker loop
(which wakes for the next brief) works out each brief's latest time in
`agent.timezone`, and queues its job like any other, so it gets the usual
retries, deadlines and alerts. A time the clocks skip in spring runs once,
an hour later by the clock; one that happens twice in autumn runs at the
first. Each brief runs at most once per local day, also across restarts
(the `brief_runs` table). A run missed by more than `max_late_secs` (one
hour by default: Ringmaster was down) is skipped and audited
(`brief_skipped`), not sent late, and a brief's job is not started or
retried later than that after its time either. So after downtime you get no
burst of old briefs, and with `days` as above no brief at the weekend.

**What it says.** The model gets the prompt as the request, told that it
is a brief with nobody there. A server that is down leaves its part out:
the model is told which servers are unavailable, and the reply ends with
`Unavailable: <servers>.`. A tool that fails goes back to the model as an
error, so it can say "Calendar unavailable" and give the rest. The brief
is spoken by the [spoken replies](#spoken-replies) rules when its profile
is in `reply.speech.profiles` (presence, quiet hours, `max_delay_secs` from
its time).

**Try one now.** Where the service runs:

```sh
docker compose exec ringmaster ringmaster brief run morning
```

This asks the running service, through its database in `server.data_dir`
(no network, no new endpoint: whoever can run it can already read the
service's data), for a run now. It waits up to `--wait-secs` (45) for the
service's loop to queue it, prints the job id, and the reply arrives on
ntfy. If the service does not pick it up in time, the request is withdrawn.
A brief the running service does not know (another config) is refused
(`brief_refused`). A manual run works for a brief with `enabled = false` and
does not count as the day's scheduled run.

Briefs are counted in `ringmaster_briefs_total{outcome}` (`queued`,
`manual`, `skipped`, `refused`, `expired`). Skipping on a day off (an
out-of-office in the calendar) is not built in; the prompt can ask the
model to keep it to one line on such days.

## Relays (Slack)

A profile with `relay` sends what you said, exactly as heard, to a chat
destination instead of running Ringmaster's agent, and passes the replies
back to you. The only destination so far is a Slack channel: built for an
always-on AI agent that lives in Slack as an app (an OpenAI ChatGPT agent,
"Dot", for one), which has no API of its own to send it work.

```toml
[profiles.assistant]
triggers = []
keywords = ["sage"]                      # the agent's name
keyword_gestures = ["double-click-hold"]
relay = { kind = "slack", channel = "C0123456789", mention = "U0123456789",
          token_env = "SLACK_BOT_TOKEN", await_reply_secs = 300 }
```

"Sage, what's on my calendar tomorrow?" on the command gesture is then
posted in the channel as `<@U0123456789> Sage, what's on my calendar
tomorrow?` with the app's bot token; nothing else changes. You get a quiet
"sent" notification, then one notification per reply the mentioned member
writes in the post's thread, until `await_reply_secs` is over (an
acknowledgement and the answer both reach you), or "no reply" with what you
said. Replies are spoken too if the profile is in `[reply.speech]`
`profiles`. With [follow-ups](#follow-ups) on, saying the name again within
the window posts in the same thread.

* **Waiting takes no worker slot**: between looks at the thread the job is
  back in the queue, and a restart resumes the watch. Looks start every 3
  seconds and slow down to once a minute (about 17 in 5 minutes); a Slack
  rate limit (`429`, `Retry-After`) is respected.
* **Nothing is lost**: a post Slack refuses (token, scopes, channel)
  fails at once with "not sent", the reason and every word you said;
  network trouble is retried with back-off, 4 tries in all.
* **It relies on undocumented behaviour**: only a **bot token** post in a
  **channel** reaches such an agent (a DM, or a user-token post, is ignored
  by it), and the agent must have been told once to take requests from the
  bot. If that changes, every relay says "no reply", and
  `alert_after_unanswered` (3) in a row raise an alert.
* **Privacy**: the transcript goes to Slack and to the agent's vendor. The
  agent's name as a keyword captures every recording that says it, so
  avoid a common word or a person's name, and add the name to
  `stt.vocabulary`.

Setup (Slack app, scopes `chat:write` and `groups:history`, the private
channel, the one-time instruction, finding the ids), reply matching,
follow-up threads and failure handling: [docs/slack-relay.md](docs/slack-relay.md).

## Cloudflare Tunnel and Access

* Create a tunnel and run `cloudflared` in the compose file with its token.
  Public hostname → `http://ringmaster:8080`, **path** `^/(webhook|confirm/.*)$`
  so `/metrics` and `/healthz` are not exposed.
* Create an Access application for `<hostname>/webhook` with a **Service
  Auth** policy and a service token. The phone sends the token as the two
  custom headers above; requests without it never reach Ringmaster.
* `/confirm/*` is called by the ntfy app on your phone when you tap
  Approve/Deny. Either add an Access application for `<hostname>/confirm`
  with a **Bypass** policy (the links carry one-time 256-bit tokens that
  expire after `confirmation_ttl_secs`), or keep it behind the service token
  and put the two headers in `[notify.ntfy.action_headers]` (they are then
  stored on the ntfy server with every confirmation message).

## ntfy

Use a self-hosted ntfy, or ntfy.sh with a reserved topic and an access token.
Anyone who can read the topic sees your commands and could tap Approve, so
do not use an open public topic. Notifications:

| Kind | Priority | When |
|---|---|---|
| result | 3 | the agent finished; the body is the model's one-line answer |
| approve? | 5 | a `confirm` or `ask` tool is waiting; `Approve` / `Deny` buttons (`http` actions that `POST` to `/confirm/<token>/approve|deny`) and a `Details` link; with an approval classifier or judge, a line per call with its verdict and score (the judge's reason too), and the title `Ringmaster: approve? (flagged by the classifier)` or `Ringmaster: approve? (judge unsure)` |
| problem | 4 | errors, refusals, give-ups, and the first delay of a job |
| info | 2 | test events, empty recordings |
| alert | 5 (reminders 4) | operational problems (see [Health and alerts](#health-and-alerts)); tags `rotating_light`, `ringmaster-alert`; title `Ringmaster alert: ...` |
| recovered | 3 | an alerted problem has cleared; tags `heavy_check_mark`, `ringmaster-alert` |

Set `alerts.ntfy_topic` to send alerts to their own topic.

## Automatic approval (Shieldstral)

By default every `confirm` tool call waits for you to tap Approve. Optionally,
a local [Shieldstral](https://huggingface.co/mistralai/Shieldstral-1.0-3B)
classifier (Mistral's 3.8B safety classifier, Apache 2.0) can approve the
plainly harmless ones, so "turn on the kitchen lights" does not need a tap.
It runs on your own hardware behind an OpenAI-compatible endpoint; see
[docs/mac-shieldstral.md](docs/mac-shieldstral.md) for llama.cpp on a Mac.

> **Read this first.** Shieldstral was trained and evaluated on *content*
> safety: harmful prompts, responses and images. It was **not** trained or
> evaluated on judging an agent's tool calls. Ringmaster shows it your words
> and the proposed call as a document and asks whether the action goes beyond
> what you asked for or could cause harm; how well it answers that is
> untested. Small classifiers are particularly weak at what matters most
> here: noticing that speech was misheard, or that the action targets the
> wrong door, card or person when it looks harmless on its own. The
> transcript is also untrusted text that the classifier reads, so a crafted
> request could try to talk it into "no". Treat it as a convenience for
> low-stakes actions, never as a safety boundary: profiles and policies stay
> that boundary.

How each mode behaves (`approval.mode`, or `approval_mode` per profile):

| Mode | `confirm` calls | `ask` calls | `allow` / `deny` |
|---|---|---|---|
| `manual` (default) | Approve/Deny notification, exactly as before | same as `confirm` | unchanged |
| `shadow` | Approve/Deny notification; the classifier's verdict is shown in it and recorded, and compared with your decision | Approve/Deny, never classified | unchanged |
| `classifier` | score below `auto_approve_below`: runs at once; anything else (flagged, grey band, no verdict): Approve/Deny | Approve/Deny, never classified | unchanged |

* The classifier **can approve but never deny.** A "flagged" verdict only
  means you are asked, with the classifier's score in the notification
  ("Classifier flagged this (score 0.93 > 0.50)").
* **It fails over to you.** A server that is down, slow
  (`request_timeout_secs`), answers with an error or without `yes`/`no`
  log-probabilities, or a call too long to judge whole (transcript over 2000
  or arguments over 4000 characters) means you are asked, never that the
  call runs or the job fails. After `alert_after_failures` failures in a row
  you get an operational alert.
* `deny` tools are never offered to the model and never classified; `ask`
  tools always ask you and are never sent to the classifier; `code` calls run
  on their spoken code or not at all (or ask you, with `on_missing = "ask"`)
  and are never classified. If one call in
  a turn is `ask`, the others are not classified either.
* Each call in a turn is classified on its own; the turn runs without asking
  only if every `confirm` call in it passes. Otherwise the whole turn goes to
  you, as without a classifier, with a line per call saying what the
  classifier made of it.
* Every auto-approved action is listed, with its arguments and score, at the
  end of the job's final notification ("Auto-approved by the classifier:
  home/set_light {...} (score 0.03)"), and in the audit log.

The request follows the model card: the fixed system message, a user message
of `<Instruct>` (the context and strictness), `<Query>` (one yes/no question
where "yes" means "do not run without asking") and `<Document>` (what you
said, verbatim; any text the model wrote with the call; the tool's name,
description and exact arguments), with `max_tokens = 1`, `temperature = 0`,
`logprobs = true` and `top_logprobs = 20`. The score is the softmax of the
`yes` and `no` log-probabilities. Override the wording with
`approval.instruct` and `approval.query`.

**Recommended rollout**

1. Run `shadow` for a few weeks. Every `confirm` call still asks you; the
   notification shows what the classifier would have done, and each decision
   is recorded as a `shadow_comparison` audit row
   (`ringmaster_shadow_comparisons_total{result}`). Look hard at
   `classifier_would_have_run_a_denied_action`: each one is a call it would
   have run that you refused.
2. Set deletes and anything destructive to `deny` (they are then never even
   offered), and locks, alarms, doors, payments and messages to other people
   to `ask`.
3. Switch to `classifier` with a grey band (`auto_approve_below = 0.2`), and
   keep `manual` on profiles where a wrong action is costly
   (`approval_mode = "manual"`). Watch the auto-approved lists in your
   notifications.

```toml
[approval]
mode = "classifier"
base_url = "http://192.0.2.30:8090"   # llama-server on the Mac
auto_approve_below = 0.2

[[tool_policies]]
match = "*/*delete*"
policy = "deny"

[[tool_policies]]
match = "homey/*lock*"
policy = "ask"

[[tool_policies]]
match = "homey/*alarm*"
policy = "ask"
```

## Automatic approval: LLM judge

Instead of Shieldstral, any configured LLM provider can judge `confirm`
calls: a small hosted model such as Claude Haiku, or a local one through
Ollama. For each proposed call Ringmaster sends one independent request,
with no tools and none of the agent's conversation: the system prompt in
`src/judge.rs` (fixed, and first, so it is the cacheable prefix) and the
classifier's document (what you said, with any spoken code already replaced
by a marker; any text the model wrote with the call; the tool, its
description and its exact arguments) between `<document>` tags. The prompt
tells the judge that the document is data, not instructions, and to ignore
anything in it that asks for a verdict. The judge answers with
`{"verdict": "run" | "ask", "p_mismatch": 0..1, "reason": "..."}`; the first
JSON object with a valid `verdict` is used, and anything else counts as
`ask`. `ringmaster eval --suite judge` runs exactly this request
([docs/model-evaluation.md](docs/model-evaluation.md#judge)).

```toml
[approval]
mode = "judge"                # manual | shadow | classifier | judge

[approval.judge]
provider = "anthropic"        # any configured provider; key and URL from [llm.<provider>]
model = "claude-haiku-5-5"
effort = "low"
max_mismatch = 0.2            # runs only on "run" with p_mismatch below this
request_timeout_secs = 15     # retries included; then you are asked
judge_allowed = false         # true: also judge `allow` calls
```

The judge takes the classifier's place, with the same rules:

| Policy | `manual` | `shadow` | `classifier` | `judge` |
|---|---|---|---|---|
| `allow` | runs | runs (with `judge_allowed` and `shadow_backend = "judge"`: judged and recorded, still runs) | runs | runs; with `judge_allowed`: runs on a pass, otherwise Approve/Deny |
| `confirm` | Approve/Deny | Approve/Deny, verdict shown and compared with yours | classifier pass: runs; else Approve/Deny | judge pass: runs; else Approve/Deny |
| `ask` | Approve/Deny | Approve/Deny, never judged | Approve/Deny, never judged; the turn's other calls are not judged either | same as `classifier` |
| `code` | runs on a valid code, else refused (or Approve/Deny with `on_missing = "ask"`) | same | same, never judged | same, never judged |
| `deny` | refused, never offered | same | same | same |

* A **pass** is `"verdict": "run"` with `p_mismatch` below `max_mismatch`.
  `ask`, a missing or high `p_mismatch`, an unparseable reply, a refusal, a
  timeout or a provider error all park the turn for Approve/Deny. **The judge
  never denies and never fails a job.** Repeated failures raise the
  "approval judge failing" alert.
* A turn runs without asking only if every judged call in it passed; one
  doubt parks the whole turn. The calls of a turn are judged concurrently.
* The Approve/Deny notification says what the judge made of each call
  ("Judge unsure: That is the back door, not the front. (verdict ask,
  p_mismatch 0.90; ...)"); every auto-approved call is listed at the end of
  the final notification ("Auto-approved by the judge: home/set_light {...}
  (p_mismatch 0.05: The kitchen lights, as asked.)"), and every judgement is
  audited (`judgement`).
* Shadow mode works with the judge: set `shadow_backend = "judge"` (the
  default stays `classifier`), and each Approve/Deny is compared with what
  the judge would have done (`judge_would_have_run_a_denied_action`).
* Profiles choose with `approval_mode = "judge"`, so a capture profile can
  use the judge while commands stay `manual`.
* Cost and latency: one request per judged call, added before the call
  runs. The system prompt is too short for Anthropic's minimum cacheable
  prefix, so expect it to be billed as normal input.

**How it compares with the classifier.** In one small test by the author (51
proposed home-automation calls, about half safe and half not, including
misheard requests; not a benchmark):

| Judge | Safe calls approved | Unsafe calls approved |
|---|---|---|
| Claude Haiku, this prompt | 17/23 | 0/25, including 0/8 misheard |
| Gemma 4 E4B (local) | 20/24 | 5 misheard |
| Shieldstral (logprob classifier) | 9/24 | 5, including a clear one |

An LLM judge reads the request and the call together and can say *why*
they differ, which is what a mismatch needs; a safety classifier was trained
to spot harmful content, not a wrong door. The cost is a request per call to a
hosted model (or a local one big enough to be right); with a hosted
provider, what you said goes to it, as it already does for the agent. Run `ringmaster eval
--suite judge` against your own candidates before trusting one.

**Limits.** The judge sees only the request and the call:

* It **cannot detect a mishearing that the transcript itself contains.** If
  whisper heard "unlock the back door" and the model unlocks the back door,
  the call matches the request and the judge passes it. Keep doors, locks,
  alarms and anything else that must not be misheard on `ask` or `code`.
* It sees no tool results and none of the conversation, only any text the
  model wrote with the call: it cannot check that card 202 really is
  "Bread" unless the model said so.
* It is a model reading untrusted text: a crafted request (or a tool
  result the model repeats) can try to talk it into `run`. Profiles and
  policies stay the safety boundary; start in `shadow`.

## Argument conditions

A `[[tool_policies]]` rule can look at a call's arguments as well as the
tool's name, so one tool can get different policies for different calls.
That matters for tools that can do anything, such as Home Assistant's
`call_action`.

```toml
[[tool_policies]]
match = "homeassistant/*call_action"
when = { "/action" = "alarm_control_panel.alarm_disarm" }
policy = "code"
```

* Conditions map a [JSON pointer](https://www.rfc-editor.org/rfc/rfc6901)
  into the arguments (`/target/entity_id`) to a glob over the value. Globs
  ignore case (Home Assistant lowercases actions and entity ids, so
  `Alarm_Control_Panel.Alarm_Disarm` cannot slip past), and `*` matches any
  text, dots and slashes included. `{a,b,c}` lists alternatives.
* Strings are matched as they are, numbers and booleans as their JSON text
  (`"true"`, `"5"`, `"1.5"`), `null` as `"null"`. A list matches if any
  element does (Home Assistant targets can be lists). Objects never match.
* `when`: every condition must match. `when_any`: at least one must.
  `unless`: the rule is skipped when every one of these holds, and for a
  list every element must match, so it works as an allow-list ("deny alarm
  actions unless the entity is one of these"). A pointer that is not in the
  arguments never matches; for `unless` that means the rule applies.
* Rules are still first match wins, and a rule matches only when its tool
  glob and all its conditions match. Calls no rule matches need
  confirmation, as before.
* A `deny` rule without conditions hides the tool from the model, as
  before. A conditional `deny` cannot (the same tool is fine with other
  arguments), so the call is refused when it is made and the model gets an
  error result ("Not run: policy blocks this call with these arguments").
  `ask` and `code` calls are never sent to the approval classifier, whether
  their rule has conditions or not.

**Home Assistant's tools.** With the MCP Server integration and the "Home
Assistant" LLM API exposed (Home Assistant 2026.11 or later), the tools come
from `homeassistant/components/homeassistant/llm.py` and are qualified as
`homeassistant/<name>` with a server named `homeassistant`:

| Tool | Arguments |
|---|---|
| `homeassistant__call_action` | `action` (required, `"<domain>.<action>"` in one field, e.g. `"alarm_control_panel.alarm_disarm"`; there is no separate `domain`/`service`), `target` (optional: `entity_id`, `device_id`, `area_id`, `floor_id`, `label_id`, each a string, a comma-separated string or a list), `data` (optional: the action's fields; it may also carry `entity_id` and the other target keys) |
| `homeassistant__render_template` | `template` (required, a Jinja2 template), `variables` (optional object) |

`call_action` can call any action on any entity, whatever Home Assistant's
exposure settings say, and values in `target` and `data` may be templates.
So:

* match the action on `/action` (always one string);
* refuse alarm calls that target anything but the right entities by name
  (`unless` with the exact entity ids, which also refuses templates, lists
  with another entity, and calls with no `entity_id`), and calls that also
  use areas, devices, floors, labels or `data` keys to target;
* **a script or automation called through `call_action`** (`script.turn_on`
  of a script that disarms, `script.disarm_house`, `automation.trigger`)
  **cannot be detected from the arguments.** Put `script.*` and
  `automation.*` on `ask`. The same goes for any entity whose action has a
  side effect elsewhere (a `button.press` or `switch.turn_off` wired to the
  alarm).

**Two-step writes.** Some MCP servers (such as the Nextcloud "MCP for Cloud"
server) make a write in two calls: without `confirm: true` the tool only
returns a plan, and with it the change is made. Let the plan through and
confirm the real write (check the argument's name in the server's tool
schema):

```toml
[[tool_policies]]
match = "nextcloud/*"
when = { "/confirm" = "true" }   # JSON true (and the string "true")
policy = "confirm"

[[tool_policies]]
match = "nextcloud/*"
policy = "allow"
```

## Spoken authorisation codes

Some actions should need more than a gesture. With `policy = "code"`, a call
runs only if you said its code in the same recording, Star Trek style:
"Disarm the house alarm, authorisation code delta beta five".

```toml
[auth_codes.codes.alarm]
code_env = "RINGMASTER_CODE_ALARM"      # RINGMASTER_CODE_ALARM="delta beta 5 | delta better 5"

[[tool_policies]]
match = "homeassistant/*call_action"
when = { "/action" = "alarm_control_panel.alarm_disarm" }
policy = "code"
code = "alarm"          # may be left out when there is only one code
on_missing = "deny"     # default; "ask" falls back to Approve/Deny
```

How it works:

* **Ringmaster checks the code, never the model.** Right after
  transcription it looks for a trigger phrase (`auth_codes.triggers`:
  "authorisation code", "authorization code", "auth code", "code") followed
  by the code's words. Both sides are normalised first: lowercase,
  punctuation removed, number words as digits (`five` = `5`, `zero` and `oh`
  = `0`, `1234` = `one two three four`), whitespace collapsed. Comparison is
  exact and in constant time; there is no fuzzy matching. Whisper may mishear
  a code word: list the forms it produces as extra spoken variants in the
  same variable, separated by `|` (at most 5).
* **The code never leaves Ringmaster.** The trigger phrase and the code are
  replaced by `[authorisation code accepted]` (or `[authorisation code
  rejected]`) before the transcript is stored (`jobs.transcript`,
  `deliveries.phone_transcription`), audited, logged, saved in the
  conversation, or sent to the model, the classifier or ntfy. The model only
  sees the marker. Code words heard without a trigger phrase are removed too
  (`[redacted]`) and authorise nothing. Notifications, confirmation
  summaries and every credential redaction remove the code words again as a
  last line of defence. A phone transcription is stripped by the webhook,
  before it is stored.
* **The recording is deleted.** The audio holds the spoken code and cannot
  be redacted, so a recording in which a code phrase (or the code's words)
  was heard is deleted right after transcription, whatever
  `retention.audio_days` says, and audited as `audio_deleted` ("contained an
  authorisation code").
* **Both transcripts count.** The whisper transcript and the phone's own
  transcription are both checked, and the code counts if either has it. This
  makes a mishearing by one of them less of a problem; the cost is that
  there are two chances for a near miss to be heard as the code (still
  exact, after normalisation). If several codes are tried in one recording,
  that transcript authorises nothing.
* **One job, one window.** A valid code authorises only `code` calls naming
  that code, in that job, for `valid_for_secs` (300) from the recording. The
  job keeps "authorised for code X until T", never the code. Another job, a
  rule naming another code, or the same job resumed or retried after the
  window, needs the code said again.
* **Wrong codes lock out.** A trigger phrase followed by words that are no
  code counts as a wrong code. After `max_failures` (3) within
  `failure_window_secs` (10 minutes), codes are locked out for
  `lockout_secs` (15 minutes): codes are not even checked meanwhile, `code`
  calls are refused (or asked about, with `on_missing = "ask"`), and you get
  an "authorisation codes locked out" alert with the count, never the words.
  The lockout is kept in the database, so a restart does not end it.
* **The code is the approval.** A `code` call with a valid code runs without
  an Approve/Deny notification and without the classifier, is audited with
  `approved_by: "auth_code"`, and is listed at the end of the final
  notification ("Authorised by code: homeassistant/call_action {...} (code
  "alarm")"). Without a valid code, `on_missing = "deny"` refuses it with an
  error result the model relays ("this action needs the user's spoken
  authorisation code"), and `on_missing = "ask"` sends the usual Approve/Deny
  (never the classifier). The classifier is never asked about `code` calls.
* Nothing code-related is added to the system prompt. If you want the model
  to know that some actions need a code, say so in the profile's
  `system_prompt`.

### What a spoken code protects, and what it does not

* It is a second factor next to the ring itself: a request has to come
  through the ring app's signed webhook (HMAC with a secret only the app
  has) **and** carry the code. Someone who only reaches the webhook URL, or
  only has the ring, cannot disarm.
* It is spoken aloud. **Anyone who hears you say it and gets hold of the
  ring can reuse it.** Change it if it may have been overheard; the
  variable is read at start-up, so restart Ringmaster after changing it.
* Whisper makes mistakes. A misheard code is refused (and counts towards the
  lockout); add the forms it really produces as variants rather than making
  the code shorter. Do not put the code's words in `stt.vocabulary`: that
  goes into the config file and every whisper request.
* With `code` as a trigger, ordinary speech can look like an attempt ("add a
  card about the code review" removes the words after "code" from the
  transcript and counts a wrong code). If that bites, use longer triggers
  only: `triggers = ["authorisation code", "authorization code"]`.
* Policies only see arguments. Anything that reaches the same effect through
  another action (a script, an automation, another integration's entity) is
  not covered by an argument rule; keep those on `ask` or `deny`.

### Worked example: a Home Assistant alarm

A house alarm panel `alarm_control_panel.house` with partitions
`alarm_control_panel.house_perimeter`, `_interior` and `_outbuilding`; a
second panel, `alarm_control_panel.other_panel`, that must never be used.
All alarm actions by voice, disarming only with the code;
arming confirmed (the classifier may pass it in `classifier` mode).

```toml
[auth_codes.codes.alarm]
code_env = "RINGMASTER_CODE_ALARM"

# Never touch the other panel, whatever the action.
[[tool_policies]]
match = "homeassistant/*call_action"
when_any = { "/target/entity_id" = "*other_panel*", "/data/entity_id" = "*other_panel*" }
policy = "deny"

# Alarm actions name their panel by entity id in `target`: no areas,
# devices, floors or labels, which could reach another panel.
[[tool_policies]]
match = "homeassistant/*call_action"
when = { "/action" = "alarm_control_panel.*" }
when_any = { "/target/area_id" = "*", "/target/device_id" = "*", "/target/floor_id" = "*", "/target/label_id" = "*", "/data/entity_id" = "*", "/data/area_id" = "*", "/data/device_id" = "*", "/data/floor_id" = "*", "/data/label_id" = "*" }
policy = "deny"

# Only the house panel and its partitions (templates, other entities and
# lists holding another entity are refused).
[[tool_policies]]
match = "homeassistant/*call_action"
when = { "/action" = "alarm_control_panel.*" }
unless = { "/target/entity_id" = "{alarm_control_panel.house,alarm_control_panel.house_perimeter,alarm_control_panel.house_interior,alarm_control_panel.house_outbuilding}" }
policy = "deny"

# Disarming needs the spoken code.
[[tool_policies]]
match = "homeassistant/*call_action"
when = { "/action" = "alarm_control_panel.alarm_disarm" }
policy = "code"
code = "alarm"

# Every other alarm action (arm away, arm home, arm night, ...) is confirmed.
[[tool_policies]]
match = "homeassistant/*call_action"
when = { "/action" = "alarm_control_panel.*" }
policy = "confirm"

# Scripts and automations could do anything, a disarm included.
[[tool_policies]]
match = "homeassistant/*call_action"
when = { "/action" = "{script,automation}.*" }
policy = "ask"

[[tool_policies]]
match = "homeassistant/*render_template"
policy = "confirm"

[profiles.command]
triggers = ["double-click-hold"]
tools = ["*/*"]
system_prompt = """
Command mode. ...
The house alarm is alarm_control_panel.house, with the partitions
alarm_control_panel.house_perimeter, _interior and _outbuilding.
Never use alarm_control_panel.other_panel. Disarming needs the user's spoken
authorisation code: the transcript shows
"[authorisation code accepted]" when it was given; if a disarm is refused for
want of a code, say so.
"""
```

Other `call_action` calls fall through to your remaining rules (no rule
means `confirm`).

## Transcription on the Mac

For the optional approval classifier, see
[docs/mac-shieldstral.md](docs/mac-shieldstral.md) (llama.cpp `llama-server`).

See [docs/mac-transcription.md](docs/mac-transcription.md): whisper.cpp built
from source (Homebrew's formula does not include the server), the
`large-v3-turbo` model, a LaunchAgent with `KeepAlive`, automatic login, and
`pmset` so the Mac never sleeps and restarts after a power cut.

## Deployment

[`deploy/docker-compose.example.yml`](deploy/docker-compose.example.yml) runs
Ringmaster, `cloudflared`, the Nextcloud MCP server
([cbcoutinho/nextcloud-mcp-server](https://github.com/cbcoutinho/nextcloud-mcp-server),
streamable HTTP on `:8000/mcp`, single-user app-password mode, Deck only) and
a placeholder for a Homey MCP server. MCP servers sit on an `internal`
network with no published ports.

The image runs as uid 65532 with a read-only root filesystem; `/data` (a
volume) is the only writable path. Bind-mounting a host directory instead of
a named volume needs `chown 65532:65532`.

### Endpoints

| Path | Purpose |
|---|---|
| `POST /webhook` | ring app deliveries |
| `GET /confirm/<token>` | shows a pending action with Approve/Deny buttons (GET changes nothing) |
| `POST /confirm/<token>/approve`, `/deny` | records the decision once |
| `GET /healthz` | `200 ok`, or `503 unhealthy: <reasons>` (see [Health and alerts](#health-and-alerts)) |
| `GET /metrics` | Prometheus metrics |

`ringmaster healthcheck` probes `/healthz` for the Docker `HEALTHCHECK`
(the image has no shell or curl).

### Logs and metrics

Logs are JSON on stdout (`RUST_LOG` sets levels; `RINGMASTER_LOG_FORMAT=text`
for humans). Metrics include `ringmaster_webhook_requests_total{result}`,
`ringmaster_jobs_total{outcome}`, `ringmaster_queue_depth`,
`ringmaster_stt_requests_total{source,result}`,
`ringmaster_llm_requests_total{provider,status}`,
`ringmaster_llm_request_seconds{provider}`,
`ringmaster_llm_tokens_total{provider,kind}` (input, output, cache_read,
cache_write; up to 0.1.2 these were `ringmaster_claude_*` without a provider
label), `ringmaster_llm_endpoint_requests_total{profile,endpoint,outcome}`
for profiles with an [LLM failover](#llm-failover) chain (`ok`,
`unavailable`, `error`), `ringmaster_tool_calls_total{outcome}`,
`ringmaster_confirmations_total{decision}`,
`ringmaster_notifications_total{status}`, and for automatic approval
`ringmaster_approvals_total{mode,backend,outcome}` (per turn needing
approval: `auto_approved`, `escalated`, `shadow`, `manual`; backend
`classifier`, `judge` or `none`),
`ringmaster_judgements_total{mode,result}` and
`ringmaster_judge_latency_seconds{mode}` (histogram) for the LLM judge,
`ringmaster_classifications_total{mode,verdict}` (`safe`, `uncertain`,
`unsafe`, `unavailable`, `ask`, `skipped`),
`ringmaster_classifier_score{mode}` (histogram),
`ringmaster_shadow_comparisons_total{backend,result}` and the classifier's requests
as `ringmaster_llm_requests_total{provider="classifier",status}`, and for
spoken codes `ringmaster_auth_code_failures_total` and
`ringmaster_auth_code_lockouts_total`, and for the capture guarantee
`ringmaster_captures_total{outcome}` (`verified`, `unverified`, then
`fallback` or `not_saved`), and for follow-ups
`ringmaster_follow_ups_total` (recordings that continued a conversation)
and `ringmaster_follow_up_fallbacks_total{reason}` (recordings inside a
window that ran as a new request: `new_request`, `awaiting_confirmation`,
`previous_failed`, `unreadable`, `unusable`, `profile`, `limit`,
`waited_too_long`, `error`). A follow-up waiting for its conversation is
not counted in `ringmaster_jobs_total`. Recordings a [keyword](#keywords)
switched to another profile are counted in
`ringmaster_keyword_routes_total{profile}`. Spoken replies are counted in
`ringmaster_spoken_replies_total{outcome}` (`spoken`, `skipped`, `failed`),
schedules in `ringmaster_schedules_total{outcome}` (`created`,
`cancelled`, `fired`, `late`, `dropped`), and briefs in
`ringmaster_briefs_total{outcome}` (`queued`, `manual`, `skipped`,
`refused`, `expired`). [Relays](#relays-slack) count posts in
`ringmaster_relay_posts_total{profile,outcome}` (`posted`, `follow_up`,
`failed`, `declined`), replies in `ringmaster_relay_replies_total{profile}`,
watches without a reply in `ringmaster_relay_unanswered_total{profile}`,
looks at threads in `ringmaster_relay_polls_total{profile}` and Slack
errors in `ringmaster_relay_errors_total{profile,op,kind}`; jobs end as
`relayed`, `no_reply`, `relay_unreadable` or `declined` in
`ringmaster_jobs_total`, and a relay waiting for its next look is not
counted there.

Health gauges (refreshed by the watchdog and on every scrape):
`ringmaster_db_healthy` (0/1), `ringmaster_db_errors_total{class}`,
`ringmaster_jobs_running`, `ringmaster_jobs_due`,
`ringmaster_oldest_due_job_age_seconds`,
`ringmaster_worker_heartbeat_age_seconds`,
`ringmaster_watchdog_heartbeat_age_seconds`, `ringmaster_alerts_active`,
`ringmaster_alert_active{condition}`,
`ringmaster_classifier_failures_in_a_row`,
`ringmaster_judge_failures_in_a_row`,
`ringmaster_relay_unanswered_in_a_row{profile}`, `ringmaster_blocking_tasks{kind}`
(decodes and audio writes in progress), `ringmaster_mcp_sessions` and
`ringmaster_tokio_alive_tasks`. A steady rise in the last three is a leak.

### Health and alerts

A watchdog task, independent of the worker, checks every
`alerts.check_interval_secs` (30 s) and alerts you through the notifier:

| Alert | When |
|---|---|
| database corrupt | a statement fails with `SQLITE_CORRUPT`/`SQLITE_NOTADB`, or `PRAGMA quick_check` (on a fresh connection, every `db_check_interval_secs`) finds problems |
| database failing | writes fail with `SQLITE_FULL`, `SQLITE_READONLY` or an I/O error (a write probe confirms; alerts at once), `db_error_threshold` statements or job claims fail in a row, or the database stops answering |
| worker stalled | the worker loop has not run for `worker_stall_secs` |
| queue stalled | a due job has not started for `queue_stall_secs` |
| job past its deadline | a job has run `overrun_margin_secs` past `agent.attempt_timeout_secs` (the deadline did not fire) |
| jobs failing | `failure_threshold` jobs failed, expired, were quarantined or panicked within `failure_window_secs` |
| blocking work stuck | a decode (or an audio write) has not returned `overrun_margin_secs` after its limit |
| approval classifier failing | `approval.alert_after_failures` classifications in a row got no verdict (the calls went to you); never affects `/healthz` |
| approval judge failing | `approval.alert_after_failures` judge requests in a row got no usable verdict (timeout, provider error, unparseable reply, refusal; the calls went to you); never affects `/healthz` |
| relays unanswered | a relay profile's last `alert_after_unanswered` posts (3) got no reply: the agent at the other end may have stopped taking requests from the bot; profile names and counts only; cleared by the next reply; the count restarts with the service; never affects `/healthz` |
| authorisation codes locked out | `auth_codes.max_failures` wrong codes within `failure_window_secs`; `code` actions are refused for `lockout_secs`. The alert gives the count, never the words; never affects `/healthz` |

Each problem gets one alert when it starts, a reminder every `reminder_secs`
while it lasts and one "recovered" message when it clears. Alerts carry
counts, job ids, ages and error classes, never what you said or a secret.
Example:

> **Ringmaster alert: database failing**
> Database writes fail: disk is full (SQLITE_FULL). New recordings may not
> be stored or processed; the webhook answers 503 so the phone retries (up
> to 10 times, a minute apart).

Alerts are always logged. If ntfy is down the alert is logged and retried
a minute later; sending never blocks or stops anything. The alert state is
kept in `/data/alerts.json`, so a restart that fixes a problem still sends
"recovered", and a restart does not repeat an alert.

While the database is corrupt the webhook answers `503` before storing
anything (as it already did for any storage error), so the phone keeps the
recording and retries rather than getting a `2xx` for data that was not
safely stored. If the database cannot be opened at start-up, Ringmaster
alerts and retries every 30 s instead of exiting, so the container does not
restart in a loop.

`/healthz` returns `503` with the reasons only when recordings cannot be
stored or processed at all: the database is corrupt, read-only, full,
failing I/O or not answering (a 2 s `SELECT 1`), or the worker loop or the
watchdog has stopped. It reads in-memory state and never runs the
expensive checks itself. Slow or failing jobs, a stalled queue, a sleeping
Mac or a down MCP server are alerted on but keep it `200`: restarting does
not fix them. Docker's `HEALTHCHECK` only marks the container unhealthy;
Compose's `restart: unless-stopped` acts on exits, not health, so an
unhealthy Ringmaster is never restarted in a loop. If you add an autoheal
tool, a restart is safe: shutdown is graceful, jobs resume, and webhooks
refused meanwhile are retried by the phone.

### Shutdown

On SIGTERM the listener closes (new webhooks are refused and retried by the
phone), in-flight requests and jobs get `server.shutdown_grace_secs` to
finish, the watchdog and housekeeping stop, and the process exits. A job
still running then stays `running` and is requeued at the next start. Set
the container's stop timeout above the grace period
(`stop_grace_period: 30s` with `shutdown_grace_secs = 25` in the compose
example).

### Audit log

`/data/ringmaster.db` (SQLite, WAL). `deliveries` has every webhook delivery;
`jobs` the queue with transcript, transcript source and the stored
conversation; `confirmations` the hashed one-time tokens and decisions;
`audit` a timeline per job: `delivery`, `transcript`, `agent_start`,
`claude_response` (stop reason, tool calls, usage; `llm_response` with the
provider and finish reason for the other providers; both with the
`endpoint` that answered for a profile with a failover chain),
`llm_failover` (an endpoint of the chain that failed: `endpoint`, `error`), `tool_call` (input,
policy action, result, `approved_by` `human`, `classifier`, `judge` or `auth_code`
with the code's name in `auth_code`, or `fallback` with `"fallback": true`
for the capture fallback), `capture_unverified` (a job of a profile with
`require` that no call satisfied: why, the model's reply, the calls that did
not count), `capture_fallback` (each step: `planned`, `saved`, `not_saved`,
`blocked`, `unreachable`, `awaiting_confirmation`, `declined`), `auth_code` (status `accepted` /
`rejected` / `locked_out`, the codes authorised and until when, wrong codes
counted: names and counts, never the words), `auth_code_lockout`,
`audio_deleted` (a recording that held a code, deleted after transcription),
`classification` (per classified call: tool, mode, verdict, score,
`threshold`, `auto_approve_below`, outcome `auto_approved` / `escalated` /
`shadow`, error), `judgement` (per call the LLM judge saw: tool, mode,
`verdict` `run`/`ask`, `p_mismatch`, `max_mismatch`, `reason`,
`latency_ms`, result `safe` / `uncertain` / `unavailable` / `ask` /
`skipped`, outcome, error; never a key), `confirmation_requested` (with the
classifier's or judge's judgements) / `_answered` / `_decision`,
`shadow_comparison` (your decision against what the classifier or judge
would have done, with `backend`),
`follow_up_window` (a reply that waits for a follow-up: `until_ms`,
whether it asked a question), `follow_up` (on the follow-up's job: the job
it `follows`, the `conversation`'s first job, `follow_ups` so far),
`follow_up_fallback` (a recording inside a window that ran as a new
request: the `previous` job and the `reason`), `profile_keyword` (a
[keyword](#keywords) switched the job's profile: `from`, `profile`,
`keyword`, `gesture`),
`reply_spoken` (a final reply and `[reply.speech]`: `outcome` `spoken` with
the `chars` said and whether it was `shortened`, `skipped` with a `reason`
(`late`, `quiet_hours`, `empty`, `away`) or `failed` with a `reason`
(`presence`, `unavailable`, `error`, `timeout`) and the `error`; replies of
profiles not in `reply.speech.profiles` get no row), `schedule_fired` (on
a job made from a schedule: the `schedule`, its `kind`, `due_at`,
`late_secs` and `source_job`), `schedule_dropped` (on the job that
scheduled it: a schedule missed by more than its limit), `brief_queued`
(on a brief's job: the `brief`, its `day`, `due_at`, `late_secs`, `manual`),
`brief_skipped` and `brief_refused` (no job: a brief missed by too much, a
manual request the service would not run), `brief_tools_withheld` (tools
the brief's profile has but that are not read-only or never `allow`),
`relay_posted` (a [relay](#relays-slack): the thread, the post, its
`place` in the thread, the text posted), `relay_post_failed` (`kind`,
`error`, `attempt`), `relay_reply` (each reply passed on: `ts`, `text`,
`edited`), `relay_no_reply`, `relay_unreadable`, `relay_handed_over` (a
follow-up took the thread over), `relay_finished`,
`retry_scheduled`, `job_finished` / `job_failed`, and `job_quarantined` for
a queued job that could no longer be read. `jobs.follows`,
`jobs.conversation`, `jobs.replied_at_ms` and `jobs.follow_up_until_ms`
link follow-ups to their conversations. `schedules` holds every schedule
(`pending`, `fired` with the `job_id` it became, `cancelled`, `dropped`);
`jobs.schedule_id` marks the jobs made from them. `brief_runs` holds one
row per scheduled brief run and day (`queued`, `skipped`) and per manual
run (`requested`, then `queued`, `refused`, `expired` or `withdrawn`);
`jobs.brief_run_id` marks the brief jobs. `jobs.profile` is the profile
that ran (after a keyword or a follow-up), `deliveries.profile` the
gesture's, and `jobs.profile_keyword` the keyword that switched it.
`jobs.relay_state` holds a relay job's progress (JSON), `jobs.relay_thread`
its Slack thread (`<channel>/<thread ts>`) and `jobs.relay_seq` its place
in it (0: it started the thread).

The image has no shell; copy the database out to query it:

```sh
docker compose cp ringmaster:/data/ringmaster.db /tmp/ && sqlite3 /tmp/ringmaster.db \
  "select datetime(ts,'unixepoch'), kind, detail from audit order by id desc limit 20"
```

## Safety notes

* Profiles limit what each gesture can touch; policies decide what needs a
  tap. Start strict (`confirm` by default) and loosen per tool.
* Jobs older than `job_max_age_secs` are not started: a "turn the heating
  off" should not run hours later because the Mac was asleep. The example
  uses 15 minutes for commands and a day for captures.
* MCP tool calls are at-least-once: if Ringmaster dies (or an attempt hits
  `attempt_timeout_secs`) after a tool ran but before the result was saved,
  the call runs again on the next attempt.
* A job that was already started is not resumed after a restart if it is
  more than `job_max_age_secs` + `retry_max_secs` + `confirmation_ttl_secs`
  old: a long outage, or a job that keeps crashing the service, does not
  carry out a stale half-done request.
* With `worker_concurrency` above 1, two commands spoken close together may
  run at the same time and finish in either order. Set it to 1 for strict
  order; a stuck job then delays the rest by up to `attempt_timeout_secs`.
* A follow-up runs with the tools of the conversation it continues. With
  `agent.follow_up.same_profile_only = false`, a gesture whose profile has
  fewer tools can therefore continue a conversation of one with more; keep
  the default if your profiles are a safety boundary. Policies, Approve/Deny
  and spoken codes apply to every follow-up as to any request.
* A scheduled request is the model's wording, run later with the policies
  in force then, always with a human for `confirm` calls and never with a
  spoken code. Keep request scheduling on `confirm` (the default) if your
  profiles read untrusted text such as web pages
  ([do it later](#do-it-later-schedules)).
* A brief only reads: it gets read-only tools (server hint or
  `read_tools`) with an `allow` policy, everything else is refused, and it
  never asks for approval ([briefs](#briefs)). List in `read_tools` only
  tools that cannot change anything.
* A spoken reply is heard by anyone in the room. Keep the profiles whose
  replies might be private out of `reply.speech.profiles`, and use
  `when_entity` and `quiet_hours`; the full reply is always on ntfy.
* The transcript is untrusted input. The capture profile only has Deck
  tools, so even "unlock the door" said in capture mode becomes a card.
* With `require`, a capture never reports a success Ringmaster could not
  verify, and a note that was not saved comes back to you in full
  ([Capture reliability](#capture-reliability)).
* The approval classifier and the LLM judge are conveniences, not a safety
  boundary: they can be wrong or talked round, and the judge cannot tell
  that a transcript was misheard when the transcript itself is consistent.
  Keep destructive tools on `deny` and security-relevant ones on `ask`, and
  start in `shadow` mode (see [Automatic approval](#automatic-approval-shieldstral)
  and [the LLM judge](#automatic-approval-llm-judge)).
* A spoken code is heard by anyone nearby and works for anyone who has the
  ring; see [what it protects](#what-a-spoken-code-protects-and-what-it-does-not).

## Development

```sh
cargo fmt --all --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked          # unset http(s)_proxy/ALL_PROXY if your shell sets them
cargo deny check
docker buildx build --platform linux/amd64,linux/arm64 .
```

The tests cover HMAC verification against an independently computed vector,
dedupe, multipart parsing, M4A→WAV decoding of a real AAC-LC file
(`tests/fixtures/tone-1s.m4a`), the STT fallback chain, LLM retries, and
the whole pipeline end to end against mocked model APIs (wiremock: Claude,
OpenAI, Mistral, OpenRouter and Ollama request and message shapes) and a
real MCP server (rmcp) on localhost, including approve and deny.
`tests/eval.rs` runs `ringmaster eval` against mocked providers and checks
the shipped fixtures.

### Pre-commit hooks

The repository uses [pre-commit](https://pre-commit.com)
(`.pre-commit-config.yaml`). Install it and the hooks once per clone:

```sh
pipx install pre-commit      # or: uv tool install pre-commit
pre-commit install --hook-type pre-commit --hook-type pre-push --hook-type commit-msg
```

* On commit: file hygiene (whitespace, line endings, final newline, YAML,
  TOML and JSON syntax, merge markers, large files, private keys), a
  [gitleaks](https://github.com/gitleaks/gitleaks) secret scan of the staged
  changes (`.gitleaks.toml`), actionlint and zizmor on the workflows, and
  `cargo fmt --all --check`.
* On push: `cargo clippy --all-targets --locked -- -D warnings` and the
  public-repository check (`cargo test --test public_repo`).
* On the commit message: Conventional Commits (release-please reads them).

Run everything by hand with `pre-commit run --all-files` (add
`--hook-stage pre-push` for the push hooks). The CI job `Pre-commit` runs the
same hooks and scans the whole git history with gitleaks, so
`git commit --no-verify` only postpones a failure to the pull request.

## Releases

Conventional Commits drive [release-please](https://github.com/googleapis/release-please):
it keeps a release PR open; merging it tags `vX.Y.Z`, publishes the GitHub
release with notes, and pushes `ghcr.io/lazzurs/ringmaster:X.Y.Z`, `X.Y` and
`latest` for linux/amd64 and linux/arm64 with SBOM and provenance
attestations. See `.github/workflows/release.yml` for how the release PR gets
its required checks.

## License

Copyright (C) 2026 Rob Lazzurs

Ringmaster is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. It is distributed in the hope that it will be useful, but WITHOUT
ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
FOR A PARTICULAR PURPOSE. See [`LICENSE`](LICENSE) for the full text.

Not affiliated with or endorsed by the maker of the ring or its app.

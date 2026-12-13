# Design: secrets from OpenBao or Vault

Status: investigation and proposal. Nothing here is built yet. Facts were
checked on 2026-12-11 against the code on `main` (0.1.18), OpenBao 2.7.3 and
HashiCorp Vault 2.2.2 (both run locally with `server -dev`, see
[Appendix: what was checked](#appendix-what-was-checked)).

## Contents

- [Problem and goals](#problem-and-goals)
- [Summary of the recommendation](#summary-of-the-recommendation)
- [What Ringmaster does today](#what-ringmaster-does-today)
- [Secret inventory](#secret-inventory)
- [The baseline: an agent and `_FILE`](#the-baseline-an-agent-and-_file)
- [Options](#options)
- [Comparison](#comparison)
- [Recommendation](#recommendation)
- [Phase 1 in detail: better `_FILE` secrets](#phase-1-in-detail-better-_file-secrets)
- [Phase 2 in detail: native KV v2 references (only if wanted)](#phase-2-in-detail-native-kv-v2-references-only-if-wanted)
- [Failure modes](#failure-modes)
- [Secret hygiene](#secret-hygiene)
- [OpenBao and Vault compatibility](#openbao-and-vault-compatibility)
- [Test plan](#test-plan)
- [Proposed follow-up issues](#proposed-follow-up-issues)
- [Open questions for the owner](#open-questions-for-the-owner)
- [Appendix: what was checked](#appendix-what-was-checked)
- [Sources](#sources)

## Problem and goals

Ringmaster reads every secret from an environment variable or from a file
named by `<NAME>_FILE` (invariant 6 in `AGENTS.md`). Operators who keep
their secrets in OpenBao or HashiCorp Vault can already use them: an
OpenBao/Vault agent logs in, renders the secret to a file on a tmpfs, and
Ringmaster reads that file through `<NAME>_FILE`. This works in practice.
Its rough edges are:

1. A secret is read once, at start-up. Rotating it means restarting the
   container, and nothing tells the operator that the file changed and the
   service is still using the old value.
2. Until the agent has rendered the file, `serve` exits with
   `reading RINGMASTER_WEBHOOK_SECRET_FILE (...)` and the container restarts
   in a loop. Restart back-off (Docker, Kubernetes `CrashLoopBackOff`) can
   then delay the start for minutes after the file has appeared.
3. Some broken renders are not caught: the agent's default template
   behaviour writes the literal text `<no value>` for a missing field, which
   Ringmaster would take as the secret.
4. There is no way to check, before deploying, that every secret a config
   needs can actually be read: `check-config` never looks at secrets.

The question is whether Ringmaster should talk to OpenBao/Vault itself, or
whether it is better to document the agent pattern and make Ringmaster a
better consumer of `_FILE` secrets.

Goals, in order:

- No secret ever in config structs, logs, audit rows, alerts, metrics
  labels or `Debug` output (invariant 6 stays true).
- External problems degrade and never wedge the queue or crash the running
  service (invariants 1, 9, 10). A secret store that goes away after start-up
  must not stop recordings from being stored or jobs from running.
- Missing credentials are visible before and at start-up, with a message an
  operator can act on.
- Little new code, no new heavy dependencies, testable without Docker.

Non-goals: dynamic secrets (database credentials, PKI), writing anything to
OpenBao, and secrets for the MCP servers themselves (those are the MCP
servers' business).

## Summary of the recommendation

**Phase 1 (recommended, build it):** keep OpenBao/Vault outside the process.
Document the agent + `_FILE` pattern generically, and improve Ringmaster
around it:

- re-read `_FILE` secrets when they change, without a restart (webhook
  secret, ntfy token, LLM keys, classifier key, MCP credentials, and the
  forthcoming Slack token);
- accept the previous webhook secret for a short, configurable grace window
  after a rotation, because a request refused with `401` is not retried by
  the ring app and the recording would be lost;
- wait (bounded) at start-up for secret files that are named but not there
  yet, instead of exiting at once; recognise `<no value>` and other broken
  renders and say so;
- `ringmaster check-config --secrets` to report, per secret, whether it is
  set and readable (never the value);
- metrics and one alert for secrets that cannot be re-read;
- small hygiene fixes (bounded file reads, a redacting secret type with
  `zeroize`, a warning when both `NAME` and `NAME_FILE` are set).

**Phase 2 (optional, only if a deployment cannot run an agent):** native
KV v2 references resolved by Ringmaster, keyed by the existing variable
names (`[secrets.openbao.refs] ANTHROPIC_API_KEY = { mount = "secret",
path = "ringmaster", field = "anthropic_api_key" }`), AppRole or token-file
login first, written directly against `reqwest` (already a dependency), not
`vaultrs`. Values are cached in memory only; an unreachable OpenBao after
start-up keeps the last good values and alerts.

Phase 1 delivers almost everything native support would (rotation without a
restart, clear start-up behaviour, verification) for a fraction of the code,
and keeps the OpenBao credential (role id / secret id / token) out of the
process that faces the internet.

## What Ringmaster does today

- `config::secret_from_env(name)` (`src/config.rs`) returns `NAME` if it is
  set and non-empty after trimming; otherwise, if `NAME_FILE` is set, it
  reads that whole file (`read_to_string`, no size limit) and returns the
  trimmed contents, or `None` if empty. A `NAME_FILE` that cannot be read is
  an error. If `NAME` is set it wins and `NAME_FILE` is silently ignored.
- `Secrets::from_env` (`src/config.rs`) reads the LLM keys, webhook secret,
  ntfy token, classifier key and MCP credentials once, in `serve()`
  (`src/lib.rs`), before anything else starts. `AuthCodes::load`
  (`src/authcode.rs`) reads the spoken codes through the same function.
  `ringmaster eval` reads its keys through it too.
- After that, values are copied into long-lived clients: LLM keys become
  sensitive `HeaderValue`s inside `ClaudeClient` / `ChatCompletions`
  (`config::credential_header`), MCP credentials become per-server header
  maps in `McpBackend` (applied when a session connects), the ntfy token is
  a `String` in `NtfyNotifier` (`bearer_auth` per request), the webhook
  secret is an `Option<String>` in `http::AppState` (checked per request),
  and spoken codes become keyed HMAC tags. Nothing is ever re-read.
- `Secrets` has a redacting `Debug`; error text from servers goes through
  `config::redact_credentials`.
- `check-config` loads and validates the TOML only. It never resolves a
  secret, so a config that `check-config` accepts can still fail to start.
- HTTP: `reqwest` 0.13 with rustls (aws-lc-rs) and
  `rustls-platform-verifier`. The LLM `Transport` disables redirects so
  credential headers are never replayed to another host.

## Secret inventory

"Read" is when the value is read from the environment or file. "Used" is
when the value is needed. "Missing" is what happens today when it is not
set, its file is empty, or its file cannot be read.

| Secret | Named by | Read | Held by | Used | Missing today |
|---|---|---|---|---|---|
| Webhook signing secret | fixed `RINGMASTER_WEBHOOK_SECRET` | start-up (`Secrets::from_env`) | `AppState::webhook_secret` | every `POST /webhook` | unset or empty: refuses to start when `require_signature = true` (default); unreadable file: start-up error; shorter than 32 characters: refuses to start |
| LLM API keys (Anthropic, OpenAI, Mistral, OpenRouter) | `[llm]` / `[llm.<provider>]` `api_key_env`, defaults `ANTHROPIC_API_KEY` etc. | start-up | sensitive `HeaderValue` in each client | every model request, the judge's too | provider in use: refuses to start (`validate_runtime`), unreadable file is a start-up error; provider not in use: warning |
| Approval classifier key | `approval.api_key_env` | start-up, only if the classifier is used | `Classifier` header | every classification | warning; calls go without a key and fail over to the human |
| ntfy token | fixed `NTFY_TOKEN` | start-up | `NtfyNotifier::token` (results and the alert notifier) | every notification and alert | unset: sends without a token; **unreadable file: start-up error** (inconsistent with the token being optional) |
| MCP bearer token | `[[mcp_servers]]` `token_env` | start-up | `McpBackend` header map | when a session connects | warning; server tried without it |
| MCP Basic password | `basic_auth.password_env` | start-up | as above | as above | warning |
| MCP extra headers | `headers_env` values | start-up | as above | as above | warning, header left out |
| Spoken authorisation codes | `[auth_codes.codes.<name>]` `code_env` | start-up (`AuthCodes::load`) | keyed HMAC tags; raw forms registered with `redact_credentials` | every transcript scan | refuses to start |
| Eval keys | same as LLM keys | start of `ringmaster eval` | eval clients | eval run | that model fails |
| **Forthcoming:** Slack bot token for the Slack relay | a `token_env`-style key (for example `SLACK_BOT_TOKEN`) | presumably start-up, like the ntfy token | presumably the relay client | every Slack API call | to be decided by that feature; should match the ntfy token (warn, degrade) |

Not secrets: `RINGMASTER_CONFIG`, `RINGMASTER_LOG_FORMAT`. `ringmaster
healthcheck` and `ringmaster brief run` read no secrets.

Observations that matter for this design:

- Every secret is read at start-up only. A rotated value is picked up only
  by a restart.
- How each holder would take a new value differs: the webhook secret and
  the ntfy/Slack tokens are read per request (easy to swap); LLM and
  classifier keys sit in client header maps (swap the header per request);
  MCP credentials are used when a session connects (new sessions pick up the
  new value; an existing session keeps the old one until it is closed for
  being idle or dead, or should be closed on a `401`); spoken codes are
  turned into HMAC tags (rebuild the `AuthCodes`).
- No secret is persisted: `AgentState`, the database and `alerts.json` never
  hold one, so rotation has no stored state to migrate.

## The baseline: an agent and `_FILE`

The pattern that works today, written generically:

```
OpenBao / Vault  <--AppRole login, KV v2 read--  bao agent (or vault agent)
                                                    |
                                                    | renders /run/ringmaster-secrets/webhook_secret
                                                    v   (tmpfs volume, shared, read-only for Ringmaster)
                                               Ringmaster: RINGMASTER_WEBHOOK_SECRET_FILE=/run/ringmaster-secrets/webhook_secret
```

The agent owns the OpenBao credential (role id and secret id files), keeps
its token renewed, re-reads KV secrets on a timer (`static_secret_render_interval`,
default 5 minutes for non-leased secrets such as KV v2) and rewrites the
file when the value changes. Ringmaster only ever sees the secret itself.

Facts checked with `bao agent` 2.7.3 that the design depends on:

- **The agent replaces the file; it does not rewrite it in place.** After a
  KV update the rendered file had a new inode. A container that bind-mounts
  the *file* (`-v host/webhook_secret:/run/secrets/webhook_secret:ro`) keeps
  the old inode and never sees the new value; mount the *directory*
  instead. Kubernetes Secret volumes behave similarly: a `subPath` mount
  never receives updates. File-change detection in Ringmaster must
  therefore re-open the path (polling), not watch an open file.
- **A missing field renders as `<no value>`** unless the template sets
  `error_on_missing_key = true`; with it, the agent logs the error, retries
  with back-off and leaves the file absent. With the default, Ringmaster
  would start with the ten-character string `<no value>` as the secret (a
  webhook secret that short is refused, but an API key or MCP token would
  be used and fail with `401`s).
- The template `perms` option sets the file mode (`0400` worked). Ringmaster
  runs as uid 65532, so the agent must write the file as that uid, or with a
  group both share.

## Options

### A. Documentation only

Write a generic guide for the agent + `_FILE` pattern (Compose and
Kubernetes examples, directory mounts, `error_on_missing_key`, file
ownership, restart after rotation). No code.

### B. Documentation plus a better `_FILE` consumer (phase 1)

Option A, plus: periodic re-reading of `_FILE` secrets with atomic swap of
the in-memory value, a grace window for the previous webhook secret, a
bounded start-up wait for named files, detection of broken renders,
`check-config --secrets`, metrics and an alert. See
[Phase 1 in detail](#phase-1-in-detail-better-_file-secrets).

### C. Native OpenBao/Vault client in Ringmaster

Ringmaster logs in itself (AppRole, token file, Kubernetes/JWT), reads
KV v2 secrets, renews its token, refreshes values and swaps them in. Two
ways to build it:

- **C1, hand-written on `reqwest`.** The API surface needed is five calls:
  `POST auth/<mount>/login`, `GET <mount>/data/<path>`,
  `POST auth/token/renew-self`, `GET auth/token/lookup-self` (optional) and
  `GET sys/health` (optional). All are small JSON documents.
- **C2, the `vaultrs` crate** (0.8.0, MIT, March 2026; repository active,
  last commit October 2026, its own tests now cover OpenBao). It passes
  `cargo deny` licences, bans and sources with the current `deny.toml`
  (checked by adding `vaultrs = { version = "0.8", default-features = false,
  features = ["rustls"] }` to a scratch copy). It adds 14 crates to the lock
  file: `rustify`, `rustify_derive`, `derive_builder` (+2), `darling` (+2),
  a second `syn` (1.x), `synstructure`, `thiserror` 1.x (+impl),
  `unicode-xid` and itself, and duplicate-version warnings. It covers the
  API calls but not the parts that are actually hard here (renewal timing,
  re-login, caching, swap, alerts), which would be written either way.

### D. Both: B now, C later if needed

The recommended path.

## Comparison

| | A. Docs only | B. Better `_FILE` (phase 1) | C. Native client |
|---|---|---|---|
| **Security** | Ringmaster holds no OpenBao credential; secret on tmpfs | same as A; the previous webhook secret is accepted for a bounded window after rotation | Ringmaster (the internet-facing process) holds a login credential (secret id or token) that can read *every* path its policy allows, and keeps it alive; adds a TLS client and CA config to the service. Removes the tmpfs file. Net: slightly worse, mostly because of the long-lived login credential in the exposed process |
| **Operational complexity** | one more container, agent config and template per secret; restart after rotation | as A, no restarts; start-up order stops mattering; `check-config --secrets` catches mistakes before deploying | no sidecar; OpenBao address, CA, auth and refs in Ringmaster's config; debugging OpenBao problems moves into Ringmaster's logs |
| **Code size (estimate)** | 0 (one docs page) | about 400 to 600 lines plus tests: a `SecretCell` type, a poller task, swapping in five holders, start-up wait, `check-config` output, metrics/alert | phase 1's swapping plus about 700 to 1000 lines: config, login methods, KV read, renewal/re-login loop, error mapping, alerts; plus tests. `vaultrs` would save perhaps 150 of those lines and add 14 crates |
| **Testability** | n/a | plain files in a temp dir; existing wiremock harness; deterministic (call the poller with an explicit time, like `Watchdog::check`) | wiremock for the API (login, KV, renew, `403`, `503` sealed); a real-server smoke test needs the `bao` release binary in CI (no Docker), outside the required checks |
| **Fit with the design** | invariant 6 unchanged | invariant 6 unchanged (still env or `_FILE`); fits invariants 1 and 10 (degrade, alert, never `/healthz`) | invariant 6 gains a third source; a new external dependency at start-up; must follow invariant 10 (bounded tasks) and the redirect rule of the LLM transport |
| **Who benefits** | anyone with an agent | anyone with any file-based secret delivery: OpenBao/Vault agents, Kubernetes Secrets, Docker/Compose secrets, sops, 1Password Connect, systemd credentials | only OpenBao/Vault users who cannot or will not run an agent |

## Recommendation

1. **Build phase 1.** It solves the actual pain (rotation without a restart,
   the start-up crash loop, broken renders, unverifiable configs) for every
   file-based secret source, not only OpenBao, with no new external
   dependency in the service.
2. **Write the generic guide** (`docs/openbao-agent.md` or a README section)
   with the agent pattern as the supported way to use OpenBao or Vault.
3. **Do not build phase 2 now.** Revisit it only if a deployment cannot run
   an agent (for example a single binary under launchd on a Mac with no
   container runtime), or if the number of secrets makes agent templates a
   real burden. If it is built: refs keyed by the existing variable names,
   AppRole and token file first, Kubernetes/JWT later, hand-written on
   `reqwest`, no redirects, in-memory cache only.

## Phase 1 in detail: better `_FILE` secrets

### Config

```toml
[secrets]
# Re-read every secret given as <NAME>_FILE this often and use a changed
# value from then on. 0 = never (read at start-up only, as before).
reload_interval_secs = 30
# At start-up, wait this long for <NAME>_FILE files that are named but not
# there yet (or empty), then give up with an error naming them.
startup_wait_secs = 120
# After the webhook secret changes, also accept signatures made with the
# previous one for this long (0 = never). The ring app's secret is changed
# by hand, so the two cannot switch at the same moment.
webhook_previous_secret_grace_secs = 900
```

All three have defaults; an existing config without `[secrets]` behaves as
today except that `_FILE` secrets are re-read (or keep `reload_interval_secs
= 0` as the default for a release if that is preferred; see the open
questions).

### Mechanism

- A `SecretCell` holds the current value of one secret (an `Arc` behind a
  `std::sync::RwLock`, or `arc-swap` if lock contention ever shows; no new
  dependency needed) plus where it came from (`Env`, `File(path)`) and a
  SHA-256 fingerprint of the value (`sha2` is already a dependency) for
  change detection. Its `Debug` prints the variable name and source only.
- Values from plain environment variables never change; only `File`
  sources are polled.
- One poller task (spawned in `serve`, ended by `run_service` like the
  watchdog) runs every `reload_interval_secs`: for each `File` cell it
  re-opens the path (so renamed-over files are seen), reads at most 64 KiB,
  requires UTF-8, trims, and compares the fingerprint. The read is bounded
  by a timeout and registered with `Health::blocking`, as invariant 10
  requires for blocking work. A read is cheap (a tmpfs file), so polling
  beats inotify: no new dependency, works through bind mounts and
  Kubernetes' symlink swaps, and is deterministic in tests (call
  `poll(now)` directly).
- A changed value is validated with the same rules as at start-up (webhook
  secret at least 32 characters, valid header value, not `<no value>`). A
  valid one is swapped in, logged as `secret reloaded` with the variable
  name, and counted. An invalid, empty or missing one is **not** swapped in:
  the last good value stays, a warning is logged, and the cell is marked
  failing.
- Consumers read the cell when they need the value:
  - webhook: per request; during the grace window both the current and the
    previous secret are tried (each with the constant-time `verify_slice`;
    a match on the previous one is logged and counted so the operator sees
    the ring app has not been updated yet);
  - ntfy (and the Slack relay when it lands): per request;
  - LLM and classifier clients: build the credential header from the cell
    per request (still `credential_header`, still sensitive);
  - MCP: `McpBackend::connect` takes the headers from the cell, so every new
    session uses the current value; on a reload, sessions of that server
    are closed at their next idle check (or immediately, a cheap addition)
    so the next call reconnects with the new credential;
  - spoken codes: optional (codes change rarely). If included, the
    `AuthCodes` is rebuilt and swapped as a whole; the lockout state lives
    in the database and is unaffected; new forms are registered with
    `register_secret` (old forms stay registered, which is harmless).
- `redact_credentials` callers pass the current and the previous value of
  each cell, so an error echoing a just-rotated credential is still
  redacted.

### Start-up

- For each secret that is needed (the same rules as today: a provider in
  use, `require_signature`, a configured code) and given as `NAME_FILE`:
  if the file is missing or empty, `serve` logs once per secret
  `waiting for RINGMASTER_WEBHOOK_SECRET_FILE (path) to appear` and polls
  until `startup_wait_secs`, then exits with an error naming every secret
  still missing. SIGTERM ends the wait (signals are already watched first
  in `serve`). This replaces the crash loop with one clear message and no
  restart back-off.
- A value that is exactly `<no value>` is refused with a hint: "the
  template rendered a missing field; set `error_on_missing_key = true` in
  the agent's template".
- Optional secrets (ntfy token, MCP credentials, classifier key, an unused
  provider's key) never hold up the start: if their file is missing they
  are warnings as today, and the poller picks them up when they appear.
  This also fixes the current inconsistency where an unreadable
  `NTFY_TOKEN_FILE` stops the service.
- Both `NAME` and `NAME_FILE` set: warning (today `NAME` silently wins).
- A `NAME_FILE` that is set but missing or empty is never treated as "not
  configured" for the webhook secret, even with `require_signature =
  false`: an operator who points at a file means requests to be signed,
  so a missing file must never quietly turn verification off.

### `check-config --secrets`

`check-config` keeps validating the TOML without touching secrets (it runs
in CI against `config.example.toml`). With `--secrets` it also resolves
every secret the config needs and prints one line each:

```
secrets:
  RINGMASTER_WEBHOOK_SECRET   file /run/ringmaster-secrets/webhook_secret   ok (64 chars)
  ANTHROPIC_API_KEY           env                                          ok
  NTFY_TOKEN                  not set                                      optional
  HOME_MCP_TOKEN              file /run/ringmaster-secrets/home_mcp_token   MISSING (needed by mcp server "home")
```

It exits non-zero if a required secret is missing or invalid. It prints
lengths and sources, never values or prefixes.

### Health, metrics and alerts

- `ringmaster_secret_reloads_total{secret, outcome}` (`changed`,
  `unchanged`, `missing`, `invalid`, `unreadable`), where `secret` is the
  variable name from the config, never a value.
- `ringmaster_secret_last_change_seconds{secret}` (time of the last change
  seen), so a rotation can be confirmed from Prometheus.
- `ringmaster_webhook_previous_secret_used_total`.
- `Condition::SecretUnreadable`: raised when a file-backed secret has failed
  to re-read for longer than a few intervals; the alert text names the
  variable and the error class (missing, empty, invalid, permission), never
  the path contents. One alert, reminders and a "recovered" as for every
  condition.
- `/healthz` is **not** affected: a failing re-read leaves the last good
  value in use, and a restart would make things worse (the start-up wait
  would then fail). This follows the rule in invariant 10.

## Phase 2 in detail: native KV v2 references (only if wanted)

Kept here so the shape is settled if it is ever built.

### Config

```toml
[secrets.openbao]
address = "https://bao.example.org:8200"   # no redirects are followed
ca_file = "/run/openbao/ca.pem"            # optional; else the system roots
namespace = ""                             # optional (X-Vault-Namespace)
request_timeout_secs = 10
refresh_secs = 300                         # KV v2 has no lease; re-read this often
startup_timeout_secs = 120

[secrets.openbao.auth]
method = "approle"                         # approle | token_file | kubernetes | jwt
mount = "approle"
role_id_file = "/run/openbao/role_id"
secret_id_file = "/run/openbao/secret_id"
# method = "token_file"
# token_file = "/run/openbao/token"
# method = "kubernetes"
# role = "ringmaster"
# jwt_file = "/var/run/secrets/kubernetes.io/serviceaccount/token"

# Keyed by the variable names Ringmaster already uses, so every *_env key
# and every fixed name (webhook secret, ntfy token) can come from OpenBao
# without a new config key per secret.
[secrets.openbao.refs]
RINGMASTER_WEBHOOK_SECRET = { mount = "secret", path = "ringmaster", field = "webhook_secret" }
ANTHROPIC_API_KEY = { mount = "secret", path = "ringmaster", field = "anthropic_api_key" }
NTFY_TOKEN = { mount = "secret", path = "ringmaster", field = "ntfy_token" }
```

Why refs keyed by variable name rather than a `token_ref` next to every
`token_env`:

- It leaves every existing section and key unchanged (they are all
  `deny_unknown_fields`), and fixed secrets such as the webhook secret have
  no config key to put a `_ref` next to.
- Resolution becomes one chain for every secret: `NAME`, then `NAME_FILE`,
  then a ref; `secret_from_env` grows a third source and every caller
  (including `ringmaster eval` and `check-config --secrets`) gets it for
  free. A name that has a ref *and* `NAME`/`NAME_FILE` set is a
  `check-config` warning.
- A structured `{ mount, path, field }` instead of a `kv://mount/path#field`
  string avoids guessing where the mount ends: mounts can contain `/`, and
  the KV v2 API path is `<mount>/data/<path>`.

### Behaviour

- **Login.** All four methods are one `POST /v1/auth/<mount>/login` with a
  small JSON body (`role_id`/`secret_id`, or `role`/`jwt`), returning
  `auth.client_token`, `auth.lease_duration` and `auth.renewable`. The token
  file method skips the login and re-reads the file when it changes (as in
  phase 1). Credentials for the login (role id, secret id, JWT) come from
  files, are re-read before every login (Kubernetes rotates the projected
  service account token), and are never logged.
- **Reading.** `GET /v1/<mount>/data/<path>` returns the fields under
  `data.data` and the version under `data.metadata.version`. Each distinct
  `(mount, path)` is read once per refresh, however many refs point into
  it. KV v2 answers with `lease_duration: 0`, so refresh is on
  `refresh_secs`, not on a lease.
- **Token renewal.** Renew with `POST /v1/auth/token/renew-self` at about
  two thirds of the lease. When the renewal is capped by the token's
  `max_ttl` (the server answers with a shorter `lease_duration` and a
  warning) or fails with `403`, log in again. Re-login uses bounded
  exponential back-off. A secret id that has expired or run out of uses
  makes re-login fail: alert, keep the cached values.
- **Start-up.** Required refs (as in phase 1) must resolve within
  `startup_timeout_secs`, else `serve` exits naming them. A field that is
  missing from an existing secret is an error naming the ref (never the
  other fields). `check-config --secrets` logs in and reads every ref.
- **Runtime outages.** OpenBao down, sealed (`503`), a `403` after a policy
  change or a network problem: keep the last good values (KV secrets do not
  expire), count the failure, and raise `Condition::SecretStoreUnavailable`
  after a few failed refreshes. Never `/healthz`, never a failed job. Each
  request is bounded by `request_timeout_secs`; the refresh loop is one task
  ended by `run_service`.
- **No disk cache.** Values live in memory only. Writing them under `/data`
  would put secrets into the database volume and its backups.
- **No redirects.** An HA standby can answer with a redirect to the active
  node; following it would replay the token header to whatever host the
  redirect names (reqwest strips `Authorization` on cross-host redirects
  but not `X-Vault-Token`). Like the LLM `Transport`, the client disables
  redirects and reports them; the operator points `address` at the active
  node or a load balancer.
- **Header.** Both servers accept `X-Vault-Token` and
  `Authorization: Bearer <token>` (checked). Use either, marked sensitive
  via `credential_header`.
- **Client.** Hand-written on `reqwest` (already in the tree with rustls and
  the platform verifier; a custom CA is added from `ca_file`). The five
  calls need perhaps 150 lines of request and response types; `vaultrs`
  would save those and add 14 crates (see [Options](#options)), so it is not
  worth it here.

### Metrics and alerts (phase 2 additions)

- `ringmaster_secret_store_requests_total{op, outcome}` (`op`: `login`,
  `renew`, `read`; `outcome`: `ok`, `denied`, `sealed`, `unreachable`,
  `error`).
- `ringmaster_secret_store_token_ttl_seconds`.
- `Condition::SecretStoreUnavailable` (alert only).

## Failure modes

| Situation | Today | Phase 1 | Phase 2 |
|---|---|---|---|
| Secret file not rendered yet at start-up | exits; container restart loop with back-off | waits up to `startup_wait_secs`, then exits naming the files | waits up to `startup_timeout_secs` for OpenBao |
| File renders `<no value>` | used as the secret (webhook: refused for length; keys: `401`s) | refused with a hint about `error_on_missing_key` | n/a (missing field is an error) |
| File empty | treated as unset (webhook: refuses to start with the default `require_signature`) | waits at start-up; at runtime keeps the last good value and alerts | n/a |
| Secret rotated | old value until a restart | new value within `reload_interval_secs`; webhook also accepts the previous one during the grace window | new value within `refresh_secs` |
| Ring app updated after Ringmaster | n/a | previous secret accepted during the grace window; afterwards `401` and the recording is lost (the app does not retry 4xx) | same |
| File deleted or unreadable at runtime | not noticed (never re-read) | last good value kept; `SecretUnreadable` alert; healthy | n/a |
| Single-file bind mount | works at start-up; rotation never seen | same: rotation never seen. The guide says to mount the directory; `check-config --secrets` cannot detect this | n/a |
| OpenBao unreachable or sealed at start-up | n/a (agent's problem) | n/a (agent's problem) | waits, then exits naming the refs |
| OpenBao unreachable or sealed at runtime | n/a | n/a | last good values kept; alert after a few failures |
| Token expired / max TTL reached | n/a | n/a | re-login; if that fails, alert and keep values |
| Secret id expired | n/a (agent's problem) | n/a | re-login fails: alert, keep values; a restart would fail start-up, so `/healthz` stays healthy |
| Policy no longer allows a path (`403`) | n/a | n/a | that ref keeps its last value; alert names the ref |
| `NAME` and `NAME_FILE` both set | `NAME` wins silently | warning | warning (also for a ref) |
| `NTFY_TOKEN_FILE` unreadable | service does not start | warning; picked up when readable | n/a |

## Secret hygiene

Already in place and kept: values only from env, files (and, in phase 2,
refs); `Secrets` redacting `Debug`; sensitive `HeaderValue`s;
`redact_credentials` on every error built from a server reply; no
redirects for credential-bearing clients; `tests/log_redaction.rs`.

Additions proposed:

- A `SecretString` newtype (redacting `Debug` and `Display`, `zeroize` on
  drop) used by `Secrets`, `SecretCell` and the phase 2 cache. `zeroize` is
  already in the dependency tree (via rustls and others), so it adds no new
  crate. This is defence in depth only: copies inside `reqwest`/`hyper`
  header maps are not zeroed, so do not claim more than "Ringmaster's own
  copies are cleared".
- Bounded `_FILE` reads (64 KiB, UTF-8), so a mistaken path such as a log
  file is refused rather than read into memory and treated as a key.
- Metrics labels and alert text carry variable names only. Variable names
  are config, not secrets.
- Phase 2: the OpenBao token, role id, secret id and JWT are `SecretString`s;
  login and read errors go through `redact_credentials` with the token and
  the secret id; KV responses are parsed and dropped (never logged, even at
  `debug`); `tests/log_redaction.rs` gains a case with rotated values and
  an OpenBao mock that echoes headers. OpenBao tokens look like `s.` plus
  random characters and Vault tokens like `hvs.`; redaction must not depend
  on either prefix.
- gitleaks: test fixtures for phase 2 use obviously fake tokens; if a
  default rule matches one (Vault token rules exist), add a narrow,
  commented allowlist entry as `AGENTS.md` describes, never a broad one.

## OpenBao and Vault compatibility

For the calls this design uses, OpenBao 2.x and HashiCorp Vault behave the
same. Checked locally against OpenBao 2.7.3 and Vault 2.2.2 dev servers
with the same script:

| Call | OpenBao 2.7.3 | Vault 2.2.2 |
|---|---|---|
| `POST auth/approle/login` | `auth.client_token`, `lease_duration`, `renewable: true` | same |
| `GET secret/data/<path>` (KV v2) | `data.data`, `data.metadata.version`, `lease_duration: 0` | same |
| missing path inside the policy | `404` | `404` |
| path outside the policy, bad token | `403` | `403` |
| soft-deleted latest version | `404` with `data.metadata.deletion_time` set | (same per docs; not run) |
| `renew-self` past `token_max_ttl` | capped `lease_duration` plus a warning | same text |
| sealed | `503`, `{"errors":["Vault is sealed"]}` | `503` per docs |
| `Authorization: Bearer` instead of `X-Vault-Token` | accepted | accepted |
| token format | `s.<random>` | `hvs.<random>` |

Differences that matter:

- **Token format.** OpenBao issues `s.`/`b.`/`r.` tokens; Vault issues
  `hvs.`/`hvb.`/`hvr.`. Nothing in Ringmaster should parse or check token
  prefixes (OpenBao migration guide).
- **Namespaces.** OpenBao has had namespaces since 2.3, with the same
  `X-Vault-Namespace` header and path forms as Vault Enterprise, so an
  optional `namespace` setting covers both.
- **Plugins.** OpenBao ships fewer built-in plugins than Vault; KV v2,
  AppRole, token, JWT/OIDC and Kubernetes auth are all built in to both.
- **`sys/health` fields** differ (Vault adds `enterprise`,
  `performance_standby`, clock-skew fields); only `initialized`, `sealed`
  and `standby` are common, so a health probe must use only those, or not
  be used at all (the KV read itself is the real check).
- **Licences.** Ringmaster would only speak the HTTP API, so the Vault
  server's BUSL licence does not affect it. `vaultrs` (if ever used) is MIT.
- **Agent.** `bao agent` and `vault agent` take the same configuration
  shape for AppRole auto-auth and templates, so the phase 1 guide can cover
  both with a note on the binary name.

## Test plan

Phase 1 (all without Docker or network):

- `SecretCell` and the reader (unit, `src/config.rs` or a new
  `src/secrets.rs`): missing file, empty file, whitespace only, trailing
  newline, `<no value>`, over 64 KiB, non-UTF-8, permission denied,
  replaced by rename (new inode) is seen, unchanged content is not a
  change, an invalid new value keeps the old one, `Debug` never prints the
  value.
- Start-up wait: a file that appears after a short delay lets `serve`
  continue; one that never appears ends with an error naming the variable;
  SIGTERM (the cancellation token) ends the wait; optional secrets never
  wait.
- `tests/pipeline.rs`, with the poller called directly (no sleeping):
  - rotate the webhook secret file: a request signed with the new secret is
    accepted; one signed with the old secret is accepted within the grace
    window (counted) and refused with `401` after it;
  - rotate `NTFY_TOKEN_FILE`: the wiremock ntfy server sees the new bearer;
  - rotate an LLM key file: the next model request carries the new header
    (via `meta(&h)`);
  - rotate an MCP token file: the next session carries the new header;
  - delete a file at runtime: jobs keep running with the old value, the
    watchdog raises `SecretUnreadable` (via `alerts(&h)`), `/healthz` stays
    `200`, the alert text holds no value.
- `tests/log_redaction.rs`: old and new values of a rotated secret never
  appear in the logs, including when a mock server echoes them back.
- `check-config --secrets`: ok, missing required, missing optional, invalid;
  output never contains a value; exit codes.
- `config.example.toml` gains a commented `[secrets]` section and still
  passes `check-config`.

Phase 2 (if built):

- wiremock OpenBao: AppRole login, KV v2 read, `renew-self`, capped renewal
  leading to re-login, `403` on read, `503` sealed, a redirect (not
  followed, reported), a missing field, a soft-deleted secret, a slow
  server (bounded by `request_timeout_secs`).
- Start-up: unreachable OpenBao waits and then exits naming the refs;
  `check-config --secrets` reports per ref.
- Runtime: OpenBao goes away after start-up: jobs run with cached values,
  `SecretStoreUnavailable` raised and recovered, `/healthz` unaffected.
- A smoke test against a real server: download the pinned `bao` release
  tarball in CI, verify it against the release's `checksums.txt`, run
  `bao server -dev` on localhost and run an ignored-by-default test against
  it. Keep it out of the required checks.

## Proposed follow-up issues

Not filed. Suggested titles and scope:

1. **docs: using OpenBao or Vault through an agent and `_FILE`**: generic
   guide with a Compose example (agent sidecar, shared tmpfs *directory*,
   AppRole files, `error_on_missing_key = true`, file owned by uid 65532,
   `perms = "0400"`), a Kubernetes note (no `subPath`), and the
   `docker-compose.example.yml` comments. No code.
2. **feat: reload `_FILE` secrets without a restart**: `SecretCell`, the
   poller, swapping in the webhook, ntfy, LLM, classifier and MCP holders;
   `[secrets] reload_interval_secs`; metrics. The Slack relay's token
   should use the same cell from the start.
3. **feat: accept the previous webhook secret for a grace window after
   rotation**: `webhook_previous_secret_grace_secs`, counter, tests.
4. **feat: wait for secret files at start-up and explain broken renders**:
   `startup_wait_secs`, `<no value>` detection, optional secrets never
   block, `NTFY_TOKEN_FILE` unreadable becomes a warning, warning when
   `NAME` and `NAME_FILE` are both set.
5. **feat: `check-config --secrets`**: resolve every required and optional
   secret and report source and status only.
6. **feat: alert when a file-backed secret cannot be re-read**:
   `Condition::SecretUnreadable`, never `/healthz`.
7. **chore: secret hygiene**: `SecretString` with `zeroize`, bounded
   `_FILE` reads; `tests/log_redaction.rs` cases for rotated values.
8. **feat (optional): reload spoken authorisation codes**: rebuild and swap
   `AuthCodes`; only if codes are expected to change without a restart.
9. **feat (phase 2, only if wanted): native OpenBao/Vault KV v2
   references**: `[secrets.openbao]`, AppRole and token file auth, refs
   keyed by variable name, renewal and re-login, in-memory cache,
   `SecretStoreUnavailable`; Kubernetes/JWT as a follow-on. Needs an
   update to invariant 6 in `AGENTS.md`.

Issues 2 to 7 touch the same code and could be two PRs: 2 + 3 + 6
(runtime) and 4 + 5 + 7 (start-up and checks).

## Open questions for the owner

1. **Is phase 2 wanted at all?** Is there a deployment (now or planned)
   where running an agent next to Ringmaster is impractical, for example a
   bare binary on a Mac? If not, phase 2 stays a parked design.
2. **Webhook rotation grace window.** Is accepting the previous secret for
   a while acceptable, and how long (the proposal says 15 minutes)? The
   alternative is that recordings sent between the two changes are refused
   and lost, because the app does not retry a `401`.
3. **Default for `reload_interval_secs`.** On by default (30 s) or off by
   default for one release (opt-in)? Re-reading a tmpfs file every 30 s is
   negligible, but it changes behaviour for anyone relying on "the file is
   read once".
4. **Default for `startup_wait_secs`.** 120 s, or fail fast (0) as today and
   leave waiting to the orchestrator?
5. **Which secrets will move to OpenBao?** If it is only the webhook secret,
   issues 2 and 3 could start with the webhook alone and cover the other
   holders later.
6. **Spoken codes.** Should rotating a code take effect without a restart
   (issue 8), or is a restart fine for something that changes rarely?
7. **Single-file mounts.** The rotation work only helps if the secret's
   directory is mounted, not the file itself. Is that acceptable as a
   documented requirement, or should Ringmaster try to detect a stale
   single-file mount (it cannot do so reliably)?
8. **Phase 2 details, if wanted:** custom CA or system roots? Namespaces?
   Is response-wrapped secret id delivery needed?

## Appendix: what was checked

On 2026-12-11, in a workspace without Docker:

- OpenBao 2.7.3 `linux_amd64` release tarball from the project's GitHub
  release, verified against the release `checksums.txt`, run as `bao server
  -dev` on `127.0.0.1`. HashiCorp Vault 2.2.2 run the same way on another
  port. Neither was reachable from outside the workspace; no other server
  was contacted.
- On both: KV v2 mount `secret/` (dev default), an AppRole role with
  `token_ttl=60s` and `token_max_ttl=180s`, a read-only policy on
  `secret/data/app/*`, then with `curl`: login, KV read, missing path, path
  outside the policy, bad token, `renew-self` with an increment past
  `max_ttl`, `Authorization: Bearer` instead of `X-Vault-Token`,
  `sys/health`. On OpenBao also: soft-deleted secret, read of a specific
  version, reads while sealed.
- `bao agent` with AppRole auto-auth (`role_id_file_path`,
  `secret_id_file_path`, `remove_secret_id_file_after_reading = false`), a
  template with `perms = "0400"` and `static_secret_render_interval = "5s"`:
  first render, a KV update rendered within the interval as a **new inode**
  (rename, not in-place write); a template referencing a missing field
  rendered `<no value>` by default and left no file with
  `error_on_missing_key = true` (logged `map has no entry for key`).
- `cargo deny check licenses bans sources` on a scratch copy of this
  repository with `vaultrs` 0.8.0 (`rustls` feature) added: licences, bans
  and sources ok; 14 new crates in the lock file. (`cargo deny check
  advisories` fails on `main` itself at the time of writing because of
  `serde_json` and yanked-crate advisories, unrelated to this design.)

## Sources

- OpenBao KV v2 API: <https://openbao.org/api-docs/secret/kv/kv-v2/>
- OpenBao AppRole API: <https://openbao.org/api-docs/auth/approle/> and
  concepts: <https://openbao.org/docs/auth/approle/>
- OpenBao token API (`renew-self`, `lookup-self`):
  <https://openbao.org/api-docs/auth/token/>
- OpenBao JWT/OIDC and Kubernetes auth: <https://openbao.org/docs/auth/jwt/>,
  <https://openbao.org/docs/auth/kubernetes/>
- OpenBao `sys/health`: <https://openbao.org/api-docs/system/health/>
- OpenBao Agent templates (`error_on_missing_key`,
  `static_secret_render_interval`, `exit_on_retry_failure`):
  <https://openbao.org/docs/agent-and-proxy/agent/template/>
- OpenBao Agent AppRole auto-auth:
  <https://openbao.org/docs/agent-and-proxy/autoauth/methods/approle/>
- OpenBao response wrapping: <https://openbao.org/docs/concepts/response-wrapping/>
- OpenBao migration guide (API compatibility, token formats, plugins):
  <https://openbao.org/docs/guides/migration/>
- OpenBao namespaces: <https://openbao.org/blog/namespaces-announcement/>
- Vault KV v2 API: <https://developer.hashicorp.com/vault/api-docs/secret/kv/kv-v2>
- Vault AppRole API: <https://developer.hashicorp.com/vault/api-docs/auth/approle>
- Vault tokens (prefixes, TTLs, renewal):
  <https://developer.hashicorp.com/vault/docs/concepts/tokens>
- Kubernetes Secrets (volume updates, `subPath`):
  <https://kubernetes.io/docs/concepts/configuration/secret/>
- `vaultrs`: <https://github.com/jmgilman/vaultrs>, <https://crates.io/crates/vaultrs>

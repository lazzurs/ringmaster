# Design: handing development issues to coding agents

Status: investigation and proposal for
[#39](https://github.com/lazzurs/ringmaster/issues/39). Nothing here is built
yet. Facts were checked on 2026-11-29. This field changes monthly, so
re-check the versions before building anything. Claims marked
**(unverified)** could not be confirmed from a primary source.

## Contents

- [Problem and goals](#problem-and-goals)
- [Summary of the recommendation](#summary-of-the-recommendation)
- [ACP in brief](#acp-in-brief)
- [The agents](#the-agents)
- [Where the agent runs](#where-the-agent-runs)
- [Recommendation](#recommendation)
- [End-to-end flow](#end-to-end-flow)
- [How it fits the queue and the invariants](#how-it-fits-the-queue-and-the-invariants)
- [Permissions](#permissions)
- [Security model](#security-model)
- [Voice control](#voice-control)
- [Choosing the agent](#choosing-the-agent)
- [Limits](#limits)
- [Graceful degradation](#graceful-degradation)
- [Phase 2: an ACP session host](#phase-2-an-acp-session-host)
- [Open questions for the owner](#open-questions-for-the-owner)
- [Proposed follow-up issues](#proposed-follow-up-issues)
- [Appendix: spike](#appendix-spike)
- [Sources](#sources)

## Problem and goals

The aim is to say "work on zmail issue 512" or "file and fix: the search box
loses focus" into the ring, and later get an ntfy notification with a link
to a pull request. Ringmaster's jobs today take minutes and run on one
distroless container. A coding task takes hours, needs a checkout and a
toolchain, and runs code nobody has reviewed.

Goals:

1. **Voice to pull request.** Ringmaster finds the repo and issue (or files
   the issue first), starts an agent, and reports the result. The result is
   a pull request. Nothing is ever merged by the agent or by Ringmaster.
2. **Fits Ringmaster as it is.** No job is held open for hours, no thread or
   connection stays alive past its bound, and one slow or broken session
   cannot affect recordings (AGENTS.md invariants 9 and 10). The image stays
   distroless. The agent runs elsewhere.
3. **Safe when the instructions are hostile.** Issue text, repository files
   and web pages can carry prompt injection. Whatever the agent can do must
   be acceptable assuming it has been talked into doing it. Approvals are a
   convenience on top of that, not the boundary.
4. **Controllable by voice.** You can ask how a task is going, stop it, and
   answer the agent's question.
5. **Bounded cost.** Sessions have a time limit, a budget limit and a
   concurrency limit, and Ringmaster alerts on stuck ones.

Non-goals: an IDE, reviewing code by voice, merging, deploying, and running
agents on the Ringmaster host itself.

## Summary of the recommendation

**ACP is not the best first step.** The best first step is a **coding task
record in Ringmaster's database, plus a CI-hosted agent run**:

- Private repos use a Gitea Actions workflow. Public repos use a GitHub
  Actions workflow.
- Ringmaster starts the run with one bounded API call (`workflow_dispatch`),
  then polls the run and the pull request from its normal worker loop until
  the run ends. It then sends the link.
- The agent runs headless (Claude Code `claude -p`, `codex exec` or
  `vibe -p`). It runs in a job that holds **no git write credential**.
- A second, deterministic job checks the diff, pushes a branch and opens the
  pull request. Branch protection makes merging a human act.

This needs no long-lived connection and no new public route. It reuses the
runners and private-repo access the owner already has, and it works the same
for all three agents.

ACP is the right tool for a later phase, if per-command interactive approval
turns out to be worth having. Then a small **session host** runs next to the
agent, in a per-task Coder workspace. It holds the stdio ACP connection for
hours and exposes a narrow, pollable HTTP API that Ringmaster calls with
bounded requests. Ringmaster maps the agent's `session/request_permission`
calls onto its existing policies and ntfy Approve/Deny.

Ringmaster itself should never hold an ACP connection. A restart would kill
the session, and a held connection breaks invariant 10.

## ACP in brief

The [Agent Client Protocol](https://agentclientprotocol.com) is JSON-RPC 2.0
between a *client* (an editor, or Ringmaster) and a coding *agent*.

| Topic | State on 2026-11-29 |
|---|---|
| Versions | v1 is stable; `protocolVersion` is the integer `1`. v2 was a Draft from 2026-07-20 and has been a **Preview** since 2026-11-20 (prompt `messageId` and `idempotencyKey`, `tool_call/cancel`, a replay marker on resume, subagents, no JSON-RPC batches). [v2 preview](https://agentclientprotocol.com/announcements/acp-v2-preview.md), [updates](https://agentclientprotocol.com/updates.md) |
| Transport | The spec defines **stdio only**, newline-delimited JSON-RPC to a subprocess. Custom transports are allowed. A Streamable HTTP and WebSocket transport is an RFD at **Draft** and is not normative. [transports](https://agentclientprotocol.com/protocol/v1/transports.md), [HTTP/WS RFD](https://agentclientprotocol.com/rfds/streamable-http-websocket-transport.md). The Rust SDK ships an HTTP+SSE/WebSocket transport crate anyway (`agent-client-protocol-http`); see the [appendix](#appendix-spike). |
| Lifecycle | `initialize` → optional `authenticate` → `session/new` (with `cwd`, `mcpServers`, optional `systemPrompt`) → `session/prompt` → `session/update` notifications (message chunks, tool calls, plans) → the prompt's response with a `stopReason`. Also `session/cancel` (a notification), `session/load` (replays history), `session/resume` (no replay), `session/list`, `session/close`, `session/delete`, `session/set_mode` and config options. [overview](https://agentclientprotocol.com/protocol/v1/overview.md) |
| Permissions | The agent sends `session/request_permission {sessionId, toolCall, options[]}` and **waits** for the answer. Options have a `kind`: `allow_once`, `allow_always`, `reject_once` or `reject_always`. The answer is `selected` with an `optionId`, or `cancelled`. After `session/cancel` the client must answer every pending request with `cancelled`. A tool call has a `kind` (`read`, `edit`, `delete`, `move`, `search`, `execute`, `think`, `fetch`, `switch_mode`, `other`), a `title`, `locations` and an agent-specific `rawInput`. [tool calls](https://agentclientprotocol.com/protocol/v1/tool-calls.md) |
| Questions | Agents can ask structured questions with `elicitation/create` (form or URL mode; stable since 2026-07-22). The client must advertise `clientCapabilities.elicitation`. [elicitation](https://agentclientprotocol.com/protocol/v1/elicitation.md) |
| Client services | Optional `fs/read_text_file` and `fs/write_text_file`, and `terminal/*`. The agent uses them only if the client advertises them. Ringmaster would advertise neither: the agent works on its own disk. |
| Rust SDK | [`agent-client-protocol`](https://crates.io/crates/agent-client-protocol) 5.6.1 (2026-11-25), Apache-2.0. It had eight minor releases in November 2026 and went from major 3 to 5 in one week, so it changes fast. Its v1 API is stable under semver; everything v2 is behind `unstable_*` features. It provides transports for stdio, byte streams, lines and in-process channels, plus a subprocess launcher. |

What this means for Ringmaster:

- **`session/prompt` is one request that lasts the whole turn**, which can be
  hours, and a permission request blocks the agent until it is answered. Whatever
  holds the connection must stay up for the whole session. The holder must
  not be Ringmaster (see [Phase 2](#phase-2-an-acp-session-host)).
- The permission request carries exactly what Ringmaster's policies match on:
  a name (`kind`) and JSON arguments (`rawInput`). But `rawInput` is
  agent-specific, so it needs normalising before it can be matched.
- `allow_always` lets the agent remember a decision, and Ringmaster could no
  longer check later calls. Ringmaster should only ever pick `allow_once` or
  `reject_once`.

## The agents

| | Claude Code | Codex (OpenAI) | Mistral Vibe |
|---|---|---|---|
| ACP | Through an adapter: [`@agentclientprotocol/claude-agent-acp`](https://github.com/agentclientprotocol/claude-agent-acp) v0.113.0 (2026-11-26, Apache-2.0). It was formerly Zed's `claude-code-acp`; the move to the ACP org is inferred from the package names. It is built on the Claude Agent SDK and supports v1 and v2. | Through an adapter: [`@agentclientprotocol/codex-acp`](https://github.com/agentclientprotocol/codex-acp) v2.12.1 (2026-11-26). It drives the Codex App Server. **No native ACP** was found in the Codex CLI (unverified beyond one code search). Codex's own protocol is the App Server, a JSON-RPC protocol of its own. | **Native**: the `vibe-acp` executable ([docs](https://github.com/mistralai/mistral-vibe/blob/main/docs/acp-setup.md)), v3.1.x. It sends `request_permission` with `allow_once`, `allow_always` and `reject_once`, and supports modes and form elicitation. |
| Headless without ACP | `claude -p` with `--output-format stream-json`, `--permission-mode`, `--allowedTools`, `--max-budget-usd`, `--permission-prompts none` (prompts are denied automatically), `--bare`. [headless](https://code.claude.com/docs/en/headless) | `codex exec` with `--json` (JSONL events), `--sandbox read-only\|workspace-write\|danger-full-access` and `--output-schema`. It is read-only by default. [non-interactive](https://learn.chatgpt.com/docs/non-interactive-mode) | `vibe -p` with `--output json\|streaming`, `--max-turns`, `--max-price`, `--max-tokens`, `--time-limit`, `--enabled-tools` and `--auto-approve`. Calls that need approval are denied unless auto-approved. [programmatic mode](https://github.com/mistralai/mistral-vibe/blob/main/docs/programmatic-mode.md) |
| Auth | `ANTHROPIC_API_KEY`, `apiKeyHelper`, or `CLAUDE_CODE_OAUTH_TOKEN` (`claude setup-token`, a paid plan). The adapter only offers terminal login methods. [auth](https://code.claude.com/docs/en/authentication.md) | `CODEX_API_KEY` or `OPENAI_API_KEY`, or ChatGPT login (device auth, or a copied `auth.json`). [auth](https://learn.chatgpt.com/docs/auth) | `MISTRAL_API_KEY`, or a browser sign-in to a Mistral account. [keys](https://docs.mistral.ai/vibe/code/cli/api-keys-profiles) |
| Subscription in automation | Anthropic's terms allow the unmodified binary with your own plan. Products, Agent SDK ones included, should use API keys. A May 2026 plan to bill `claude -p` and Agent SDK use from a separate credit was reported **paused** in June 2026 (support page; unverified whether it has been rescheduled). [legal](https://code.claude.com/docs/en/legal-and-compliance.md), [plan use](https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan) | A ChatGPT login works for the CLI. `openai/codex-action` documents API keys only. | Le Chat Pro includes Vibe, with overage at API rates. An API key works everywhere. |
| Permission and sandbox model | Modes: Manual (`default`), `acceptEdits`, `plan`, `dontAsk`, `auto`, `bypassPermissions`. Allow and deny rules per tool. No OS sandbox of its own in headless CI; the container is the sandbox. | OS sandbox (`workspace-write`, network off by default) and approval policy `on-request`, `never` or `granular`. An optional reviewer agent can answer approvals. [approvals](https://learn.chatgpt.com/docs/agent-approvals-security.md) | Approval modes `ask`, `accept-edits`, `smart-approve` and `auto-approve`. Per-tool `always`, `ask` or `never`, bash allow and deny lists, and trusted folders. [permissions](https://docs.mistral.ai/vibe/code/safety-approvals-permissions) |
| Cost control per run | `--max-budget-usd` (with `-p`). | No per-run money cap found (unverified). Use a project budget on the key. | `--max-price`, `--max-tokens`. Devstral 2 costs $0.40 in and $2.00 out per million tokens. [pricing](https://mistral.ai/en/pricing) |
| Official CI action | [`anthropics/claude-code-action`](https://github.com/anthropics/claude-code-action) (GitHub only). Community Gitea ports are beta. | [`openai/codex-action`](https://github.com/openai/codex-action). It does not open PRs itself. | None found. |

All three run headless with JSON output and a way to deny anything that
would prompt. A CI design therefore does not need ACP for any of them. For
ACP, Vibe is the cleanest target because it is native. Claude Code and Codex
go through adapters that track their CLIs closely.

Other ACP agents in the [registry](https://agentclientprotocol.com/get-started/registry.md),
which lists 46: Gemini CLI, goose, OpenCode, Cline, GitHub Copilot CLI,
Cursor, OpenHands and others. Headless ACP *clients* already exist too:
[acpx](https://github.com/openclaw/acpx), Orca CLI, acp-runner, and Matrix,
Telegram and Discord bridges. See the
[client list](https://agentclientprotocol.com/get-started/clients.md).

## Where the agent runs

| Runtime | Isolation | Private Gitea repos | Setup effort | Cost | Fit with Ringmaster's queue and invariants |
|---|---|---|---|---|---|
| **Gitea Actions job** (agent CLI headless in a job container) | A container per job, gone afterwards. The job token covers one repo, and job-level `permissions:` can make it read-only. Egress is whatever the runner's network allows. | Native. | Low: one shared workflow plus an image with toolchains and agent CLIs. The runners already exist. | Runner time is free. You pay only for the model. | **Good.** Starting is one bounded API call (`POST .../actions/workflows/{id}/dispatches`, Gitea 1.24+). Progress is polled. Stop is "cancel run". No interactive approvals. Questions become issue comments plus a new run. |
| **GitHub Actions job** (`claude-code-action`, `codex-action` or the same CLI workflow) | GitHub-hosted VM per job. Fine-grained `permissions:`. | Not applicable; this path is for public repos. | Low. | Free minutes on public repos, plus the model. | **Good**, the same as Gitea. |
| **Coder workspace per task**, with our own session host (ACP over stdio inside the workspace) | A workspace per task from a template. The agent can be run as a separate user. Egress filtering through Agent Firewall needs a Premium licence; the standalone MIT [`coder/boundary`](https://github.com/coder/boundary) needs `CAP_NET_ADMIN` or Landlock. | Native: workspaces already reach Gitea. | Medium: a template, a session-host binary, and Ringmaster's client for it. | Coder Community is free. The workspace uses home-server resources. | **Good for Phase 2.** The long connection lives in the workspace. Ringmaster polls the host's HTTP API with bounded calls, so a Ringmaster restart loses nothing. Interactive approvals are possible. |
| **Coder Tasks / AgentAPI** | | | | | **Gone.** Tasks were removed from mainline in v2.37 (2026-09-01) and survive only in a Premium ESR. [AgentAPI](https://github.com/coder/agentapi) is archived. The Coder CLI in the owner's workspaces (v2.39) has no `task` command. |
| **Coder Agents** (agent loop in the Coder control plane, tools run in a workspace; Chats API under `/api/v2`) | Model keys stay in the control plane, never in the workspace, which is a strong property. | Native. | Medium: enable it and configure models. | Free on Community for small teams, capped at 5 concurrently active agents. [licensing](https://coder.com/docs/@main/coder-agents/licensing-usage.md) | Plausible: create chat, poll, send message. But it is **Coder's own agent**, not Claude Code, Codex or Vibe. Its "ACP subagents" can drive Claude Code or Codex in the workspace, but they are experimental and **auto-approve** every permission request, which removes Ringmaster's say. [ACP subagents](https://coder.com/docs/@main/coder-agents/acp-subagents.md) |
| **Plain container per task** (Docker on the home server, started by a runner service) | Good if done well. | Native. | High. The starter needs the Docker socket, which is root on the host, and it rebuilds what CI runners and Coder templates already do (images, cleanup, limits). | Home-server resources. | Workable, but it adds a privileged component for no gain over the two options above. |
| **Claude Code on the web / routines** | Anthropic-hosted. | **No.** Clone and push need GitHub. Uploading a bundle works, but then the session "can't push results back". Self-hosted runner environments cover other git hosts, but they are beta and Team/Enterprise only. [web](https://code.claude.com/docs/en/claude-code-on-the-web.md), [self-hosted](https://code.claude.com/docs/en/self-hosted-environments-deploy.md) | Low for GitHub repos: `POST /v1/claude_code/routines/{id}/fire` (experimental; 30 fires per hour per routine). | Plan usage. | Fine for public GitHub repos; no answer for private Gitea. |
| **Claude Managed Agents** (`/v1/sessions`, beta) | Cloud or self-hosted sandbox. | Documented for GitHub repositories (non-GitHub unverified). | Medium. | API tokens plus $0.08 per session-hour. | Good API shape (sessions, polling), but Claude only. |
| **GitHub Copilot coding agent** | GitHub-hosted. | No. | Low: assign the issue to the bot via API. | AI Credits. | GitHub only, and not one of the three agents in scope. |
| **Codex cloud** | OpenAI-hosted. | No (GitHub or GitLab). | No public task API found. | Plan. | Not usable from Ringmaster. |
| **Cloudflare Sandbox, E2B, Daytona, Modal** | Strong (microVM or container). | Only if Gitea is reachable from the internet and a credential is passed in. | Medium. | Per CPU-hour. | Possible later; they remove no problem the home runners have. |
| **OpenHands Agent Canvas** (`--backend-only` REST API, a Docker container per conversation, drives ACP agents) | Good. | A Forgejo provider exists (Gitea unverified). | Medium to high: a large extra service with access to the Docker socket. | Free (MIT) plus home resources. | Interesting as a ready-made Phase 2 host, but heavy, and its approval flow would sit next to Ringmaster's rather than inside it. |

## Recommendation

1. **Phase 1: CI-hosted, no ACP.** This is described in the rest of this
   document.
   - It covers every agent in scope, private and public repos, and
     hours-long sessions.
   - Its security comes from where the credentials are, not from prompts.
   - Ringmaster's side is small and fits existing patterns: a durable record
     polled by the worker loop, like schedules and briefs, plus built-in
     tools like `ringmaster/schedule`.
   - It gives up per-command approval. The agent can do anything inside a
     job container that holds no write credential, and you review the pull
     request.
2. **Decision gate.** After some real tasks, decide whether per-command
   approval, or a live conversation with a running agent, is worth the
   extra moving parts.
3. **Phase 2: an ACP session host in a per-task Coder workspace**, starting
   with one agent (Vibe's native `vibe-acp`, or `claude-agent-acp`). The
   Phase 1 task record, voice tools and notifications stay as they are. Only
   the runtime behind them changes.

Why not ACP first:

- ACP's only standard transport is stdio. Something has to hold the
  connection for hours, so ACP needs a new component (the session host) on
  day one.
- ACP's value over headless mode is interactive permission requests, but in
  a disposable sandbox most of them would be `allow` anyway. The ones that
  matter (pushing, touching CI config, reaching the network) are better made
  impossible than asked about.
- The Rust SDK and the adapters change weekly. v2 is in Preview and the
  HTTP transport is a Draft. Waiting a few months costs little.

Why not Coder Agents first: it would be the least code, but it replaces the
three agents in scope with Coder's own. Its bridge to Claude Code and Codex
is experimental and auto-approves. It is worth re-checking at the decision
gate.

## End-to-end flow

Phase 1, from the voice request to the pull request:

```mermaid
sequenceDiagram
    autonumber
    participant U as You (ring)
    participant R as Ringmaster
    participant F as Forge API (Gitea/GitHub)
    participant A as Agent job (read-only token)
    participant P as Publish job (write token)
    participant N as ntfy

    U->>R: "work on zmail issue 512"
    R->>R: job: transcribe, profile "dev", LLM loop
    R->>F: forge MCP: read issue 512 (read-only tool)
    R->>R: ringmaster/code_start {repo: zmail, issue: 512}<br/>policy confirm -> judge or Approve/Deny
    R->>R: insert coding_tasks row (state requested); job ends
    R->>N: "Starting Claude on zmail#512"
    loop worker loop pass (bounded calls)
        R->>F: dispatch workflow (task id, issue, agent) / poll run
    end
    F->>A: run agent job: checkout, agent headless, commit locally
    A->>F: artifact: git bundle + result.json (summary, question)
    F->>P: publish job: check diff, push agent/<task> branch, open PR
    R->>F: poll: run finished, PR found
    R->>N: "zmail#512: PR #530 opened (link). Summary..."
    Note over U,N: Merging is yours. Nothing in this flow can merge.
```

Step by step:

1. **Request.** A recording on a gesture whose profile is a `dev` profile, or
   one a keyword switched to it (invariant 19), runs as a normal job. The
   model resolves "zmail" to a configured repo, and optionally reads or
   files the issue through the forge's MCP server, subject to the usual
   policies. It then calls `ringmaster/code_start`.
2. **Approval.** `code_start` matches no default rule, so it is `confirm`.
   In judge mode the judge compares the call with your words. Your words are
   the request; the issue text is not. Otherwise ntfy Approve/Deny.
3. **Record.** The tool inserts a `coding_tasks` row (`requested`) and
   returns "Started task #7 on zmail#512 with Claude". The job ends in
   seconds.
4. **Start.** On its next pass the worker loop sees a due task and makes one
   bounded dispatch call. It finds the run by its `task_id` input or run
   name, then stores the run id (`running`).
5. **Progress.** Each pass polls due tasks (every `poll_secs`) with bounded
   calls. On a state change it notifies: started, waiting for a runner,
   finished, failed, or a question.
6. **Result.** When the run ends, Ringmaster reads the pull request the
   publish job opened. The task becomes `done` with the PR URL, and ntfy
   gets the link and the agent's summary. The summary goes into the
   notification as quoted text, never into an LLM with tools. With
   `[reply.speech]`, a fixed sentence is spoken ("The zmail fix is ready for
   review"), not the agent's text.

"File and fix" adds a first forge MCP call (`create_issue`, under policy
`confirm`) before `code_start`.

## How it fits the queue and the invariants

This follows the pattern of schedules (invariant 17) and briefs (invariant
18): nothing waits on a timer, and nothing holds a job.

- **New table** `coding_tasks` (a new migration with a bumped
  `SCHEMA_VERSION`; older migrations untouched, invariant 7). Columns:
  - `id`, `source_job`, `source_call` (one task per tool call, so a call run
    again after a crash finds its task)
  - `repo`, `forge`, `issue`, `agent`, `runtime`, `state`
  - `external_run_id`, `branch`, `pr_url`, `question`, `summary`
  - `budget_usd`, `started_at`, `deadline_at`, `next_poll_at`,
    `poll_failures`, `last_error`, `updated_at`
- **States:** `requested` → `starting` → `running` → `waiting_input`,
  `done`, `failed`, `stopped` or `expired`.
- **Worker loop:** add `Worker::poll_coding_tasks(now)` next to
  `fire_schedules` and `fire_briefs`. It handles at most N due rows per pass.
  It runs in **one spawned task at a time, bounded by a deadline** (for
  example 30 s for the whole pass, 10 s per HTTP call), so the loop never
  awaits a slow forge and every task ends (invariant 10). The earliest
  `next_poll_at` joins `next_due`, so the loop wakes for it.
- **Alternative:** turn each due poll into a short model-free job of the
  queue, as reminder jobs are. This gets slots, deadlines and panic
  isolation for free. It is not proposed because polling every minute for
  hours would add hundreds of rows to `jobs` per task.
- **Restarts:** the row is the state. A restart loses nothing, because the
  run lives in CI, and the next pass carries on.
- **Notifications** go through the existing `Notifier`. Approvals reuse
  `/confirm/*` tokens. No new public route.
- **The poller never fails a job and never touches `/healthz`.** Forge
  problems are counted and alerted (a new `Condition::CodingPollFailing`)
  like the classifier's (invariants 1 and 10).
- **Secrets:** the forge tokens Ringmaster uses come from the environment
  (`RINGMASTER_GITEA_TOKEN`, `RINGMASTER_GITHUB_TOKEN`, or `_FILE`) as
  sensitive headers, and error text goes through `redact_credentials`
  (invariant 6).
- **The task record is not `AgentState`.** It has no conversation and no
  model, and nothing in it is replayed to an LLM.

Config sketch:

```toml
[coding]
enabled = true
profiles = ["dev"]            # whose jobs get the ringmaster/code_* tools
default_agent = "claude"      # "claude" | "codex" | "vibe"
fallback_agents = ["vibe"]    # tried in order when a dispatch or run fails for an agent reason
max_active = 2                # running or starting at once; more wait as requested
poll_secs = 60
max_task_secs = 14400         # 4 h from start to PR, across answers
max_wait_secs = 86400         # how long a task waits for your answer
stuck_after_secs = 1800       # queued for a runner, or no progress, this long: alert
budget_usd = 5.0              # per run, passed to the agent (--max-budget-usd / --max-price)

[[coding.repos]]
name = "zmail"                # what you say
forge = "gitea"               # or "github"
repo = "owner/zmail"
workflow = "coding-agent.yml" # in the repo, or a caller of a shared reusable workflow
agent = "codex"               # optional per-repo default
```

## Permissions

### Phase 1 (CI): enforced by placement

There is no interactive approval in CI. The rules are fixed in the workflow
and enforced by what each job holds:

| What the agent wants | Phase 1 answer | Enforced by |
|---|---|---|
| Read and edit files in the checkout | allowed | the job container; the checkout is disposable |
| Run builds and tests | allowed | the container. Note this is arbitrary code execution (`build.rs`, test code, package scripts), so the container is the boundary. |
| Commit locally | allowed | |
| Push, open PR, comment | **not available to the agent** | The agent job's token is read-only (`permissions: contents: read`), and the checkout keeps no credentials (`persist-credentials: false`). The publish job pushes. |
| Change CI config, CODEOWNERS or branch rules | refused | The publish job rejects a diff touching `.gitea/`, `.github/`, `CODEOWNERS` or other configured paths, and comments why. |
| Merge | impossible | Branch protection on the default branch requires a pull request and your approval. Neither the bot user nor the Actions token can merge or push to it. Ringmaster offers no merge tool (`deny` any forge merge tool). |
| Network | only what the job needs | runner network egress allowlist ([Security model](#security-model)) |
| Secrets | only the model key | Repo or org secret, passed only to the agent step. It has a low spend limit and is used for nothing else. |

Each agent runs in its strictest unattended mode that still lets it work:

- Claude: `--permission-mode acceptEdits`, an `--allowedTools` list for Bash,
  `--permission-prompts none`, `--max-budget-usd`.
- Codex: `--sandbox workspace-write`, approvals `never`.
- Vibe: `--enabled-tools`, a bash allowlist, `--max-price`, and no
  `--auto-approve` beyond those.

### Phase 2 (ACP): permission requests as Ringmaster policies

Each `session/request_permission` becomes a call of the virtual tool
`coding/<kind>`. Its arguments are normalised by the session host into
`{"command": "...", "paths": [...], "url": "...", "title": "...", "raw": {...}}`,
because `rawInput` differs between adapters. They are matched by the
existing `Policies` code, with argument conditions (`when`, `when_any`,
`unless`) and first match wins (invariant 5). Defaults, appended after your
rules as `schedule::default_rules` are:

| Rule (first match wins) | Policy | ACP answer |
|---|---|---|
| `coding/switch_mode` | `deny` | `reject_once`. The agent may not move itself to a bypass mode. |
| `coding/*` with any `/paths` outside the workspace root | `deny` | `reject_once` |
| `coding/edit`, `coding/delete`, `coding/move` when `/paths` matches `.gitea/**`, `.github/**`, `.git/**`, `**/.env*`, `**/*secret*`, `deploy/**` | `ask` | parked: ntfy Approve/Deny, never the judge |
| `coding/read`, `coding/search`, `coding/think` | `allow` | `allow_once` |
| `coding/edit`, `coding/move` | `allow` | `allow_once` |
| `coding/delete` | `confirm` | parked. The judge may approve. |
| `coding/execute` when `/command` matches `sudo *`, `* --force*`, `*push*--force*`, `*merge*`, `curl *`, `wget *`, `ssh *` | `ask` | parked |
| `coding/execute` when `/command` matches `git push*` | `allow` | `allow_once`; the host's credential can only push `agent/*` branches |
| `coding/execute` | `allow` | `allow_once`. The sandbox is the boundary. |
| `coding/fetch` | `confirm` | parked. The judge may approve against your request. |
| `coding/other`, or anything else | `confirm` (no match means confirm) | parked |

Rules about answers:

- Ringmaster picks `allow_once` or `reject_once` by option **kind**, never
  by position or name, and never `allow_always`. If no option of the wanted
  kind exists, it answers `cancelled`.
- **No answer within `confirmation_ttl_secs` counts as deny** (`reject_once`),
  as today. The session carries on without the action.
- **Approval modes and the judge.** `confirm` requests may be auto-approved
  by the classifier or judge (invariant 11: they approve, never deny, and
  fail over to the human). The judge's document is your spoken request plus
  the normalised call, never the issue body or the agent's text. `ask` is
  always a human. Because the task's instructions come partly from text
  that is not yours, the judge is **off by default** for coding sessions
  (`coding.approval_mode = "manual"`).
- **Spoken codes** do not carry into a session (as with scheduled requests).
  `code` rules on `coding/*` are refused or, with `on_missing = "ask"`,
  asked.
- **Batching.** One ntfy message per parked request, with the title and
  normalised command. A turn's parallel requests may share one notification,
  as `PendingTurn` does today.

## Security model

Assume the issue, the repo and anything fetched are written by an attacker,
and that the agent will sometimes do what they say.

1. **Ringmaster's secrets never leave Ringmaster.** The agent runs on other
   machines (CI runners or Coder) and never sees Ringmaster's environment,
   LLM keys, ntfy token, MCP credentials or forge token.
2. **The forge token Ringmaster holds is narrow.** It belongs to a dedicated
   bot user:
   - Gitea: a collaborator only on the opted-in repos, with scopes to
     dispatch workflows, read runs, and read or write issues.
   - GitHub: a fine-grained token limited to the opted-in repos, with
     actions write, contents read, issues write and pull requests read.
   - It cannot merge, change settings or read secrets.
3. **The agent job holds no write credential.** Job-level `permissions:`
   makes the job token read-only, the checkout does not persist it, and the
   agent step runs with a clean environment (`env -i` plus an allowlist).
   **Verify on the runner version in use:** older Gitea runners set
   `ACTIONS_RUNTIME_TOKEN` to the job's own token in the job environment;
   newer ones use a separate runtime token
   ([act_runner commit](https://gitea.psi.ch/gitea/act_runner/commit/e6630e2e369f41fc9d9f9e570610611da18dda1d)).
   This is unverified for the deployed version, which is why the agent step
   gets a clean environment either way.
4. **The model key is the one secret in reach.** Use a dedicated key per
   provider, with a low spend limit, used only by agent jobs and rotated if
   a run looks wrong. A CI subscription token is more valuable (it is your
   whole plan) and its terms are less clear ([open
   question](#open-questions-for-the-owner)).
5. **Network.**
   - Agent jobs run on a runner network whose egress is allowlisted through
     a proxy: the model API host, the forge, and the package registries the
     toolchains need. Fetches outside it fail.
   - This also limits exfiltration of the model key and the code. Private
     code is readable by the agent by design, so egress is the control that
     keeps it in.
   - In Phase 2, Coder's Agent Firewall needs Premium. The MIT `boundary`
     tool needs `CAP_NET_ADMIN` or Landlock in the workspace, so a
     network-policy-level control (a per-task network) is the realistic
     option.
6. **The publish job trusts nothing from the agent.** It applies the bundle
   onto the base commit it checked out, then:
   - refuses changed paths in the deny list, symlinks out of the tree,
     oversized diffs and binary blobs;
   - pushes only `agent/<task-id>-<slug>`;
   - opens a PR whose title and body are templates with the agent's summary
     quoted;
   - labels it `agent`.
   It never runs code from the checkout.
7. **Never merging** is enforced by the forge (branch protection and
   required approval), not by the agent's instructions or Ringmaster's
   prompt.
8. **Who can start a task.** Only Ringmaster dispatches, because
   `workflow_dispatch` needs write access:
   - No comment triggers (`@claude`) and no label triggers, so on public
     repos a stranger cannot start a run.
   - Issues opened by others may be worked on only when you name them by
     voice, and their text is still treated as hostile.
   - Pull requests from forks are never run.
9. **What comes back is untrusted.** The agent's summary, question and PR
   text reach Ringmaster:
   - They are shown in notifications as quoted text, cut to a length.
   - They are never given to an LLM with tools, and never spoken.
   - They never approve anything. An answer to a question is your next
     recording, as with follow-ups.
   - A status reply is built from the structured fields of the task row.
10. **Cleanup.** CI containers are removed after the job. Agent branches of
    closed or unmerged PRs are deleted by a scheduled workflow after N days.
    Phase 2 workspaces are deleted by Ringmaster when the task ends, with a
    `ttl_ms` set at creation as a backstop.
11. **Audit.** Every start, poll result, state change, approval and stop is
    an audit row (`coding_task_*`), counted in metrics. Alert text carries
    task ids, repos and states only (invariant 10).

## Voice control

Built-in tools, offered only to `coding.profiles`, follow the schedule tools'
pattern (`SERVER` reserved, profile `tools` globs and `[[tool_policies]]`
apply, `default_rules` appended):

| Tool | What it does | Default policy |
|---|---|---|
| `ringmaster/code_start` | `{repo, issue?, title?, instructions?, agent?}`: create a task (`requested`) | `confirm` (no rule) |
| `ringmaster/code_status` | `{task?, repo?}`: state, age, PR link, pending question, last summary line, from the row | `allow` |
| `ringmaster/code_stop` | `{task}`: cancel the run (or close the ACP session), state `stopped`, keep the branch | `allow` |
| `ringmaster/code_answer` | `{task, text}`: answer the agent's question (see below) | `allow` |
| `ringmaster/code_list` | active and recent tasks | `allow` |

Examples:

- "How is the zmail fix going?" calls `code_status {repo: "zmail"}`, which
  answers from the row: "Running for 40 minutes with Claude, no PR yet."
- "Stop it" calls `code_stop`.
- "Ask Codex to look at zmail issue 513 instead" calls `code_start` with
  `agent: "codex"`.

**Questions** (ties in with follow-ups, #34):

- *Phase 1.* The agent can end the run with a question. The workflow
  prompt asks it to write `result.json` with `{"question": "..."}` instead
  of guessing. The publish job posts the question as an issue comment, and
  Ringmaster sets the task to `waiting_input`. The notification says
  "zmail#512 asks: Should the fix also cover the reply box? (Waiting for
  your answer until 18:30.)" and opens a follow-up window on the job that
  started the task, as `open_window` does for questions.
- *Answering.* A recording inside the window continues that conversation
  (invariant 15). The model calls `code_answer`, which posts your answer as
  an issue comment (via the bot) and dispatches a new run on the same
  branch, with the issue thread as context. Outside the window, "answer the
  zmail question: yes, both boxes" works too: the model finds the task with
  `code_list` or `code_status`.
- *Phase 2.* The same tools apply. `code_answer` sends the answer as the
  next `session/prompt`, or as the reply to a pending `elicitation/create`.
- Approve/Deny never goes through voice, the same as today. A recording
  never answers a permission request.

## Choosing the agent

- **Order:** the spoken request ("ask Codex to…", the `agent` argument),
  then the repo's `agent`, then `default_agent`.
- **Validation:** the agent must be one the repo's workflow supports.
  `check-config` warns otherwise.
- **Fallback:** when a dispatch is refused or a run fails for an agent
  reason (auth, quota or rate limit, adapter crash), Ringmaster re-dispatches
  with the next of `fallback_agents`. The publish job's `result.json` or the
  job's exit code says which kind of failure it was. Ringmaster says so
  ("Claude was over quota; started Vibe instead"). It never falls back after
  the agent has pushed commits, and never more than once per agent.

## Limits

| Limit | Phase 1 | Phase 2 |
|---|---|---|
| Session length | job `timeout-minutes` (for example 120), plus `max_task_secs` across runs; past it Ringmaster cancels and notifies `expired` | the host's own deadline, plus `max_task_secs`; the workspace `ttl_ms` is the backstop |
| Waiting for an answer | `max_wait_secs`, then `expired` (the branch stays) | same; pending permission requests are answered `reject_once` at `confirmation_ttl_secs` |
| Concurrency | `max_active`; further tasks wait in `requested` and the reply says "queued behind 2 tasks" | same, also bounded by workspace capacity |
| Cost | per-run cap passed to the agent (`--max-budget-usd`, `--max-price`; Codex has no per-run cap, so a key budget) plus a provider-side spend limit on the dedicated key. Ringmaster records the reported cost when the agent's JSON output includes it. | same |
| Stuck | `Condition::CodingTaskStuck`: queued for a runner, or no state change, for `stuck_after_secs`. One alert, then reminders, then recovered, through the `Alerter` | also no `session/update` for `stuck_after_secs` |
| Polling | `poll_secs`, with back-off on errors; `max_active` bounds the calls per pass | same |

## Graceful degradation

Every failure ends as a sentence on ntfy and leaves the rest of Ringmaster
alone.

| Failure | What you hear | What happens |
|---|---|---|
| Forge unreachable at `code_start` | nothing extra: the tool only writes a row | The first dispatch fails and is retried with back-off. After `stuck_after_secs` you get "Couldn't start the zmail task: Gitea unreachable" and the task fails. |
| Forge unreachable while polling | nothing, until the problem is long | `poll_failures` counts. Above a threshold, `CodingPollFailing` alerts. `/healthz` is untouched. |
| No runner picks the job | "zmail#512 is waiting for a runner" after `stuck_after_secs` | stuck alert; the task stays `starting` until `max_task_secs` |
| Agent auth or quota failure | "Claude was unavailable; started Vibe" or "no agent available" | fallback, otherwise `failed` with the reason |
| Agent crashes or the job fails | "zmail#512 failed: tests did not build (log link)" | `failed`; the branch is pushed only if the publish job ran |
| Publish job refuses the diff | "zmail#512: the agent changed CI config; not published (log link)" | `failed`; nothing pushed |
| Config turned off (`coding.enabled = false`) | tools not offered | Running tasks are still polled to the end, so nothing is lost. New ones are refused by `code_start`, as `builtin` re-checks. |
| Phase 2: workspace build fails, host down, adapter crash | "Couldn't start a workspace for zmail" / "the agent stopped unexpectedly" | `failed`, workspace deleted |

## Phase 2: an ACP session host

Only if the decision gate says yes.

```mermaid
flowchart LR
    subgraph Home server
        R[Ringmaster<br/>distroless]
    end
    subgraph Coder
        C[Coder API]
        subgraph W[Per-task workspace]
            H[session host<br/>ACP client, HTTP API]
            A[agent<br/>vibe-acp / claude-agent-acp]
            H -- ACP over stdio --> A
        end
    end
    R -- "create/delete workspace<br/>(REST, bounded)" --> C
    R -- "poll state, answer permission,<br/>prompt, cancel (HTTP, bounded)" --> H
    R -- Approve/Deny --> N[ntfy]
```

- **Workspace.** Ringmaster creates it from a template through the Coder
  REST API (`POST /api/v2/users/me/workspaces` with `template_id`,
  `rich_parameter_values` for repo, branch, agent and task id, and `ttl_ms`).
  It deletes it with `POST /api/v2/workspaces/{id}/builds {"transition":
  "delete"}` ([create](https://coder.com/docs/reference/api/workspaces/create-user-workspace),
  [builds](https://coder.com/docs/reference/api/builds/create-workspace-build)).
  No Coder CLI is needed in the distroless image.
- **Session host.** A small binary in the template, built on the Rust ACP
  SDK's stable v1 API (Apache-2.0 is fine for a GPL-3.0 project). It runs as
  a different user from the agent:
  - It starts the agent over stdio and holds the connection.
  - It applies a floor policy from a file the template writes (the
    `deny`/`ask` rows above).
  - It normalises requests and parks the rest.
  - It exposes `GET /state` (state, plan, recent updates, pending requests,
    question) and `POST /permission/{id}`, `/prompt`, `/cancel`.
  - It is reached through Coder's workspace app proxy with a token, so there
    is no new route into the home network.
  - It keeps its own state on disk and uses `session/resume` or
    `session/load` where the adapter supports them, so a host restart can
    recover.
- **Ringmaster.** Only the runtime adapter of the coding task changes. A poll
  reads `/state`. Each new pending request goes through `Policies` and the
  normal confirmation flow (token, ntfy, TTL). The decision is posted back
  on the next pass, or at once when the human answers, because
  `/confirm/*/approve` wakes the loop.
- **Latency.** The host answers `allow` and `deny` locally from the policy
  table Ringmaster sends at start, so ordinary edits and test runs are not
  slowed down by polling. Only `confirm` and `ask` requests wait for
  Ringmaster.
- **Push credential.** In Phase 2 the host, not the agent, may hold a token
  that can push only `agent/*` branches. Alternatively the host bundles the
  commits and Ringmaster triggers the same publish workflow as Phase 1. The
  second is preferred: one publishing path for both phases.

## Open questions for the owner

1. **Interactive approval.** Is "sandboxed agent, read-only token,
   deterministic publish, you review the PR" enough? Or do you want to
   approve individual commands while it works? This decides whether Phase 2
   (ACP) is ever built.
2. **Keys or subscriptions.** Should CI runs use dedicated API keys with
   spend limits (recommended), or your Claude, ChatGPT or Mistral plans
   through their OAuth tokens? What budget per task and per month is
   acceptable?
3. **Which forge first.** Private repos on Gitea only, or GitHub public
   repos too? Which repos opt in?
4. **Runner network.** Can agent jobs run on runner labels whose network has
   an egress allowlist (proxy), separate from normal CI? Which registries do
   the toolchains need?
5. **Gitea specifics.** Are the Gitea and runner versions new enough for
   the dispatch API (1.24+), job-level `permissions:`, and artifacts
   between jobs? Does the runner put the job token in the step environment?
6. **Bot identity.** Who are the commit author and PR opener: a dedicated
   bot user, or you? Should Ringmaster comment on issues as the bot?
7. **Public repos.** May the agent work on issues opened by other people, if
   you name them by voice?
8. **Coder.** Is the Community edition fine for Phase 2, and would you
   consider Coder Agents (its own agent loop, keys kept out of the
   workspace) instead of Claude Code, Codex or Vibe?
9. **Notifications.** Coding tasks on the same ntfy topic, or a separate
   "dev" topic? Should finished tasks be spoken at all?
10. **Agent default and fallback order.** Which agent should be the default,
    per repo or overall?

## Proposed follow-up issues

In order. Each is one PR. The first three deliver a working voice-to-PR path
on Gitea.

1. **Coding agent workflow for Gitea Actions (agent job plus publish job)**.
   A reusable workflow (string inputs only: `task_id`, `issue`, `agent`,
   `instructions`, `branch`), kept in a shared repo with an example caller
   in `deploy/coding/`.
   - The agent job uses a read-only token, no persisted credentials and a
     clean environment. It runs Claude Code, Codex or Vibe headless with a
     budget and a time limit, and writes a git bundle and `result.json`.
   - The publish job checks paths and size, pushes `agent/<task>-<slug>`,
     and opens or updates the PR with a templated body. It comments a
     question if there is one, and never merges.
   - Document branch protection and the bot user.
2. **Coding tasks: `[coding]` config, `coding_tasks` table and the worker-loop
   poller**.
   - A new migration, the state machine, `Worker::poll_coding_tasks` in one
     bounded task per pass with `next_poll_at` in `next_due`, and a Gitea
     runtime: dispatch, find the run by `task_id`, poll, cancel, find the PR.
   - Notifications on state changes, `CodingTaskStuck` and
     `CodingPollFailing` conditions, audit kinds, metrics.
   - Forge tokens through `secret_from_env`, and `check-config` checks for
     repos.
   - Tests use a wiremock forge.
3. **Built-in tools `ringmaster/code_start`, `code_status`, `code_stop`,
   `code_list`**.
   - Offered to `coding.profiles` only (never captures, schedules or
     briefs).
   - `default_rules` as in this document. `builtin` re-checks the config.
   - Ringmaster's own reply note ("Started task #7…"). Pipeline tests with a
     fake forge.
4. **Answering an agent's question by voice (`code_answer`, follow-ups
   #34)**. `waiting_input` opens a follow-up window. `code_answer` posts the
   answer as a comment and dispatches a continuation run on the same branch.
   `max_wait_secs` expiry. Tests for the window, an answer outside it, and
   expiry.
5. **Agent choice and fallback**. Per-request, per-repo and default agent;
   `fallback_agents` on agent-class failures (from `result.json` or the exit
   code); never after commits. Tests.
6. **GitHub Actions runtime for public repos**. The same task flow with
   GitHub's dispatch and runs API, a fine-grained token, and the same
   two-job workflow (or `claude-code-action` / `codex-action` in the agent
   job with a read-only token). No comment or label triggers.
7. **Agent runner hardening (docs and deploy)**. An egress-allowlisted runner
   network and proxy, a toolchain image, dedicated model keys with spend
   limits, branch cleanup of stale `agent/*` branches, and a runbook for a
   suspicious run.
8. **Decision gate: review Phase 1 and decide on ACP**. Look at real tasks
   (cost, failure reasons, how often a question or an approval would have
   helped), re-check the ACP v2, HTTP transport and Coder Agents status, and
   close or schedule items 9 and 10.
9. **Spike: ACP session host in a per-task Coder workspace**. A template, a
   host binary on the Rust SDK v1 driving `vibe-acp` or `claude-agent-acp`,
   the `/state`, `/permission`, `/prompt` and `/cancel` API through the
   Coder app proxy, and workspace create and delete from Ringmaster through
   the REST API. Kept out of `main` until the gate says go.
10. **ACP permission requests as Ringmaster approvals**. The `coding/<kind>`
    virtual tools, input normalisation per adapter, default rules, parking
    on `confirm`/`ask` with ntfy Approve/Deny, TTL as `reject_once`,
    `allow_once`/`reject_once` only, judge off by default. Tests with a mock
    ACP agent.

## Appendix: spike

The spike was a throwaway, not committed. It used
`agent-client-protocol = "=5.6.1"` with the `process` feature, built with
stable Rust (about 105 crates), and a 60-line stdlib-only Python mock ACP v1
agent. The mock agent asked permission for five tool calls: edit a source
file, `cargo test`, `git push`, edit a CI workflow, and fetch a URL. The Rust
client answered them from a small policy table keyed on the tool `kind` and
`rawInput`, choosing options by `kind`.

The round trip worked as specified:

- allowed calls completed;
- the CI edit and the fetch were rejected (in a real build they would be
  parked) and reported `failed`;
- the prompt ended with `stopReason: end_turn`.

Observations that shaped this design:

- The client's whole life is inside `connect_with`, and the prompt request
  stays open until the turn ends. Holding that inside a Ringmaster job would
  need a job that lives for hours. Hence the session host.
- Permission handlers get `kind`, `title` and `rawInput`, which is enough to
  reuse `Policies` once `rawInput` is normalised per adapter.
- The SDK spawns processes with `async-process` and offers a generic
  byte-stream transport. The host could equally run the agent over an SSH
  channel. The `agent-client-protocol-http` crate (HTTP+SSE and WebSocket,
  client and server) would let the host and Ringmaster speak ACP itself over
  the network, but it implements a Draft transport. A plain pollable HTTP
  API is simpler and fits the poller.

## Sources

ACP: [spec](https://agentclientprotocol.com) ·
[transports](https://agentclientprotocol.com/protocol/v1/transports.md) ·
[HTTP/WS RFD](https://agentclientprotocol.com/rfds/streamable-http-websocket-transport.md) ·
[tool calls and permissions](https://agentclientprotocol.com/protocol/v1/tool-calls.md) ·
[elicitation](https://agentclientprotocol.com/protocol/v1/elicitation.md) ·
[v2 preview](https://agentclientprotocol.com/announcements/acp-v2-preview.md) ·
[registry](https://agentclientprotocol.com/get-started/registry.md) ·
[clients](https://agentclientprotocol.com/get-started/clients.md) ·
[Rust SDK](https://docs.rs/agent-client-protocol/latest/agent_client_protocol/)

Agents: [claude-agent-acp](https://github.com/agentclientprotocol/claude-agent-acp) ·
[Claude Code headless](https://code.claude.com/docs/en/headless) ·
[Claude Code auth](https://code.claude.com/docs/en/authentication.md) ·
[Claude Code legal](https://code.claude.com/docs/en/legal-and-compliance.md) ·
[Agent SDK with a plan](https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan) ·
[codex-acp](https://github.com/agentclientprotocol/codex-acp) ·
[Codex non-interactive](https://learn.chatgpt.com/docs/non-interactive-mode) ·
[Codex approvals](https://learn.chatgpt.com/docs/agent-approvals-security.md) ·
[Codex auth](https://learn.chatgpt.com/docs/auth) ·
[Vibe ACP](https://github.com/mistralai/mistral-vibe/blob/main/docs/acp-setup.md) ·
[Vibe programmatic](https://github.com/mistralai/mistral-vibe/blob/main/docs/programmatic-mode.md) ·
[Vibe permissions](https://docs.mistral.ai/vibe/code/safety-approvals-permissions) ·
[Mistral pricing](https://mistral.ai/en/pricing)

Runtimes: [Coder Tasks deprecation (v2.36 docs)](https://coder.com/docs/@v2.36.1/ai-coder/tasks.md) ·
[Coder 2.37 changelog](https://coder.com/changelog/coder-2-37.md) ·
[Coder Agents](https://coder.com/docs/@main/coder-agents.md) ·
[ACP subagents](https://coder.com/docs/@main/coder-agents/acp-subagents.md) ·
[Coder Agents licensing](https://coder.com/docs/@main/coder-agents/licensing-usage.md) ·
[AI governance licensing](https://coder.com/docs/@main/ai-governance.md) ·
[Coder MCP server](https://coder.com/docs/@main/mcp-server.md) ·
[AgentAPI (archived)](https://github.com/coder/agentapi) ·
[boundary](https://github.com/coder/boundary) ·
[Gitea token permissions](https://docs.gitea.com/usage/actions/token-permissions) ·
[Gitea 1.24 (dispatch API)](https://blog.gitea.com/release-of-1.24.0/) ·
[Gitea vs GitHub Actions](https://docs.gitea.com/usage/actions/comparison) ·
[claude-code-action](https://github.com/anthropics/claude-code-action) ·
[codex-action](https://github.com/openai/codex-action) ·
[Claude Code on the web](https://code.claude.com/docs/en/claude-code-on-the-web.md) ·
[self-hosted environments](https://code.claude.com/docs/en/self-hosted-environments-deploy.md) ·
[routines fire API](https://platform.claude.com/docs/en/api/claude-code/routines-fire) ·
[Managed Agents](https://platform.claude.com/docs/en/managed-agents/overview) ·
[Copilot agent API](https://docs.github.com/en/copilot/how-tos/use-copilot-agents/cloud-agent/use-cloud-agent-via-the-api) ·
[Codex cloud](https://learn.chatgpt.com/docs/cloud) ·
[OpenHands](https://github.com/OpenHands/OpenHands)

Not verified: whether the HTTP/WebSocket RFD has moved past Draft; native
ACP in Codex (none found); a per-run money cap for Codex; whether a Codex
Cloud tasks API exists; whether the paused Claude programmatic-usage credit
has been rescheduled; whether Managed Agents can clone a non-GitHub URL;
whether `GITEA_TOKEN` events trigger other workflows and whether the
deployed runner exposes the job token as `ACTIONS_RUNTIME_TOKEN`; whether
Coder Agents' ACP subagents and the Chats API are fully usable on the
Community licence; whether OpenHands' Forgejo provider works with Gitea; the
sandbox-service prices, which come from third-party comparisons.

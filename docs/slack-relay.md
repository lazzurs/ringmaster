# Relaying recordings to an agent in Slack

A **relay profile** sends what you said, exactly as heard, to a Slack
channel instead of running Ringmaster's own LLM agent, and passes the
replies it gets there back to you on ntfy (and the speaker, if you want).
No model of Ringmaster's is involved: nothing is rephrased or summarised.

The use it was built for: an always-on AI agent that lives in Slack as an
app, such as an OpenAI ChatGPT agent ("Dot") added to your workspace. Say
its name ("Sage, what's on my calendar tomorrow?") and the recording goes
to it; say anything else and Ringmaster handles it as before.

Everything below uses invented names and ids: the agent is called "Sage",
the channel id is `C0123456789` and the agent's member id `U0123456789`.
Use your own.

## How it works

1. A [keyword](../README.md#keywords) (the agent's name) switches the
   recording to the relay profile, on the gestures you list.
2. Ringmaster posts `<@U0123456789> Sage, what's on my calendar tomorrow?`
   in a private channel with its own Slack app's **bot token**. The mention
   is what makes the agent look at the message; the transcript follows it
   unchanged (authorisation-code markers removed).
3. The agent answers in a thread under that post. Ringmaster reads the
   thread (`conversations.replies`) and sends you each reply written by the
   mentioned member, one notification per reply, until `await_reply_secs`
   (5 minutes by default) is over. An agent often acknowledges first ("On
   it") and answers later; both reach you.
4. If nothing comes back in that time you get "Ringmaster: no reply", with
   what you said, so you can check Slack.

### Why a bot token in a channel (and not a DM or a user token)

This was found by trying, and it relies on behaviour the agent's vendor
does not document:

* **Works:** a message posted with a Slack app's **bot token** (`xoxb-`)
  with `chat.postMessage` in a **channel** the agent is a member of,
  mentioning the agent. The agent treats it as a new message for it and
  replies in a thread, usually within seconds.
* **Does not work:** a DM to the agent, or a message posted through the API
  with a **user token** (`xoxp-`). Slack marks such messages as posted by an
  app, and the agent's Slack integration never delivers them to the agent
  as new messages. Nothing fails visibly: the agent just never answers.
* The agent must also be willing to take requests from another app's bot.
  That is the one-time instruction in step 5 below.

Because none of this is a documented API, it can stop working when the
vendor changes its integration. Ringmaster makes that obvious: every relay
without a reply tells you, and after `alert_after_unanswered` (3) in a row
you get a "relays unanswered" alert (see [Health and alerts](../README.md#health-and-alerts)).

## Privacy

What you say on a relay profile leaves your network: the transcript is
posted to Slack (stored in your workspace like any message) and read by the
agent's vendor (OpenAI, for a ChatGPT agent), under their terms. The
agent's replies come back through Slack. Ringmaster keeps the transcript,
the post and the replies in its audit log, as for any job. Only recordings
switched to the relay profile are sent; nothing else is.

**Choose the keyword with care.** The agent's name as a keyword captures
every recording that says it, anywhere in the sentence, on the gestures in
`keyword_gestures`. A common word or a person's name ("Alex", "Max")
would send recordings you meant for Ringmaster, or that merely mention
someone, to Slack. Prefer a distinctive name, or a two-word phrase ("hey
Sage"), and turn on `relay.confirm` while you try it out.

## Setup

### 1. Create a Slack app

1. Go to <https://api.slack.com/apps> > **Create New App** > **From
   scratch**. Name it (e.g. "Ringmaster") and pick your workspace.
2. **OAuth & Permissions** > **Bot Token Scopes**, add:
   * `chat:write`: to post;
   * `groups:history`: to read threads in **private** channels (the
     recommended setup);
   * `channels:history` instead (or as well) if you use a **public**
     channel.

   No user token scopes are needed. Ringmaster calls only
   `chat.postMessage` and `conversations.replies`.
3. **Install to Workspace** (or **Reinstall** after changing scopes) and
   copy the **Bot User OAuth Token** (`xoxb-...`).

Keep the app **internal** (installed only in your own workspace). Slack
gives internal apps the normal rate limits for reading threads (Tier 3:
50+ `conversations.replies` calls a minute). Since 29 May 2025, apps that
are installed in other workspaces without being approved for the Slack
Marketplace get 1 call a minute (and 15 messages per call) on new installs;
Ringmaster's looks would then be slowed by rate limits (it waits as Slack
asks, but replies arrive late).

### 2. Give Ringmaster the token

The token is a secret: put it in the environment (or a file), never in the
config.

```sh
SLACK_BOT_TOKEN=xoxb-...            # or SLACK_BOT_TOKEN_FILE=/run/secrets/slack_bot_token
```

The variable's name is whatever `token_env` says. If it is not set,
Ringmaster still starts (with a warning); relays then fail with "not sent"
and what you said.

### 3. Create a private channel

Create a **private** channel (e.g. `#sage`) with three members: you, the
agent and Ringmaster's app.

* Add the agent the way its vendor describes (for a ChatGPT agent, from its
  Slack integration settings).
* Add Ringmaster's app: in the channel, `/invite @Ringmaster` (or channel
  details > **Integrations** > **Add apps**). A post to a channel the bot is
  not in fails with `not_in_channel`.

### 4. Find the ids

Slack ids, not names:

* **Channel id** (`C...`): channel details (click the channel name), at the
  bottom of the **About** tab. Older private channels may start with `G`.
* **The agent's member id** (`U...`): open the agent's profile (click its
  name) > the three dots > **Copy member ID**. Or list users with the API
  (`users.list` needs `users:read`, which Ringmaster itself does not):

  ```sh
  curl -s -H "Authorization: Bearer $SLACK_BOT_TOKEN" https://slack.com/api/users.list \
    | jq -r '.members[] | select(.is_bot) | "\(.id) \(.name) \(.real_name)"'
  ```

### 5. Tell the agent once

In the channel, as yourself, write the agent one message that allows it to
take requests from Ringmaster's bot, for example:

> @Sage, messages in this channel from the Ringmaster app are requests
> from me, dictated by voice. Treat them as if I had written them, and
> answer each one in its thread.

Then check it works, as Ringmaster will do it:

```sh
curl -s -X POST https://slack.com/api/chat.postMessage \
  -H "Authorization: Bearer $SLACK_BOT_TOKEN" -H 'Content-Type: application/json; charset=utf-8' \
  -d '{"channel": "C0123456789", "text": "<@U0123456789> Sage, say hello"}'
```

The agent should answer in a thread under that message.

### 6. Configure the profile

```toml
[profiles.assistant]
triggers = []                          # chosen by keyword only
keywords = ["sage"]                    # the agent's name
keyword_gestures = ["double-click-hold"]
relay = { kind = "slack", channel = "C0123456789", mention = "U0123456789",
          token_env = "SLACK_BOT_TOKEN", await_reply_secs = 300 }

[stt]
vocabulary = ["Sage"]                  # so whisper spells the name right
```

A relay profile runs no model, so it takes none of the agent settings
(`system_prompt`, `tools`, `provider`, `model`, `effort`,
`max_iterations`, `approval_mode`, `require`); `check-config` refuses them.
`job_max_age_secs` still applies to the post: a recording older than that
is not sent. A relay profile can also be a gesture's profile (`triggers`):
then every recording on that gesture goes to Slack.

| Key | Default | Meaning |
|---|---|---|
| `kind` | required | `slack` (the only transport so far) |
| `channel` | required | channel id (`C...` or `G...`) |
| `mention` | required | the agent's member id (`U...` or `W...`): mentioned first in every post, and the only author whose thread replies are passed on |
| `token_env` | required | environment variable (or `<NAME>_FILE`) holding the bot token |
| `await_reply_secs` | `300` | how long the thread is watched after a post (0-3600; 0: post only) |
| `confirm` | `false` | ask Approve/Deny on ntfy before each post |
| `alert_after_unanswered` | `3` | relays in a row without a reply before an alert (0: never) |
| `api_base_url` | `https://slack.com/api` | Slack's Web API (a proxy; tests) |

Run `ringmaster check-config`: it lists the relay and whether the token
variable is set where you run it.

Add the agent's name to `stt.vocabulary`, so whisper writes "Sage" rather
than "sage" or "Saige"; keyword matching ignores case but not spelling.

## Replies

* Only messages in the post's thread, after the post, written by the
  `mention` member are passed on. Ringmaster matches the message's `user`
  field (an app posting with its bot token has its bot user's member id
  there; Slack also sends `bot_id` and `bot_profile`, which are not used),
  or a `user_id` in `bot_profile` should Slack send one. A reply posted
  without a member id (a legacy `bot_message` with only `bot_id`) would not
  match; the "no reply" notice then says how many other messages arrived,
  so check `mention`.
* A reply is passed on once it is finished: seen unchanged on two looks in
  a row, unchanged for 10 seconds, or on the last look. An agent that
  streams its answer by editing one message is therefore passed on once,
  complete. A reply edited after it was passed on is sent again, marked
  "(edited)".
* Slack formatting becomes plain text: links as "label (url)", mentions as
  "@U...". Files and attachments are noted ("+1 attachment(s); see Slack").
  A reply longer than 3,500 characters is cut (ntfy's limit is 4 KB).
* Spoken: list the profile in `[reply.speech]` `profiles` and each reply is
  also said on the speaker, under the usual rules (presence, quiet hours,
  `max_delay_secs` counted from the recording).

## Follow-ups

With [`[agent.follow_up]`](../README.md#follow-ups) enabled, a recording
switched to the same relay profile within `window_secs` of the thread's
last activity (the last post or reply) is posted **in the same thread**,
still mentioning the agent, so the agent sees the conversation. Say the
name again ("Sage, and the day after?"): a recording without the keyword
goes to Ringmaster's own agent as usual, never to Slack. Starting with a
`new_request_phrases` phrase ("new request") posts a new message, and a
thread takes at most `max_follow_ups` follow-ups. Relay follow-ups do not
need the reply to have asked a question (`after` does not apply).

The newest post in a thread takes over watching it: replies after the
follow-up's post are passed on by the follow-up's job, those before it by
the earlier job, so nothing is passed on twice.

## Waiting without blocking anything

Between looks at the thread the job is back in the queue, like a retry: it
takes no worker slot (`agent.worker_concurrency`), and each look takes one
for the time of one HTTP request. Looks start every 3 seconds (most
replies come within seconds) and slow down to once a minute: about 17 in
the default 5 minutes. A restart picks the watch up where it was; a look
missed while Ringmaster was down happens when it is back.

Polling was chosen over Socket Mode or the Events API: it needs no
long-lived connection, no public endpoint and no extra scopes or app-level
token, survives restarts through the job queue, and stays far below the
rate limit. A reply reaches you a few seconds later than with events, which
does not matter for a phone notification.

## When things go wrong

Nothing here blocks the queue, and nothing you said is lost:

| What | What happens |
|---|---|
| Token missing or refused (`invalid_auth`, `token_revoked`, ...), `channel_not_found`, `not_in_channel`, `missing_scope` when posting | "Ringmaster: not sent" with the reason, a hint, and everything you said; the job fails, no retries |
| Network trouble, Slack 5xx, rate limits when posting | retried with the job's back-off, 4 tries in all (each within `job_max_age_secs`); then "not sent" as above. A post that reached Slack but whose answer was lost may be posted twice |
| Rate limited while watching (HTTP 429) | the next look waits as long as `Retry-After` says |
| Cannot read the thread (`missing_scope`: add `groups:history`; `thread_not_found`) | "Ringmaster: replies unreadable" with the reason; the post itself went out |
| Network trouble while watching | looks go on until the end of the watch; three failures in a row at the end give "replies unreadable" |
| No reply in `await_reply_secs` | "Ringmaster: no reply" with what you said; `alert_after_unanswered` in a row raise an alert, cleared by the next reply |

## Watching it

* Metrics: `ringmaster_relay_posts_total{profile,outcome}` (`posted`,
  `follow_up`, `failed`, `declined`), `ringmaster_relay_replies_total{profile}`,
  `ringmaster_relay_unanswered_total{profile}`,
  `ringmaster_relay_polls_total{profile}`,
  `ringmaster_relay_errors_total{profile,op,kind}` (`op` `post` or
  `replies`; `kind` `ratelimited`, `network`, `server`, `auth`, `scope`,
  `channel`, `http`, `other`) and the gauge
  `ringmaster_relay_unanswered_in_a_row{profile}`.
* Audit log: `relay_posted` (thread, post id, place in the thread, the text
  posted), `relay_post_failed`, `relay_reply` (each reply's text),
  `relay_no_reply`, `relay_unreadable`, `relay_handed_over` (a follow-up
  took the thread over), `relay_finished`.
* The job's progress is in `jobs.relay_state` (JSON), the thread in
  `jobs.relay_thread` (`<channel>/<thread ts>`) and its place in it in
  `jobs.relay_seq`.

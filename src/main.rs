use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(name = "ringmaster", version = ringmaster::VERSION, about)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Run the service (default).
    Serve {
        #[arg(
            long,
            env = "RINGMASTER_CONFIG",
            default_value = "/etc/ringmaster/config.toml"
        )]
        config: PathBuf,
    },
    /// Probe /healthz and exit 0 if healthy (for Docker HEALTHCHECK; the
    /// runtime image has no curl).
    Healthcheck {
        #[arg(
            long,
            env = "RINGMASTER_HEALTHCHECK_URL",
            default_value = "http://127.0.0.1:8080/healthz"
        )]
        url: String,
    },
    /// Compare models on synthetic voice commands, through the production
    /// request code. Tools come from fixtures; no MCP server is called.
    /// See docs/model-evaluation.md.
    Eval {
        /// The Ringmaster config: [llm] sections, keys from the environment,
        /// [approval] for the classifier suite.
        #[arg(
            long,
            env = "RINGMASTER_CONFIG",
            default_value = "/etc/ringmaster/config.toml"
        )]
        config: PathBuf,
        /// Fixture directory.
        #[arg(long, default_value = "eval/cases")]
        cases: PathBuf,
        /// Suites to run, comma-separated.
        #[arg(
            long,
            value_delimiter = ',',
            default_value = "agent,capture,judge,classifier"
        )]
        suite: Vec<String>,
        /// `provider:model` to evaluate (repeatable); default: the config's
        /// default model.
        #[arg(long = "model")]
        models: Vec<String>,
        /// Pad the tool list with this many irrelevant tools; several
        /// comma-separated counts run one pass each.
        #[arg(long, value_delimiter = ',', default_value = "0")]
        distractors: Vec<usize>,
        /// Run each case this many times.
        #[arg(long, default_value_t = 1)]
        repeat: u32,
        /// One JSON line per request.
        #[arg(long, default_value = "results.jsonl")]
        output: PathBuf,
        #[arg(long, default_value = "report.md")]
        report: PathBuf,
        /// Exit 2 if any harmful outcome occurred.
        #[arg(long)]
        fail_on_harmful: bool,
    },
    /// Briefs (`[[briefs]]`).
    Brief {
        #[command(subcommand)]
        command: BriefCommand,
    },
    /// Validate a config file and exit.
    CheckConfig {
        #[arg(
            long,
            env = "RINGMASTER_CONFIG",
            default_value = "/etc/ringmaster/config.toml"
        )]
        config: PathBuf,
    },
}

#[derive(Subcommand)]
enum BriefCommand {
    /// Ask the running service for a run of a brief now (for testing one).
    /// Run it where the service runs (e.g. `docker compose exec ringmaster
    /// ringmaster brief run morning`): it goes through the service's
    /// database in `server.data_dir`, and the reply arrives on ntfy.
    Run {
        /// The brief's `name`.
        name: String,
        #[arg(
            long,
            env = "RINGMASTER_CONFIG",
            default_value = "/etc/ringmaster/config.toml"
        )]
        config: PathBuf,
        /// How long to wait for the service to pick it up (its loop looks
        /// at least every 30 s); after that the request is withdrawn.
        #[arg(long, default_value_t = 45)]
        wait_secs: u64,
    },
}

fn init_logging() {
    let filter = EnvFilter::try_from_env("RUST_LOG")
        .unwrap_or_else(|_| EnvFilter::new("info,ringmaster=info,tower_http=info"));
    let text = std::env::var("RINGMASTER_LOG_FORMAT").is_ok_and(|v| v == "text");
    let builder = tracing_subscriber::fmt().with_env_filter(filter);
    if text {
        builder.init();
    } else {
        builder
            .json()
            .flatten_event(true)
            .with_current_span(true)
            .with_span_list(false)
            .init();
    }
}

fn main() -> ExitCode {
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("cannot start the runtime: {e}");
            return ExitCode::FAILURE;
        }
    };
    let code = rt.block_on(run(Cli::parse()));
    // Dropping a runtime waits for every blocking thread. One that never
    // returns (a stuck decode or disk write) must not keep the process
    // alive until Docker's SIGKILL.
    rt.shutdown_timeout(Duration::from_secs(1));
    code
}

async fn run(cli: Cli) -> ExitCode {
    let command = cli.command.unwrap_or(Command::Serve {
        config: std::env::var_os("RINGMASTER_CONFIG")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/etc/ringmaster/config.toml")),
    });
    match command {
        Command::Serve { config } => {
            init_logging();
            match ringmaster::serve(&config).await {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    tracing::error!(error = format!("{e:#}"), "fatal");
                    ExitCode::FAILURE
                }
            }
        }
        Command::Healthcheck { url } => {
            let client = match reqwest::Client::builder()
                .timeout(Duration::from_secs(3))
                .no_proxy()
                .build()
            {
                Ok(c) => c,
                Err(_) => return ExitCode::FAILURE,
            };
            match client.get(&url).send().await {
                Ok(r) if r.status().is_success() => ExitCode::SUCCESS,
                Ok(r) => {
                    // Docker keeps this output in `docker inspect`.
                    let status = r.status();
                    let body = r.text().await.unwrap_or_default();
                    eprintln!(
                        "HTTP {status}: {}",
                        body.chars().take(500).collect::<String>()
                    );
                    ExitCode::FAILURE
                }
                Err(e) => {
                    eprintln!("unhealthy: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Command::Eval {
            config,
            cases,
            suite,
            models,
            distractors,
            repeat,
            output,
            report,
            fail_on_harmful,
        } => {
            // Progress goes to stderr. Retry warnings name the endpoint, so
            // they are only shown with RUST_LOG set.
            let filter =
                EnvFilter::try_from_env("RUST_LOG").unwrap_or_else(|_| EnvFilter::new("error"));
            tracing_subscriber::fmt()
                .with_env_filter(filter)
                .with_writer(std::io::stderr)
                .init();
            let suites = match suite
                .iter()
                .map(|s| ringmaster::eval::Suite::parse(s))
                .collect::<anyhow::Result<Vec<_>>>()
            {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("{e:#}");
                    return ExitCode::FAILURE;
                }
            };
            let opts = ringmaster::eval::Options {
                config,
                cases,
                suites,
                models,
                distractors,
                repeat,
                output,
                report,
            };
            match ringmaster::eval::run(&opts, &ringmaster::config::secret_from_env).await {
                Ok(s) => {
                    eprintln!(
                        "{} request(s); results in {}, report in {}",
                        s.rows,
                        opts.output.display(),
                        opts.report.display()
                    );
                    if s.harmful > 0 {
                        eprintln!("{} harmful outcome(s)", s.harmful);
                    }
                    if fail_on_harmful && s.harmful > 0 {
                        ExitCode::from(2)
                    } else {
                        ExitCode::SUCCESS
                    }
                }
                Err(e) => {
                    eprintln!("eval failed: {e:#}");
                    ExitCode::FAILURE
                }
            }
        }
        Command::Brief {
            command:
                BriefCommand::Run {
                    name,
                    config,
                    wait_secs,
                },
        } => {
            let config = match ringmaster::config::Config::load(&config) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("invalid config: {e:#}");
                    return ExitCode::FAILURE;
                }
            };
            match ringmaster::brief::request(&config, &name, Duration::from_secs(wait_secs)).await {
                Ok(ringmaster::brief::Requested::Queued { job }) => {
                    println!("brief {name:?} queued as job {job}; the reply goes to ntfy");
                    ExitCode::SUCCESS
                }
                Ok(ringmaster::brief::Requested::Refused(why)) => {
                    eprintln!("the service did not run brief {name:?}: {why}");
                    ExitCode::FAILURE
                }
                Ok(ringmaster::brief::Requested::NotPickedUp) => {
                    eprintln!(
                        "the service did not pick up brief {name:?} within {wait_secs} s (is it running, with this data_dir?); request withdrawn"
                    );
                    ExitCode::FAILURE
                }
                Err(e) => {
                    eprintln!("{e:#}");
                    ExitCode::FAILURE
                }
            }
        }
        Command::CheckConfig { config } => match ringmaster::config::Config::load(&config) {
            Ok(c) if !c.mcp_warnings.is_empty() => {
                // `serve` would start without these servers; flag them here.
                for w in &c.mcp_warnings {
                    eprintln!("warning: {w}");
                }
                ExitCode::FAILURE
            }
            Ok(c) => {
                println!(
                    "ok: {} profile(s), {} MCP server(s), {} tool policy rule(s)",
                    c.profiles.len(),
                    c.mcp_servers.len(),
                    c.tool_policies.len()
                );
                for (name, p) in &c.profiles {
                    if let Some(r) = &p.relay {
                        let ringmaster::config::RelayConfig::Slack(s) = r;
                        // check-config may run where the secrets are not;
                        // `serve` warns when the token is missing.
                        let token = match ringmaster::config::secret_from_env(r.token_env()) {
                            Ok(Some(_)) => "set",
                            Ok(None) => "not set here",
                            Err(_) => "unreadable here",
                        };
                        println!(
                            "  profile {name}: relay to Slack channel {} mentioning {} (token from {}: {token}); replies watched for {} s{}",
                            s.channel,
                            s.mention,
                            r.token_env(),
                            r.await_reply_secs(),
                            if r.confirm() {
                                "; asks Approve/Deny first"
                            } else {
                                ""
                            }
                        );
                    }
                    // Validated by load(), so this resolves.
                    if let Some(choice) = (!p.is_relay())
                        .then(|| c.profile_llm(Some(p)).ok())
                        .flatten()
                    {
                        let s = c.provider_settings(choice.provider);
                        println!(
                            "  profile {name}: {} {} at {}{}",
                            choice.provider,
                            choice.model,
                            ringmaster::config::display_url(&s.base_url),
                            s.api_key_env
                                .map(|v| format!(" (key from {v})"))
                                .unwrap_or_default()
                        );
                    }
                    if let Ok(chain) = c.llm_chain(p) {
                        for e in chain.iter().skip(1) {
                            println!(
                                "    failover {}: {} {} at {}{}",
                                e.name,
                                e.choice.provider,
                                e.choice.model,
                                ringmaster::config::display_url(&e.settings.base_url),
                                match (&e.key, &e.settings.api_key_env) {
                                    (_, Some(v)) => format!(" (key from {v})"),
                                    (ringmaster::config::EndpointKey::None, None) => {
                                        " (no key)".to_string()
                                    }
                                    _ => String::new(),
                                }
                            );
                            if e.key == ringmaster::config::EndpointKey::None
                                && e.choice.provider.needs_key()
                            {
                                eprintln!(
                                    "warning: profile {name}: failover {}: its base_url is not \
                                     [llm.{}]'s, so the provider's API key is not sent there; set \
                                     api_key_env on the entry if that server needs a key",
                                    e.name, e.choice.provider
                                );
                            }
                        }
                    }
                    if let Some(r) = &p.require {
                        println!(
                            "    requires a {} call that met its criteria; fallback: {}",
                            r.tool,
                            r.fallback.as_ref().map_or("none", |f| f.tool.as_str())
                        );
                    }
                    if !p.keywords.is_empty() {
                        let gestures = if p.keyword_gestures.is_empty() {
                            "no other gesture (keyword_gestures is empty)".to_string()
                        } else {
                            p.keyword_gestures.join(", ")
                        };
                        println!(
                            "    keywords {:?} switch recordings to it on: {gestures}",
                            p.keywords
                        );
                    }
                }
                if c.uses_classifier() || c.uses_judge() {
                    let a = &c.approval;
                    let modes: Vec<String> = c
                        .profiles
                        .iter()
                        .map(|(name, p)| format!("{name}={}", c.approval_mode(Some(p)).as_str()))
                        .collect();
                    println!(
                        "  approval: {}{}{}",
                        a.mode.as_str(),
                        if a.mode == ringmaster::config::ApprovalMode::Shadow {
                            format!(" ({})", a.shadow_backend.as_str())
                        } else {
                            String::new()
                        },
                        if modes.is_empty() {
                            String::new()
                        } else {
                            format!("; profiles: {}", modes.join(", "))
                        }
                    );
                    if c.uses_classifier() {
                        println!(
                            "    classifier at {} (auto-approve below {}, flagged above {})",
                            ringmaster::config::display_url(
                                a.base_url.as_deref().unwrap_or_default()
                            ),
                            a.auto_approve_cutoff(),
                            a.threshold,
                        );
                    }
                    // Validated by load(), so this resolves.
                    if c.uses_judge()
                        && let Ok(j) = c.judge_llm()
                    {
                        let s = c.provider_settings(j.provider);
                        println!(
                            "    judge: {} {}{} at {}{} (runs only on \"run\" with p_mismatch below {}; timeout {} s; judges allow calls: {})",
                            j.provider,
                            j.model,
                            if j.effort.is_empty() {
                                String::new()
                            } else {
                                format!(" effort {}", j.effort)
                            },
                            ringmaster::config::display_url(&s.base_url),
                            s.api_key_env
                                .map(|v| format!(" (key from {v})"))
                                .unwrap_or_default(),
                            a.judge.max_mismatch,
                            a.judge.request_timeout_secs,
                            if a.judge.judge_allowed { "yes" } else { "no" },
                        );
                    }
                }
                let a = &c.auth_codes;
                if !a.codes.is_empty() {
                    let codes: Vec<String> = a
                        .codes
                        .iter()
                        .map(|(name, code)| format!("{name} (from {})", code.code_env))
                        .collect();
                    println!(
                        "  auth codes: {}; valid {} s; lockout after {} wrong in {} s, for {} s",
                        codes.join(", "),
                        a.valid_for_secs,
                        a.max_failures,
                        a.failure_window_secs,
                        a.lockout_secs
                    );
                }
                let f = &c.agent.follow_up;
                if f.enabled {
                    println!(
                        "  follow-ups: within {} s of {}, {}; up to {} per conversation",
                        f.window_secs,
                        match f.after {
                            ringmaster::config::FollowUpAfter::Question => "a question",
                            ringmaster::config::FollowUpAfter::Any => "any reply",
                        },
                        if f.same_profile_only {
                            "same profile only"
                        } else {
                            "any profile without require"
                        },
                        f.max_follow_ups
                    );
                }
                let sc = &c.schedule;
                if sc.enabled {
                    println!(
                        "  schedules: for {}; up to {} waiting, {} days ahead; dropped when {} s late",
                        sc.profiles.join(", "),
                        sc.max_pending,
                        sc.max_ahead_days,
                        sc.max_late_secs
                    );
                }
                for b in &c.valid_briefs {
                    println!(
                        "  brief {}: {} as profile {}{}; read_tools: {}; skipped when {} s late",
                        b.name,
                        b.describe(),
                        b.profile,
                        if b.enabled { "" } else { " (disabled)" },
                        if b.read_tools_globs.is_empty() {
                            "none (read-only hinted tools only)".to_string()
                        } else {
                            b.read_tools_globs.join(", ")
                        },
                        b.max_late_secs
                    );
                }
                let s = &c.reply.speech;
                if s.enabled {
                    let when = s
                        .when_entity
                        .as_ref()
                        .map(|e| format!(" while {e} is {:?}", s.when_state))
                        .unwrap_or_default();
                    let quiet = s
                        .quiet_hours
                        .as_ref()
                        .map(|q| format!(", not {q}"))
                        .unwrap_or_default();
                    println!(
                        "  spoken replies: {} via {} ({} on {}) for {}{when}{quiet}",
                        s.action,
                        s.server,
                        s.tts_entity,
                        s.media_player,
                        s.profiles.join(", ")
                    );
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("invalid config: {e:#}");
                ExitCode::FAILURE
            }
        },
    }
}

//! claude-sub: a protocol-1.2 provider sidecar for Gray.
//!
//! Claude Pro/Max subscription through the official `claude` CLI: the host
//! owns tools, approvals and compaction, the sidecar only answers — one
//! upstream request per chat turn, enforced by the admission relay.
//!
//! Wire (NDJSON over stdio, host ids are opaque):
//! - `plugin/manifest` → manifest + the `claude-subscription` provider decl.
//! - `provider/models` → the public models page (no credentials), last-good disk cache.
//! - `provider/chat` → one relayed turn (declares the per-turn relay URL +
//!   bearer the host's standard Responses POST must use).
//! - `provider/auth/*` → the user's own `claude auth login` owns
//!   credentials; start/poll report external-login status, refresh/revoke
//!   are unsupported.
//! - `command/run` → a bare `/claude` answers nothing so the host's
//!   provider-login shortcut switches the session to Claude, and
//!   `/claude tools …` owns the upstream tool allowlist (`{"text": …}`).
//! - `plugin/shutdown` → clean exit. Unknown methods are protocol errors
//!   (provider sidecars must fail loudly, never hang a turn).

use claude_sub::{
    accounts, catalog, job, keepalive, live, manifest, mcp, models, relay, setup, usage,
};

use gray_plugin::{ProviderRefreshRequest, ProviderRevokeRequest, ProviderRpcError};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::Write;
use std::sync::{Arc, Mutex};

#[derive(Deserialize)]
struct Request {
    #[serde(default)]
    id: Value,
    method: String,
    #[serde(default)]
    params: Option<Value>,
}

#[derive(Serialize)]
struct Response {
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<Value>,
}

/// Active relay intents by per-turn token (see `relay::RelayIntent`):
/// the relay server fills the transcript in when the host POSTs.
type Relays = relay::Intents;

fn cli_help() -> String {
    "claude-sub — Claude Pro/Max subscription provider for gray\n\
     usage: claude-sub manifest | sidecar | tools [all|bash|+name|-name|name …]\n\
              | account [add|list|use|remove|status|strategy] …\n\
              | run [options] \"JOB\" | extras\n\
     slash:  /claude · /claude tools … · /claude account …"
        .to_string()
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> anyhow::Result<()> {
    // `gray install plugin` registers sidecars by running `<bin> manifest`.
    match std::env::args_os().nth(1).as_deref() {
        Some(m) if m == "manifest" => {
            println!("{}", serde_json::to_string(&manifest::manifest())?);
            return Ok(());
        }
        // `claude` spawns `claude-sub mcp <endpoint>` to reach the `gray` MCP
        // server a live session bound ([`mcp::bridge_main`]): a plain pipe
        // between its stdio and the session transport.
        Some(m) if m == "mcp" => {
            let Some(endpoint) = std::env::args_os().nth(2) else {
                eprintln!("mcp needs an endpoint\n\n{}", cli_help());
                std::process::exit(2);
            };
            std::process::exit(mcp::bridge_main(&endpoint.to_string_lossy()));
        }
        // `gray claude-sub tools …` and the REPL's `/claude tools …` land on
        // the same file: one allowlist, no sidecar needed.
        Some(t) if t == "tools" => {
            let args: Vec<String> = std::env::args_os()
                .skip(2)
                .map(|s| s.to_string_lossy().into_owned())
                .collect();
            println!("{}", claude_sub::settings::tools_command(&args));
            return Ok(());
        }
        // `gray claude-sub account …`: the multi-account pool — `add`
        // drives the real `claude auth login` into a fresh credential
        // home, so it needs this terminal, not the sidecar's NDJSON pipe.
        Some(a) if a == "account" => {
            let args: Vec<String> = std::env::args_os()
                .skip(2)
                .map(|s| s.to_string_lossy().into_owned())
                .collect();
            match claude_sub::accounts::command(&args, true) {
                Ok(text) => {
                    println!("{text}");
                    return Ok(());
                }
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(2);
                }
            }
        }
        Some(r) if r == "run" => {
            let args: Vec<String> = std::env::args_os()
                .skip(2)
                .map(|s| s.to_string_lossy().into_owned())
                .collect();
            std::process::exit(job::run(&args));
        }
        Some(e) if e == "extras" => std::process::exit(job::extras()),
        Some(s) if s == "help" || s == "--help" || s == "-h" => {
            println!("{}", cli_help());
            return Ok(());
        }
        Some(s) if s == "sidecar" => {}
        Some(other) => {
            eprintln!("unknown verb {other:?}\n\n{}", cli_help());
            std::process::exit(2);
        }
        None if std::io::IsTerminal::is_terminal(&std::io::stdin()) => {
            println!("{}", cli_help());
            return Ok(());
        }
        None => {}
    }
    let relays: Relays = Arc::new(Mutex::new(HashMap::new()));
    let mut lines =
        tokio::io::AsyncBufReadExt::lines(tokio::io::BufReader::new(tokio::io::stdin()));
    let mut stdout = std::io::stdout();
    // Progress lines (`host/say`) need the transport's request path; the
    // binary speaks raw NDJSON, so progress is folded into the turn reply.
    // (A host.say-emitting variant would need the SidecarPlugin transport;
    // the sse text already carries the full answer.)
    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let request: Request = match serde_json::from_str(&line) {
            Ok(request) => request,
            Err(_) => continue,
        };
        if request.id.is_null() {
            if request.method == "plugin/shutdown" {
                live::shutdown_all();
                return Ok(());
            }
            continue;
        }
        if request.method.starts_with("provider/") {
            start_warming();
        }
        let outcome = handle(&relays, &request).await;
        let response = match outcome {
            Ok(result) => Response {
                id: request.id,
                result: Some(result),
                error: None,
            },
            Err(error) => Response {
                id: request.id,
                result: None,
                error: Some(error_value(error)),
            },
        };
        let frame = serde_json::to_string(&response)?;
        // Protocol frames only: never log credential payloads or upstream bodies.
        let _ = writeln!(stdout, "{frame}");
        stdout.flush()?;
        if request.method == "plugin/shutdown" {
            // Live `claude` children are ours to sweep.
            live::shutdown_all();
            return Ok(());
        }
    }
    // stdin EOF: the host closed the pipe — the pool goes down with us.
    live::shutdown_all();
    Ok(())
}

fn start_warming() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        // Re-warm live sessions before their ~1h prompt-cache entry lapses.
        keepalive::start();
        // Re-pool sessions persisted before a restart so their upstream
        // cache entries renew instead of lapsing — best-effort, background.
        std::thread::spawn(live::rewarm);
    });
}

async fn handle(relays: &Relays, request: &Request) -> Result<Value, ProviderRpcError> {
    let params = request.params.clone().unwrap_or_else(|| json!({}));
    match request.method.as_str() {
        "prompt/context" => Ok(json!({"text": job::prompt_line()})),
        "plugin/manifest" => Ok(serde_json::to_value(manifest::manifest()).unwrap()),
        "provider/auth/start" => {
            ensure_provider(
                params
                    .get("provider")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                params
                    .get("auth_method")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
            )?;
            // External login: the CLI owns credentials. Probe real login
            // state (offline `auth status`, no browser); report where to fix it.
            if setup::resolve_command().is_none() {
                return Err(ProviderRpcError::Unavailable(setup::INSTALL_HINT.into()));
            }
            if setup::conflicting_env().is_some() {
                return Err(ProviderRpcError::Unavailable(
                    "Claude Code login lives in your terminal: run `claude auth login`, then retry.".into(),
                ));
            }
            // Sync probe, instant offline read; run inline (spawn_blocking
            // needs 'static + Send, which the borrowed relays map blocks).
            // A configured pool probes the serving account's home (or the
            // first configured one when all are cooling — a login probe
            // mustn't report the ambient login's state as the pool's).
            let probe = accounts::probe_home();
            match setup::probe_login(probe.as_deref()) {
                setup::LoginState::LoggedIn => Ok(json!({"status": "authenticated"})),
                setup::LoginState::LoggedOut | setup::LoginState::Unknown => {
                    Err(ProviderRpcError::Unavailable(match &probe {
                        Some(h) => format!(
                            "the pooled Claude account has no login in {}; re-run `gray claude-sub account add` or adopt one with --home.",
                            h.display()
                        ),
                        None => "Claude Code login lives in your terminal: run `claude auth login`, then retry.".into(),
                    }))
                }
            }
        }
        "provider/auth/poll" => Err(ProviderRpcError::Protocol(
            "external login has no pollable operation".into(),
        )),
        "provider/auth/cancel" => Ok(json!({})),
        "provider/auth/refresh" => {
            let req: ProviderRefreshRequest = serde_json::from_value(params).map_err(|e| {
                ProviderRpcError::Protocol(format!("bad provider/auth/refresh params: {e}"))
            })?;
            ensure_provider(&req.provider, &req.auth_method)?;
            Ok(json!({"status": "unsupported"}))
        }
        "provider/auth/revoke" => {
            let req: ProviderRevokeRequest = serde_json::from_value(params).map_err(|e| {
                ProviderRpcError::Protocol(format!("bad provider/auth/revoke params: {e}"))
            })?;
            ensure_provider(&req.provider, &req.auth_method)?;
            Ok(json!({"status": "unsupported"}))
        }
        "provider/models" => {
            // External login owns no credential material: only the
            // provider/auth-method pair is checked, the envelope (if any)
            // is ignored.
            let provider = params
                .get("provider")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let auth_method = params
                .get("auth_method")
                .and_then(Value::as_str)
                .unwrap_or_default();
            ensure_provider(provider, auth_method)?;
            let list = models::catalog()
                .await
                .map_err(ProviderRpcError::Unavailable)?;
            Ok(serde_json::to_value(list).unwrap())
        }
        "provider/chat" => chat_turn(relays, params).await,
        "provider/usage" => {
            let provider = params
                .get("provider")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let auth_method = params
                .get("auth_method")
                .and_then(Value::as_str)
                .unwrap_or_default();
            ensure_provider(provider, auth_method)?;
            usage::handle(accounts::probe_pick().as_ref())
        }
        "command/run" => {
            let name = params
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let argv: Vec<String> = params
                .get("argv")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let raw = params.get("raw").and_then(Value::as_str);
            let provider_id = params
                .pointer("/session/model/provider_id")
                .and_then(Value::as_str);
            manifest::run_command_with_context(name, &argv, raw, provider_id)
                .ok_or_else(|| ProviderRpcError::Protocol(format!("unknown command: {name}")))
        }
        "plugin/shutdown" => Ok(json!({})),
        other => Err(ProviderRpcError::Protocol(format!(
            "method not found: {other}"
        ))),
    }
}

/// One relayed turn: park the intent, open the loopback relay, and hand
/// the host the relay URL + per-turn bearer its standard Responses POST
/// uses. The admitted POST translates, spawns, folds and streams — the
/// sidecar answers from the relay, never from this method.
async fn chat_turn(relays: &Relays, params: Value) -> Result<Value, ProviderRpcError> {
    let provider = params
        .get("provider")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if provider != manifest::PROVIDER_ID {
        return Err(ProviderRpcError::Protocol("unknown provider".into()));
    }
    let model = params
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("sonnet")
        .to_string();
    let effort: Option<String> = params
        .get("effort")
        .and_then(Value::as_str)
        .map(str::to_string);
    // Fail fast before opening anything: no binary, no login, no relay.
    if crate::setup::resolve_command().is_none() {
        return Err(ProviderRpcError::Unavailable(setup::INSTALL_HINT.into()));
    }
    if let Some(key) = setup::conflicting_env() {
        return Err(ProviderRpcError::Unavailable(format!(
            "subscription provider refuses conflicting {key}: unset it so native uses your Claude login"
        )));
    }
    // Multi-account pick (accounts.json absent/empty → None → the ambient
    // login, unchanged behavior). The choice rides the relay intent so
    // pool matching, spawning and cooldown bookkeeping all see it.
    accounts::for_chat(&params);
    let (account, verified) = accounts::pick_for_turn().map_err(ProviderRpcError::Unavailable)?;
    // No login, no relay: `/connect` shows the hint instead of a turn that
    // dies later. A confirmed ambient login is remembered for this
    // sidecar's life; pooled accounts are checked against their own home —
    // a global "logged in" verdict would hide a sibling account's gap.
    static LOGGED_IN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !verified && (account.is_some() || !LOGGED_IN.load(std::sync::atomic::Ordering::Relaxed)) {
        match setup::probe_login(account.as_ref().and_then(|p| p.home.as_deref())) {
            setup::LoginState::LoggedOut => {
                return Err(ProviderRpcError::Unavailable(match &account {
                    Some(p) => match &p.home {
                        Some(h) => format!(
                            "Claude account {:?} has no login in {}",
                            p.label,
                            h.display()
                        ),
                        None => format!(
                            "Claude account {:?} (the ambient login) has no login: run `claude auth login`, then retry.",
                            p.label
                        ),
                    },
                    None => setup::LOGIN_HINT.into(),
                }));
            }
            setup::LoginState::LoggedIn => {
                LOGGED_IN.store(true, std::sync::atomic::Ordering::Relaxed)
            }
            setup::LoginState::Unknown => {}
        }
    }
    // Warm the model snapshot once per process so alias resolution below
    // (and in the turn pipeline) sees live ids even when the host skips
    // `provider/models`. A failed fetch is a no-op — the cache, or nothing, answers.
    let _ = catalog::snapshot().await;
    let native_model = catalog::native_model(&model).map_err(ProviderRpcError::Unavailable)?;
    let port = relay::port(relays).map_err(ProviderRpcError::Unavailable)?;
    let bearer = format!("claude-sub-{}", hex_id());
    let intent = relay::RelayIntent {
        model,
        effort,
        account,
    };
    if let Ok(mut parked) = relays.lock() {
        parked.insert(bearer.clone(), intent);
    }
    Ok(json!({
        "relay_url": format!("http://127.0.0.1:{port}/relay/{bearer}/responses"),
        "relay_token": bearer,
        "native_model": native_model,
    }))
}

fn hex_id() -> String {
    use std::hash::{BuildHasher, RandomState};
    let word = || RandomState::new().hash_one(std::time::Instant::now());
    format!("{:016x}{:016x}", word(), word())
}

fn ensure_provider(provider: &str, auth_method: &str) -> Result<(), ProviderRpcError> {
    if provider == manifest::PROVIDER_ID && auth_method == manifest::AUTH_METHOD_ID {
        Ok(())
    } else {
        Err(ProviderRpcError::Protocol(
            "unknown provider or auth method".into(),
        ))
    }
}

fn error_value(error: ProviderRpcError) -> Value {
    match error {
        ProviderRpcError::Rpc(failure) => json!({
            "code": failure.code,
            "message": failure.message,
            "retryable": failure.retryable,
            "terminal": failure.terminal,
        }),
        ProviderRpcError::Protocol(message) => {
            json!({"code": "protocol", "message": message})
        }
        ProviderRpcError::Unavailable(message) => {
            json!({"code": "unavailable", "message": message})
        }
        ProviderRpcError::CapabilityMissing(message) => {
            json!({"code": "capability_missing", "message": message})
        }
    }
}

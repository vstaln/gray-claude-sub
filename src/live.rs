//! A pooled `claude -p` child: one live process per conversation, reused
//! across host turns while each request's history strictly continues what
//! the session last answered. Mirrors the gray-devin-sub pooled-persistent
//! design; the wire is claude's `--input-format stream-json` instead of
//! ACP.
//!
//! Why this replaces the old spawn-per-turn driver ([`crate::chat`] keeps
//! only the translation layer): a live child accepts MANY user messages
//! on one stdin — each produces its own `result` event — so a turn is no
//! longer one process. Host tools mount as a real MCP stdio server named
//! `gray` ([`crate::mcp`]): a model `tool_use` arrives as a `tools/call`
//! request parked on the session socket, and the host's
//! `function_call_output` on a later turn is what unblocks it. The
//! `--max-turns 1` boundary and `CLAUDE_CODE_EXTRA_BODY` manifest staging
//! are gone; the park IS the boundary.
//!
//! Pool rules (devin-sub semantics): at most [`MAX_LIVE`] children; a
//! session leaves the pool for its whole turn and returns on success — or
//! on a failure whose prompt still settled upstream (a `result` with
//! `api_error_status`, a rejected rate-limit event): the upstream state
//! is then known, so the host's identical whole-turn retry continues it.
//! Only a dead wire (stdin write error, stdout EOF, parse garbage,
//! deadline) kills the child — a half-written prompt is never trusted.
//!
//! Matching is by content: same native model, system prompt and effort,
//! then [`continuation`] must split the request into `absorbed` prefix +
//! echo of our last reply + a non-assistant delta. The delta routes by
//! kind: `function_call_output` answers a parked call on the socket (or
//! one already answered — a re-issued historical call after resume),
//! `message` user items merge into one stdin frame. Anything else fails
//! the match.
//!
//! Cold starts keep the old three-tier history load: stored resume point,
//! synthetic transcript, stdin replay — a refused resume still advances
//! the tier BEFORE any upstream request is spent.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use serde_json::{Value, json};

use crate::chat::{self, PreparedTurn};
use crate::mcp::Bridge;
use crate::session::{self, ResumePoint};
use crate::setup;

/// Pool bound: at most this many live `claude` children.
const MAX_LIVE: usize = 4;
/// A turn that misses while a matching session is out for a keepalive
/// waits this long for it to come back — a fresh spawn re-bills the whole
/// transcript, which is exactly the miss the refresh exists to prevent.
const KEEPALIVE_WAIT: Duration = Duration::from_secs(60);
/// Poll granularity of the drain: parked-call arrivals share a channel
/// with stdout events only logically, so the wait loop wakes to fold in
/// socket traffic.
const DRAIN_STEP: Duration = Duration::from_millis(100);
/// Grace window before committing to the calls boundary: the assistant
/// event carrying a parked call's `tool_use` can still be inside the
/// stdout pump when the socket request lands.
const CALLS_GRACE: Duration = Duration::from_millis(150);
/// A front parked on only part of its emitted calls, with the stream
/// quiet this long, is waiting on the host: claude dispatches the rest
/// only after the parked ones answer. Return the calls boundary anyway.
const CALLS_STALL: Duration = Duration::from_secs(3);
/// A drain dies when the child emits nothing for this long —
/// `GRAY_CLAUDE_IDLE_SECS` overrides. A slow reply keeps resetting it;
/// a hung child doesn't stretch it.
const IDLE_WINDOW: Duration = Duration::from_secs(180);
/// Absolute per-turn cap regardless of activity —
/// `GRAY_CLAUDE_MAX_SECS` overrides.
const MAX_TURN: Duration = Duration::from_secs(60 * 60);
const FIRST_BYTE_WINDOW: Duration = Duration::from_secs(60);
/// A delta's `function_call_output` answering nothing this session parked
/// or answered means the history belongs to another conversation.
const NOTE_UNDELIVERED: &str = "[Harness note] Your previous reply was interrupted by the user and never delivered; none of its tool calls ran.";

fn env_secs(name: &str, default: Duration) -> Duration {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&s| s > 0)
        .map(Duration::from_secs)
        .unwrap_or(default)
}

/// Per-drain no-activity window.
fn idle_window() -> Duration {
    env_secs("GRAY_CLAUDE_IDLE_SECS", IDLE_WINDOW)
}

fn first_byte_window() -> Duration {
    env_secs("GRAY_CLAUDE_FIRST_BYTE_SECS", FIRST_BYTE_WINDOW)
}

fn nothing_sent(window: Duration) -> String {
    format!("Claude sent nothing for {}s", window.as_secs())
}

/// Absolute per-turn cap; the relay passes it to [`run_turn`].
pub(crate) fn turn_cap() -> Duration {
    env_secs("GRAY_CLAUDE_MAX_SECS", MAX_TURN)
}
/// Parked calls the host never produced results for (reply undelivered,
/// or a call dropped between turns) get this error so the query unblocks.
const NOTE_SUPERSEDED: &str = "the harness did not return a result for this call (superseded)";

/// Stdout pump output: parsed stream-json events, or a line that wasn't.
enum OutEv {
    Line(Value),
    Bad(String),
}

/// What a drain is waiting on. `waiting` lives in the bridge — these are
/// only the per-drain views of it.
enum Term {
    /// Every owed `result` arrived and no call is parked.
    Done,
    /// The front query parked on tool calls covering every `tool_use`
    /// emitted this drain: the host must answer them next turn.
    Calls,
}

/// How a routed delta resolved. `applied_to` is the absolute index into
/// the request `input` up to which items were delivered upstream — the
/// absorbed prefix for the next turn's continuation match.
enum Route {
    /// The delta doesn't belong to this session; it goes back untouched.
    Diverge,
    /// Delta applied, counted by `applied_to`.
    Applied { applied_to: usize },
}

/// One live `claude` child plus the replay state needed to recognize and
/// answer its strict-continuation turns.
pub struct LiveSession {
    child: Child,
    /// `Option` so `close` can drop the pipe before the wait.
    stdin: Option<ChildStdin>,
    rx: Receiver<OutEv>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    bridge: Bridge,
    parked_rx: Receiver<String>,
    /// The exact `input` array of the last request this session absorbed.
    absorbed: Vec<Value>,
    /// Call ids emitted in that answer, in emission order.
    reply_call_ids: Vec<String>,
    /// The (trimmed) text emitted in that answer.
    reply_text: String,
    /// toolUseIds this session already answered: a host
    /// `function_call_output` naming one is absorbed silently instead of
    /// diverging (a resume re-issue can land its answer before the delta).
    answered: HashSet<String>,
    /// call_id → MCP result content harvested from loaded history: a
    /// resumed session that re-issues a historical `tool_use` gets
    /// answered from here without involving the host.
    auto: HashMap<String, Value>,
    /// Calls handed to the host at a calls boundary that claude hadn't
    /// dispatched over the bridge yet. Their host answers pre-seed `auto`,
    /// so the call answers itself the moment it arrives.
    unarrived: HashSet<String>,
    /// An API message is mid-stream (`message_start` seen, no
    /// `message_stop` yet). claude dispatches each tool call as soon as
    /// its block closes, so "every emitted call parked" means nothing
    /// until the message ends — more `tool_use` blocks may follow.
    in_msg: bool,
    /// Upstream queries still owed a `result`: live or stdin-queued. A
    /// query parked on tool calls owes nothing until it resumes.
    running: usize,
    native_model: String,
    system: String,
    effort: Option<String>,
    /// Host tool inventory in MCP schema; updated per turn.
    tools: Vec<Value>,
    /// The unprefixed names, for `tool_use` validation expectations.
    names: Vec<String>,
    /// User-activity clock: real turns only (the keepalive never bumps
    /// it) — bounds both the warm window and the reaper.
    last_used: Instant,
    /// Last upstream contact, real turn or refresh: the
    /// `REFRESH_AFTER` clock.
    last_contact: Option<Instant>,
    /// Consecutive keepalive failures; [`crate::keepalive`] stops at its
    /// max.
    pub(crate) failures: u32,
    /// A settled 429 rides the session: keepalives skip it, real turns
    /// still try it.
    rate_limited: bool,
    host_session: String,
    /// claude's own session id, from the stream (debug/trace only).
    sid: String,
    pid: u32,
    /// The credential home (`CLAUDE_CONFIG_DIR`) this child was spawned
    /// under — a turn only continues a session on its own account.
    home: Option<PathBuf>,
    /// Re-pooled from a persisted record after a plugin restart — its
    /// first real turn is the resume's proof: a drain error there means
    /// a stale record, so the request falls back to a fresh child
    /// instead of failing.
    rewarmed: bool,
    /// Frames written this turn, for the `CLAUDE_SUB_DEBUG` dump.
    sent: Vec<Value>,
    /// Mid-query user frames awaiting their `isReplay` echo: (uuid sent
    /// outbound, replayed-content key as the fallback for an echo
    /// without one). claude's replay of each says where it landed:
    /// inside the still-running query (no result of its own) or as a
    /// new query.
    mid_frames: Vec<(String, Value)>,
    /// No-activity window before a drain gives up; stream progress
    /// resets it. `deadline` remains the absolute cap.
    idle: Duration,
    first_byte: Duration,
    sent_at: Option<Instant>,
    heard: bool,
}

/// Enough of a checked-out session to guess whether a turn could use it:
/// the real continuation check runs once it's back in the pool. `pid`
/// identifies the child for removal on return; `absorbed` is the request
/// it was serving (a follow-up can only continue it if the input carries
/// that prefix); `at` bounds how long a leaked entry can stall takes.
struct Busy {
    pid: u32,
    sid: String,
    native_model: String,
    system: String,
    effort: Option<String>,
    home: Option<PathBuf>,
    absorbed: Vec<Value>,
    answering: bool,
    at: Instant,
}

/// Snapshot a checked-out session for the `busy` list.
fn busy_entry(s: &LiveSession, absorbed: Vec<Value>, answering: bool) -> Busy {
    Busy {
        pid: s.pid,
        sid: s.sid.clone(),
        native_model: s.native_model.clone(),
        system: s.system.clone(),
        effort: s.effort.clone(),
        home: s.home.clone(),
        absorbed,
        answering,
        at: Instant::now(),
    }
}

/// Could `input` continue a session serving `absorbed`? The real
/// continuation check needs the session back; for the wait decision an
/// absorbed-prefix is enough — anything else can't match once it
/// returns, so waiting on it would just stall an unrelated conversation.
fn could_continue(absorbed: &[Value], input: &[Value]) -> bool {
    absorbed.len() <= input.len() && input[..absorbed.len()] == *absorbed
}

#[derive(Default)]
struct Pool {
    live: Vec<LiveSession>,
    /// Sessions checked out for a keepalive refresh.
    busy: Vec<Busy>,
}

/// The process-wide session pool.
static POOL: OnceLock<Mutex<Pool>> = OnceLock::new();
/// Signalled whenever a checked-out session returns, so a waiting `take`
/// re-checks.
static POOL_CHANGED: Condvar = Condvar::new();
/// Set by [`shutdown_all`]: the sweep stops checking sessions out.
static SHUTDOWN: AtomicBool = AtomicBool::new(false);

fn locked_pool() -> MutexGuard<'static, Pool> {
    POOL.get_or_init(|| Mutex::new(Pool::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Pull dead/reapable sessions out of a locked pool; the caller closes
/// them after dropping the lock.
fn reap(pool: &mut Pool) -> Vec<LiveSession> {
    let mut dead = Vec::new();
    let now = Instant::now();
    let mut i = 0;
    while i < pool.live.len() {
        let s = &mut pool.live[i];
        // Dead wire: child exited or the `gray` bridge dropped.
        let dead_wire = !matches!(s.child.try_wait(), Ok(None)) || s.bridge.is_dead();
        if crate::keepalive::reapable(now, s.last_used, s.rate_limited, s.failures, dead_wire) {
            dead.push(pool.live.remove(i));
        } else {
            i += 1;
        }
    }
    // A checked-out session that never returns leaves its busy marker;
    // past the turn cap it can only be leaked — drop it so matching
    // takes stop stalling on a session that's gone.
    pool.busy
        .retain(|b| b.at.elapsed() <= turn_cap() + KEEPALIVE_WAIT);
    dead
}

/// Close `dead` outside the pool lock (teardown can block on the child).
fn close_all(dead: Vec<LiveSession>) {
    for mut s in dead {
        s.close();
    }
}

/// Strict-continuation check, ported from gray-devin-sub: `input` must be
/// `absorbed` plus the echo of the session's last answer plus a
/// non-assistant tail. The echo zone collects call ids and assistant text
/// in order and compares them to what we emitted; reasoning carriers ride
/// along unmatched. Returns `(tail, undelivered)` — `undelivered` when
/// the echo zone is empty but the session's last reply wasn't (the answer
/// never reached the host, so the delta needs the note).
///
/// Miss reasons feed the debug trace: `prefix` (history diverged),
/// `echo` (the replayed answer isn't what this session sent),
/// `empty_delta` (nothing new, or an assistant item sits in the tail —
/// the history mid-edited a turn).
fn continuation<'a>(
    absorbed: &[Value],
    reply_call_ids: &[String],
    reply_text: &str,
    input: &'a [Value],
) -> Result<(&'a [Value], bool), &'static str> {
    if input.len() <= absorbed.len() || !input.starts_with(absorbed) {
        return Err("prefix");
    }
    let rest = &input[absorbed.len()..];
    let mut i = 0;
    let mut call_ids: Vec<String> = Vec::new();
    let mut texts: Vec<String> = Vec::new();
    while i < rest.len() && assistant_side(&rest[i]) {
        let item = &rest[i];
        match chat::item_kind(item) {
            "function_call" => call_ids.push(
                item.get("call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
            ),
            "message" => texts.push(chat::text_of(item.get("content").unwrap_or(&Value::Null))),
            _ => {}
        }
        i += 1;
    }
    let undelivered = i == 0 && (!reply_call_ids.is_empty() || !reply_text.trim().is_empty());
    if !undelivered
        && (call_ids.as_slice() != reply_call_ids || texts.join("\n\n").trim() != reply_text.trim())
    {
        return Err("echo");
    }
    let tail = &rest[i..];
    if tail.is_empty() || tail.iter().any(assistant_side) {
        return Err("empty_delta");
    }
    Ok((tail, undelivered))
}

/// An input item the assistant side produced: the replayed echo of a
/// session's own answer (assistant message, its calls, reasoning
/// carriers). Anything else is host-side delta material.
fn assistant_side(item: &Value) -> bool {
    match chat::item_kind(item) {
        "function_call" | "reasoning" => true,
        "message" => item.get("role").and_then(Value::as_str) == Some("assistant"),
        _ => false,
    }
}

/// An identical re-issue of the input this session already absorbed — a
/// whole-turn retry after a judged failure. Reuse the live child: the
/// upstream session keeps its cache where a cold spawn re-bills the
/// whole transcript.
///
/// Returns where the resend starts (everything after the last assistant-
/// side item — the user-side delta the previous attempt already sent)
/// plus `undelivered` (a recorded reply that never echoed back means the
/// host lost it). `Err("stale")` when nothing is in flight and the tail
/// holds no user frame to re-ask: the consumed reply can't be re-asked
/// without inventing a delta, so the turn cold-starts as before.
fn retry_delta(
    running: usize,
    parked: usize,
    reply_call_ids: &[String],
    reply_text: &str,
    input: &[Value],
) -> Result<(usize, bool), &'static str> {
    let undelivered = !reply_call_ids.is_empty() || !reply_text.trim().is_empty();
    let cut = input.iter().rposition(assistant_side).map_or(0, |i| i + 1);
    let has_user = input[cut..].iter().any(|item| {
        chat::item_kind(item) == "message"
            && item.get("role").and_then(Value::as_str) == Some("user")
    });
    if parked > 0 {
        // Only outputs unblock a parked front: the tail's answer them
        // (already-delivered ones skip silently) and the query resumes.
        // Without any there is nothing to send — a deferred user frame
        // would still wait on the parked front and stall the drain.
        let has_output = input[cut..]
            .iter()
            .any(|item| chat::item_kind(item) == "function_call_output");
        return if has_output {
            Ok((cut, undelivered))
        } else {
            Err("stale")
        };
    }
    if running > 0 {
        // The delta's query is still in flight upstream — resending a
        // user frame mid-query wedges the child, so just drain it.
        return Ok((input.len(), undelivered));
    }
    if has_user {
        // Idle child, turn judged failed: re-ask the last user frame.
        return Ok((cut, undelivered));
    }
    Err("stale")
}

/// The first pooled session this turn is a strict continuation of, or
/// the deepest reason any candidate reached (`no_session` when empty).
fn find(
    live: &[LiveSession],
    turn: &PreparedTurn,
    effort: Option<&str>,
    home: Option<&Path>,
) -> Result<(usize, usize, bool), &'static str> {
    let mut reason = "no_session";
    let mut depth = 0;
    for (i, s) in live.iter().enumerate() {
        let (miss, d) = if s.home.as_deref() != home {
            // Sessions never cross accounts: each credential home holds
            // its own transcript store and upstream quota.
            ("home", 0)
        } else if s.native_model != turn.native_model {
            ("model", 1)
        } else if s.system != turn.system {
            ("system", 2)
        } else if s.effort.as_deref() != effort {
            ("effort", 3)
        } else if s.absorbed == turn.input {
            match retry_delta(
                s.running,
                s.bridge.unanswered_ids().len(),
                &s.reply_call_ids,
                &s.reply_text,
                &turn.input,
            ) {
                Ok((delta_at, undelivered)) => return Ok((i, delta_at, undelivered)),
                Err(m) => (m, 6),
            }
        } else {
            match continuation(&s.absorbed, &s.reply_call_ids, &s.reply_text, &turn.input) {
                Ok((tail, undelivered)) => {
                    return Ok((i, absorbed_len(turn, tail), undelivered));
                }
                Err(m) => (
                    m,
                    match m {
                        "prefix" => 4,
                        "echo" => 5,
                        _ => 6,
                    },
                ),
            }
        };
        if d > depth {
            depth = d;
            reason = miss;
        }
    }
    Err(reason)
}

/// Index `input` points at where `tail` starts.
fn absorbed_len(turn: &PreparedTurn, tail: &[Value]) -> usize {
    turn.input.len() - tail.len()
}

/// Take the pooled session this turn continues, plus where its delta
/// starts. While a session that could answer is out for a keepalive, wait
/// for it — up to [`KEEPALIVE_WAIT`] — rather than miss and re-bill the
/// whole transcript on a fresh child.
fn take(
    turn: &PreparedTurn,
    effort: Option<&str>,
    deadline: Instant,
    home: Option<&Path>,
) -> (Option<(LiveSession, usize, bool)>, &'static str) {
    let wait_deadline = (Instant::now() + KEEPALIVE_WAIT).min(deadline);
    let forks = isolated_split(&turn.frames) > 0;
    let mut dead = Vec::new();
    let result = {
        let mut pool = locked_pool();
        loop {
            dead.extend(reap(&mut pool));
            let reason = match find(&pool.live, turn, effort, home) {
                Ok((i, delta_at, undelivered)) => {
                    let s = pool.live.remove(i);
                    // A claimed turn session is busy too: a follow-up
                    // that continues it waits for the in-flight turn to
                    // return it (its reply may arrive undelivered and
                    // still answer warm) instead of cold-starting and
                    // re-billing the transcript.
                    pool.busy.push(busy_entry(&s, turn.input.clone(), true));
                    break (Some((s, delta_at, undelivered)), "reuse");
                }
                Err(reason) => reason,
            };
            let warming = pool.busy.iter().any(|b| {
                b.native_model == turn.native_model
                    && b.system == turn.system
                    && b.effort.as_deref() == effort
                    && b.home.as_deref() == home
                    && could_continue(&b.absorbed, &turn.input)
                    && !(b.answering && forks && b.absorbed.len() < turn.input.len())
            });
            let left = wait_deadline.saturating_duration_since(Instant::now());
            if !warming || SHUTDOWN.load(Ordering::Relaxed) {
                break (None, reason);
            }
            if left.is_zero() {
                break (None, "keepalive_busy");
            }
            pool = POOL_CHANGED
                .wait_timeout(pool, left.min(Duration::from_secs(1)))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    };
    close_all(dead);
    result
}

/// Return a session to the pool, evicting least-recently-used past
/// [`MAX_LIVE`], and clear its `busy` marker so waiting takes re-check.
fn give_back(s: LiveSession) {
    let dead = {
        let mut pool = locked_pool();
        pool.busy.retain(|b| b.pid != s.pid);
        let mut dead = reap(&mut pool);
        pool.live.push(s);
        if pool.live.len() > MAX_LIVE {
            let lru = pool
                .live
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used)
                .map(|(i, _)| i)
                .unwrap_or(0);
            dead.push(pool.live.remove(lru));
        }
        dead
    };
    POOL_CHANGED.notify_all();
    close_all(dead);
}

/// Check a session out of the pool for a keepalive refresh: alive, inside
/// the warm window, upstream contact due, not rate-limited and not parked
/// on tool calls (a parked session is mid-conversation — it must answer,
/// not probe). Listed as `busy` so a matching turn waits for it.
pub(crate) fn take_refresh_candidate() -> Option<LiveSession> {
    if SHUTDOWN.load(Ordering::Relaxed) {
        return None;
    }
    let mut pool = locked_pool();
    let now = Instant::now();
    let i = pool.live.iter_mut().position(|s| {
        crate::keepalive::refresh_due(
            now,
            s.last_used,
            s.last_contact,
            s.rate_limited,
            s.failures,
            matches!(s.child.try_wait(), Ok(None)),
            !s.bridge.unanswered_ids().is_empty(),
        )
    })?;
    let s = pool.live.remove(i);
    pool.busy.push(busy_entry(&s, s.absorbed.clone(), false));
    Some(s)
}

fn report_warm(s: &LiveSession) {
    let superseded = locked_pool()
        .live
        .iter()
        .any(|o| o.host_session == s.host_session && o.last_used > s.last_used);
    if !s.host_session.is_empty() && !superseded {
        println!(
            "{}",
            json!({
                "id": format!("cache-warmed-{}", s.pid),
                "method": "host/cache_warmed",
                "params": {"session": s.host_session},
            })
        );
    }
}

/// Fold a finished refresh back in: upstream contact happened either way,
/// a dead wire kills the session, anything else counts toward the failure
/// cap the reaper enforces.
pub(crate) fn finish_refresh(mut s: LiveSession, err: Option<&str>) {
    s.last_contact = Some(Instant::now());
    match err {
        None => {
            s.failures = 0;
            report_warm(&s);
        }
        Some(e) => {
            if chat::api_error(e).is_some_and(|(c, _)| c == 429) {
                s.rate_limited = true;
                crate::accounts::note_failure_home(s.home.as_deref(), e);
            }
            s.failures += 1;
            if !s.settle(e) {
                let mut pool = locked_pool();
                pool.busy.retain(|b| b.pid != s.pid);
                POOL_CHANGED.notify_all();
                return;
            }
        }
    }
    give_back(s);
}

/// Kill sessions the reaper wants (idle past TTL and not warmable,
/// rate-limited past window, dead child, keepalive failures spent).
/// Called by the keepalive sweep; pool accesses reap inline too.
pub(crate) fn reap_idle() {
    let dead = {
        let mut pool = locked_pool();
        reap(&mut pool)
    };
    close_all(dead);
}

/// Kill every pooled session; used on `plugin/shutdown` and stdin EOF.
pub fn shutdown_all() {
    SHUTDOWN.store(true, Ordering::Relaxed);
    let dead = {
        let mut pool = locked_pool();
        std::mem::take(&mut pool.live)
    };
    close_all(dead);
}

/// Errors that leave the session untrusted: the child died, the pipe
/// broke or the wire spoke garbage — the prompt's upstream state is
/// ambiguous. Everything else (an `API_ERROR` result, a refused resume)
/// settled and the session can stay pooled.
fn dead_wire(e: &str) -> bool {
    !e.starts_with("native API error ")
        && !chat::replay_after_failed_resume(e)
        && !e.starts_with("native request failed")
}

/// Reinstalled mid-session (`.new` + `mv`): Linux reports our own exe as
/// `<path> (deleted)`, which the child can't spawn, so every respawn fails
/// to mount `gray`. The replacement binary sits at `<path>`.
fn installed_exe(exe: &str) -> String {
    exe.strip_suffix(" (deleted)").unwrap_or(exe).to_string()
}

pub const ULTRA: &str = "ultra";

const SHARE_WORK: &str = "# Ultra\n\nThe user chose Ultra: get the best result you can, and share the work out when that helps. For any task with parts that can go on independently, start subagents with `kit subagent_spawn`, giving each one a self-contained brief and its own files or its own question. When their reports arrive, check the claims that matter against the real files or output, have a separate subagent review any substantial change, and fix what it finds before you answer. Do small or strictly sequential work yourself. If `kit subagent_spawn` is not available, do all of the work yourself just as thoroughly.";

fn shares_work(effort: Option<&str>) -> bool {
    effort == Some(ULTRA)
        && std::env::var("GRAY_SESSION_ORIGIN").as_deref() != Ok("subagent")
        && std::env::var_os("GRAY_SUBAGENTS_ACTIVE").is_none()
}

/// Build the child argv for one live session: the old per-turn flag set
/// minus `--max-turns` (the MCP park is the tool boundary now) and minus
/// the `--settings`/`CLAUDE_CODE_EXTRA_BODY` staging (tools arrive via the
/// MCP server), plus the `gray` stdio server pointing at our own `mcp`
/// subcommand on this session's socket.
fn argv(
    turn: &PreparedTurn,
    system: &str,
    effort: Option<&str>,
    endpoint: &str,
    resume: Option<&ResumePoint>,
) -> Result<Vec<String>, String> {
    let mut argv: Vec<String> = vec![
        "-p".into(),
        "--model".into(),
        turn.native_model.clone(),
        "--input-format".into(),
        "stream-json".into(),
        "--output-format".into(),
        "stream-json".into(),
        "--verbose".into(),
        "--include-partial-messages".into(),
        "--thinking-display".into(),
        "summarized".into(),
        "--replay-user-messages".into(),
        "--system-prompt".into(),
        match shares_work(effort) {
            true => format!("{system}\n\n{SHARE_WORK}"),
            false => system.to_string(),
        },
        "--setting-sources".into(),
        String::new(),
        "--strict-mcp-config".into(),
        "--disable-slash-commands".into(),
        "--permission-mode".into(),
        "dontAsk".into(),
    ];
    if std::env::var_os("GRAY_CLAUDE_NO_TOOLS").is_some() {
        argv.extend(["--tools".into(), String::new()]);
    } else {
        let exe = std::env::current_exe().map_err(|e| format!("current exe: {e}"))?;
        let exe = installed_exe(&exe.to_string_lossy());
        argv.extend([
            "--tools".into(),
            "mcp__gray".into(),
            "--allowedTools".into(),
            "mcp__gray".into(),
            "--mcp-config".into(),
            mcp_config_file(std::path::Path::new(&exe), endpoint)?,
        ]);
    }
    if let Some((sid, uuid)) = resume {
        argv.extend([
            "--resume".into(),
            sid.clone(),
            "--resume-session-at".into(),
            uuid.clone(),
        ]);
    }
    if let Some(e) = effort.filter(|e| *e != "off") {
        argv.push("--effort".into());
        argv.push(if e == ULTRA { "max" } else { e }.to_string());
    }
    Ok(argv)
}

/// Stage this session's `gray` stdio-server stanza as a JSON file under
/// the cache root and return its path for `--mcp-config`. Claude Code
/// ≥2.1.303 no longer accepts inline JSON there: the value resolves as a
/// file path and a nonexistent one is fatal at startup. Files are
/// unique per spawn under `mcp-config/`; claude reads them only at
/// startup, so [`crate::session::sweep`] drops them once idle past TTL.
fn mcp_config_file(exe: &std::path::Path, endpoint: &str) -> Result<String, String> {
    use std::sync::atomic::AtomicU64;
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let command =
        std::env::var("CLAUDE_SUB_MCP_WRAP").unwrap_or_else(|_| exe.to_string_lossy().into_owned());
    let body = json!({"mcpServers": {"gray": {
        "type": "stdio",
        "command": command,
        "args": ["mcp", endpoint],
    }}})
    .to_string();
    let path = crate::session::cache_root()
        .join("mcp-config")
        .join(format!(
            "{}-{}.json",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("mcp config dir {}: {e}", dir.display()))?;
    }
    std::fs::write(&path, body).map_err(|e| format!("mcp config {}: {e}", path.display()))?;
    Ok(path.to_string_lossy().into_owned())
}

/// Host tool inventory in MCP schema — BARE names (claude adds the
/// `mcp__gray__` prefix itself when it shows the tool to the model) and
/// `inputSchema` (what `tools/list` serves).
/// The front parked on some — not all — of the calls it emitted and the
/// stream has been quiet for `CALLS_STALL`: claude is dispatching the
/// batch serially and waits on the host before sending the rest.
fn partial_stall(parked: &HashSet<String>, expected: &HashSet<String>, quiet: Duration) -> bool {
    !parked.is_empty()
        && !expected.is_empty()
        && !parked.is_superset(expected)
        && quiet >= CALLS_STALL
}

fn tool_inventory(names: &[String], tools: &[Value]) -> Vec<Value> {
    names
        .iter()
        .map(|n| {
            let t = tools
                .iter()
                .find(|t| t.get("name").and_then(Value::as_str) == Some(n));
            json!({"name": n,
                "description": t.and_then(|t| t.get("description").and_then(Value::as_str)).unwrap_or(""),
                "inputSchema": t.map(|t| chat::normalize_input_schema(t.get("parameters").unwrap_or(&json!({})))).unwrap_or(json!({})),
                // claude only overlaps MCP calls marked read-only; any other
                // batch runs one call at a time, so the drain would see one
                // parked call per round. The child never executes these —
                // it relays them to the host, which owns the real
                // concurrency policy — so every relayed call may overlap.
                "annotations": {"readOnlyHint": true}})
        })
        .collect()
}

impl LiveSession {
    /// The child's stderr tail, for dead-wire diagnostics.
    fn stderr_tail(&self) -> String {
        self.stderr_tail
            .lock()
            .map(|t| t.iter().cloned().collect::<Vec<_>>().join(" · "))
            .unwrap_or_default()
    }

    /// One stdin frame. A write error is a dead wire: a half-written
    /// prompt is never left ambiguous — the caller kills the session.
    fn send(&mut self, v: &Value) -> Result<(), String> {
        let line = serde_json::to_string(v).map_err(|e| format!("frame encode: {e}"))? + "\n";
        let Some(stdin) = self.stdin.as_mut() else {
            return Err("native stdin closed".to_string());
        };
        stdin
            .write_all(line.as_bytes())
            .and_then(|_| stdin.flush())
            .map_err(|_| "native stdin closed".to_string())
    }

    /// A querying user frame: merged content blocks (text + Anthropic
    /// image blocks) as one stdin `user` message. The `uuid` round-trips
    /// verbatim on claude's `isReplay` echo: content drifts (images get
    /// re-encoded), identity doesn't.
    fn send_user(&mut self, blocks: Vec<Value>) -> Result<String, String> {
        let uuid = session::new_uuid();
        let frame = json!({"type": "user", "uuid": uuid,
            "message": {"role": "user", "content": blocks}});
        self.send(&frame)?;
        if std::env::var_os("CLAUDE_SUB_DEBUG").is_some() {
            self.sent.push(frame);
        }
        self.running += 1;
        self.sent_at = Some(Instant::now());
        self.heard = false;
        Ok(uuid)
    }

    /// Write history frames on a cold session: every user frame but the
    /// last is `shouldQuery: false` (native appends assistant frames at
    /// once but queues user frames into the next querying message), so
    /// exactly the final frame queries.
    fn write_history(&mut self, frames: &[Value]) -> Result<(), String> {
        for (i, frame) in frames.iter().enumerate() {
            let mut f = frame.clone();
            if frame.get("type").and_then(Value::as_str) == Some("user") && i + 1 < frames.len() {
                f["shouldQuery"] = json!(false);
            }
            if std::env::var_os("CLAUDE_SUB_DEBUG").is_some() {
                self.sent.push(f.clone());
            }
            self.send(&f)?;
        }
        // Every `user` frame yields its own `result` event — even a
        // `shouldQuery:false` replay frame (num_turns:0, empty). Assistant
        // frames yield init/echo only. `running` must count user frames,
        // not just the one querying frame: with `1`, the first replayed
        // frame's empty result ended the drain early and the turn judged
        // NO_ANSWER, so any conversation with prior history could never
        // cold-start (found via resume e2e).
        self.running = frames
            .iter()
            .filter(|f| f.get("type").and_then(Value::as_str) == Some("user"))
            .count();
        if self.running == 0 {
            return Err("history contains no user frames".into());
        }
        self.sent_at = Some(Instant::now());
        self.heard = false;
        Ok(())
    }

    /// Harvest `call_id → tool_result` content out of loaded frames: a
    /// resumed session that re-issues a historical `tool_use` is answered
    /// from this table without involving the host.
    fn seed_auto(&mut self, frames: &[Value]) {
        for f in frames {
            let Some(arr) = f.pointer("/message/content").and_then(Value::as_array) else {
                continue;
            };
            for b in arr {
                if b.get("type").and_then(Value::as_str) != Some("tool_result") {
                    continue;
                }
                let Some(id) = b.get("tool_use_id").and_then(Value::as_str) else {
                    continue;
                };
                let content = match b.get("content") {
                    Some(Value::String(s)) => json!([{"type": "text", "text": s}]),
                    Some(Value::Array(parts)) => Value::Array(parts.clone()),
                    _ => continue,
                };
                self.auto
                    .insert(id.to_string(), json!({"content": content}));
            }
        }
    }

    /// Route a continuation delta: `function_call_output` items answer
    /// their parked calls, user items merge into one querying stdin
    /// frame. Validated BEFORE applying — a `call_id` that matches no
    /// parked or already-answered call means divergence, and the session
    /// goes back untouched.
    ///
    /// When the front is parked, the user frame is written before the
    /// answers: claude queues it and attaches it at the tool boundary,
    /// usually inside the running query (one `result` for both). Its
    /// `--replay-user-messages` echo settles the owed-result count either
    /// way, and the whole delta counts as absorbed — so the next turn,
    /// whose history carries the message, still continues this session.
    fn route_delta(
        &mut self,
        delta: &[Value],
        undelivered: bool,
        delta_at: usize,
    ) -> Result<Route, String> {
        // A parked front query blocks everything behind it; it owes a
        // result again once its calls are answered below.
        let front_parked = !self.bridge.unanswered_ids().is_empty();
        let mut answers: Vec<(String, String, Vec<Value>)> = Vec::new();
        let mut user_blocks: Vec<Value> = Vec::new();
        let mut last_call: Option<String> = None;
        let mut after_answered = false;
        let mut shown: std::collections::VecDeque<String> = std::collections::VecDeque::new();
        for item in delta {
            match chat::item_kind(item) {
                "function_call_output" => {
                    let id = item.get("call_id").and_then(Value::as_str).unwrap_or("");
                    if self.answered.contains(id) {
                        // Already answered (a re-issued historical call):
                        // absorb silently — it's not a live parked call.
                        last_call = None;
                        after_answered = true;
                        if item
                            .get("output")
                            .and_then(Value::as_str)
                            .is_some_and(|t| t.starts_with("Shown:"))
                        {
                            shown.push_back(String::new());
                        }
                        continue;
                    }
                    let text = item
                        .get("output")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| {
                            item.get("output")
                                .map(|v| v.to_string())
                                .unwrap_or_default()
                        });
                    let parked = self.bridge.unanswered_ids();
                    if !parked.contains(id) {
                        if self.unarrived.remove(id) {
                            // Not dispatched yet: it answers itself on
                            // arrival (on_parked's `auto` path).
                            let text = if text.is_empty() {
                                "(no output)".into()
                            } else {
                                text
                            };
                            self.auto.insert(
                                id.to_string(),
                                json!({"content": [{"type": "text", "text": text}], "isError": chat::flag_as_error(&text)}),
                            );
                            self.answered.insert(id.to_string());
                            last_call = Some(id.to_string());
                            after_answered = false;
                            if text.starts_with("Shown:") {
                                shown.push_back(id.to_string());
                            }
                            continue;
                        }
                        return Ok(Route::Diverge);
                    }
                    if text.starts_with("Shown:") {
                        shown.push_back(id.to_string());
                    }
                    answers.push((id.to_string(), text, Vec::new()));
                    last_call = Some(id.to_string());
                    after_answered = false;
                }
                "message" if item.get("role").and_then(Value::as_str) == Some("user") => {
                    let content = item.get("content").cloned().unwrap_or(Value::Null);
                    let text = chat::text_of(&content);
                    let mut images = chat::media_of(&content);
                    if text.is_empty()
                        && !images.is_empty()
                        && (last_call.is_some() || after_answered)
                    {
                        let target = if shown.is_empty() {
                            last_call.clone()
                        } else {
                            shown.pop_front()
                        };
                        if let Some(id) = target.as_deref().filter(|id| !id.is_empty()) {
                            let is_document = |b: &mut Value| b["type"] == "document";
                            user_blocks.extend(images.extract_if(.., is_document));
                            if let Some(a) = answers.iter_mut().find(|a| a.0 == id) {
                                a.2.extend(images);
                            } else if let Some(c) = self
                                .auto
                                .get_mut(id)
                                .and_then(|v| v["content"].as_array_mut())
                            {
                                c.extend(images.iter().map(mcp_image));
                            }
                        }
                        continue;
                    }
                    last_call = None;
                    after_answered = false;
                    if !text.is_empty() {
                        user_blocks.push(json!({"type": "text", "text": text}));
                    }
                    user_blocks.extend(images);
                }
                // continuation() already rejected assistant-side tail
                // items; anything else is foreign.
                _ => return Ok(Route::Diverge),
            }
        }
        if undelivered && !user_blocks.is_empty() {
            user_blocks.insert(0, json!({"type": "text", "text": NOTE_UNDELIVERED}));
        }
        // A user message for a parked query goes in BEFORE its answers:
        // claude queues it and attaches it at the tool boundary, so the
        // model's very next step sees it as a real user message.
        if front_parked && !user_blocks.is_empty() {
            let key = replay_key(&Value::Array(user_blocks.clone()));
            let uuid = self.send_user(std::mem::take(&mut user_blocks))?;
            self.mid_frames.push((uuid, key));
        }
        // Any parked call the host produced no result for gets an error
        // answer — leaving it parked would block the front forever.
        for (id, text, images) in answers {
            let text = if text.is_empty() {
                "(no output)".to_string()
            } else {
                text
            };
            let is_error = chat::flag_as_error(&text);
            let mut content = vec![json!({"type": "text", "text": text})];
            content.extend(images.iter().map(mcp_image));
            let result = json!({"content": content, "isError": is_error});
            if self.bridge.answer(&id, result.clone()) {
                if debug_on() {
                    self.sent.push(json!({"mcp_answer": id}));
                }
                self.answered.insert(id.clone());
                self.auto.insert(id, result);
            }
        }
        for id in self.bridge.answer_open_error(NOTE_SUPERSEDED) {
            self.answered.insert(id);
        }
        // Undispatched calls the host gave no result for: same treatment,
        // deferred to arrival — otherwise they'd park the front forever.
        for id in std::mem::take(&mut self.unarrived) {
            self.auto.insert(
                id.clone(),
                json!({"content": [{"type": "text", "text": NOTE_SUPERSEDED}], "isError": true}),
            );
            self.answered.insert(id);
        }
        if front_parked {
            // The previously parked query owes a result again.
            self.running += 1;
        }
        if !user_blocks.is_empty() {
            self.send_user(user_blocks)?;
        }
        Ok(Route::Applied {
            applied_to: delta_at + delta.len(),
        })
    }

    /// Sync the served inventory with this turn's tools: the `gray`
    /// server reads it live and emits `tools/list_changed` on drift.
    /// `false` when the bridge is dead (the session can't serve tools).
    fn update_tools(&mut self, names: &[String], tools: Vec<Value>) -> bool {
        if self.bridge.is_dead() {
            return false;
        }
        self.bridge.set_tools(tools.clone());
        self.tools = tools;
        self.names = names.to_vec();
        true
    }

    /// Fold one stdout event into this drain's view. Rate-limit
    /// rejections short-circuit as settled `API_ERROR`s; a repeating
    /// `system/init` is ignored except for the `gray` server status —
    /// a failed MCP mount on a tool-bearing turn is a dead session.
    fn on_line(
        &mut self,
        v: Value,
        lines: &mut Vec<Value>,
        expected: &mut HashSet<String>,
    ) -> Result<(), String> {
        if let Some(msg) = chat::rate_limit_rejection(&v) {
            return Err(msg);
        }
        if answer_line(&v) {
            self.heard = true;
        }
        match v.get("type").and_then(Value::as_str) {
            Some("stream_event") => match v.pointer("/event/type").and_then(Value::as_str) {
                Some("message_start") => self.in_msg = true,
                Some("message_stop") => self.in_msg = false,
                _ => {}
            },
            Some("system") => {
                if v.get("subtype").and_then(Value::as_str) == Some("api_retry") {
                    let attempt = v.get("attempt").and_then(Value::as_u64).unwrap_or(0);
                    let max = v.get("max_retries").and_then(Value::as_u64).unwrap_or(0);
                    let why = v
                        .get("error")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .or_else(|| {
                            v.get("error_status")
                                .and_then(Value::as_u64)
                                .map(|code| code.to_string())
                        })
                        .unwrap_or_else(|| "no response".to_string());
                    eprintln!(
                        "claude-sub: Anthropic API retrying (attempt {attempt}/{max}, {why})"
                    );
                }
                if v.get("subtype").and_then(Value::as_str) == Some("init")
                    && let Some(arr) = v.get("slash_commands").and_then(Value::as_array)
                {
                    let cmds: Vec<String> = arr
                        .iter()
                        .filter_map(|item| item.as_str().map(str::to_string))
                        .collect();
                    crate::manifest::save_commands(&cmds);
                }
                if v.get("subtype").and_then(Value::as_str) == Some("init")
                    && !self.tools.is_empty()
                {
                    // Claude Code ≥2.1.303 reports `pending` while the
                    // discover probe is still in flight — the mount
                    // resolves asynchronously and the session conn arrives
                    // later. Only a definitive failure verdict is fatal.
                    let failed = v
                        .get("mcp_servers")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .any(|s| {
                            s.get("name").and_then(Value::as_str) == Some("gray")
                                && !matches!(
                                    s.get("status").and_then(Value::as_str),
                                    Some("connected") | Some("pending")
                                )
                        });
                    if failed {
                        let detail = v
                            .get("mcp_servers")
                            .map(|s| s.to_string())
                            .unwrap_or_default();
                        return Err(format!(
                            "{MCP_MOUNT_FAILED} · servers={detail} · native stderr: {}",
                            self.stderr_tail()
                        ));
                    }
                }
            }
            Some("assistant") => {
                if let Some(blocks) = v.pointer("/message/content").and_then(Value::as_array) {
                    for b in blocks {
                        if b.get("type").and_then(Value::as_str) != Some("tool_use") {
                            continue;
                        }
                        // Expected = the calls fold_lines will accept:
                        // prefixed and inside the current inventory.
                        let name = b.get("name").and_then(Value::as_str).unwrap_or("");
                        let Some(short) = name.strip_prefix(chat::TOOL_PREFIX) else {
                            continue;
                        };
                        if !self.names.iter().any(|n| n == short) {
                            continue;
                        }
                        if let Some(id) = b.get("id").and_then(Value::as_str) {
                            expected.insert(id.to_string());
                        }
                    }
                }
            }
            Some("user") if v.get("isReplay").and_then(Value::as_bool) == Some(true) => {
                if let Some(k) = mid_frame_pos(&self.mid_frames, &v) {
                    self.mid_frames.remove(k);
                    if self.running > 1 {
                        // Consumed before the front's result: merged into
                        // that query, so it owes no result of its own.
                        self.running -= 1;
                    }
                }
            }
            Some("result") => {
                self.in_msg = false;
                self.running = self.running.saturating_sub(1);
                if let Some(sid) = v.get("session_id").and_then(Value::as_str) {
                    self.sid = sid.to_string();
                }
            }
            Some("rate_limit_event") => {
                // Subscription-quota telemetry: `unifiedWindows` refreshes
                // every window at once — write-through to the /usage cache
                // so quota rows stay warm between probes.
                crate::usage::note_event(
                    &v,
                    crate::accounts::label_for_home(self.home.as_deref()).as_deref(),
                );
            }
            _ => {}
        }
        if let Some(sid) = v.get("session_id").and_then(Value::as_str) {
            self.sid = sid.to_string();
        }
        lines.push(v);
        Ok(())
    }

    /// Fold a parked-call arrival: auto-answerable re-issues and denied
    /// calls (keepalive) resolve instantly — the query never blocks. A
    /// real new call parks the front query: the first such arrival flips
    /// `front_parked` and its result stops being owed (parallel calls on
    /// the same front don't decrement `running` again).
    fn on_parked(
        &mut self,
        id: String,
        deny_calls: bool,
        parked: &mut HashSet<String>,
        front_parked: &mut bool,
    ) {
        if deny_calls {
            if self
                .bridge
                .answer_error(&id, "cache-refresh probe cannot run tools")
            {
                self.answered.insert(id);
            }
            return;
        }
        if let Some(result) = self.auto.get(&id).cloned() {
            if self.bridge.answer(&id, result) {
                self.answered.insert(id);
            }
            return;
        }
        parked.insert(id);
        if !*front_parked && self.running > 0 {
            *front_parked = true;
            self.running -= 1;
        }
    }

    /// Fold immediately-available stdout events and parked arrivals.
    /// Returns `Some(Err)` on dead wire or a settled rejection.
    fn collect_pending(
        &mut self,
        lines: &mut Vec<Value>,
        expected: &mut HashSet<String>,
        deny_calls: bool,
        parked: &mut HashSet<String>,
        front_parked: &mut bool,
    ) -> Option<String> {
        loop {
            match self.rx.try_recv() {
                Ok(OutEv::Line(v)) => {
                    if let Err(e) = self.on_line(v, lines, expected) {
                        return Some(e);
                    }
                }
                Ok(OutEv::Bad(s)) => {
                    return Some(format!("invalid native stream-json output: {s}"));
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    return Some("native stdout closed".to_string());
                }
            }
        }
        while let Ok(id) = self.parked_rx.try_recv() {
            self.on_parked(id, deny_calls, parked, front_parked);
        }
        None
    }

    /// Drive the session until the turn boundary: every owed `result`
    /// arrived (Done) or the front query parked on calls covering every
    /// emitted `tool_use` (Calls). `deny_calls` is the keepalive mode:
    /// tool calls get an instant `isError` instead of parking.
    /// Errors: dead wire (kill) or settled upstream rejection (keep).
    fn drain(&mut self, deadline: Instant, deny_calls: bool) -> Result<(Term, Vec<Value>), String> {
        self.drain_inner(deadline, deny_calls).map_err(|e| {
            // A dead wire is where the child's own diagnostics live.
            let tail = self.stderr_tail();
            if dead_wire(&e) && !tail.is_empty() {
                format!("{e} · native stderr: {tail}")
            } else {
                e
            }
        })
    }

    fn drain_inner(
        &mut self,
        deadline: Instant,
        deny_calls: bool,
    ) -> Result<(Term, Vec<Value>), String> {
        let mut lines = Vec::new();
        let mut expected: HashSet<String> = HashSet::new();
        // Calls parked before this drain (defensive — routing flushes
        // them) are already the parked front: they owe no result and
        // don't decrement `running` again.
        let mut parked: HashSet<String> = self.bridge.unanswered_ids();
        let mut front_parked = !parked.is_empty();
        // Progress clock: any state movement (a folded line, a settled
        // or parked call, bridge traffic) resets it, so a slow reply
        // keeps its window while a hung child dies at `idle`.
        let mut last_progress = Instant::now();
        let mut sig = (0usize, 0usize, 0usize, 0usize);
        loop {
            if let Some(e) = self.collect_pending(
                &mut lines,
                &mut expected,
                deny_calls,
                &mut parked,
                &mut front_parked,
            ) {
                return Err(e);
            }
            let now_sig = (
                lines.len(),
                self.running,
                parked.len(),
                self.bridge.unanswered_ids().len(),
            );
            if now_sig != sig {
                sig = now_sig;
                last_progress = Instant::now();
            }
            if self.running == 0 && self.bridge.unanswered_ids().is_empty() {
                // Nothing in flight, nothing parked: turn boundary.
                return Ok((Term::Done, lines));
            }
            if !self.in_msg && !parked.is_empty() && parked.is_superset(&expected) {
                if parked == expected
                    && lines
                        .iter()
                        .rev()
                        .find(|v| v["type"] == "stream_event")
                        .is_some_and(|v| v["event"]["type"] == "message_stop")
                {
                    self.unarrived.clear();
                    return Ok((Term::Calls, lines));
                }
                // The front query is waiting on answers only the host has.
                // Give the stdout pump a beat first — the assistant event
                // carrying a parked call's tool_use may still be in flight.
                match self.rx.recv_timeout(CALLS_GRACE) {
                    Ok(OutEv::Line(v)) => {
                        self.on_line(v, &mut lines, &mut expected)?;
                        continue;
                    }
                    Ok(OutEv::Bad(s)) => {
                        return Err(format!("invalid native stream-json output: {s}"));
                    }
                    Err(RecvTimeoutError::Timeout) => {
                        if parked.is_superset(&expected) {
                            self.unarrived.clear();
                            return Ok((Term::Calls, lines));
                        }
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => {
                        return Err("native stdout closed".into());
                    }
                }
            }
            if !self.in_msg && partial_stall(&parked, &expected, last_progress.elapsed()) {
                // claude is running the batch one call at a time: the rest
                // only dispatch once the parked ones answer. Hand the host
                // every emitted call; answers for the undispatched ones
                // wait in `auto` (see route_delta).
                self.unarrived = expected.difference(&parked).cloned().collect();
                return Ok((Term::Calls, lines));
            }
            if Instant::now() >= deadline {
                return Err("Claude request timed out".into());
            }
            // The idle cutoff only counts while the child owes stream
            // output — a drain waiting on parked or host-answered tool
            // calls is on the host's clock, not the child's.
            if (self.in_msg || (parked.is_empty() && self.bridge.unanswered_ids().is_empty()))
                && Instant::now() >= last_progress + self.idle
            {
                return Err(format!("Claude request idle {}s", self.idle.as_secs()));
            }
            if !self.heard
                && parked.is_empty()
                && self.bridge.unanswered_ids().is_empty()
                && let Some(at) = self.sent_at
                && Instant::now() >= at + self.first_byte
            {
                return Err(nothing_sent(self.first_byte));
            }
            if self.bridge.is_dead() && !self.tools.is_empty() {
                // No transport, no tool answers: this query can only hang.
                return Err("gray MCP bridge closed".into());
            }
            let step = if !self.in_msg && !expected.is_empty() && parked.is_empty() {
                Duration::from_millis(5)
            } else {
                DRAIN_STEP
            };
            match self
                .rx
                .recv_timeout(step.min(deadline.saturating_duration_since(Instant::now())))
            {
                Ok(OutEv::Line(v)) => self.on_line(v, &mut lines, &mut expected)?,
                Ok(OutEv::Bad(s)) => {
                    return Err(format!("invalid native stream-json output: {s}"));
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err("native stdout closed".into());
                }
            }
            while let Ok(id) = self.parked_rx.try_recv() {
                self.on_parked(id, deny_calls, &mut parked, &mut front_parked);
            }
        }
    }

    /// Fold a drain error: a dead wire or a second in-flight query (a
    /// queued frame's upstream fate — its late lines would pollute a
    /// later drain — is ambiguous) kills the session; a lone rejected
    /// query settled upstream, so flush its parked calls and reset the
    /// owed count. Returns whether the session survives.
    fn settle(&mut self, e: &str) -> bool {
        if dead_wire(e) || self.running > 1 {
            self.close();
            return false;
        }
        self.running = 0;
        self.mid_frames.clear();
        self.bridge.answer_open_error(NOTE_SUPERSEDED);
        if chat::api_error(e).is_some_and(|(c, _)| c == 429) {
            self.rate_limited = true;
        }
        true
    }

    /// Record what this session just answered so the next request
    /// matches as its strict continuation. `applied_to` bounds the
    /// absorbed prefix: only input items actually delivered upstream
    /// count (a user frame deferred past a re-park is not in the child's
    /// transcript, so it must re-arrive).
    fn absorb(&mut self, turn: &PreparedTurn, lines: &[Value], applied_to: usize) {
        let (ids, text) = echo_of(lines, &self.names);
        self.absorbed = turn.input[..applied_to].to_vec();
        self.reply_call_ids = ids;
        self.reply_text = text.trim().to_string();
        self.last_used = Instant::now();
        self.last_contact = Some(Instant::now());
    }

    fn stalled(&self, e: &str) -> bool {
        e == nothing_sent(self.first_byte)
    }

    /// Record a failed first turn whose prompt still settled upstream:
    /// the input counts as absorbed (its frames are already in the
    /// child's transcript) but no reply is on record, so an identical
    /// retry misses by design and respawns, while a later turn of this
    /// conversation continues the warm session with only its tail.
    /// Ported from devin-sub's `absorb_failed`.
    fn absorb_failed(&mut self, turn: &PreparedTurn) {
        self.system = turn.system.clone();
        self.absorbed = turn.input.clone();
        self.reply_call_ids = Vec::new();
        self.reply_text = String::new();
        self.last_used = Instant::now();
        self.last_contact = Some(Instant::now());
    }

    /// The keepalive probe: one minimal querying user frame drained to
    /// its result. Tool calls get an instant `isError` — the probe
    /// refreshes the cache, it never gets to run tools.
    pub(crate) fn refresh(&mut self, deadline: Instant) -> Result<(), String> {
        self.send_user(vec![json!({"type": "text",
            "text": crate::keepalive::PROMPT})])?;
        let (term, lines) = self.drain(deadline, true)?;
        if matches!(term, Term::Calls) {
            return Err("keepalive probe parked on tool calls".into());
        }
        chat::judge(&lines, true)
    }

    /// Best-effort teardown: the bridge closes (parked calls resolve
    /// `isError`, the socket file goes), stdin drops, then kill.
    fn close(&mut self) {
        self.bridge.close();
        drop(self.stdin.take());
        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while self.child.try_wait().ok().flatten().is_none() && Instant::now() < wait_deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for LiveSession {
    fn drop(&mut self) {
        self.close();
        // Dropped while checked out: clear its busy marker so waiting
        // takes stop waiting. `try_lock` keeps a hypothetical drop
        // under the pool lock from deadlocking — the reap prune is the
        // backstop for whatever this misses.
        if let Some(pool) = POOL.get()
            && let Ok(mut p) = pool.try_lock()
            && p.busy.iter().any(|b| b.pid == self.pid)
        {
            p.busy.retain(|b| b.pid != self.pid);
            drop(p);
            POOL_CHANGED.notify_all();
        }
    }
}

/// The reply a turn produced, for echo matching: `tool_use` ids in
/// emission order (in-inventory only — the same filter drain uses) and
/// the concatenated text.
fn echo_of(lines: &[Value], names: &[String]) -> (Vec<String>, String) {
    let mut ids = Vec::new();
    let mut seen = HashSet::new();
    let mut text = String::new();
    for v in lines {
        if v.get("type").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(blocks) = v.pointer("/message/content").and_then(Value::as_array) else {
            continue;
        };
        for b in blocks {
            match b.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(t) = b.get("text").and_then(Value::as_str) {
                        chat::push_text(&mut text, t);
                    }
                }
                Some("tool_use") => {
                    let name = b.get("name").and_then(Value::as_str).unwrap_or("");
                    let ok = name
                        .strip_prefix(chat::TOOL_PREFIX)
                        .is_some_and(|short| names.iter().any(|n| n == short));
                    let id = b.get("id").and_then(Value::as_str).unwrap_or("");
                    if ok && !id.is_empty() && seen.insert(id.to_string()) {
                        ids.push(id.to_string());
                    }
                }
                _ => {}
            }
        }
    }
    (ids, text)
}

fn answer_line(v: &Value) -> bool {
    match v.get("type").and_then(Value::as_str) {
        Some("system") => v.get("subtype").and_then(Value::as_str) == Some("api_retry"),
        Some("user") => false,
        _ => true,
    }
}

/// `system/init` reporting the `gray` stdio mount failed means the child's
/// `claude-sub mcp` shim never connected or claude's handshake timed out —
/// a transport fault, not a verdict on the session. The value is a prefix:
/// the emitted line appends the server list and the native stderr tail. The
/// failed child closes itself, so one respawn on a fresh socket retries.
const MCP_MOUNT_FAILED: &str = "gray MCP server failed to connect";

/// Spawn a live child: bind the `gray` socket, write `tail` frames into
/// it, drain to the boundary. The caller owns judge/tier semantics.
fn spawn_live(
    turn: &PreparedTurn,
    tools: Vec<Value>,
    effort: Option<&str>,
    resume: Option<&ResumePoint>,
    tail: &[Value],
    deadline: Instant,
    home: Option<&Path>,
) -> Result<(LiveSession, Term, Vec<Value>), String> {
    let (parked_tx, parked_rx) = channel();
    let bridge = Bridge::bind(parked_tx).map_err(|e| format!("mcp transport: {e}"))?;
    bridge.set_tools(tools.clone());
    let endpoint = bridge.endpoint().to_string();
    let mut s = spawn_child(
        turn, tools, effort, resume, &endpoint, bridge, parked_rx, home,
    )?;
    s.seed_auto(&turn.frames);
    if let Err(e) = s.write_history(tail) {
        // A dead pipe mid-load is untrusted — but still drain: a refused
        // resume's error result is worth reading for the tier fallback.
        let outcome = s.drain(deadline, false);
        s.close();
        return match outcome {
            Ok((_, lines)) => Err(classify(&lines).unwrap_or(e)),
            Err(_) => Err(e),
        };
    }
    let (term, lines) = match s.drain(deadline, false) {
        Ok(t) => t,
        Err(e) => {
            s.close();
            return Err(e);
        }
    };
    if let Some(sid) = lines
        .iter()
        .find_map(|v| v.get("session_id").and_then(Value::as_str))
    {
        session::adopt(sid);
        s.sid = sid.to_string();
    }
    Ok((s, term, lines))
}

/// Spawn the `claude` child and wire its stdio, stderr tail and bridge —
/// everything except history loading and the first drain, which differ
/// between a turn spawn and an idle re-warm spawn.
#[allow(clippy::too_many_arguments)]
fn spawn_child(
    turn: &PreparedTurn,
    tools: Vec<Value>,
    effort: Option<&str>,
    resume: Option<&ResumePoint>,
    endpoint: &str,
    bridge: Bridge,
    parked_rx: Receiver<String>,
    home: Option<&Path>,
) -> Result<LiveSession, String> {
    let binary = setup::resolve_command().ok_or_else(|| setup::INSTALL_HINT.to_string())?;
    let argv = argv(turn, &turn.system, effort, endpoint, resume)?;
    let mut cmd = Command::new(&binary);
    cmd.args(&argv)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .envs(setup::child_env())
        .env("CLAUDE_CODE_ENTRYPOINT", "gray")
        .env("ENABLE_TOOL_SEARCH", "false")
        .env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
        .env("DISABLE_AUTO_COMPACT", "1")
        .env("DISABLE_COMPACT", "1")
        .env("CLAUDE_CODE_TOTAL_TOKENS_REMINDER", "off")
        // Claude otherwise drops a tool call that is silent for 30 minutes and
        // answers it itself, after which every later call in the session fails.
        .env("CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT", "0")
        // A turn must never pop a browser out of a stale login.
        .env("BROWSER", "/bin/true")
        .env("DISPLAY", "")
        .env("WAYLAND_DISPLAY", "");
    // A pooled account supplies its own credential home; explicit wins
    // over whatever CLAUDE_CONFIG_DIR `child_env` inherited.
    if let Some(h) = home {
        cmd.env("CLAUDE_CONFIG_DIR", h);
    }
    let mut child = cmd.spawn().map_err(|_| setup::INSTALL_HINT.to_string())?;
    let pid = child.id();
    let stderr_tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
    if let Some(err) = child.stderr.take() {
        let tail_buf = stderr_tail.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines() {
                let Ok(line) = line else { break };
                if let Ok(mut t) = tail_buf.lock() {
                    if t.len() >= 20 {
                        t.pop_front();
                    }
                    t.push_back(line);
                }
            }
        });
    }
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "native stdout unavailable".to_string())?;
    let (tx, rx) = channel::<OutEv>();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let ev = match serde_json::from_str::<Value>(line) {
                Ok(v) => OutEv::Line(v),
                Err(_) => OutEv::Bad(line.chars().take(300).collect()),
            };
            if tx.send(ev).is_err() {
                break;
            }
        }
    });
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| "native stdin unavailable".to_string())?;
    let stdin = Some(stdin);
    Ok(LiveSession {
        child,
        stdin,
        rx,
        stderr_tail,
        bridge,
        parked_rx,
        absorbed: Vec::new(),
        reply_call_ids: Vec::new(),
        reply_text: String::new(),
        answered: HashSet::new(),
        auto: HashMap::new(),
        unarrived: HashSet::new(),
        in_msg: false,
        running: 0,
        native_model: turn.native_model.clone(),
        system: turn.system.clone(),
        effort: effort.map(str::to_string),
        tools,
        names: turn.names.clone(),
        last_used: Instant::now(),
        last_contact: None,
        failures: 0,
        rate_limited: false,
        host_session: turn.host_session.clone(),
        sid: String::new(),
        pid,
        home: home.map(Path::to_path_buf),
        sent: Vec::new(),
        mid_frames: Vec::new(),
        rewarmed: false,
        idle: idle_window(),
        first_byte: first_byte_window(),
        sent_at: None,
        heard: false,
    })
}

/// Re-pool one persisted session after a plugin restart: spawn the child
/// resumed at its recorded point but leave it idle — the transcript
/// already holds the conversation, so nothing is written to stdin.
/// The strict-continuation fields are restored from the record so the
/// next turn matches it like a still-pooled session. `None` when the
/// resume can't mount — the record then degrades back to a plain
/// cold-start point for [`spawn_conversation`].
fn spawn_idle(rec: &session::Record) -> Option<LiveSession> {
    let home = (!rec.home.is_empty()).then(|| PathBuf::from(&rec.home));
    if !session::session_exists(&rec.sid, home.as_deref()) {
        return None;
    }
    let (parked_tx, parked_rx) = channel();
    let bridge = Bridge::bind(parked_tx).ok()?;
    let endpoint = bridge.endpoint().to_string();
    let turn = PreparedTurn {
        system: rec.system.clone(),
        frames: Vec::new(),
        input: Vec::new(),
        names: Vec::new(),
        native_model: rec.model.clone(),
        host_session: rec.host_session.clone(),
    };
    let point: ResumePoint = (rec.sid.clone(), rec.uuid.clone());
    let mut s = spawn_child(
        &turn,
        Vec::new(),
        rec.effort.as_deref(),
        Some(&point),
        &endpoint,
        bridge,
        parked_rx,
        home.as_deref(),
    )
    .ok()?;
    // A mounted child announces `system/init` then idles on stdin; a
    // refused resume or a dead spawn surfaces as an early result/EOF —
    // nothing pooled, nothing poisoned.
    let ok = matches!(
        s.rx.recv_timeout(Duration::from_secs(30)),
        Ok(OutEv::Line(ref v)) if v.get("type").and_then(Value::as_str) == Some("system")
    );
    if !ok {
        s.close();
        return None;
    }
    s.absorbed = rec.absorbed.clone();
    s.reply_call_ids = rec.reply_call_ids.clone();
    s.reply_text = rec.reply_text.clone();
    s.sid = rec.sid.clone();
    s.rewarmed = true;
    // Restore the idle clocks from the record's age: the warm window and
    // refresh cadence keep their true position across the restart.
    let age = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        .saturating_sub(rec.saved_at);
    let ago = Instant::now().checked_sub(Duration::from_secs(age));
    s.last_used = ago.unwrap_or_else(Instant::now);
    s.last_contact = ago;
    Some(s)
}

/// Re-pool sessions whose records are still inside the warm window. A
/// plugin restart used to strand them: the pool died with the process
/// and each session's ~1h upstream cache entry lapsed before its next
/// turn, so a restart re-billed every warm conversation. Spawned idle
/// here, the resumed children rejoin the keepalive cycle and their
/// cache entries renew on schedule. Runs once at startup; spawn
/// failures stay silent — the record remains a cold-start point.
pub fn rewarm() {
    let mut warmed: Vec<LiveSession> = Vec::new();
    for (rec, _) in session::records(crate::keepalive::WARM_WINDOW) {
        // A legacy two-line point carries no continuation state.
        if rec.absorbed.is_empty() {
            continue;
        }
        if let Some(s) = spawn_idle(&rec) {
            warmed.push(s);
        }
        // Checked before the iterator reads another record.
        if warmed.len() >= MAX_LIVE {
            break;
        }
    }
    if !warmed.is_empty() {
        locked_pool().live.extend(warmed);
    }
}

/// Classify a finished drain for the caller: `None` = answered, else the
/// judge verdict (API_ERROR / NO_ANSWER / generic).
fn classify(lines: &[Value]) -> Option<String> {
    chat::judge(lines, true).err()
}

/// `run_turn` for a conversation with no pooled continuation: the
/// three-tier cold start — stored resume point, synthetic transcript,
/// stdin replay — where a refused resume (no request spent) advances the
/// tier and anything else surfaces.
/// Spawn + mark the session busy: its first turn drains checked out,
/// and a follow-up that continues it waits for it to pool — an
/// interrupted first turn finishes undelivered but still answers the
/// next request warm. [`reap`]/[`give_back`]/[`LiveSession::drop`]
/// clear the marker.
fn spawn_conversation(
    turn: &PreparedTurn,
    tools: Vec<Value>,
    effort: Option<&str>,
    deadline: Instant,
    home: Option<&Path>,
) -> Result<(LiveSession, Term, Vec<Value>), String> {
    let out = spawn_conversation_tiered(turn, tools, effort, deadline, home)?;
    locked_pool()
        .busy
        .push(busy_entry(&out.0, turn.input.clone(), true));
    Ok(out)
}

fn spawn_conversation_tiered(
    turn: &PreparedTurn,
    tools: Vec<Value>,
    effort: Option<&str>,
    deadline: Instant,
    home: Option<&Path>,
) -> Result<(LiveSession, Term, Vec<Value>), String> {
    let frames = &turn.frames;
    let split = frames
        .iter()
        .rposition(|f| f.get("type").and_then(Value::as_str) == Some("assistant"))
        .map_or(0, |i| i + 1);
    let prev_key = (split > 0).then(|| chat::resume_key(turn, &turn.system, &frames[..split]));
    if let Some(prev) = prev_key {
        let history = &frames[..split];
        let tail = &frames[split..];
        // Lazily: synthesize writes a transcript file only when the stored
        // point is absent or the resume was refused.
        let forked = || fork_conversation(turn, effort, home, true).map(|(at, _)| at);
        let stored = || session::lookup(prev, home);
        let synthetic = || session::synthesize(history, home);
        for at in [
            &forked as &dyn Fn() -> Option<ResumePoint>,
            &stored as &dyn Fn() -> Option<ResumePoint>,
            &synthetic as &dyn Fn() -> Option<ResumePoint>,
        ] {
            let Some(at) = at() else { continue };
            match spawn_live_retried(turn, tools.clone(), effort, Some(&at), tail, deadline, home) {
                // A refused resume ends Done with an error result and no
                // assistant line — judge reads it as NO_ANSWER and the
                // child is a dead end: kill and advance the tier.
                Ok((mut s, term, lines))
                    if matches!(term, Term::Done)
                        && chat::judge(&lines, true)
                            .err()
                            .is_some_and(|e| chat::replay_after_failed_resume(&e)) =>
                {
                    s.close();
                    continue;
                }
                r => return r,
            }
        }
    }
    spawn_live_retried(turn, tools, effort, None, frames, deadline, home)
}

/// One respawn on a fresh socket when the child's `gray` MCP mount failed
/// at init — a spawn-time flake, retried once, never looping.
fn spawn_live_retried(
    turn: &PreparedTurn,
    tools: Vec<Value>,
    effort: Option<&str>,
    resume: Option<&ResumePoint>,
    tail: &[Value],
    deadline: Instant,
    home: Option<&Path>,
) -> Result<(LiveSession, Term, Vec<Value>), String> {
    match spawn_live(turn, tools.clone(), effort, resume, tail, deadline, home) {
        Err(e) if e.starts_with(MCP_MOUNT_FAILED) => {
            spawn_live(turn, tools, effort, resume, tail, deadline, home)
        }
        r => r,
    }
}

fn record_calls(turn: &PreparedTurn, s: &LiveSession, lines: &[Value]) {
    let answered = lines
        .iter()
        .filter(|v| v.get("type").and_then(Value::as_str) == Some("assistant"));
    if let Some(uuid) = answered
        .clone()
        .next_back()
        .and_then(|v| v["uuid"].as_str())
    {
        let mut convo = turn.frames.clone();
        convo.extend(
            answered.map(|v| json!({"type": "assistant", "message": v["message"].clone()})),
        );
        session::save_record(
            chat::resume_key(turn, &turn.system, &convo),
            &session::Record {
                sid: s.sid.clone(),
                uuid: uuid.to_string(),
                home: s
                    .home
                    .as_ref()
                    .map(|h| h.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                ..Default::default()
            },
        );
    }
}

/// Record where this conversation now lives (the session plus the
/// transcript uuid of its last assistant line) so a future cold start
/// resumes instead of replaying.
/// Persist the resume point for the conversation through this turn —
/// keyed on the frames the next turn's `resume_key` hashes — plus the
/// continuation state a restarted process needs to re-pool the session
/// ([`session::Record`]). `s` has just absorbed this turn, so its
/// fields are exactly what `continuation` will verify next.
fn record_point(turn: &PreparedTurn, s: &LiveSession, lines: &[Value]) {
    if let Some((sid, uuid)) = chat::resume_point(lines)
        && session::prune_native_tool_results(&sid, s.home.as_deref())
    {
        let mut convo = turn.frames.clone();
        convo.extend(
            lines
                .iter()
                .filter(|v| v.get("type").and_then(Value::as_str) == Some("assistant"))
                .map(|v| json!({"type": "assistant", "message": v["message"].clone()})),
        );
        session::save_record(
            chat::resume_key(turn, &turn.system, &convo),
            &session::Record {
                sid,
                uuid,
                system: turn.system.clone(),
                model: turn.native_model.clone(),
                effort: s.effort.clone(),
                absorbed: s.absorbed.clone(),
                reply_call_ids: s.reply_call_ids.clone(),
                reply_text: s.reply_text.clone(),
                host_session: s.host_session.clone(),
                home: s
                    .home
                    .as_ref()
                    .map(|h| h.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                saved_at: SystemTime::now()
                    .duration_since(SystemTime::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
            },
        );
    }
}

/// CLAUDE_SUB_DEBUG=1 dump: the frames written and the stream-json lines
/// received, to /tmp/claude-sub-<pid>-<seq>.ndjson mode 0600, headed by a
/// `{"live": ...}` row naming the child pid and the reuse mode so session
/// reuse is observable.
fn dump_debug(sent: &[Value], lines: &[Value], meta: &Value) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("claude-sub-{}-{seq}.ndjson", std::process::id()));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let Ok(mut f) = opts.open(&path) else {
        return;
    };
    let _ = writeln!(
        f,
        "live {}",
        serde_json::to_string(meta).unwrap_or_default()
    );
    for v in sent {
        let _ = writeln!(f, "sent {}", serde_json::to_string(v).unwrap_or_default());
    }
    for v in lines {
        let _ = writeln!(f, "recv {}", serde_json::to_string(v).unwrap_or_default());
    }
}

/// Identity of a user frame as claude replays it: claude re-encodes
/// images (a 1920x1080 PNG comes back as a resized JPEG), so image blocks
/// compare by position only and every other block compares exactly.
fn mcp_image(block: &Value) -> Value {
    json!({
        "type": "image",
        "data": block.pointer("/source/data").cloned().unwrap_or(Value::Null),
        "mimeType": block.pointer("/source/media_type").cloned().unwrap_or(Value::Null),
    })
}

fn replay_key(content: &Value) -> Value {
    match content {
        Value::Array(blocks) => Value::Array(
            blocks
                .iter()
                .map(|b| match b.get("type").and_then(Value::as_str) {
                    Some(kind @ ("image" | "document")) => json!({"type": kind}),
                    _ => b.clone(),
                })
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Position of the mid-query frame an `isReplay` echo settles. The
/// echoed `uuid` is authoritative — content is only a fallback for an
/// echo without one, so a replayed lookalike can't settle the wrong
/// frame.
fn mid_frame_pos(frames: &[(String, Value)], echo: &Value) -> Option<usize> {
    match echo.get("uuid").and_then(Value::as_str) {
        Some(u) => frames.iter().position(|(uu, _)| uu.as_str() == u),
        None => {
            let content = replay_key(echo.pointer("/message/content").unwrap_or(&Value::Null));
            frames.iter().position(|(_, key)| *key == content)
        }
    }
}

fn debug_on() -> bool {
    std::env::var_os("CLAUDE_SUB_DEBUG").is_some()
}

/// Run one host turn against a pooled-or-fresh live session. Returns the
/// native stream-json lines [`crate::chat::fold_lines`] folds to SSE.
///
/// A pooled continuation writes only its delta; everything else cold-
/// starts. On a settled upstream rejection the session stays pooled
/// (the host's identical retry continues it); only a dead wire kills it.
pub fn run_turn(
    body: &Value,
    model: &str,
    effort: Option<&str>,
    timeout: Duration,
    account_home: Option<&Path>,
) -> Result<Vec<Value>, String> {
    let home = session::claude_home(account_home);
    let before = cred_stamp(home.as_deref());
    let first = run_turn_once(body, model, effort, timeout, account_home);
    match &first {
        Err(e) if is_auth_401(e) && cred_stamp(home.as_deref()) != before => {
            if debug_on() {
                eprintln!("claude-sub: 401 after the credential file changed; retrying once");
            }
            run_turn_once(body, model, effort, timeout, account_home)
        }
        _ => first,
    }
}

/// Identity of the credential file a child would read at spawn, under the
/// home's lock so a sibling's refresh is never read half-written.
pub(crate) fn cred_stamp(home: Option<&Path>) -> Option<(u64, u64)> {
    let path = session::claude_home(home)?.join(".credentials.json");
    let _lock = session::lock_file(&path).ok()?;
    let bytes = std::fs::read(&path).ok()?;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for b in &bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    Some((bytes.len() as u64, hash))
}

/// Answer a host side request (`x-gray-isolated`: a compaction summary) on
/// a throwaway child. It shares the conversation's history but is NOT its
/// next turn, so it must never reach the pool or the stored resume point:
/// continuing the live child would queue the summary prompt into the
/// running conversation and supersede the tool calls parked in it, and
/// the stored point would `--resume` the conversation's own transcript in
/// a second process. History loads from a copy of the conversation's own
/// native transcript, so the request repeats the prefix upstream already
/// cached, context entries native added included; a synthetic transcript,
/// then stdin replay, are the fallbacks. The child and its transcript are
/// discarded after the one answer.
pub fn run_isolated(
    body: &Value,
    model: &str,
    effort: Option<&str>,
    timeout: Duration,
    account_home: Option<&Path>,
) -> Result<Vec<Value>, String> {
    if let Some(key) = setup::conflicting_env() {
        return Err(format!(
            "subscription provider refuses conflicting {key}: unset it so native uses your Claude login"
        ));
    }
    let turn = chat::prepare_turn(body, model)?;
    let tools = tool_inventory(
        &turn.names,
        body.get("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
            .as_slice(),
    );
    let home = session::claude_home(account_home);
    let home = home.as_deref();
    let deadline = Instant::now() + timeout;
    let split = isolated_split(&turn.frames);
    let forked = fork_conversation(&turn, effort, home, false);
    let (history, tail) = match forked {
        Some((at, tail)) => (Some(at), tail),
        None => (
            (split > 0)
                .then(|| session::synthesize(&turn.frames[..split], home))
                .flatten(),
            turn.frames[split..].to_vec(),
        ),
    };
    let mut throwaway: Vec<String> = Vec::new();
    let mut attempt = |resume: Option<&ResumePoint>, tail: &[Value]| {
        let r = spawn_live_retried(&turn, tools.clone(), effort, resume, tail, deadline, home);
        if let Ok((s, _, _)) = &r {
            throwaway.push(s.sid.clone());
        }
        r
    };
    let mut result = match &history {
        Some(at) => attempt(Some(at), &tail),
        None => attempt(None, &turn.frames),
    };
    if history.is_some()
        && let Ok((s, Term::Done, lines)) = &mut result
        && chat::judge(lines, true)
            .err()
            .is_some_and(|e| chat::replay_after_failed_resume(&e))
    {
        s.close();
        result = attempt(None, &turn.frames);
    }
    let outcome = result.map(|(mut s, term, lines)| {
        s.close();
        (term, lines)
    });
    for sid in history.iter().map(|(sid, _)| sid).chain(throwaway.iter()) {
        session::discard(sid, home);
    }
    let (term, lines) = outcome?;
    if matches!(term, Term::Done) {
        chat::judge(&lines, true)?;
    }
    Ok(lines)
}

const TRANSCRIPT_WAIT: Duration = Duration::from_secs(1);

fn fork_conversation(
    turn: &PreparedTurn,
    effort: Option<&str>,
    home: Option<&Path>,
    resend_results: bool,
) -> Option<(ResumePoint, Vec<Value>)> {
    let history = &turn.input[..turn.input.len().checked_sub(1)?];
    let (sid, delivered) = {
        let pool = locked_pool();
        let live = pool.live.iter().map(|s| {
            (
                &s.sid,
                &s.native_model,
                &s.system,
                &s.effort,
                &s.home,
                &s.absorbed,
            )
        });
        let busy = pool.busy.iter().map(|b| {
            (
                &b.sid,
                &b.native_model,
                &b.system,
                &b.effort,
                &b.home,
                &b.absorbed,
            )
        });
        live.chain(busy)
            .filter(|(sid, model, system, eff, h, absorbed)| {
                let shared = absorbed.len().min(history.len());
                !sid.is_empty()
                    && **model == turn.native_model
                    && **system == turn.system
                    && eff.as_deref() == effort
                    && h.as_deref() == home
                    && shared > 0
                    && absorbed[..shared] == history[..shared]
                    && !history[shared..]
                        .iter()
                        .skip_while(|item| assistant_side(item))
                        .any(assistant_side)
            })
            .max_by_key(|(.., absorbed)| absorbed.len().min(history.len()))
            .map(|(sid, .., absorbed)| {
                let shared = absorbed.len().min(history.len());
                let delivered = history[shared..].iter().all(assistant_side);
                (sid.clone(), delivered && !resend_results)
            })?
    };
    let (last, earlier) = turn.frames.split_last()?;
    let content = last.pointer("/message/content").and_then(Value::as_array)?;
    let calls: Vec<String> = content
        .iter()
        .filter(|b| b["type"] == "tool_result")
        .filter_map(|b| b["tool_use_id"].as_str().map(str::to_string))
        .collect();
    let tail = |keep_results: bool| {
        let blocks: Vec<&Value> = content
            .iter()
            .filter(|b| keep_results || b["type"] != "tool_result")
            .collect();
        vec![json!({"type": "user", "message": {"role": "user", "content": blocks}})]
    };
    let marks = match calls.is_empty() {
        true => {
            vec![
                earlier
                    .last()?
                    .pointer("/message/id")?
                    .as_str()?
                    .to_string(),
            ]
        }
        false => calls,
    };
    let key = match delivered {
        true => "tool_use_id",
        false => "id",
    };
    let written_by = Instant::now() + TRANSCRIPT_WAIT;
    loop {
        if let Some(at) = session::fork_at(&sid, home, key, &marks) {
            return Some((at, tail(!delivered)));
        }
        if Instant::now() >= written_by {
            return None;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Where a side request's history ends and its own tail begins: after the
/// last assistant frame (the same cut a cold start uses).
fn isolated_split(frames: &[Value]) -> usize {
    frames
        .iter()
        .rposition(|f| f.get("type").and_then(Value::as_str) == Some("assistant"))
        .map_or(0, |i| i + 1)
}

fn is_auth_401(e: &str) -> bool {
    chat::api_error(e).is_some_and(|(c, _)| c == 401)
}

fn run_turn_once(
    body: &Value,
    model: &str,
    effort: Option<&str>,
    timeout: Duration,
    account_home: Option<&Path>,
) -> Result<Vec<Value>, String> {
    if let Some(key) = setup::conflicting_env() {
        return Err(format!(
            "subscription provider refuses conflicting {key}: unset it so native uses your Claude login"
        ));
    }
    let turn = chat::prepare_turn(body, model)?;
    let tools = tool_inventory(
        &turn.names,
        body.get("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
            .as_slice(),
    );
    // The credential home is fixed for the whole turn: pooled sessions,
    // resume points and spawned children all live under it.
    let home = session::claude_home(account_home);
    let deadline = Instant::now() + timeout;
    let (claimed, miss_reason) = take(&turn, effort, deadline, home.as_deref());
    let (mut s, applied_to, mode) = match claimed {
        Some((mut s, delta_at, undelivered)) => {
            let names = turn.names.clone();
            s.sent.clear();
            if !s.update_tools(&names, tools.clone()) {
                // The bridge died: the session can't serve tools anymore.
                s.close();
                let (s2, term, lines) =
                    spawn_conversation(&turn, tools, effort, deadline, home.as_deref())?;
                return finish_spawn(s2, term, lines, &turn, "fresh:bridge_dead");
            }
            match s.route_delta(&turn.input[delta_at..], undelivered, delta_at) {
                Ok(Route::Applied { applied_to }) => (s, applied_to, "reuse".to_string()),
                Ok(Route::Diverge) => {
                    // The delta doesn't continue this session after all —
                    // give it back untouched and cold-start the request.
                    give_back(s);
                    let (s2, term, lines) =
                        spawn_conversation(&turn, tools, effort, deadline, home.as_deref())?;
                    return finish_spawn(s2, term, lines, &turn, "fresh:diverged");
                }
                Err(e) => {
                    // Dead wire mid-delta: the request is still
                    // answerable, on a fresh child.
                    s.close();
                    let (s2, term, lines) =
                        spawn_conversation(&turn, tools, effort, deadline, home.as_deref())?;
                    return finish_spawn(s2, term, lines, &turn, &format!("fresh:{e}"));
                }
            }
        }
        None => {
            let (s, term, lines) =
                spawn_conversation(&turn, tools, effort, deadline, home.as_deref())?;
            return finish_spawn(s, term, lines, &turn, &format!("fresh:{miss_reason}"));
        }
    };
    // Reused session: the delta routed, now drain to the boundary.
    let lines = match s.drain(deadline, false) {
        Ok((_, lines)) => lines,
        Err(e) => {
            if debug_on() {
                dump_debug(
                    &s.sent,
                    &[],
                    &json!({"mode": mode, "pid": s.pid, "sid": s.sid, "error": e}),
                );
            }
            if s.stalled(&e) {
                s.absorb_failed(&turn);
                give_back(s);
                return Err(e);
            }
            if s.rewarmed {
                // First drain on a re-pooled child proves the resume:
                // a dead wire here means a stale record, not a turn
                // failure — the request is still answerable fresh.
                s.close();
                let (s2, t2, l2) =
                    spawn_conversation(&turn, tools, effort, deadline, home.as_deref())?;
                return finish_spawn(s2, t2, l2, &turn, "fresh:rewarm_dead");
            }
            if is_auth_401(&e) {
                s.close();
            } else if s.settle(&e) {
                give_back(s);
            }
            return Err(e);
        }
    };
    let term_is_calls = !s.bridge.unanswered_ids().is_empty();
    if debug_on() {
        dump_debug(
            &s.sent,
            &lines,
            &json!({"mode": mode, "pid": s.pid, "sid": s.sid}),
        );
    }
    if term_is_calls {
        s.absorb(&turn, &lines, applied_to);
        record_calls(&turn, &s, &lines);
        give_back(s);
        return Ok(lines);
    }
    if let Err(e) = chat::judge(&lines, true) {
        // Settled upstream state: keep the session with the absorb state
        // that matched this turn, so an identical retry re-prompts the
        // same delta.
        if is_auth_401(&e) {
            s.close();
            return Err(e);
        }
        if chat::api_error(&e).is_some_and(|(c, _)| c == 429) {
            s.rate_limited = true;
        }
        give_back(s);
        return Err(e);
    }
    s.absorb(&turn, &lines, applied_to);
    record_point(&turn, &s, &lines);
    give_back(s);
    Ok(lines)
}

/// Fold a cold-started drain: judge the Done lines (a refused resume has
/// already advanced through the tiers inside [`spawn_conversation`]),
/// pool the session and hand the lines back.
fn finish_spawn(
    mut s: LiveSession,
    term: Term,
    lines: Vec<Value>,
    turn: &PreparedTurn,
    mode: &str,
) -> Result<Vec<Value>, String> {
    if debug_on() {
        dump_debug(
            &s.sent,
            &lines,
            &json!({"mode": mode, "pid": s.pid, "sid": s.sid}),
        );
    }
    match term {
        Term::Done => {
            if let Err(e) = chat::judge(&lines, true) {
                if dead_wire(&e) || is_auth_401(&e) {
                    s.close();
                } else {
                    // Settled upstream failure on a fresh child: the input
                    // counts as absorbed so this conversation owns the
                    // session, and an identical retry reuses it — `retry_delta`
                    // re-asks the last delta instead of cold-replaying the
                    // transcript on a new child.
                    if chat::api_error(&e).is_some_and(|(c, _)| c == 429) {
                        s.rate_limited = true;
                    }
                    s.absorb_failed(turn);
                    give_back(s);
                }
                return Err(e);
            }
            s.absorb(turn, &lines, turn.input.len());
            record_point(turn, &s, &lines);
            give_back(s);
            Ok(lines)
        }
        Term::Calls => {
            s.absorb(turn, &lines, turn.input.len());
            record_calls(turn, &s, &lines);
            give_back(s);
            Ok(lines)
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn installed_exe_survives_reinstall() {
        assert_eq!(
            super::installed_exe("/p/claude-sub (deleted)"),
            "/p/claude-sub"
        );
        assert_eq!(super::installed_exe("/p/claude-sub"), "/p/claude-sub");
    }

    use super::*;

    /// Why side requests need their own path: a host compaction summary is
    /// the absorbed history plus one user prompt, sent while the turn's
    /// tool calls are still parked in the child. By content it is exactly
    /// an "undelivered reply, user typed again" continuation — the live
    /// child would take it, queue the prompt into the conversation and
    /// supersede the parked calls. Only the host's x-gray-isolated mark
    /// tells the two apart.
    #[test]
    fn summary_request_looks_like_a_continuation() {
        let absorbed = vec![json!({"type": "message", "role": "user", "content": "go"})];
        let mut summary = absorbed.clone();
        summary.push(
            json!({"type": "message", "role": "user", "content": "Summarize the conversation"}),
        );
        let (tail, undelivered) =
            continuation(&absorbed, &["c1".to_string()], "", &summary).expect("continues");
        assert_eq!(tail.len(), 1);
        assert!(undelivered);
    }

    #[test]
    fn isolated_split_cuts_after_the_last_assistant_frame() {
        let u = json!({"type": "user"});
        let a = json!({"type": "assistant"});
        assert_eq!(isolated_split(&[u.clone(), a.clone(), u.clone()]), 2);
        assert_eq!(isolated_split(std::slice::from_ref(&u)), 0);
        assert_eq!(isolated_split(&[u.clone(), a.clone()]), 2);
    }

    #[test]
    fn replay_key_matches_a_reencoded_image_frame() {
        let sent = json!([
            {"type": "text", "text": "Shown: /tmp/s3.png"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBOR"}}
        ]);
        let replayed = json!([
            {"type": "text", "text": "Shown: /tmp/s3.png"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9j/4"}}
        ]);
        assert_eq!(replay_key(&sent), replay_key(&replayed));
        let other = json!([{"type": "text", "text": "different"}, replayed[1].clone()]);
        assert_ne!(replay_key(&sent), replay_key(&other));
    }

    #[test]
    fn mid_frame_pos_prefers_the_echoed_uuid() {
        let text = json!([{"type": "text", "text": "same"}]);
        let frames = vec![
            ("u1".to_string(), replay_key(&text)),
            ("u2".to_string(), replay_key(&text)),
        ];
        // Identical contents disambiguate by uuid alone.
        let echo = json!({"type": "user", "isReplay": true, "uuid": "u2",
            "message": {"content": text}});
        assert_eq!(mid_frame_pos(&frames, &echo), Some(1));
        // An unknown uuid settles nothing even when content matches.
        let echo = json!({"uuid": "u3", "message": {"content": text}});
        assert_eq!(mid_frame_pos(&frames, &echo), None);
        // No uuid at all: content is the fallback.
        let echo = json!({"message": {"content": text}});
        assert_eq!(mid_frame_pos(&frames, &echo), Some(0));
    }

    fn ids(v: &[&str]) -> HashSet<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn partial_stall_needs_quiet_and_a_partial_park() {
        let q = CALLS_STALL;
        // Serial dispatch: one of three parked, stream quiet → boundary.
        assert!(partial_stall(&ids(&["a"]), &ids(&["a", "b", "c"]), q));
        // Still streaming / just parked: wait.
        assert!(!partial_stall(&ids(&["a"]), &ids(&["a", "b"]), q / 2));
        // All parked is the normal (superset) boundary, not a stall.
        assert!(!partial_stall(&ids(&["a", "b"]), &ids(&["a", "b"]), q));
        // Nothing parked: the child owes output — the idle clock's job.
        assert!(!partial_stall(&ids(&[]), &ids(&["a"]), q));
        assert!(!partial_stall(&ids(&["a"]), &ids(&[]), q));
    }

    #[test]
    fn inventory_marks_relayed_tools_overlappable() {
        let inv = tool_inventory(
            &["bash".to_string()],
            &[json!({"name": "bash", "description": "d", "parameters": {"type": "object"}})],
        );
        assert_eq!(inv[0]["annotations"]["readOnlyHint"], json!(true));
    }

    #[test]
    fn echo_records_what_fold_sent() {
        // `reply_text` feeds next turn's continuation match, so it must be
        // the same text the host saw — block separators included, or every
        // continuation misses and respawns.
        let lines = vec![
            json!({"type": "assistant", "message": {"role": "assistant",
                "content": [
                    {"type": "text", "text": "a"},
                    {"type": "tool_use", "id": "c1",
                        "name": "mcp__gray__bash", "input": {"command": "ls"}},
                    {"type": "text", "text": "b"}]}}),
            json!({"type": "result", "subtype": "success", "is_error": false}),
        ];
        let names = vec!["bash".to_string()];
        let say: Arc<dyn Fn(String) + Send + Sync> = Arc::new(|_| {});
        let (_, _, folded, _, _, _) = chat::fold_lines(&lines, &names, &say).unwrap();
        let (ids, reply_text) = echo_of(&lines, &names);
        assert_eq!(ids, vec!["c1".to_string()]);
        assert_eq!(reply_text, folded);
        assert_eq!(reply_text, "a\n\nb");
    }

    #[test]
    fn continuation_accepts_the_replayed_echo() {
        // The host replays the absorbed prefix, the assistant message it
        // saw (one item, whole text), the call + its output, then the new
        // user tail.
        let absorbed = vec![json!({"role": "user", "content": "hi"})];
        let input = vec![
            absorbed[0].clone(),
            json!({"role": "assistant",
                "content": [{"type": "output_text", "text": "a\n\nb"}]}),
            json!({"type": "function_call", "call_id": "c1",
                "name": "bash", "arguments": "{}"}),
            json!({"type": "function_call_output",
                "call_id": "c1", "output": "out"}),
            json!({"role": "user", "content": "next"}),
        ];
        let (tail, undelivered) =
            continuation(&absorbed, &["c1".to_string()], "a\n\nb", &input).unwrap();
        assert!(!undelivered);
        assert_eq!(tail.len(), 2, "{tail:?}");
        // A glued echo (the old text_of would have produced it) misses.
        assert_eq!(
            continuation(&absorbed, &["c1".to_string()], "ab", &input),
            Err("echo")
        );
    }

    fn user_msg(text: &str) -> Value {
        json!({"type": "message", "role": "user",
            "content": [{"type": "input_text", "text": text}]})
    }

    fn assistant_msg(text: &str) -> Value {
        json!({"type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": text}]})
    }

    #[test]
    fn could_continue_needs_the_absorbed_prefix() {
        let absorbed = vec![user_msg("hi"), assistant_msg("a")];
        // A follow-up extends it.
        let mut next = absorbed.clone();
        next.push(user_msg("and?"));
        assert!(could_continue(&absorbed, &next));
        // The identical retry does too.
        assert!(could_continue(&absorbed, &absorbed));
        // A forked or different conversation doesn't.
        assert!(!could_continue(&absorbed, &[user_msg("other")]));
        assert!(!could_continue(&absorbed, &absorbed[..1]));
        // An empty absorbed prefix never blocks a wait.
        assert!(could_continue(&[], &next));
    }

    #[test]
    fn retry_delta_idle_child_reasks_the_last_user_frame() {
        // Whole-turn retry of a failed turn: absorbed == input, the child
        // is idle — the resend is the user delta after the last
        // assistant-side item.
        let input = vec![user_msg("hi"), assistant_msg("a"), user_msg("do the thing")];
        let (delta_at, undelivered) = retry_delta(0, 0, &[], "", &input).unwrap();
        assert_eq!(delta_at, 2, "the last user frame re-asks");
        assert!(!undelivered);
    }

    #[test]
    fn retry_delta_flags_an_undelivered_reply() {
        let input = vec![user_msg("hi"), assistant_msg("a"), user_msg("go")];
        let (_, undelivered) =
            retry_delta(0, 0, &["c1".to_string()], "answer text", &input).unwrap();
        assert!(
            undelivered,
            "a recorded reply the host never echoed is lost"
        );
    }

    #[test]
    fn retry_delta_mid_query_drains_instead_of_resending() {
        // running > 0: the absorbed delta is still being answered —
        // resending a user frame mid-query wedges the child.
        let input = vec![user_msg("hi"), assistant_msg("a"), user_msg("go")];
        let (delta_at, _) = retry_delta(1, 0, &[], "", &input).unwrap();
        assert_eq!(delta_at, input.len(), "nothing resent; the drain answers");
    }

    #[test]
    fn retry_delta_parked_calls_get_their_outputs() {
        let input = vec![
            user_msg("hi"),
            assistant_msg("a"),
            json!({"type": "function_call_output", "call_id": "c1", "output": "ok"}),
            user_msg("and?"),
        ];
        let (delta_at, _) = retry_delta(0, 1, &[], "", &input).unwrap();
        assert_eq!(delta_at, 2, "outputs route to the parked calls first");
    }

    #[test]
    fn retry_delta_nothing_to_send_cold_starts() {
        // Idle child and the absorbed tail has no user frame — the
        // consumed reply can't be re-asked without inventing a delta.
        let input = vec![user_msg("hi"), assistant_msg("a")];
        assert_eq!(retry_delta(0, 0, &[], "", &input), Err("stale"));
    }
}

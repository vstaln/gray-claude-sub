//! Native session files: where a conversation lives between turns.
//!
//! Each turn persists its native session (`~/.claude/projects/<cwd>/<sid>.jsonl`,
//! written by the CLI) and records a resume point for the conversation in
//! `~/.cache/claude-sub/resume/<key>`. When no resume point matches, the
//! history is written as a synthetic transcript and resumed instead of being
//! replayed over stdin (stdin replay detaches every historical tool_result
//! from its tool_use; see `live::spawn_conversation`).
//!
//! Everything here is best-effort: a lost or unreadable file only costs a
//! re-synthesis, never a failed turn. Files we create are swept once idle
//! for [`TTL`]; resume is a cache optimization (the prompt cache lives an
//! hour), so nothing of value outlives a day.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use serde_json::{Value, json};

/// Idle age past which our resume points and native session files go.
pub const TTL: Duration = Duration::from_secs(24 * 3600);
/// Minimum gap between sweeps (shared across processes via a marker file).
const SWEEP_EVERY: Duration = Duration::from_secs(3600);

/// Where a conversation lives: native session id + transcript uuid of the
/// assistant message to resume at.
pub type ResumePoint = (String, String);

/// The user's home dir: `$HOME`, or `%USERPROFILE%` on Windows where
/// HOME isn't set.
pub(crate) fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

/// `$XDG_CACHE_HOME/claude-sub` (or `~/.cache/claude-sub`).
pub fn cache_root() -> PathBuf {
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| home_dir().map(|h| h.join(".cache")))
        .unwrap_or_else(std::env::temp_dir)
        .join("claude-sub")
}

/// The CLI's config home: `account_home` when a multi-account pick
/// supplies one ([`crate::accounts`]), else the ambient
/// `$CLAUDE_CONFIG_DIR` or `~/.claude`.
pub fn claude_home(account_home: Option<&Path>) -> Option<PathBuf> {
    account_home
        .map(Path::to_path_buf)
        .or_else(|| {
            std::env::var_os("CLAUDE_CONFIG_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| home_dir().map(|h| h.join(".claude")))
}

/// The CLI's project store under its config home.
pub fn projects_root(home: Option<&Path>) -> Option<PathBuf> {
    claude_home(home).map(|d| d.join("projects"))
}

/// The CLI's project directory name for `cwd`: every UTF-16 unit outside
/// `[A-Za-z0-9]` becomes `-`. Past 200 units the CLI appends a hash we
/// don't reproduce, so those cwds get `None` (no synthetic transcript).
pub fn project_dir_name(cwd: &str) -> Option<String> {
    let mut out = String::with_capacity(cwd.len());
    for c in cwd.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c);
        } else {
            out.extend(std::iter::repeat_n('-', c.len_utf16()));
        }
    }
    (out.len() <= 200).then_some(out)
}

/// Canonical 8-4-4-4-12 hex uuid. Checked before an id becomes an argv or
/// path component.
pub fn is_uuid(s: &str) -> bool {
    s.len() == 36
        && s.char_indices().all(|(i, c)| match i {
            8 | 13 | 18 | 23 => c == '-',
            _ => c.is_ascii_hexdigit(),
        })
}

/// Random v4 uuid without a crate: std's per-instance random SipHash keys.
pub fn new_uuid() -> String {
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let word = || {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u64(SEQ.fetch_add(1, Ordering::Relaxed));
        h.write_u128(
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos()),
        );
        h.finish()
    };
    let (a, b) = (word(), word());
    let n = (u128::from(a) << 64 | u128::from(b)) & !(0xf000u128 << 64) & !(0xc << 60)
        | (0x4000u128 << 64)
        | (0x8u128 << 60);
    let h = format!("{n:032x}");
    format!(
        "{}-{}-{}-{}-{}",
        &h[0..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..32]
    )
}

/// RFC 3339 UTC timestamp with milliseconds, as the CLI writes them.
pub fn iso_timestamp(t: SystemTime) -> String {
    let d = t.duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs();
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        rem / 3600,
        rem / 60 % 60,
        rem % 60,
        d.subsec_millis()
    )
}

/// Write `bytes` to `path` atomically (temp file + rename), mode 0600,
/// creating the parent directory. Concurrent writers never expose a torn
/// file: readers see the old content or the new, whole.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    write_via_tmp(path, bytes, false)
}

pub fn write_durable(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    write_via_tmp(path, bytes, true)
}

pub fn lock_file(path: &Path) -> std::io::Result<std::fs::File> {
    ensure_dir(path.parent().unwrap_or(Path::new(".")))?;
    let mut lock = path.as_os_str().to_os_string();
    lock.push(".lock");
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(std::path::PathBuf::from(lock))?;
    file.lock()?;
    Ok(file)
}

fn ensure_dir(dir: &Path) -> std::io::Result<()> {
    let mut mkdir = std::fs::DirBuilder::new();
    mkdir.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        mkdir.mode(0o700);
    }
    mkdir.create(dir)
}

fn write_via_tmp(path: &Path, bytes: &[u8], sync: bool) -> std::io::Result<()> {
    use std::io::Write;
    let dir = path.parent().unwrap_or(Path::new("."));
    ensure_dir(dir)?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let tmp = dir.join(format!(".{name}.{}.{}.tmp", std::process::id(), new_uuid()));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let res = opts
        .open(&tmp)
        .and_then(|mut f| {
            f.write_all(bytes)?;
            if sync {
                f.sync_all()?;
            }
            Ok(())
        })
        .and_then(|()| std::fs::rename(&tmp, path));
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// Native transcript lines for `frames` (history ending in an assistant
/// frame) under session `sid`, chained by parentUuid. Returns the lines and
/// the last entry's uuid (the `--resume-session-at` point). `uuid` mints
/// entry ids; assistant messages without an id get a stable synthetic one
/// so the CLI doesn't merge neighbours.
pub fn transcript_lines(
    frames: &[Value],
    sid: &str,
    cwd: &str,
    timestamp: &str,
    mut uuid: impl FnMut() -> String,
) -> (Vec<String>, String) {
    let mut lines = Vec::with_capacity(frames.len());
    let mut parent: Option<String> = None;
    for (i, f) in frames.iter().enumerate() {
        let kind = f.get("type").and_then(Value::as_str).unwrap_or("user");
        let mut message = f.get("message").cloned().unwrap_or(json!({}));
        if kind == "assistant" {
            for (k, v) in [
                ("id", json!(format!("msg_claude_sub_{i}"))),
                ("type", json!("message")),
                ("role", json!("assistant")),
            ] {
                if message.get(k).is_none_or(Value::is_null) {
                    message[k] = v;
                }
            }
        }
        let id = uuid();
        lines.push(
            json!({
                "parentUuid": parent,
                "isSidechain": false,
                "type": kind,
                "message": message,
                "uuid": id,
                "timestamp": timestamp,
                "userType": "external",
                "cwd": cwd,
                "sessionId": sid,
            })
            .to_string(),
        );
        parent = Some(id);
    }
    (lines, parent.unwrap_or_default())
}

/// Write `frames` as a fresh native session for the current cwd and return
/// where to resume it. `None` when the CLI's project dir can't be derived
/// or the file can't be written: the caller falls back to stdin replay.
pub fn synthesize(frames: &[Value], home: Option<&Path>) -> Option<ResumePoint> {
    let cwd = std::env::current_dir().ok()?;
    let cwd = cwd.to_str()?;
    let dir = projects_root(home)?.join(project_dir_name(cwd)?);
    let sid = new_uuid();
    let (lines, at) = transcript_lines(
        frames,
        &sid,
        cwd,
        &iso_timestamp(SystemTime::now()),
        new_uuid,
    );
    if at.is_empty() {
        return None;
    }
    touch_ledger(&sid);
    write_atomic(
        &dir.join(format!("{sid}.jsonl")),
        (lines.join("\n") + "\n").as_bytes(),
    )
    .ok()?;
    Some((sid, at))
}

pub fn fork_at(sid: &str, home: Option<&Path>, key: &str, marks: &[String]) -> Option<ResumePoint> {
    let path = session_file(sid, home)?;
    let text = std::fs::read_to_string(&path).ok()?;
    let lines: Vec<&str> = text.lines().collect();
    let mut missing: std::collections::HashSet<&str> = marks.iter().map(String::as_str).collect();
    let mut end: Option<(usize, String)> = None;
    for (i, line) in lines.iter().enumerate() {
        let Ok(v) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let mut borne: Vec<&str> = v
            .pointer("/message/content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|b| b.get(key).and_then(Value::as_str))
            .collect();
        borne.extend(v.pointer("/message/id").and_then(Value::as_str));
        if borne.iter().any(|m| marks.iter().any(|k| k == m))
            && let Some(uuid) = v.get("uuid").and_then(Value::as_str)
        {
            missing.retain(|m| !borne.contains(m));
            end = Some((i, uuid.to_string()));
        }
    }
    let (last, uuid) = end.filter(|_| missing.is_empty())?;
    let fork = new_uuid();
    let owner = |id: &str| format!("\"sessionId\":\"{id}\"");
    let body = lines[..=last]
        .join("\n")
        .replace(&owner(sid), &owner(&fork))
        + "\n";
    touch_ledger(&fork);
    write_atomic(
        &path.with_file_name(format!("{fork}.jsonl")),
        body.as_bytes(),
    )
    .ok()?;
    Some((fork, uuid))
}

/// Session file the CLI keeps for `sid` under the current cwd.
fn session_file(sid: &str, home: Option<&Path>) -> Option<PathBuf> {
    let cwd = std::env::current_dir().ok()?;
    let name = project_dir_name(cwd.to_str()?)?;
    Some(projects_root(home)?.join(name).join(format!("{sid}.jsonl")))
}

/// Delete a throwaway session we created (a keepalive probe's fork): its
/// transcript, its sidecar directory and its ledger entry. Best-effort.
pub fn discard(sid: &str, home: Option<&Path>) {
    if !is_uuid(sid) {
        return;
    }
    if let Some(path) = session_file(sid, home) {
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir_all(path.with_extension(""));
    }
    let _ = std::fs::remove_file(cache_root().join("sessions").join(sid));
}

/// Make session `sid` safe to resume: drop native's own tool executions.
///
/// With `--max-turns 1` native still tries each tool_use before stopping —
/// gray's tools don't exist natively, so it records an `is_error` "No such
/// tool available" result (marked `sourceToolAssistantUUID`). The next turn
/// branches the real result off the same assistant entry, but on a later
/// resume native re-attaches its own error result to that tool_use, and the
/// model sees its earlier call fail. Returns whether the session file is
/// in place and clean (only then is a resume point worth recording).
pub fn prune_native_tool_results(sid: &str, home: Option<&Path>) -> bool {
    let Some(path) = session_file(sid, home) else {
        return false;
    };
    let Ok(text) = std::fs::read_to_string(&path) else {
        return false;
    };
    match prune_lines(&text) {
        None => true,
        Some(clean) => write_atomic(&path, clean.as_bytes()).is_ok(),
    }
}

/// [`prune_native_tool_results`] on transcript text: drop every `user`
/// entry holding native's "No such tool available" error and re-parent its
/// children onto its parent. Results the `gray` MCP server returned carry the
/// same `sourceToolAssistantUUID` mark and stay. Parallel calls need the
/// re-parenting: native chains the second tool_use block's entry under the
/// first block's error result.
/// `None` when nothing needs dropping. Lines that don't parse are kept
/// verbatim.
pub fn prune_lines(text: &str) -> Option<String> {
    // Dropped entry uuid -> its nearest kept ancestor (None at the root).
    let mut dropped: std::collections::HashMap<String, Value> = std::collections::HashMap::new();
    let mut out = String::with_capacity(text.len());
    let mut changed = false;
    for line in text.lines() {
        let Ok(mut v) = serde_json::from_str::<Value>(line) else {
            out.push_str(line);
            out.push('\n');
            continue;
        };
        let parent = v.get("parentUuid").cloned().unwrap_or(Value::Null);
        let kept_parent = parent
            .as_str()
            .and_then(|p| dropped.get(p))
            .cloned()
            .unwrap_or_else(|| parent.clone());
        if v.get("type").and_then(Value::as_str) == Some("user")
            && v.get("sourceToolAssistantUUID").is_some()
            && v.get("toolUseResult")
                .and_then(Value::as_str)
                .is_some_and(|r| r.starts_with("Error: No such tool available"))
        {
            changed = true;
            if let Some(u) = v.get("uuid").and_then(Value::as_str) {
                dropped.insert(u.to_string(), kept_parent);
            }
            continue;
        }
        if kept_parent != parent {
            changed = true;
            v["parentUuid"] = kept_parent;
            out.push_str(&v.to_string());
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    changed.then_some(out)
}

fn resume_file(key: u64) -> PathBuf {
    cache_root().join("resume").join(format!("{key:016x}"))
}

/// A persisted pool entry: the resume point plus the continuation state
/// a restarted plugin needs to re-warm the session into the pool (see
/// [`crate::live::rewarm`]) instead of letting its upstream cache entry
/// lapse. Legacy files are two lines (`<sid>\n<uuid>`) — they still
/// resume but carry no continuation state, so they can't re-warm.
#[derive(serde::Serialize, serde::Deserialize, Default)]
pub struct Record {
    pub sid: String,
    pub uuid: String,
    #[serde(default)]
    pub system: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub effort: Option<String>,
    /// The request `input` array the session had absorbed at save time
    /// — the strict-continuation prefix the next turn must extend.
    #[serde(default)]
    pub absorbed: Vec<Value>,
    /// Call ids and text of the session's last answer — the echo zone
    /// the next turn replays and `continuation` verifies.
    #[serde(default)]
    pub reply_call_ids: Vec<String>,
    #[serde(default)]
    pub reply_text: String,
    /// Unix seconds when written; restores the warm-window clock.
    #[serde(default)]
    pub saved_at: u64,
    /// The credential home (`CLAUDE_CONFIG_DIR`) the session lives in —
    /// transcripts are per-home, so a resume only works there. Empty on
    /// records predating multi-account: the ambient home answers.
    #[serde(default)]
    pub home: String,
    #[serde(default)]
    pub host_session: String,
}

impl Record {
    /// The credential home this record's transcript lives under: the
    /// stored path, or the ambient default for pre-multi-account records.
    pub fn home_path(&self) -> Option<PathBuf> {
        if self.home.is_empty() {
            claude_home(None)
        } else {
            Some(PathBuf::from(&self.home))
        }
    }
}

fn record_of(text: &str) -> Option<Record> {
    let r = if let Ok(r) = serde_json::from_str::<Record>(text) {
        r
    } else {
        let (sid, uuid) = parse_point(text)?;
        Record {
            sid,
            uuid,
            ..Default::default()
        }
    };
    (is_uuid(&r.sid) && is_uuid(&r.uuid)).then_some(r)
}

/// The resume point recorded for conversation `key`, if any and
/// well-formed — and only when the record's home is the turn's: a
/// transcript written under one `CLAUDE_CONFIG_DIR` cannot resume
/// under another.
pub fn lookup(key: u64, home: Option<&Path>) -> Option<ResumePoint> {
    let text = std::fs::read_to_string(resume_file(key)).ok()?;
    let r = record_of(&text)?;
    (r.home_path() == claude_home(home)).then_some((r.sid, r.uuid))
}

/// The full record for `key`, if the file parses — legacy points fill
/// only `sid`/`uuid` (resumable, not rewammable).
#[allow(dead_code)]
pub fn load(key: u64) -> Option<Record> {
    record_of(&std::fs::read_to_string(resume_file(key)).ok()?)
}

/// Stored records no older than `max_age`, with their file age, freshest
/// first. Ages come from metadata and each file is read only when the
/// iterator reaches it: records hold whole conversations, so reading all
/// of them costs every plugin process the size of the entire store.
/// Unreadable files are skipped — worst case a conversation falls back to
/// the plain cold-start tiers.
pub fn records(max_age: Duration) -> impl Iterator<Item = (Record, Duration)> {
    records_in(&cache_root().join("resume"), max_age)
}

pub(crate) fn records_in(
    dir: &Path,
    max_age: Duration,
) -> impl Iterator<Item = (Record, Duration)> + use<> {
    let now = SystemTime::now();
    let mut fresh: Vec<(PathBuf, Duration)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|p| {
            let modified = p.metadata().and_then(|m| m.modified()).ok()?;
            // A file stamped after `now` was just written: age zero.
            let age = now.duration_since(modified).unwrap_or_default();
            (age <= max_age).then(|| (p.path(), age))
        })
        .collect();
    fresh.sort_by_key(|(_, age)| *age);
    fresh
        .into_iter()
        .filter_map(|(path, age)| Some((record_of(&std::fs::read_to_string(path).ok()?)?, age)))
}

/// Write the full pool record for `key` — resume point + continuation
/// state — so a plugin restart can re-warm the session, and sweep idle
/// leftovers. Same durability rules as [`save`]: atomic, best-effort.
pub fn save_record(key: u64, rec: &Record) {
    if !(is_uuid(&rec.sid) && is_uuid(&rec.uuid)) {
        return;
    }
    if let Ok(text) = serde_json::to_string(rec) {
        let _ = write_atomic(&resume_file(key), text.as_bytes());
        touch_ledger(&rec.sid);
        if let Some(projects) = rec.home_path().map(|h| h.join("projects")) {
            sweep_if_due(&cache_root(), &projects, SystemTime::now());
        }
    }
}

/// Whether the CLI's transcript for `sid` is still on disk — a record
/// whose transcript was swept can't resume, so rewarm skips it.
pub fn session_exists(sid: &str, home: Option<&Path>) -> bool {
    is_uuid(sid) && session_file(sid, home).is_some_and(|p| p.exists())
}

/// Parse a resume file: `<sid>\n<uuid>\n`, both canonical uuids.
pub fn parse_point(s: &str) -> Option<ResumePoint> {
    let mut it = s.lines();
    let (sid, uuid) = (it.next()?.trim(), it.next()?.trim());
    (is_uuid(sid) && is_uuid(uuid)).then(|| (sid.to_string(), uuid.to_string()))
}

/// Record that conversation `key` now lives at (`sid`, `uuid`), mark the
/// session as ours and recently used, and sweep idle leftovers.
pub fn save(key: u64, sid: &str, uuid: &str) {
    if !is_uuid(sid) || !is_uuid(uuid) {
        return;
    }
    let _ = write_atomic(&resume_file(key), format!("{sid}\n{uuid}\n").as_bytes());
    touch_ledger(sid);
    if let Some(projects) = projects_root(None) {
        sweep_if_due(&cache_root(), &projects, SystemTime::now());
    }
}

/// Mark native session `sid` (from a run's stream-json) as ours, so the
/// sweep reclaims it even if the turn failed and no resume point names it.
pub fn adopt(sid: &str) {
    if is_uuid(sid) {
        touch_ledger(sid);
    }
}

/// Ledger entry `sessions/<sid>`: marks a native session as created or used
/// by us; its mtime is the last use.
fn touch_ledger(sid: &str) {
    let _ = write_atomic(&cache_root().join("sessions").join(sid), b"");
}

fn idle_past(path: &Path, now: SystemTime, ttl: Duration) -> bool {
    path.symlink_metadata()
        .and_then(|m| m.modified())
        .is_ok_and(|t| now.duration_since(t).is_ok_and(|age| age > ttl))
}

/// At most once per [`SWEEP_EVERY`] (marker `root/.swept`), run [`sweep`].
fn sweep_if_due(root: &Path, projects: &Path, now: SystemTime) {
    let marker = root.join(".swept");
    if marker.exists() && !idle_past(&marker, now, SWEEP_EVERY) {
        return;
    }
    if write_atomic(&marker, b"").is_ok() {
        sweep(root, projects, now, TTL);
    }
}

/// Delete resume points idle past `ttl`, and every native session in the
/// ledger idle past `ttl` (its `<sid>.jsonl` and `<sid>/` in any project
/// dir — only ids we created or resumed, never the user's own sessions).
pub fn sweep(root: &Path, projects: &Path, now: SystemTime, ttl: Duration) {
    let entries = |d: PathBuf| {
        std::fs::read_dir(d)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
    };
    for p in entries(root.join("resume")).chain(entries(root.join("mcp-config"))) {
        if idle_past(&p, now, ttl) {
            let _ = std::fs::remove_file(&p);
        }
    }
    let mut gone: Vec<String> = Vec::new();
    for p in entries(root.join("sessions")) {
        let name = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        if !idle_past(&p, now, ttl) {
            continue;
        }
        if is_uuid(&name) {
            gone.push(name);
        }
        let _ = std::fs::remove_file(&p);
    }
    if gone.is_empty() {
        return;
    }
    for proj in entries(projects.to_path_buf()) {
        for sid in &gone {
            let _ = std::fs::remove_file(proj.join(format!("{sid}.jsonl")));
            let sub = proj.join(sid);
            if sub.is_dir() {
                let _ = std::fs::remove_dir_all(sub);
            }
        }
    }
}

#[path = "session_tests.rs"]
#[cfg(test)]
mod tests;

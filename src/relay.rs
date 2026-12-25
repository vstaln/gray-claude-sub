//! Loopback admission relay: the single-request gate in front of `claude`.
//! Port of the Hermes DirectSDK `admission.py`
//! (NousResearch/hermes-plugin-claude-subscription-directsdk, MIT).
//!
//! Per chat turn the sidecar opens a loopback HTTP server and hands the
//! host a per-turn relay URL + bearer. The host POSTs its standard
//! Responses body there; the relay admits exactly ONE request (anything
//! past it gets 400 `ADMISSION_CONSUMED`), translates it to native frames,
//! spawns `claude` (which makes exactly one upstream request on its own),
//! folds the native transcript to Responses SSE and streams it back.
//!
//! A turn can outlive the host's per-read timeout: past `HEADER_GRACE`
//! the response becomes a close-delimited SSE stream kept alive with
//! `: keepalive` comments every `KEEPALIVE`. A client that goes away is
//! just a failed write — the turn finishes unread.
//!
//! Credentials are forwarded, never persisted: the bearer is a per-turn
//! token minted by the sidecar, never the user's OAuth token.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};

/// How long the relay may hold the response headers before committing to
/// the close-delimited keepalive path (the host's per-read timeout).
const HEADER_GRACE: Duration = Duration::from_secs(20);
/// SSE comment cadence once the response is streaming.
const KEEPALIVE: Duration = Duration::from_secs(15);

/// What `provider/chat` parked for one turn: the relay fills the body in.
pub struct RelayIntent {
    pub model: String,
    pub effort: Option<String>,
    /// The multi-account pick for this turn — `None` keeps the ambient
    /// `claude` login (no `accounts.json`).
    pub account: Option<crate::accounts::Pick>,
}

pub type Intents = Arc<Mutex<HashMap<String, RelayIntent>>>;

/// Start the per-turn relay server. Returns the loopback port + handle.
/// The admitted POST does the whole turn synchronously; the server stays
/// open afterwards only to answer 400s to anything past the single
/// admission (native retries must see denial, not a hang).
pub fn start_turn_server(
    intents: Intents,
    bearer: String,
) -> Result<(u16, std::thread::JoinHandle<()>), String> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("relay bind: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("relay addr: {e}"))?
        .port();
    let used = Arc::new(AtomicBool::new(false));
    let handle = std::thread::spawn(move || serve(listener, intents, bearer, used));
    Ok((port, handle))
}

const MAX_BODY: usize = 256 << 20;

fn serve(listener: TcpListener, intents: Intents, bearer: String, used: Arc<AtomicBool>) {
    for stream in listener.incoming() {
        let Ok(mut s) = stream else { continue };
        handle_conn(&mut s, &intents, &bearer, &used);
    }
}

fn handle_conn(
    s: &mut std::net::TcpStream,
    intents: &Intents,
    bearer: &str,
    used: &Arc<AtomicBool>,
) {
    let _ = s.set_read_timeout(Some(Duration::from_secs(330)));
    let mut buf = vec![0u8; 65536];
    let mut head = Vec::new();
    loop {
        let Ok(n) = s.read(&mut buf) else { return };
        if n == 0 {
            return;
        }
        head.extend_from_slice(&buf[..n]);
        if head.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
        if head.len() > 1_048_576 {
            return;
        }
    }
    let Head {
        request_line,
        len,
        auth,
        isolated,
        session,
    } = parse_head(&String::from_utf8_lossy(&head));
    let header_end = head
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|i| i + 4)
        .unwrap_or(head.len());
    let mut body = head[header_end..].to_vec();
    // Image-heavy histories run past 8 MiB; read the whole declared body.
    while body.len() < len.min(MAX_BODY) {
        let Ok(n) = s.read(&mut buf) else { return };
        if n == 0 {
            break;
        }
        body.extend_from_slice(&buf[..n]);
    }
    let ok_path = request_line.starts_with("POST /relay/")
        && request_line.contains("/responses")
        && request_line.contains(bearer);
    let ok_bearer = auth == format!("Bearer {bearer}");
    if !ok_path || !ok_bearer {
        write_resp(s, 404, b"not found");
        return;
    }
    if len > MAX_BODY || body.len() < len {
        let body = json!({"type": "error", "error": {
            "type": "invalid_request_error",
            "message": format!("relay body incomplete: read {} of {len} bytes (limit {MAX_BODY})", body.len()),
        }});
        write_resp(
            s,
            if len > MAX_BODY { 413 } else { 400 },
            body.to_string().as_bytes(),
        );
        return;
    }
    if used.swap(true, Ordering::SeqCst) {
        let body = json!({"type": "error", "error": {
            "type": "invalid_request_error",
            "message": crate::chat::ADMISSION_CONSUMED,
        }});
        write_resp(s, 400, body.to_string().as_bytes());
        return;
    }
    // Admitted: the one request. The turn runs on a worker thread so the
    // connection can answer within HEADER_GRACE — or commit to a
    // close-delimited stream and keep it alive until the turn ends.
    let (tx, rx) = mpsc::channel::<Result<Vec<u8>, String>>();
    {
        let intents = intents.clone();
        let bearer = bearer.to_string();
        std::thread::spawn(move || {
            let _ = tx.send(run_turn(&intents, &bearer, &body, isolated, &session));
        });
    }
    match rx.recv_timeout(HEADER_GRACE) {
        Ok(Ok(sse)) => {
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                sse.len()
            );
            let _ = s.write_all(header.as_bytes());
            let _ = s.write_all(&sse);
            let _ = s.flush();
        }
        Ok(Err(detail)) => {
            // Terminal auth verdicts stay HTTP: the host maps 401/403
            // straight to an auth error — no retry is coming, so the
            // message lands as-is.
            // A 400 (model refused for this plan, malformed request) or 404
            // (no such model) is just as final: streamed, the host would
            // retry it into its budget.
            if let Some((code, msg)) =
                crate::chat::api_error(&detail).filter(|(c, _)| terminal_status(*c))
            {
                let kind = if matches!(code, 401 | 403) {
                    "authentication_error"
                } else {
                    "invalid_request_error"
                };
                let body = json!({"type": "error", "error": {
                    "type": kind, "message": msg}});
                write_resp(s, code, body.to_string().as_bytes());
                return;
            }
            if !write_sse_head(s) {
                return;
            }
            write_sse_failure(s, &detail);
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            if write_sse_head(s) {
                write_sse_failure(s, "turn worker died");
            }
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            // Slow turn: no Content-Length, the stream ends at close.
            // eventsource-stream ignores `:` comment lines.
            if !write_sse_head(s) {
                return;
            }
            loop {
                match rx.recv_timeout(KEEPALIVE) {
                    Ok(Ok(sse)) => {
                        let _ = s.write_all(&sse);
                        let _ = s.flush();
                        return;
                    }
                    Ok(Err(detail)) => {
                        write_sse_failure(s, &detail);
                        return;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        // Client gone is just a failed write — the turn
                        // finishes unread.
                        if s.write_all(b": keepalive\n\n")
                            .and_then(|_| s.flush())
                            .is_err()
                        {
                            return;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            }
        }
    }
}

/// The request line plus the headers the relay acts on.
struct Head {
    request_line: String,
    len: usize,
    auth: String,
    isolated: bool,
    session: String,
}

fn parse_head(head: &str) -> Head {
    let mut lines = head.lines();
    let mut out = Head {
        request_line: lines.next().unwrap_or("").to_string(),
        len: 0,
        auth: String::new(),
        isolated: false,
        session: String::new(),
    };
    for line in lines {
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        let Some((name, v)) = line.split_once(':') else {
            continue;
        };
        if name.eq_ignore_ascii_case("content-length") {
            out.len = v.trim().parse().unwrap_or(0);
        } else if name.eq_ignore_ascii_case("authorization") {
            out.auth = v.trim().to_string();
        } else if name.eq_ignore_ascii_case(ISOLATED_HEADER) {
            out.isolated = v.trim() == "1";
        } else if name.eq_ignore_ascii_case("session-id") {
            out.session = v.trim().to_string();
        }
    }
    out
}

/// The host marks side requests (its compaction summaries) with this
/// header: they are not the conversation's next turn.
const ISOLATED_HEADER: &str = "x-gray-isolated";

fn run_turn(
    intents: &Intents,
    bearer: &str,
    raw: &[u8],
    isolated: bool,
    session: &str,
) -> Result<Vec<u8>, String> {
    let intent = intents
        .lock()
        .map(|mut m| m.remove(bearer))
        .ok()
        .flatten()
        .ok_or_else(|| "relay intent expired".to_string())?;
    let mut body: Value = serde_json::from_slice(raw)
        .map_err(|e| format!("relay body is not JSON ({} bytes): {e}", raw.len()))?;
    if let Some(body) = body.as_object_mut() {
        body.insert("host_session".to_string(), json!(session));
    }
    // The effort rides inside the POST body's `reasoning` object —
    // `provider/chat` params have no effort field.
    let effort = body
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(Value::as_str)
        .or(intent.effort.as_deref());
    // One live native session per conversation: a continuing request
    // writes only its delta into the pooled child; tool calls park inside
    // the child's `gray` MCP server until a later turn answers them.
    let mut account = intent.account;
    let mut attempts = 0usize;
    let lines = loop {
        let home = account.as_ref().and_then(|p| p.home.as_deref());
        let result = if isolated {
            crate::live::run_isolated(&body, &intent.model, effort, crate::live::turn_cap(), home)
        } else {
            crate::live::run_turn(&body, &intent.model, effort, crate::live::turn_cap(), home)
        };
        match result {
            Ok(lines) => {
                if let Some(p) = &account {
                    crate::accounts::note_success(&p.label);
                }
                break lines;
            }
            Err(e) => {
                let prev_label = account.as_ref().map(|p| p.label.clone());
                if let Some(p) = &account {
                    crate::accounts::note_failure(&p.label, &e);
                }
                let retryable = matches!(crate::chat::api_error(&e), Some((401 | 429, _)));
                if retryable && attempts < 3 && prev_label.is_some() {
                    attempts += 1;
                    if let Ok(Some(next)) = crate::accounts::pick()
                        && Some(next.label.as_str()) != prev_label.as_deref()
                    {
                        account = Some(next);
                        continue;
                    }
                }
                return Err(e);
            }
        }
    };
    // The fold's inventory is the advertised set, not the raw request:
    // `/claude tools` narrows what the model may call upstream.
    let policy = crate::settings::ToolPolicy::load();
    let names: Vec<String> = body
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|t| t.get("name").and_then(Value::as_str).map(str::to_string))
        .filter(|n| policy.allows(n))
        .collect();
    let say: Arc<dyn Fn(String) + Send + Sync> = Arc::new(|_| {});
    let (sse, _, _, _, _, _) = crate::chat::fold_lines(&lines, &names, &say)?;
    Ok(sse)
}

/// Headers for a close-delimited SSE response (no Content-Length — the
/// stream ends at connection close).
fn write_sse_head(s: &mut std::net::TcpStream) -> bool {
    s.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
    )
    .and_then(|_| s.flush())
    .is_ok()
}

/// Turn failure as an SSE `response.failed` frame. A retryable HTTP
/// status would only be re-POSTed into the consumed admission —
/// surfacing ADMISSION_CONSUMED instead of the real failure — so turn
/// errors (limits, timeouts, spawn failures) ride the stream; the
/// host's turn-level retry re-enters through `provider/chat` → a fresh
/// relay. Caller writes the head first if the stream isn't open yet.
fn write_sse_failure(s: &mut std::net::TcpStream, detail: &str) {
    // Quota-window rejections ride a typed code: a host that classifies on
    // `code` alone marks the turn exhausted (terminal) instead of stream-
    // retrying it — a retried quota request re-bills the whole prompt for
    // nothing. Other upstream verdicts keep their real status so hosts
    // can tell a 429 throttle from a dead wire.
    let code = match crate::chat::api_error(detail) {
        Some((429, text))
            if ["usage limit", "session limit", "resets in", "resets at"]
                .iter()
                .any(|h| text.to_lowercase().contains(h)) =>
        {
            "insufficient_quota".to_string()
        }
        Some((status, _)) => status.to_string(),
        None => "server_error".to_string(),
    };
    let failed = json!({"type": "response.failed",
        "response": {"status": "failed",
            "error": {"code": code, "message": detail}}});
    let _ = s
        .write_all(format!("data: {failed}\n\ndata: [DONE]\n\n").as_bytes())
        .and_then(|_| s.flush());
}

/// Upstream verdicts no retry can change: answered as real HTTP statuses so
/// the host classifies them terminal instead of stream-retrying them.
fn terminal_status(code: u16) -> bool {
    matches!(code, 400 | 401 | 403 | 404)
}

fn write_resp(s: &mut std::net::TcpStream, status: u16, body: &[u8]) {
    let reason = match status {
        400 => "Bad Request",
        413 => "Payload Too Large",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        429 => "Too Many Requests",
        _ => "Error",
    };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = s.write_all(header.as_bytes());
    let _ = s.write_all(body);
    let _ = s.flush();
}
#[cfg(test)]
mod tests {
    #[test]
    fn isolated_header_marks_side_requests() {
        let head = "POST /relay/b/responses HTTP/1.1\r\nContent-Length: 12\r\n\
                    Authorization: Bearer b\r\nX-Gray-Isolated: 1\r\n\r\n{}";
        let h = super::parse_head(head);
        assert!(h.isolated);
        assert_eq!((h.len, h.auth.as_str()), (12, "Bearer b"));
        let plain = "POST /relay/b/responses HTTP/1.1\r\nContent-Length: 2\r\n\r\n\
                     X-Gray-Isolated: 1";
        // A header-looking line in the body is not a header.
        assert!(!super::parse_head(plain).isolated);
    }
}

#[cfg(test)]
mod terminal_status_tests {
    use super::terminal_status;

    #[test]
    fn final_verdicts_are_terminal_and_throttles_are_not() {
        for c in [400, 401, 403, 404] {
            assert!(terminal_status(c), "{c}");
        }
        for c in [408, 429, 500, 502, 503, 529] {
            assert!(!terminal_status(c), "{c}");
        }
    }

    #[test]
    fn a_missing_model_is_a_terminal_404() {
        let detail = "native API error 404: There's an issue with the selected model (x).";
        let (code, _) = crate::chat::api_error(detail).unwrap();
        assert_eq!(code, 404);
        assert!(terminal_status(code));
    }
}

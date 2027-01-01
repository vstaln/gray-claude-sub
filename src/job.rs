use crate::gate::{Gate, REPLY_ENDED, Verdict};
use crate::setup;
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const PROMPT_LINE: &str = "Claude Code: `gray claude-sub run \"JOB\"` hands one job to the real Claude Code in this folder, with its own tools, skills, plugins and connectors. Use it when the person asks for it or the job needs something only it has. Give the bash call `timeout` 3600; `gray claude-sub run --help` has the options.";

pub const HELP: &str = "Hand one job to the real Claude Code, in this folder, and get its answer.\n\
usage: gray claude-sub run [options] \"JOB\"     (or JOB on stdin)\n\
       gray claude-sub extras                  list its skills, commands and agents\n\
\n\
  --continue ID   follow up on an earlier job; run it in the same folder\n\
  --read-only     look and plan, change nothing\n\
  --edits         let it edit files in this folder\n\
  --allow RULE    let it use a tool, as Claude Code writes its rules: \"Bash(cargo test:*)\"\n\
  --model NAME    a Claude model; its own default otherwise\n\
  --chrome        let it use its Chrome extension\n\
\n\
Start JOB with /NAME to run one of its skills or commands.\n\
It uses the person's own Claude Code sign-in and plan. Gray checks every tool call\n\
first, then Claude Code's own permission rules decide. What those rules refuse is\n\
listed at the end: ask the person before you allow it.\n\
Stop it like any other command, then --continue it or leave it.";

const INSIDE: &str = "GRAY_HANDED_OVER";
const POLL: Duration = Duration::from_millis(250);
const EXIT_GRACE: Duration = Duration::from_secs(5);
const NOBODY_TO_ASK: &[(&str, &str)] = &[
    (
        "AskUserQuestion",
        "Nobody can answer here. End with the question as your answer.",
    ),
    ("ExitPlanMode", "End here with the plan as your answer."),
];
const OUTLIVES_THE_JOB: &str = "ScheduleWakeup,CronCreate,CronDelete,CronList,Monitor";
const CHANGES_FILES: &str = "Edit,Write,NotebookEdit";
const TOOL_NAMES: &[(&str, &str)] = &[
    ("Bash", "bash"),
    ("Read", "read"),
    ("Write", "write"),
    ("Edit", "edit"),
    ("Grep", "grep"),
    ("Glob", "find"),
    ("WebSearch", "web_search"),
    ("WebFetch", "web_fetch"),
];

#[derive(Default)]
struct Job {
    task: String,
    follow_up: Option<String>,
    read_only: bool,
    edits: bool,
    allow: Vec<String>,
    model: Option<String>,
    chrome: bool,
}

pub fn prompt_line() -> &'static str {
    static READY: OnceLock<()> = OnceLock::new();
    if READY.get().is_none() {
        if std::env::var_os(INSIDE).is_some() || ready().is_err() {
            return "";
        }
        let _ = READY.set(());
    }
    PROMPT_LINE
}

pub fn run(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        return 0;
    }
    let outcome = parse(args).and_then(|job| {
        ready()?;
        hand_over(&job)
    });
    outcome.unwrap_or_else(|e| {
        eprintln!("{e}");
        1
    })
}

pub fn extras() -> i32 {
    match ready().and_then(|()| list_extras()) {
        Ok(text) => {
            println!("{text}");
            0
        }
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

fn ready() -> Result<(), String> {
    let binary = setup::resolve_command().ok_or(setup::INSTALL_HINT)?;
    let status = Command::new(binary)
        .args(["auth", "status"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| format!("starting claude: {e}"))?;
    match status.success() {
        true => Ok(()),
        false => Err(setup::LOGIN_HINT.to_string()),
    }
}

fn parse(args: &[String]) -> Result<Job, String> {
    if std::env::var_os(INSIDE).is_some() {
        return Err("This already runs inside a handed-over job. Do the work here.".to_string());
    }
    let mut job = Job::default();
    let mut words: Vec<&str> = Vec::new();
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let mut value = || {
            rest.next()
                .cloned()
                .ok_or_else(|| format!("{arg} needs a value\n\n{HELP}"))
        };
        match arg.as_str() {
            "--continue" => job.follow_up = Some(value()?),
            "--allow" => job.allow.push(value()?),
            "--model" => job.model = Some(value()?),
            "--read-only" => job.read_only = true,
            "--edits" => job.edits = true,
            "--chrome" => job.chrome = true,
            "--" => words.extend(rest.by_ref().map(String::as_str)),
            other if other.starts_with("--") => {
                return Err(format!("unknown option {other}\n\n{HELP}"));
            }
            word => words.push(word),
        }
    }
    if job.read_only && (job.edits || !job.allow.is_empty()) {
        return Err("--read-only does not go with --edits or --allow".to_string());
    }
    job.task = words.join(" ");
    if job.task.trim().is_empty() {
        if std::io::IsTerminal::is_terminal(&std::io::stdin()) {
            return Err(HELP.to_string());
        }
        std::io::stdin()
            .read_to_string(&mut job.task)
            .map_err(|e| format!("reading the job: {e}"))?;
    }
    if job.task.trim().is_empty() {
        return Err(HELP.to_string());
    }
    Ok(job)
}

struct Claude {
    child: Child,
    stdin: Arc<Mutex<Option<ChildStdin>>>,
    lines: Receiver<Value>,
}

impl Claude {
    fn spawn(args: &[String]) -> Result<Self, String> {
        let binary = setup::resolve_command().ok_or(setup::INSTALL_HINT)?;
        let mut child = Command::new(binary)
            .args([
                "-p",
                "--input-format",
                "stream-json",
                "--output-format",
                "stream-json",
                "--verbose",
            ])
            .args(args)
            .env(INSIDE, "1")
            .env("CLAUDE_CODE_DISABLE_BACKGROUND_TASKS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("starting claude: {e}"))?;
        let stdin = Arc::new(Mutex::new(child.stdin.take()));
        let stdout = child.stdout.take().ok_or("claude has no output")?;
        let (tx, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if let Ok(value) = serde_json::from_str(&line)
                    && tx.send(value).is_err()
                {
                    return;
                }
            }
        });
        Ok(Self {
            child,
            stdin,
            lines,
        })
    }

    fn send(&self, frame: &Value) {
        write_frame(&self.stdin, frame);
    }

    fn finish(mut self) {
        *self.stdin.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let end = Instant::now() + EXIT_GRACE;
        while matches!(self.child.try_wait(), Ok(None)) && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn write_frame(stdin: &Mutex<Option<ChildStdin>>, frame: &Value) {
    let mut stdin = stdin.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pipe) = stdin.as_mut() {
        let _ = pipe
            .write_all(format!("{frame}\n").as_bytes())
            .and_then(|()| pipe.flush());
    }
}

fn claude_args(job: &Job) -> Vec<String> {
    let mut args: Vec<String> = Vec::new();
    let mut flag = |name: &str, value: &str| args.extend([name.to_string(), value.to_string()]);
    if let Some(id) = &job.follow_up {
        flag("--resume", id);
    }
    if let Some(model) = &job.model {
        flag("--model", model);
    }
    if job.read_only {
        flag("--permission-mode", "plan");
        flag(
            "--disallowedTools",
            &format!("{OUTLIVES_THE_JOB},{CHANGES_FILES}"),
        );
    } else {
        if job.edits {
            flag("--permission-mode", "acceptEdits");
        }
        flag("--disallowedTools", OUTLIVES_THE_JOB);
    }
    for rule in &job.allow {
        flag("--allowedTools", rule);
    }
    if job.chrome {
        args.push("--chrome".to_string());
    }
    args
}

struct Checks {
    gate: Option<Gate>,
    seen: Mutex<HashSet<String>>,
    reply_ended: AtomicBool,
}

fn hand_over(job: &Job) -> Result<i32, String> {
    let claude = Claude::spawn(&claude_args(job))?;
    let checks = Arc::new(Checks {
        gate: Gate::from_env(),
        seen: Mutex::new(HashSet::new()),
        reply_ended: AtomicBool::new(false),
    });
    let mut start = json!({"subtype": "initialize"});
    if checks.gate.is_some() {
        start["hooks"] = json!({"PreToolUse": [{
            "matcher": null, "hookCallbackIds": ["gray"], "timeout": 86_400,
        }]});
    }
    claude.send(&json!({
        "type": "control_request", "request_id": "gray-init", "request": start,
    }));
    claude.send(&json!({
        "type": "user",
        "message": {"role": "user", "content": [{"type": "text", "text": job.task}]},
    }));
    let outcome = follow(&claude, &checks);
    claude.finish();
    outcome
}

fn follow(claude: &Claude, checks: &Arc<Checks>) -> Result<i32, String> {
    let mut id = String::new();
    let mut ran: HashSet<String> = HashSet::new();
    let mut stopping: Option<Instant> = None;
    loop {
        let line = match claude.lines.recv_timeout(POLL) {
            Ok(line) => line,
            Err(RecvTimeoutError::Timeout) => {
                match stopping {
                    None if checks.reply_ended.load(Ordering::SeqCst) => {
                        claude.send(&json!({
                            "type": "control_request", "request_id": "gray-stop",
                            "request": {"subtype": "interrupt"},
                        }));
                        stopping = Some(Instant::now());
                    }
                    Some(since) if since.elapsed() > EXIT_GRACE => return Ok(paused(&id)),
                    _ => {}
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => {
                return Err("Claude Code ended without an answer".to_string());
            }
        };
        match line["type"].as_str().unwrap_or("") {
            "system" if line["subtype"] == "init" && id.is_empty() => {
                id = line["session_id"].as_str().unwrap_or("").to_string();
                say(&format!("Claude Code job {id}"));
            }
            "control_request" => answer(claude, checks, line),
            "control_response" if line["response"]["subtype"] == "error" => {
                let error = line["response"]["error"].as_str().unwrap_or("no reason");
                return Err(format!("Claude Code did not start the job: {error}"));
            }
            "assistant" => {
                let inner = !line["parent_tool_use_id"].is_null();
                for call in blocks(&line, "tool_use") {
                    say(&step(call, inner));
                    if checks.gate.is_some()
                        && acts(call["name"].as_str().unwrap_or(""))
                        && let Some(call) = call["id"].as_str()
                    {
                        ran.insert(call.to_string());
                    }
                }
            }
            "user" => {
                let seen = checks.seen.lock().unwrap_or_else(|e| e.into_inner());
                let unchecked = blocks(&line, "tool_result").any(|result| {
                    let call = result["tool_use_id"].as_str().unwrap_or("");
                    result["is_error"] != true && ran.contains(call) && !seen.contains(call)
                });
                if unchecked && !checks.reply_ended.load(Ordering::SeqCst) {
                    return Err(
                        "Claude Code ran a tool call without asking Gray first, so the job was \
                         stopped. Its settings may turn hooks off (`disableAllHooks`)."
                            .to_string(),
                    );
                }
            }
            "result" => {
                if checks.reply_ended.load(Ordering::SeqCst) {
                    return Ok(paused(&id));
                }
                return Ok(finished(&line, &id));
            }
            _ => {}
        }
    }
}

fn blocks<'a>(line: &'a Value, kind: &'a str) -> impl Iterator<Item = &'a Value> {
    let content = line["message"]["content"].as_array();
    content
        .into_iter()
        .flatten()
        .filter(move |block| block["type"] == kind)
}

fn acts(name: &str) -> bool {
    matches!(name, "Bash" | "Edit" | "Write" | "NotebookEdit") || name.starts_with("mcp__")
}

fn say(text: &str) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{text}").and_then(|()| out.flush());
}

fn step(call: &Value, inner: bool) -> String {
    let input = &call["input"];
    let about = [
        "command",
        "file_path",
        "pattern",
        "url",
        "query",
        "skill",
        "description",
    ]
    .iter()
    .find_map(|key| input[*key].as_str())
    .unwrap_or("");
    let about: String = about
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(100)
        .collect();
    let lead = if inner { "  " } else { "" };
    let name = call["name"].as_str().unwrap_or("tool");
    format!("{lead}· {name} {about}").trim_end().to_string()
}

fn finished(result: &Value, id: &str) -> i32 {
    let failed = result["is_error"] == true || result["subtype"] != "success";
    let errors: Vec<&str> = result["errors"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let text = match result["result"].as_str() {
        Some(text) if !text.is_empty() => text.to_string(),
        _ if !errors.is_empty() => errors.join("\n"),
        _ => result["subtype"]
            .as_str()
            .unwrap_or("no answer")
            .to_string(),
    };
    say(&format!(
        "\n{}\n{text}",
        if failed {
            "Claude Code stopped:"
        } else {
            "Claude Code's answer:"
        }
    ));
    let refused: Vec<String> = result["permission_denials"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|call| {
            !NOBODY_TO_ASK
                .iter()
                .any(|(name, _)| call["tool_name"] == *name)
        })
        .map(|call| {
            step(
                &json!({"name": call["tool_name"], "input": call["tool_input"]}),
                false,
            )
        })
        .collect();
    if !refused.is_empty() {
        say(&format!(
            "\nRefused by Claude Code's own permissions or by Gray:\n{}\n\
             If the person agrees, allow it with --edits or --allow and --continue {id}.",
            refused.join("\n")
        ));
    }
    say(&format!("\nFollow up with --continue {id}"));
    i32::from(failed)
}

fn paused(id: &str) -> i32 {
    say(&format!(
        "\nPaused: {REPLY_ENDED}.\nGo on with: gray claude-sub run --continue {id} \"Go on\", \
         with the bash call's `timeout` at 3600 so the reply stays open."
    ));
    3
}

fn answer(claude: &Claude, checks: &Arc<Checks>, line: Value) {
    let stdin = claude.stdin.clone();
    let checks = checks.clone();
    std::thread::spawn(move || {
        let id = &line["request_id"];
        let request = &line["request"];
        let response = match request["subtype"].as_str() {
            Some("hook_callback") => json!({
                "subtype": "success", "request_id": id,
                "response": decide(&checks, &request["input"]),
            }),
            Some("can_use_tool") => json!({
                "subtype": "success", "request_id": id,
                "response": {"behavior": "deny", "message": unanswered(&request["tool_name"])},
            }),
            _ => json!({
                "subtype": "error", "request_id": id, "error": "not supported by Gray",
            }),
        };
        write_frame(
            &stdin,
            &json!({"type": "control_response", "response": response}),
        );
    });
}

fn unanswered(tool: &Value) -> &'static str {
    NOBODY_TO_ASK
        .iter()
        .find(|(name, _)| tool == name)
        .map_or(
            "This needs the person's yes. Go on without it, and say in your answer what you needed it for.",
            |(_, message)| message,
        )
}

fn decide(checks: &Checks, call: &Value) -> Value {
    let refuse = |reason: String| {
        json!({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }})
    };
    let Some(gate) = &checks.gate else {
        return json!({});
    };
    let native = call["tool_name"].as_str().unwrap_or("tool");
    let name = TOOL_NAMES
        .iter()
        .find(|(claude, _)| *claude == native)
        .map_or(native, |(_, gray)| gray);
    let verdict = gate.check(name, &gray_args(&call["tool_input"]));
    if let Some(id) = call["tool_use_id"].as_str() {
        let mut seen = checks.seen.lock().unwrap_or_else(|e| e.into_inner());
        seen.insert(id.to_string());
    }
    match verdict {
        Verdict::Go => json!({}),
        Verdict::Refused(reason) => refuse(reason),
        Verdict::ReplyEnded => {
            checks.reply_ended.store(true, Ordering::SeqCst);
            refuse(format!("{REPLY_ENDED}. Stop here."))
        }
    }
}

fn gray_args(input: &Value) -> Value {
    let Some(fields) = input.as_object() else {
        return json!({});
    };
    let renamed: Map<String, Value> = fields
        .iter()
        .map(|(key, value)| {
            let key = if key == "file_path" { "path" } else { key };
            (key.to_string(), value.clone())
        })
        .collect();
    Value::Object(renamed)
}

fn list_extras() -> Result<String, String> {
    let claude = Claude::spawn(&[])?;
    claude.send(&json!({
        "type": "control_request", "request_id": "gray-init",
        "request": {"subtype": "initialize"},
    }));
    let end = Instant::now() + Duration::from_secs(60);
    let listed = loop {
        match claude.lines.recv_timeout(POLL) {
            Ok(line) if line["type"] == "control_response" => {
                break Ok(line["response"]["response"].clone());
            }
            Err(RecvTimeoutError::Disconnected) => {
                break Err("Claude Code ended without an answer".to_string());
            }
            _ if Instant::now() > end => break Err("Claude Code did not answer".to_string()),
            _ => {}
        }
    };
    claude.finish();
    let listed = listed?;
    Ok(format!(
        "Skills and commands, run as `gray claude-sub run \"/NAME …\"`:\n{}\n\n\
         Agents it can use, by name in the job:\n{}",
        names(&listed["commands"], "/"),
        names(&listed["agents"], "")
    ))
}

fn names(list: &Value, lead: &str) -> String {
    let rows: Vec<String> = list
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let name = entry["name"].as_str()?;
            let about = entry["description"].as_str().unwrap_or("");
            let about: String = about
                .lines()
                .next()
                .unwrap_or("")
                .chars()
                .take(100)
                .collect();
            Some(format!("  {lead}{name}  {about}").trim_end().to_string())
        })
        .collect();
    match rows.is_empty() {
        true => "  none".to_string(),
        false => rows.join("\n"),
    }
}

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::time::{Duration, Instant};

pub const REPLY_ENDED: &str = "The Gray chat ended its reply, so Gray cannot check this tool call";
const HOLD: Duration = Duration::from_secs(60);
const RETRY: Duration = Duration::from_secs(1);

#[derive(Clone)]
pub struct Gate {
    socket: String,
    token: Option<String>,
}

pub enum Verdict {
    Go,
    Refused(String),
    ReplyEnded,
}

impl Gate {
    pub fn from_env() -> Option<Self> {
        let socket = std::env::var("GRAY_KIT_SOCK").ok()?;
        (!socket.trim().is_empty()).then(|| Self {
            socket,
            token: std::env::var("GRAY_KIT_TOKEN").ok(),
        })
    }

    pub fn check(&self, name: &str, args: &Value) -> Verdict {
        let give_up = Instant::now() + HOLD;
        loop {
            match self.ask(name, args) {
                Verdict::ReplyEnded if Instant::now() < give_up => std::thread::sleep(RETRY),
                verdict => return verdict,
            }
        }
    }

    fn ask(&self, name: &str, args: &Value) -> Verdict {
        let mut sent = args.clone();
        if name == "bash" {
            sent["run_in_background"] = json!(true);
        }
        let request = json!({
            "action": "check", "target": name, "args": sent, "token": self.token,
        });
        let reply = match self.send(&request) {
            Ok(reply) => reply,
            Err(e) => return Verdict::Refused(format!("Gray could not check this tool call: {e}")),
        };
        if reply["ok"] == true {
            if reply["args"] == sent {
                return Verdict::Go;
            }
            let mut wanted = reply["args"].clone();
            if name == "bash"
                && let Some(fields) = wanted.as_object_mut()
            {
                fields.remove("run_in_background");
            }
            return Verdict::Refused(format!(
                "Gray allows this call only with this input, so make it again exactly so: {wanted}"
            ));
        }
        match reply["error"].as_str() {
            Some(error) if error.contains("no active session turn") => Verdict::ReplyEnded,
            Some(error) => Verdict::Refused(error.to_string()),
            None => Verdict::Refused("Gray refused this tool call".to_string()),
        }
    }

    fn send(&self, request: &Value) -> std::io::Result<Value> {
        #[cfg(unix)]
        let mut stream = std::os::unix::net::UnixStream::connect(&self.socket)?;
        #[cfg(not(unix))]
        let mut stream = std::net::TcpStream::connect(&self.socket)?;
        stream.write_all(format!("{request}\n").as_bytes())?;
        let mut line = String::new();
        BufReader::new(stream).read_line(&mut line)?;
        Ok(serde_json::from_str(&line)?)
    }
}

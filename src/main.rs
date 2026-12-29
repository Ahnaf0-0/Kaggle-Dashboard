//! trainstat: status of the review training jobs (Kaggle accounts + lab-PC queue).
//!
//!   trainstat serve   [--port 8765] [--every 120]  local dashboard on 127.0.0.1; keys from ~/.kaggle/<member>/
//!   trainstat publish [--no-push]                  lab PC: write site/data/{jobs,local}.json, commit + push
//!   trainstat check                                GitHub Actions: Kaggle states from KAGGLE_JSON_<MEMBER> secrets
//!
//! Common options: --root <project dir> (default: parent of this crate), --site <site dir>,
//! --kaggle <cli path> (default: <root>/.venv/bin/kaggle if present, else `kaggle` on PATH).
//! Read-only towards Kaggle: it never pushes, pulls or uploads kernels. Keys are never printed.

use chrono::{DateTime, Local, NaiveDateTime, SecondsFormat::Secs, TimeZone, Utc};
use regex::Regex;
use serde_json::{json, Map, Value};
use std::fs;
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use std::{env, thread};

const SLUG: &str = "skin-review-v2";
const INDEX: &str = include_str!("../site/index.html");

struct Cfg {
    root: PathBuf,
    site: PathBuf,
    kaggle: String,
}

impl Cfg {
    fn review(&self) -> PathBuf {
        self.root.join("results/review_v2")
    }
    fn runs(&self) -> PathBuf {
        self.review().join("runs")
    }
    fn logs(&self) -> PathBuf {
        self.review().join("logs")
    }
    fn data(&self) -> PathBuf {
        self.site.join("data")
    }
}

fn now_local() -> String {
    Local::now().to_rfc3339_opts(Secs, false)
}

fn arm_name(arm: &str) -> &'static str {
    match arm {
        "A" => "no_balance",
        "B" => "aug_balanced",
        "C" => "class_balanced",
        _ => "unknown",
    }
}

fn read_json(p: &Path) -> Option<Value> {
    serde_json::from_str(&fs::read_to_string(p).ok()?).ok()
}

/// Lab-PC timestamps are naive local time; give them an offset so a browser anywhere reads them right.
fn aware(v: &Value) -> Value {
    v.as_str()
        .and_then(|s| NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S").ok())
        .and_then(|n| Local.from_local_datetime(&n).single())
        .map(|d| json!(d.to_rfc3339_opts(Secs, false)))
        .unwrap_or_else(|| v.clone())
}

/// A naive timestamp written on a UTC machine (Kaggle).
fn utc(v: &Value) -> Value {
    v.as_str()
        .and_then(|s| NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S").ok())
        .map(|n| json!(Utc.from_utc_datetime(&n).to_rfc3339_opts(Secs, false)))
        .unwrap_or_else(|| v.clone())
}

fn tail_chars(s: &str, n: usize) -> String {
    let c: Vec<char> = s.chars().collect();
    c[c.len().saturating_sub(n)..].iter().collect()
}

// ---------- lab PC state ----------

/// results/review_v2/kaggle/jobs.json in the shape the page reads.
fn jobs_view(cfg: &Cfg) -> Value {
    let raw = read_json(&cfg.review().join("kaggle/jobs.json")).unwrap_or(json!({}));
    let mut out = Map::new();
    for (m, e) in raw.as_object().into_iter().flatten() {
        let run = e["run"].as_str().unwrap_or("");
        let sessions: Vec<Value> = e["sessions"]
            .as_array()
            .map(|a| a.iter().map(|s| json!({"pushed": aware(&s["pushed"]), "resume": s["resume"]})).collect())
            .unwrap_or_default();
        out.insert(
            m.clone(),
            json!({"job": e["job"], "run": run, "finished": aware(&e["finished"]),
                   "pulled": !run.is_empty() && cfg.runs().join(run).join("DONE.json").exists(),
                   "sessions": sessions}),
        );
    }
    json!({ "jobs": out })
}

/// Every epoch of a run's results.csv: epoch, seconds, train loss, val top-1/top-5, val loss.
fn epoch_rows(p: &Path) -> Vec<Value> {
    let Ok(text) = fs::read_to_string(p) else { return vec![] };
    let mut lines = text.lines();
    let Some(head) = lines.next() else { return vec![] };
    let hdr: Vec<&str> = head.split(',').map(str::trim).collect();
    let num = |r: &[&str], name: &str| {
        hdr.iter().position(|h| *h == name).and_then(|i| r.get(i)).and_then(|v| v.parse::<f64>().ok())
    };
    lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let r: Vec<&str> = l.split(',').map(str::trim).collect();
            json!({"epoch": num(&r, "epoch").map(|e| e as i64), "time_s": num(&r, "time"),
                   "train_loss": num(&r, "train/loss"), "top1": num(&r, "metrics/accuracy_top1"),
                   "top5": num(&r, "metrics/accuracy_top5"), "val_loss": num(&r, "val/loss")})
        })
        .collect()
}

/// results/review_v2/runs/*: per-epoch history and final report (DONE.json) of every run on this PC.
fn results_doc(cfg: &Cfg) -> Value {
    let mut dirs: Vec<PathBuf> = fs::read_dir(cfg.runs()).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    let mut runs = Map::new();
    for d in dirs {
        let name = d.file_name().unwrap().to_string_lossy().into_owned();
        let mut report = read_json(&d.join("DONE.json")).unwrap_or(Value::Null);
        // runs trained on Kaggle use the runner's /tmp/arm_data (args.yaml exists from epoch 1, DONE.json only at the end)
        let args = fs::read_to_string(d.join("args.yaml")).unwrap_or_default();
        let kaggle = args.contains("/tmp/arm_data") || report["data"].as_str().is_some_and(|x| x.starts_with("/tmp/arm_data"));
        if let Some(o) = report.as_object_mut() {
            // Kaggle machines stamp `finished` in UTC
            o.shift_remove("host");
            o.shift_remove("data");
            if let Some(f) = o.get("finished").cloned() {
                o.insert("finished".into(), if kaggle { utc(&f) } else { aware(&f) });
            }
        }
        runs.insert(name, json!({"where": if kaggle { "Kaggle" } else { "Lab PC" }, "report": report,
                                 "epochs": epoch_rows(&d.join("results.csv"))}));
    }
    json!({"updated": now_local(), "runs": runs})
}

fn last_row(p: &Path) -> Value {
    let Ok(text) = fs::read_to_string(p) else { return Value::Null };
    let mut lines = text.lines();
    let Some(head) = lines.next() else { return Value::Null };
    let hdr: Vec<&str> = head.split(',').map(str::trim).collect();
    let rows: Vec<Vec<&str>> =
        lines.filter(|l| !l.trim().is_empty()).map(|l| l.split(',').map(str::trim).collect()).collect();
    let Some(last) = rows.last() else { return Value::Null };
    fn col<'a>(hdr: &[&str], r: &[&'a str], name: &str) -> Option<&'a str> {
        hdr.iter().position(|h| *h == name).and_then(|i| r.get(i).copied())
    }
    let best = rows
        .iter()
        .filter_map(|r| col(&hdr, r, "metrics/accuracy_top1")?.parse::<f64>().ok())
        .fold(0.0, f64::max);
    json!({"epoch": col(&hdr, last, "epoch").and_then(|e| e.parse::<f64>().ok()).map(|e| e as i64),
           "top1": col(&hdr, last, "metrics/accuracy_top1"), "val_loss": col(&hdr, last, "val/loss"), "best_top1": best})
}

/// Progress of the epoch in flight, from the end of the Ultralytics progress-bar log.
fn live(p: &Path) -> Option<Value> {
    let mut f = fs::File::open(p).ok()?;
    let meta = f.metadata().ok()?;
    f.seek(SeekFrom::Start(meta.len().saturating_sub(4000))).ok()?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).ok()?;
    let tail = String::from_utf8_lossy(&buf);
    let has_count = Regex::new(r"\d+/\d+").unwrap();
    let seg = Regex::new(r"[\r\n]|\x1b\[K").unwrap().split(&tail).filter(|s| has_count.is_match(s)).last()?.to_string();
    let epoch = Regex::new(r"^\s*(\d+)/(\d+)").unwrap().captures(&seg).map(|c| json!([&c[1], &c[2]]));
    let batch = Regex::new(r"(\d+)/(\d+)\s+[\d.]+\S*/it|(\d+)/(\d+)\s+[\d.]+it/s")
        .unwrap()
        .captures(&seg)
        .map(|c| json!(c.iter().skip(1).flatten().map(|m| m.as_str()).take(2).collect::<Vec<_>>()));
    let eta = Regex::new(r"<([\d:]+)").unwrap().captures(&seg).map(|c| c[1].to_string());
    let updated: DateTime<Local> = meta.modified().ok()?.into();
    Some(json!({"epoch": epoch, "batch": batch, "eta_epoch": eta, "updated": updated.to_rfc3339_opts(Secs, false)}))
}

/// Distinct command lines of running `python -m src.train ...` processes (DataLoader workers share one).
fn trainers() -> Vec<String> {
    let mut out: Vec<String> = fs::read_dir("/proc")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| fs::read(e.path().join("cmdline")).ok())
        .map(|c| String::from_utf8_lossy(&c).replace('\0', " ").trim().to_string())
        .filter(|c| c.contains("src.train"))
        .collect();
    out.sort();
    out.dedup();
    out
}

fn local(cfg: &Cfg) -> Value {
    let logs = cfg.logs();
    let train_log = Regex::new(r"^[A-Z]_s\d+\.log$").unwrap();
    let mut files: Vec<(std::time::SystemTime, String, PathBuf)> = fs::read_dir(&logs)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| (e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), e.file_name().to_string_lossy().into_owned(), e.path()))
        .collect();
    files.sort();
    // queues: every *.pid whose process is alive
    let queues: Vec<String> = files
        .iter()
        .filter(|(_, n, _)| n.ends_with(".pid"))
        .filter_map(|(_, n, p)| {
            let pid = fs::read_to_string(p).ok()?.trim().to_string();
            (!pid.is_empty() && Path::new(&format!("/proc/{pid}")).exists()).then(|| format!("{n} ({pid})"))
        })
        .collect();
    // queue logs: end of every non-training .log, oldest file first
    let mut log = Vec::new();
    let mut starts = Vec::new();
    for (_, n, p) in files.iter().filter(|(_, n, _)| n.ends_with(".log") && !train_log.is_match(n)) {
        let text = fs::read_to_string(p).unwrap_or_default();
        let lines: Vec<&str> = text.lines().collect();
        starts.extend(lines.iter().map(|l| l.to_string()));
        log.push(format!("── {n}"));
        log.extend(lines[lines.len().saturating_sub(6)..].iter().map(|l| l.to_string()));
    }
    // current run: a running trainer's --arm/--seed, else the last "start arm=X seed=N" line
    let tr = trainers();
    let arg = Regex::new(r"--arm\s+(\w)\s+--seed\s+(\d+)").unwrap();
    let start = Regex::new(r"start arm=(\w) seed=(\d+)").unwrap();
    let pick = tr
        .iter()
        .find_map(|c| arg.captures(c))
        .or_else(|| starts.iter().rev().find_map(|l| start.captures(l)))
        .map(|c| (c[1].to_string(), c[2].to_string()));
    let current = pick.map(|(arm, seed)| {
        let run = format!("{arm}_{}_s{seed}", arm_name(&arm));
        let rd = cfg.runs().join(&run);
        let mut cur = json!({"run": run, "done": rd.join("DONE.json").exists(), "csv": last_row(&rd.join("results.csv"))});
        if let Some(l) = live(&logs.join(format!("{arm}_s{seed}.log"))) {
            cur["live"] = l;
        }
        cur
    });
    json!({"training": tr, "queues": queues, "queue_alive": !queues.is_empty(), "log": log, "current": current})
}

fn local_doc(cfg: &Cfg) -> Value {
    json!({"updated": now_local(), "local": local(cfg)})
}

// ---------- Kaggle ----------

fn run_timeout(mut cmd: Command, secs: u64) -> io::Result<Output> {
    let mut child = cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    // drain both pipes while waiting, or a large output (kernel logs) blocks the child forever
    let drain = |r: Option<Box<dyn Read + Send>>| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut r) = r {
                let _ = r.read_to_end(&mut buf);
            }
            buf
        })
    };
    let out = drain(child.stdout.take().map(|r| Box::new(r) as Box<dyn Read + Send>));
    let err = drain(child.stderr.take().map(|r| Box::new(r) as Box<dyn Read + Send>));
    let t0 = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if t0.elapsed().as_secs() > secs {
            let _ = child.kill();
            let _ = child.wait();
            return Err(io::Error::new(io::ErrorKind::TimedOut, "timed out"));
        }
        thread::sleep(Duration::from_millis(200));
    };
    Ok(Output { status, stdout: out.join().unwrap_or_default(), stderr: err.join().unwrap_or_default() })
}

/// State of <user>/skin-review-v2, using the kaggle.json in `config_dir`.
fn kernel_state(kaggle: &str, config_dir: &Path) -> Value {
    let user = read_json(&config_dir.join("kaggle.json"))
        .and_then(|j| j["username"].as_str().map(String::from))
        .unwrap_or_default();
    if user.is_empty() {
        return json!({"state": "unknown", "raw": "no username in kaggle.json"});
    }
    let mut cmd = Command::new(kaggle);
    cmd.args(["kernels", "status", &format!("{user}/{SLUG}")]).env("KAGGLE_CONFIG_DIR", config_dir);
    match run_timeout(cmd, 120) {
        Err(e) => json!({"state": "unknown", "raw": format!("kaggle cli: {e}")}),
        Ok(o) => {
            let text = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
                .replace(&user, "<user>");
            // e.g. `<user>/skin-review-v2 has status "KernelWorkerStatus.RUNNING"`; anything else is shown as-is
            match Regex::new(r#"has status "(?:\w+\.)?(\w+)""#).unwrap().captures(&text) {
                Some(c) => {
                    let state = c[1].to_lowercase();
                    let mut v = json!({"state": state, "raw": ""});
                    if state == "complete" || state == "error" {
                        v["session"] = session_from_logs(kaggle, config_dir, &user);
                    }
                    v
                }
                None => json!({"state": "unknown", "raw": tail_chars(text.trim(), 200)}),
            }
        }
    }
}

/// Summary of a finished Kaggle session from `kaggle kernels logs` (only available once a session ends).
fn session_from_logs(kaggle: &str, config_dir: &Path, user: &str) -> Value {
    let mut cmd = Command::new(kaggle);
    cmd.args(["kernels", "logs", &format!("{user}/{SLUG}")]).env("KAGGLE_CONFIG_DIR", config_dir);
    let Ok(o) = run_timeout(cmd, 180) else { return Value::Null };
    let out = String::from_utf8_lossy(&o.stdout);
    let Some(start) = out.find('[') else { return Value::Null };
    let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&out[start..]) else { return Value::Null };
    let text: String = items.iter().filter_map(|i| i["data"].as_str()).collect::<String>().replace(user, "<user>");
    let last_f = |key: &str| {
        Regex::new(&format!(r#""{key}": ([\d.]+)"#)).unwrap().captures_iter(&text).last().and_then(|c| c[1].parse::<f64>().ok())
    };
    // runner's final line: {"run": ..., "done": ..., "epochs_logged": N}
    let status = Regex::new(r#"\{"run": "[^"]*", "rc": .*?"epochs_logged": \d+\}"#)
        .unwrap()
        .find_iter(&text)
        .last()
        .and_then(|m| serde_json::from_str::<Value>(m.as_str()).ok());
    let has_count = Regex::new(r"^\s*\d+/\d+\s").unwrap();
    let epoch = Regex::new(r"[\r\n]|\x1b\[K")
        .unwrap()
        .split(&text)
        .filter(|s| has_count.is_match(s))
        .last()
        .and_then(|s| Regex::new(r"^\s*(\d+)/(\d+)").unwrap().captures(s).map(|c| format!("{}/{}", &c[1], &c[2])));
    let tail: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    // the runner prints DONE.json; Ultralytics prints `all <top1> <top5>` after every epoch's validation
    let report = Regex::new(r#"(?s)\{\s*"run": "[^"]*",\s*"arm":.*?"test_accuracy": [\d.eE+-]+\s*\}"#)
        .unwrap()
        .find_iter(&text)
        .last()
        .and_then(|m| serde_json::from_str::<Value>(m.as_str()).ok())
        .map(|mut r| {
            if let Some(o) = r.as_object_mut() {
                o.shift_remove("host");
                o.shift_remove("data");
                if let Some(f) = o.get("finished").cloned() {
                    o.insert("finished".into(), utc(&f)); // Kaggle machines run in UTC
                }
            }
            r
        });
    let mut epochs: Vec<Value> = Regex::new(r"(?m)^\s*all\s+([\d.]+)\s+([\d.]+)\s*$")
        .unwrap()
        .captures_iter(&text)
        .enumerate()
        .map(|(i, c)| json!({"epoch": i + 1, "top1": c[1].parse::<f64>().ok(), "top5": c[2].parse::<f64>().ok()}))
        .collect();
    // the last `all` line can be the final best.pt validation, not an epoch
    if let Some(n) = status.as_ref().and_then(|s| s["epochs_logged"].as_u64()) {
        epochs.truncate(n as usize);
    }
    json!({"status": status, "report": report, "epochs": epochs, "last_epoch": epoch, "val_accuracy": last_f("val_accuracy"),
           "test_accuracy": last_f("test_accuracy"),
           "tail": if status.is_none() { tail_chars(&tail[tail.len().saturating_sub(3)..].join(" | "), 300) } else { String::new() }})
}

/// Latest per-epoch progress each Kaggle runner posted to ntfy.sh/<topic> (ntfy keeps 12 h), keyed by member.
fn ntfy_live(topic: &str) -> Value {
    if topic.is_empty() {
        return json!({});
    }
    let mut cmd = Command::new("curl");
    cmd.args(["-sf", "--max-time", "30", &format!("https://ntfy.sh/{topic}/json?poll=1&since=12h")]);
    let Ok(o) = run_timeout(cmd, 40) else { return json!({}) };
    let mut out = Map::new();
    for line in String::from_utf8_lossy(&o.stdout).lines() {
        let Ok(ev) = serde_json::from_str::<Value>(line) else { continue };
        if ev["event"] != "message" {
            continue;
        }
        let Some(Ok(mut msg)) = ev["message"].as_str().map(serde_json::from_str::<Value>) else { continue };
        let Some(member) = msg["member"].as_str().map(String::from) else { continue };
        if let Some(t) = ev["time"].as_i64().and_then(|t| DateTime::<Utc>::from_timestamp(t, 0)) {
            msg["at"] = json!(t.to_rfc3339_opts(Secs, false));
        }
        let hist: Vec<Value> = out
            .get(&member)
            .filter(|prev| prev["run"] == msg["run"])
            .and_then(|prev| prev["history"].as_array().cloned())
            .unwrap_or_default();
        let mut hist: Vec<Value> = hist.into_iter().filter(|h| h["epoch"] != msg["epoch"]).collect();
        if msg["event"] == "epoch" && msg["epoch"].as_i64().unwrap_or(0) > 0 {
            hist.push(json!({"epoch": msg["epoch"], "top1": msg["top1"], "val_loss": msg["val_loss"],
                             "epoch_min": msg["epoch_min"], "at": msg["at"]}));
        }
        msg["history"] = json!(hist);
        out.insert(member, msg); // messages come oldest first, so the last one wins
    }
    Value::Object(out)
}

fn ntfy_topic(cfg: &Cfg) -> String {
    env::var("NTFY_TOPIC").ok().filter(|t| !t.trim().is_empty()).unwrap_or_else(|| {
        fs::read_to_string(cfg.review().join("kaggle/ntfy_topic.txt")).unwrap_or_default()
    }).trim().to_string()
}

/// Check every member in parallel; `state_of` returns one member's state.
fn check_all(members: Vec<String>, state_of: impl Fn(&str) -> Value + Sync) -> Value {
    let results: Vec<(String, Value)> = thread::scope(|s| {
        let hs: Vec<_> = members.iter().map(|m| (m.clone(), s.spawn(|| state_of(m)))).collect();
        hs.into_iter().map(|(m, h)| (m, h.join().unwrap_or(json!({"state": "unknown"})))).collect()
    });
    json!({"checked": Utc::now().to_rfc3339_opts(Secs, false), "members": Map::from_iter(results)})
}

fn members(jobs: &Value) -> Vec<String> {
    jobs["jobs"].as_object().map(|o| o.keys().cloned().collect()).unwrap_or_default()
}

// ---------- commands ----------

fn serve(cfg: Arc<Cfg>, port: u16, every: u64) {
    let kaggle_state: Arc<Mutex<Option<Value>>> = Arc::default();
    {
        let (cfg, st) = (cfg.clone(), kaggle_state.clone());
        thread::spawn(move || loop {
            let home = PathBuf::from(env::var("KAGGLE_ACCOUNTS").unwrap_or_else(|_| {
                format!("{}/.kaggle", env::var("HOME").unwrap_or_default())
            }));
            let mut v = check_all(members(&jobs_view(&cfg)), |m| kernel_state(&cfg.kaggle, &home.join(m)));
            v["live"] = ntfy_live(&ntfy_topic(&cfg));
            *st.lock().unwrap() = Some(v);
            thread::sleep(Duration::from_secs(every));
        });
    }
    let server = tiny_http::Server::http(("127.0.0.1", port)).expect("cannot bind port");
    println!("dashboard on http://127.0.0.1:{port}  (Kaggle polled every {every}s)");
    for req in server.incoming_requests() {
        let path = req.url().split('?').next().unwrap_or("/").to_string();
        let (body, ctype, code) = match path.as_str() {
            "/" | "/index.html" => (INDEX.to_string(), "text/html; charset=utf-8", 200),
            "/data/jobs.json" => (jobs_view(&cfg).to_string(), "application/json", 200),
            "/data/local.json" => (local_doc(&cfg).to_string(), "application/json", 200),
            "/data/results.json" => (results_doc(&cfg).to_string(), "application/json", 200),
            "/data/kaggle.json" => match kaggle_state.lock().unwrap().clone() {
                Some(v) => (v.to_string(), "application/json", 200),
                None => ("{}".into(), "application/json", 404), // not polled yet
            },
            _ => ("not found".into(), "text/plain", 404),
        };
        let resp = tiny_http::Response::from_string(body)
            .with_status_code(code)
            .with_header(tiny_http::Header::from_bytes(&b"Content-Type"[..], ctype.as_bytes()).unwrap())
            .with_header(tiny_http::Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..]).unwrap());
        let _ = req.respond(resp);
    }
}

fn write_json(p: &Path, v: &Value) {
    fs::create_dir_all(p.parent().unwrap()).expect("cannot create data dir");
    fs::write(p, serde_json::to_string_pretty(v).unwrap()).expect("cannot write json");
}

fn publish(cfg: &Cfg, push: bool) {
    write_json(&cfg.data().join("jobs.json"), &jobs_view(cfg));
    write_json(&cfg.data().join("local.json"), &local_doc(cfg));
    write_json(&cfg.data().join("results.json"), &results_doc(cfg));
    if !push {
        println!("wrote {}; not pushed", cfg.data().display());
        return;
    }
    let git = |args: &[&str]| Command::new("git").arg("-C").arg(&cfg.site.parent().unwrap()).args(args).output();
    let _ = git(&["add", "site/data/jobs.json", "site/data/local.json", "site/data/results.json"]);
    if git(&["diff", "--cached", "--quiet"]).map(|o| o.status.success()).unwrap_or(false) {
        println!("nothing changed");
        return;
    }
    let msg = format!("status {}", Local::now().format("%F %H:%M"));
    let _ = git(&["commit", "-q", "-m", &msg]);
    match git(&["push", "-q"]) {
        Ok(o) if o.status.success() => println!("pushed"),
        Ok(o) => println!("push failed: {}", tail_chars(String::from_utf8_lossy(&o.stderr).trim(), 300)),
        Err(e) => println!("push failed: {e}"),
    }
}

/// GitHub Actions: secrets KAGGLE_JSON_<MEMBER> hold each member's kaggle.json text.
fn check(cfg: &Cfg) {
    let jobs = read_json(&cfg.data().join("jobs.json")).expect("site/data/jobs.json missing");
    let mut v = check_all(members(&jobs), |m| {
        let var = format!("KAGGLE_JSON_{}", m.to_uppercase());
        let cred = env::var(&var).unwrap_or_default();
        if cred.trim().is_empty() {
            return json!({"state": "no secret", "raw": format!("secret {var} is not set")});
        }
        let dir = env::temp_dir().join(format!("trainstat-{}-{m}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let file = dir.join("kaggle.json");
        let ok = fs::write(&file, cred.trim()).and_then(|_| fs::set_permissions(&file, fs::Permissions::from_mode(0o600)));
        let st = match ok {
            Ok(_) => kernel_state(&cfg.kaggle, &dir),
            Err(e) => json!({"state": "unknown", "raw": format!("temp file: {e}")}),
        };
        let _ = fs::remove_dir_all(&dir);
        st
    });
    v["live"] = ntfy_live(&ntfy_topic(cfg));
    write_json(&cfg.data().join("kaggle.json"), &v);
    let summary: Vec<String> = v["members"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(m, s)| format!("{m}: {}", s["state"].as_str().unwrap_or("?")))
        .collect();
    println!("{}", summary.join(", "));
}

fn opt(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = opt(&args, "--root").map(PathBuf::from).unwrap_or_else(|| crate_dir.parent().unwrap().to_path_buf());
    let site = opt(&args, "--site").map(PathBuf::from).unwrap_or_else(|| crate_dir.join("site"));
    let venv_kaggle = root.join(".venv/bin/kaggle");
    let kaggle = opt(&args, "--kaggle").unwrap_or_else(|| {
        if venv_kaggle.exists() { venv_kaggle.display().to_string() } else { "kaggle".into() }
    });
    let cfg = Cfg { root, site, kaggle };
    match args.first().map(String::as_str) {
        Some("serve") => serve(
            Arc::new(cfg),
            opt(&args, "--port").and_then(|p| p.parse().ok()).unwrap_or(8765),
            opt(&args, "--every").and_then(|p| p.parse().ok()).unwrap_or(120),
        ),
        Some("publish") => publish(&cfg, !args.iter().any(|a| a == "--no-push")),
        Some("check") => check(&cfg),
        _ => {
            eprintln!("usage: trainstat serve [--port N] [--every S] | publish [--no-push] | check   [--root DIR] [--site DIR] [--kaggle CLI]");
            std::process::exit(2);
        }
    }
}

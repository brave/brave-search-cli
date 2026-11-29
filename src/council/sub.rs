//! The sub-commands, each a word in the subject's position with no nested clap grammar. Most
//! only read; `set-key`, `useful-yes` and `useful-no` write, and only `prune` deletes: run
//! directories under the state root and expired cached model lists, with `--dry-run` honored.

use std::io::Write;

use super::resolve::{panel_slugs, rate_of, routes, state_dir};
use super::wire::env_of;
use super::{CouncilArgs, cfg, output, task, util, wire};
use crate::query::build_json_body;

/// Whether this invocation wants machine output; `--format` defaults to `json`.
fn machine(a: &CouncilArgs) -> bool {
    a.format != "text"
}

/// Runs the sub-command `what`, a word of `mod.rs::RESERVED`. `brave_key` is the Brave Search
/// API key `main.rs` resolved.
pub fn dispatch(what: &str, a: &CouncilArgs, brave_key: &str) -> Result<i32, String> {
    match what {
        "tasks" => tasks(a),
        "ls" => ls(a),
        "prune" => prune(a),
        "status" => status(a),
        "findings" => findings(a),
        "useful-yes" => score(a, true),
        "useful-no" => score(a, false),
        // Reserved so that it is refused with this message.
        "useful" => Err(
            "run `bx council useful-yes` or `bx council useful-no`. Each scores the newest \
             run, or the run you name after it or with --out"
                .into(),
        ),
        "set-key" => set_key(a),
        "doctor" => doctor(a, brave_key),
        // An error, because under `panic = "abort"` a panic has no exit code.
        _ => Err(format!("'{what}' has no handler; this is a bug in bx")),
    }
}

/// Lists the tasks, built-in and on disk, and how to write one.
fn tasks(a: &CouncilArgs) -> Result<i32, String> {
    let c = cfg::load(None)?;
    let default = cfg::default_task(&c);
    let on_disk = task::on_disk_rows()?;
    // Built-ins in `BUILTINS` order, then task files; a file replaces the built-in of its name.
    let rows: Vec<(&str, &str, &str)> = task::BUILTINS
        .iter()
        .filter(|(n, _, _)| !on_disk.iter().any(|(d, _)| d == n))
        .map(|(n, d, _)| (*n, *d, "builtin"))
        .chain(
            on_disk
                .iter()
                .map(|(n, d)| (n.as_str(), d.as_str(), "on-disk")),
        )
        .collect();
    let dir = task::dir();
    if machine(a) {
        say!(
            "{}",
            serde_json::json!({
                "default": util::sanitize(default),
                "dir": dir.as_ref().map(|d| util::sanitize(&d.display().to_string())),
                "frontmatter": task::FRONTMATTER,
                // Sanitized before serializing, since an invalid file's error echoes its raw text.
                "tasks": rows.iter().map(|(n, d, src)| serde_json::json!({
                    "name": n, "description": util::sanitize(d), "source": src,
                })).collect::<Vec<_>>(),
            })
        );
        return Ok(0);
    }
    let w = rows.iter().map(|(n, _, _)| n.len()).max().unwrap_or(0);
    for (name, what, source) in &rows {
        let mark = if *name == default { '\u{2605}' } else { ' ' };
        let what: &str = if what.is_empty() { source } else { what };
        say!("{mark} {name:w$}  {what}");
    }
    say!(
        "\n  To add a task, put a .md file in {}\n  \
         --task takes the file name without .md. `{{doc}}` marks where the subject goes; \
         without it the subject is appended.\n  \
         Optional `---` frontmatter keys: {}\n  \
         Start the opening `---` at column 1 of line 1, as in this example:\n\n{}",
        dir.map_or_else(
            || "(no config directory on this platform)".to_string(),
            |d| d.display().to_string()
        ),
        task::FRONTMATTER.join(", "),
        task::EXAMPLE
    );
    Ok(0)
}

/// Lists the newest runs with their state and verdict.
fn ls(a: &CouncilArgs) -> Result<i32, String> {
    let root = state_dir()?;
    let runs = run_ids(&root);
    // An unreadable file means no verdicts. Only the last `MAX_HISTORY` bytes are read.
    let verdicts =
        util::read_tail(&root.join(output::SCORES), output::MAX_HISTORY).unwrap_or_default();
    let verdicts = output::scores(&verdicts.text);
    // One `run_state` per row, so a row's fields describe one moment.
    let rows: Vec<(&String, std::path::PathBuf, RunState)> = runs
        .iter()
        .rev()
        .take(LS_LIMIT)
        .map(|r| {
            let dir = root.join(r);
            let state = run_state(&dir);
            (r, dir, state)
        })
        .collect();
    if machine(a) {
        say!(
            "{}",
            serde_json::json!({
                "root": util::sanitize(&root.display().to_string()),
                "total": runs.len(),
                "shown": rows.len(),
                // `build_json_body` drops a `None`: `useful` is absent until judged.
                // `done`/`total` are `null` when the run published no count.
                "runs": rows.iter().enumerate().map(|(n, (r, dir, st))| build_json_body(&[
                    ("run", Some(r.as_str().into())),
                    // Sanitized before serializing, since `serde_json` escapes an ESC into text
                    // that `say!` does not strip and a JSON reader decodes back.
                    ("dir", Some(util::sanitize(&dir.display().to_string()).into())),
                    ("prompt_sha", Some(subject_sha(dir).into())),
                    ("phase", Some(st.phase.into())),
                    ("done", Some(serde_json::json!(st.done))),
                    ("total", Some(serde_json::json!(st.total))),
                    ("useful", verdicts.get(dir.display().to_string().as_str()).map(|u| (*u).into())),
                    ("latest", Some((n == 0).into())),
                ])).collect::<Vec<_>>(),
            })
        );
        return Ok(0);
    }
    if rows.is_empty() {
        say!("no runs yet under {}", root.display());
    }
    for (n, (r, dir, st)) in rows.iter().enumerate() {
        // The id and the path come first, since `status` takes either.
        say!(
            "{}\t{}\t{}\t{}{}{}",
            r,
            dir.display(),
            subject_sha(dir),
            st.rendered(),
            match verdicts.get(dir.display().to_string().as_str()) {
                Some(true) => " · useful",
                Some(false) => " · not useful",
                None => "",
            },
            if n == 0 { " · latest" } else { "" }
        );
    }
    if runs.len() > rows.len() {
        say!(
            "{1} of {2} shown, newest first; {0} more are older",
            runs.len() - rows.len(),
            rows.len(),
            runs.len()
        );
    }
    Ok(0)
}

/// One run's state: the named run, else the newest.
fn status(a: &CouncilArgs) -> Result<i32, String> {
    let dir = target(a)?;
    // A run writes `status.json` before its first request: without one this is not a run.
    let file = dir.join("status.json");
    util::read_artifact(&file, util::MAX_LOCAL_FILE)
        .map_err(|e| format!("{}: {e}", file.display()))?;
    let st = run_state(&dir);
    if !machine(a) {
        say!("{}\t{}", st.rendered(), dir.display());
    } else {
        say!(
            "{}",
            serde_json::json!({
                // Names the run, because the newest run can change between two polls.
                "run": dir.file_name().map(|n| util::sanitize(&n.to_string_lossy())),
                "dir": util::sanitize(&dir.display().to_string()),
                "phase": st.phase, "done": st.done, "total": st.total,
            })
        );
    }
    Ok(0)
}

/// Splits each member's reply into its `## ` sections, so one section can be read across the panel.
/// It only extracts. Grouping or ranking findings would need a model request, and this command is
/// free. A section is keyed by its heading as the model wrote it, and models reword headings.
fn findings(a: &CouncilArgs) -> Result<i32, String> {
    let dir = target(a)?;
    // A run writes the manifest last, so a killed run has none and its reply files are read
    // directly. An unreadable or malformed manifest is an error.
    let path = dir.join("manifest.json");
    let man: Option<serde_json::Value> = match util::read_artifact(&path, util::MAX_LOCAL_FILE) {
        Ok(s) => Some(
            crate::query::parse_json(s.as_bytes())
                .map_err(|e| format!("{}: {e}", path.display()))?,
        ),
        // Only "not there" is absent; any other error may hide an intact manifest.
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            None
        }
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let state = man.as_ref().map_or_else(|| run_state(&dir), finished_state);
    let members: Vec<serde_json::Value> = match &man {
        Some(man) => man["members"]
            .as_array()
            .ok_or_else(|| format!("{}: `members` is not a list", path.display()))?
            .iter()
            // Rows may repeat a file and each is read, so they are bounded like `member_files`.
            .take(super::run::MAX_PANEL)
            .map(|m| {
                // Only the file name is used, and only one `reply_named` accepts: a planted
                // manifest could name any path, or the run's transcript.
                let name = m["file"]
                    .as_str()
                    .and_then(|f| std::path::Path::new(f).file_name()?.to_str())
                    .filter(|f| reply_named(f))
                    .map(|f| dir.join(f));
                member_row(name.as_deref(), m)
            })
            .collect(),
        // Without a manifest the reply files are read in member order. `model` is left absent:
        // the file name went through `slugify`, which is lossy, and the header is free text.
        None => member_files(&dir)
            .iter()
            .map(|p| member_row(Some(p), &serde_json::Value::Null))
            .collect(),
    };
    if man.is_none() && members.is_empty() {
        return Err(format!(
            "{} holds no manifest.json and no replies for findings to read",
            dir.display()
        ));
    }
    if !machine(a) {
        if man.is_none() {
            say!("{} (no manifest; members named by file)", state.rendered());
        }
        // Text output lists headings and sizes; the text is in the reply files. A tab or newline
        // in a manifest field is replaced, since it would add a column or a row.
        let flat = |v: &serde_json::Value| str_of(v).replace(['\n', '\t'], " ");
        for m in &members {
            let who = if m["model"].is_null() {
                &m["file"]
            } else {
                &m["model"]
            };
            say!("{}\t{}", flat(who), flat(&m["status"]));
            for s in m["sections"].as_array().unwrap_or(&Vec::new()) {
                let head = str_of(&s["heading"]);
                say!(
                    "  {:<48} {} chars",
                    if head.is_empty() { "(preamble)" } else { head },
                    str_of(&s["text"]).chars().count()
                );
            }
        }
        return Ok(0);
    }
    say!(
        "{}",
        serde_json::json!({
            "schema": 1,
            "run": dir.file_name().map(|n| util::sanitize(&n.to_string_lossy())),
            "dir": util::sanitize(&dir.display().to_string()),
            // Sanitized before serializing, like every field read from the run.
            "task": man.as_ref().and_then(|m| m["task"].as_str()).map(util::sanitize),
            // Says whether absent names mean a killed run.
            "phase": state.phase,
            "members": members,
        })
    );
    Ok(0)
}

/// One row of `members`: the reply's path and sections, plus what `m` (the manifest row, or `Null`)
/// says about who wrote it. Every string is sanitized. A field the manifest omits or a file that
/// cannot be read is absent, not null; `partial` is present (`true`) only for a draft.
fn member_row(path: Option<&std::path::Path>, m: &serde_json::Value) -> serde_json::Value {
    // The path is kept only for a regular file (`lstat`). `read_artifact` checks the same on the
    // handle it opens. A reply too large to read keeps its path.
    let path = path.filter(|p| std::fs::symlink_metadata(p).is_ok_and(|m| m.is_file()));
    let body = path.and_then(|p| util::read_artifact(p, util::MAX_LOCAL_FILE).ok());
    build_json_body(&[
        // From the manifest. The file's `<!-- … -->` header is free text.
        (
            "model",
            m["model"].as_str().map(|v| util::sanitize(v).into()),
        ),
        (
            "status",
            m["status"].as_str().map(|v| util::sanitize(v).into()),
        ),
        (
            "reason",
            m["reason"].as_str().map(|v| util::sanitize(v).into()),
        ),
        (
            "file",
            path.map(|p| util::sanitize(&p.display().to_string()).into()),
        ),
        (
            "partial",
            // A `.md` is a draft too while its first line is the `DRAFT` header.
            path.filter(|p| is_partial(p) || body.as_deref().is_some_and(super::output::is_draft))
                .map(|_| true.into()),
        ),
        (
            "sections",
            body.as_deref()
                .map(|b| sections(b, !path.is_some_and(is_partial)).into()),
        ),
    ])
}

/// Whether `p` is a member's `.md.partial`, the draft a run writes beside `{idx:02}-{slug}.md`.
fn is_partial(p: &std::path::Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with(".md.partial"))
}

/// Whether a name starts with a member's `NN-` prefix, in bytes: a file name need not be UTF-8.
fn seat_named(n: &[u8]) -> bool {
    matches!(n, [d1, d2, b'-', ..] if d1.is_ascii_digit() && d2.is_ascii_digit())
}

/// Whether a name is one `run.rs` gives a reply: `NN-*.md` or `NN-*.md.partial`, in `slugify`'s
/// alphabet. A run writes no other reply name, and another could add a row to the text output or
/// be published in a form `sanitize` altered.
fn reply_named(n: &str) -> bool {
    seat_named(n.as_bytes())
        && (n.ends_with(".md") || n.ends_with(".md.partial"))
        && n.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Whether a run directory holds a billed reply. `prune` keeps an unfinished run that does. A
/// directory that cannot be read counts as holding one.
fn holds_reply(dir: &std::path::Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return true;
    };
    entries.into_iter().any(|e| {
        e.map_or(true, |e| {
            paid_entry(e.file_type(), e.file_name().as_encoded_bytes())
        })
    })
}

/// True for any regular file with the `NN-` prefix, which includes a temp file `write_private`
/// kept, and for an entry whose type cannot be read. `member_files` is stricter.
fn paid_entry(kind: std::io::Result<std::fs::FileType>, name: &[u8]) -> bool {
    kind.map_or(true, |t| t.is_file() && seat_named(name))
}

/// The reply files of a run that has no manifest: one per member, in member order (the `NN-`
/// prefix sorts them), drafts included. Stricter than [`holds_reply`], and used only to read.
fn member_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut found: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        // `DirEntry::file_type` is `lstat`, so this keeps regular files only.
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(reply_named)
        })
        .collect();
    found.sort();
    // One file per member: a `.md.partial` beside its `.md` is dropped. This comes before the
    // truncation, so a draft cannot take a finished reply's place within the bound.
    let finished: std::collections::HashSet<std::path::PathBuf> =
        found.iter().filter(|p| !is_partial(p)).cloned().collect();
    // `X.md.partial` less its extension is `X.md`, as `run.rs` names them.
    found.retain(|p| !is_partial(p) || !finished.contains(&p.with_extension("")));
    // No run has more members than a panel may hold.
    found.truncate(super::run::MAX_PANEL);
    found
}

fn str_of(v: &serde_json::Value) -> &str {
    v.as_str().unwrap_or_default()
}

/// Every `## ` section of one reply, in order; a finished reply's `<!-- model -->` header and an
/// empty preamble are dropped. A non-empty preamble is a section named `""` (it can carry a
/// caveat), and duplicate headings stay separate entries.
fn sections(body: &str, headed: bool) -> Vec<serde_json::Value> {
    // bx writes the header. A `.md.partial` has none, so a comment opening one is the model's.
    let body = body
        .strip_prefix("<!--")
        .filter(|_| headed)
        .and_then(|r| r.split_once("-->"))
        .map_or(body, |(_, rest)| rest);
    // The open section is held in `head` and `text`; `last_mut` would need an `expect`.
    let mut out: Vec<(String, String)> = Vec::new();
    let (mut head, mut text) = (String::new(), String::new());
    // A `## ` line inside a code fence is code. `gate`'s delivery check uses the same `Fence`.
    let mut fence = super::gate::Fence::default();
    for line in body.lines() {
        match fence.heading(line) {
            Some(next) => {
                out.push((std::mem::take(&mut head), std::mem::take(&mut text)));
                head = next.trim().to_string();
            }
            None => {
                text.push_str(line);
                text.push('\n');
            }
        }
    }
    out.push((head, text));
    out.into_iter()
        .filter(|(head, text)| !head.is_empty() || !text.trim().is_empty())
        .map(|(head, text)| {
            // Sanitized before serializing. Leading blank lines are dropped; the first line's
            // indentation stays, as it may be code.
            let t = text.trim_end();
            let lead = t.len() - t.trim_start().len();
            let t = &t[t[..lead].rfind('\n').map_or(0, |i| i + 1)..];
            serde_json::json!({"heading": util::sanitize(&head), "text": util::sanitize(t)})
        })
        .collect()
}

/// Records whether a run was useful, in `scores.jsonl` (`history.jsonl` has one line per member).
/// It needs a readable `status.json`, as `status` does, so a killed run can be scored. A running
/// one is refused. Readers take the latest verdict for a run.
fn score(a: &CouncilArgs, useful: bool) -> Result<i32, String> {
    let dir = target(a)?;
    if !std::fs::symlink_metadata(&dir).is_ok_and(|m| m.is_dir()) {
        return Err(format!("{} is not a run directory", dir.display()));
    }
    let status = dir.join("status.json");
    util::read_artifact(&status, util::MAX_LOCAL_FILE)
        .map_err(|e| format!("{}: {e}", status.display()))?;
    let st = run_state(&dir);
    if st.phase == "running" {
        return Err(format!(
            "{} is still running; score it once it has finished",
            dir.display()
        ));
    }
    // Both are recorded, as under `--out` the directory name need not be a run id. `ls` looks a
    // verdict up by `root.join(id)`, so a run under the state root is recorded as that path,
    // however it was spelled (`..`, a linked root). Any other directory is made absolute.
    let root = state_dir()?;
    let in_root = std::fs::canonicalize(&dir).ok().and_then(|real| {
        let id = real.file_name()?.to_str().filter(|n| util::is_run_id(n))?;
        (real.parent() == std::fs::canonicalize(&root).ok().as_deref()).then(|| root.join(id))
    });
    let dir = in_root.unwrap_or_else(|| {
        std::path::absolute(&dir)
            .unwrap_or(dir)
            .components()
            .collect()
    });
    let run = dir
        .file_name()
        .map_or_else(String::new, |n| util::sanitize(&n.to_string_lossy()));
    let line = serde_json::json!({
        "schema": 1, "ts": util::iso8601_now(), "run": run,
        "dir": dir.display().to_string(), "useful": useful,
    });
    // The printed copy is sanitized. The record keeps the raw path, which `ls` matches.
    let mut shown = line.clone();
    shown["dir"] = util::sanitize(&dir.display().to_string()).into();
    shown["dry_run"] = a.dry_run.into();
    if !a.dry_run {
        let path = root.join(output::SCORES);
        super::run::make_private_dir(&root).map_err(|e| format!("{}: {e}", root.display()))?;
        let mut f =
            super::run::open_append(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        // After a last line with no newline, this record would join it and neither would parse.
        let heal = if super::run::ends_mid_line(&mut f) {
            "\n"
        } else {
            ""
        };
        // One `write_all`, newline included: `O_APPEND` is atomic per call, so two could
        // interleave.
        f.write_all(format!("{heal}{line}\n").as_bytes())
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    if machine(a) {
        say!("{shown}");
    } else {
        say!(
            "{}{} {}",
            if a.dry_run { "would record " } else { "" },
            if useful { "useful" } else { "not useful" },
            dir.display()
        );
    }
    Ok(0)
}

/// Run directories under the state root, oldest first; `ls`, `latest_run` and `prune` share it.
/// A run is a real directory (a link is skipped) named in the run-id format. An unreadable root
/// yields none, with a warning.
fn run_ids(root: &std::path::Path) -> Vec<String> {
    let entries = match std::fs::read_dir(root) {
        Ok(entries) => entries,
        // A missing root means no runs yet. Any other error gets a warning.
        Err(e) => {
            if e.kind() != std::io::ErrorKind::NotFound {
                note!("warning: {}: {e}", root.display());
            }
            return Vec::new();
        }
    };
    let mut runs: Vec<String> = entries
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| util::is_run_id(n))
        .collect();
    // Sorted by the UTC second in the id, which `cp` or `touch` cannot change. Within one second,
    // by the mtime of `brief.md` (written once), else the directory's. Both are read with `lstat`.
    runs.sort_by_cached_key(|r| {
        let dir = root.join(r);
        let started = std::fs::symlink_metadata(dir.join("brief.md"))
            .or_else(|_| std::fs::symlink_metadata(&dir))
            .and_then(|m| m.modified())
            .ok();
        (r[..15].to_string(), started, r.clone())
    });
    runs
}

/// The run a sub-command acts on: the positional, else `--out`, else the newest. A positional
/// that is a bare run id names the run under the state root, so `status <id>` takes an id `ls`
/// printed. Anything else, `<id>/` and every `--out` included, is a path used as given.
fn target(a: &CouncilArgs) -> Result<std::path::PathBuf, String> {
    match a.run_target()? {
        Some(d) if a.out.is_none() && d.to_str().is_some_and(util::is_run_id) => {
            Ok(state_dir()?.join(d))
        }
        Some(d) => Ok(d),
        None => latest_run(),
    }
}

/// The newest run by `run_ids`' order, the one `ls` marks latest.
fn latest_run() -> Result<std::path::PathBuf, String> {
    let root = state_dir()?;
    run_ids(&root)
        .pop()
        .map(|r| root.join(r))
        .ok_or_else(|| format!("no runs under {}", root.display()))
}

/// The run's `prompt_sha`, hashed from the bytes of `brief.md`, which a run writes at its start.
/// The read is bounded and takes a regular file only, so a FIFO cannot hang `ls`.
fn subject_sha(dir: &std::path::Path) -> String {
    util::read_artifact_bytes(&dir.join("brief.md"), util::MAX_LOCAL_FILE)
        .map_or_else(|_| "-".repeat(16), |b| util::sha256_short(&b))
}

/// One run's state, as fields; [`RunState::rendered`] is the terminal form. `manifest.json` is
/// written last and `status.json` before the first request.
struct RunState {
    /// `ok` | `partial` | `failed` | `running` | `stalled` | `incomplete` | `unknown`.
    phase: &'static str,
    done: Option<u64>,
    total: Option<u64>,
}

fn run_state(dir: &std::path::Path) -> RunState {
    let read = |name: &str| {
        util::read_artifact(&dir.join(name), util::MAX_LOCAL_FILE)
            .ok()
            .and_then(|s| crate::query::parse_json(&s).ok())
    };
    // A manifest that does not parse gives `unknown`; it does not fall through to `running`.
    if std::fs::symlink_metadata(dir.join("manifest.json")).is_ok() {
        return finished_state(&read("manifest.json").unwrap_or(serde_json::Value::Null));
    }
    let lock = dir.join(super::run::LOCK);
    match read("status.json").filter(serde_json::Value::is_object) {
        // A run holds its lock from before this file's first write until it exits.
        Some(s) => RunState {
            phase: if lock.symlink_metadata().is_ok() && writer_alive(&lock) {
                "running"
            } else {
                "stalled"
            },
            done: s["done"].as_u64(),
            total: s["total"].as_u64(),
        },
        None => RunState {
            phase: "incomplete",
            done: None,
            total: None,
        },
    }
}

/// A finished run's state, from its manifest. The phase is one of four fixed words, so a planted
/// manifest cannot print a word of its own.
fn finished_state(m: &serde_json::Value) -> RunState {
    let q = &m["quorum"];
    RunState {
        phase: match m["state"].as_str() {
            Some("ok") => "ok",
            Some("partial") => "partial",
            Some("failed") => "failed",
            _ => "unknown",
        },
        done: q["delivered"].as_u64(),
        total: q["total"].as_u64(),
    }
}

impl RunState {
    /// The terminal form, a glyph for the phase with the progress beside it.
    fn rendered(&self) -> String {
        let mark = match self.phase {
            "ok" => "\u{2713}",      // ✓
            "partial" => "\u{25d0}", // ◐
            "failed" => "\u{2717}",  // ✗
            "running" => "\u{25cf}", // ●
            "stalled" => "\u{26a0}", // ⚠
            "incomplete" => return "\u{26a0} incomplete".into(),
            _ => "?",
        };
        match (self.done, self.total) {
            (Some(d), Some(t)) => format!(
                "{mark} {d}/{t}{}",
                if self.phase == "stalled" {
                    " stalled"
                } else {
                    ""
                }
            ),
            _ => mark.to_string(),
        }
    }
}

/// How many runs `ls` prints, newest first; both forms say how many were left out.
const LS_LIMIT: usize = 20;

/// How old a run must be before `prune` may remove it. The rule is an age, so starting new runs
/// does not make an older one removable.
const PRUNE_AFTER: std::time::Duration = std::time::Duration::from_secs(30 * 24 * 60 * 60);

/// Removes runs older than [`PRUNE_AFTER`] that finished or hold no billed reply, and deletes
/// expired cached model lists. A run whose lock exists is kept, unless the lock is that old too
/// and its holder is proved dead. `history.jsonl` is kept: it is the only record of a pruned run.
fn prune(a: &CouncilArgs) -> Result<i32, String> {
    let root = state_dir()?;
    // A file lock on the state root lets one prune run at a time: two removing one run could
    // each report a failure. Windows cannot open a directory, so nothing is held there.
    let _serial = std::fs::File::open(&root).and_then(|d| d.lock().map(|()| d));
    let mut removed: Vec<(String, u64)> = Vec::new();
    let mut failed: Vec<String> = Vec::new();
    let mut locked: Vec<String> = Vec::new();
    let mut kept: Vec<(String, u64)> = Vec::new();
    // `lstat`, so a planted link cannot make a run look old or finished.
    let regular = |p: std::path::PathBuf| std::fs::symlink_metadata(p).ok().filter(|m| m.is_file());
    // Called after the lock step below, when no run is writing. An unfinished run is kept only
    // if it holds a billed reply.
    let keeps_paid_output =
        |dir: &std::path::Path| regular(dir.join("manifest.json")).is_none() && holds_reply(dir);
    for id in run_ids(&root) {
        let dir = root.join(&id);
        // A run's age is that of `brief.md`, written once before the first request, else the
        // directory's. An mtime in the future counts as young.
        let aged = |m: std::fs::Metadata| {
            m.modified()
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age > PRUNE_AFTER)
        };
        let old = regular(dir.join("brief.md"))
            .or_else(|| std::fs::symlink_metadata(&dir).ok())
            .is_some_and(aged);
        if !old {
            continue;
        }
        // Measured and listed before this prune creates the lock file, so neither includes it.
        let bytes = dir_bytes(&dir);
        let before = entry_names(&dir);
        // Every run holds this lock while it writes, so taking it keeps a writer out until the
        // removal. An existing lock keeps the run, unless it is older than `PRUNE_AFTER` and
        // `writer_alive` proves its holder dead (age alone is no proof, since the clock can
        // jump). `--dry-run` only checks whether the lock exists: creating it would change the
        // directory mtime, which is the age of a run with no `brief.md`.
        let lock = dir.join(super::run::LOCK);
        let taken = if a.dry_run {
            match std::fs::symlink_metadata(&lock) {
                Ok(_) => Err(std::io::ErrorKind::AlreadyExists.into()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(e),
            }
        } else {
            // The lock file's existence keeps a run out, and its file lock is dropped at once.
            // If this prune is killed, the lock it leaves reads as a dead holder's.
            super::run::lock(&dir).map(|(l, _)| Some(l))
        };
        let held = match taken {
            Ok(l) => l,
            Err(e)
                if e.kind() == std::io::ErrorKind::AlreadyExists
                    && std::fs::symlink_metadata(&lock).is_ok_and(aged)
                    && !writer_alive(&lock) =>
            {
                None
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                locked.push(id);
                continue;
            }
            Err(e) => {
                failed.push(util::sanitize(&format!("{}: {e}", lock.display())));
                continue;
            }
        };
        // Checked again by `brief.md` only: creating the lock changed the directory mtime.
        if regular(dir.join("brief.md")).is_some_and(|m| !aged(m)) {
            continue;
        }
        if keeps_paid_output(&dir) {
            kept.push((id, bytes));
            continue;
        }
        if a.dry_run {
            removed.push((id, bytes));
            continue;
        }
        match std::fs::remove_dir_all(&dir) {
            Ok(()) => {
                // The lock went with the directory. Dropping `held` would unlink a new run's lock.
                std::mem::forget(held);
                removed.push((id, bytes));
            }
            // `remove_dir_all` stops at the first entry it cannot unlink, after removing the
            // ones before it. The warning says which are gone.
            Err(e) => failed.push(util::sanitize(&format!(
                "{}: {e} ({})",
                dir.display(),
                lost(&before, &dir)
            ))),
        }
    }
    // An expired model list is never read again.
    let cache = stale_rosters(&root.join("cache"), a.dry_run);
    let freed: u64 = removed.iter().map(|(_, b)| b).sum();
    if machine(a) {
        say!(
            "{}",
            serde_json::json!({
                "root": util::sanitize(&root.display().to_string()),
                "dry_run": a.dry_run,
                "removed": removed.iter().map(|(id, b)| serde_json::json!({
                    "run": id, "bytes": b,
                })).collect::<Vec<_>>(),
                "bytes_freed": freed,
                "stale_cache_bytes": cache,
                "kept_newer_than_days": PRUNE_AFTER.as_secs() / 86_400,
                "failed": failed,
                "locked": locked,
                "kept_unfinished": kept.iter().map(|(id, b)| serde_json::json!({
                    "run": id, "bytes": b,
                })).collect::<Vec<_>>(),
            })
        );
    } else {
        let verb = if a.dry_run { "would remove" } else { "removed" };
        for (id, bytes) in &removed {
            say!("{verb} {id} ({bytes} bytes)");
        }
        for id in &locked {
            say!("kept {id}: locked (a run in progress or crashed)");
        }
        for (id, bytes) in &kept {
            say!("kept {id}: unfinished, holds reply files ({bytes} bytes)");
        }
        say!(
            "{verb} {} run(s), {freed} bytes{}. Runs newer than {} days are kept.{}",
            removed.len(),
            if cache > 0 {
                format!(" (plus {cache} bytes of expired model lists)")
            } else {
                String::new()
            },
            PRUNE_AFTER.as_secs() / 86_400,
            if a.dry_run {
                " Nothing was deleted."
            } else {
                ""
            }
        );
        for f in &failed {
            note!("warning: {f}");
        }
    }
    Ok(if failed.is_empty() { 0 } else { 2 })
}

/// Deletes every cached model list older than `ROSTER_TTL` and returns the bytes freed. It looks
/// one level deep, at regular files only. A run whose list is deleted fetches it again.
fn stale_rosters(dir: &std::path::Path, dry_run: bool) -> u64 {
    // lstat the directory first: `read_dir` would follow a `cache` link out of the root.
    let m = std::fs::symlink_metadata(dir);
    if !m.as_ref().is_ok_and(std::fs::Metadata::is_dir) {
        // A missing directory is normal. Anything else that is not a directory gets a warning.
        if m.is_ok() {
            note!(
                "warning: {} is not a directory; no model list was removed",
                dir.display()
            );
        }
        return 0;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut bytes = 0;
    for e in entries.flatten() {
        let p = e.path();
        let Ok(m) = std::fs::symlink_metadata(&p) else {
            continue;
        };
        // Matches the two names bx writes here, the list and the temp `write_private` leaves
        // when interrupted (`.json` replaced by `.tmp{pid}-{nanos}`).
        let expired = p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
            let temp = n.rsplit_once(".tmp").and_then(|(_, t)| t.split_once('-'));
            let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
            n.starts_with(super::resolve::ROSTER_PREFIX)
                && (n.ends_with(".json") || temp.is_some_and(|(pid, ns)| digits(pid) && digits(ns)))
        }) && m.is_file()
            && m.modified()
                .and_then(|t| t.elapsed().map_err(std::io::Error::other))
                .is_ok_and(|age| age > super::resolve::ROSTER_TTL);
        if expired {
            match if dry_run {
                Ok(())
            } else {
                std::fs::remove_file(&p)
            } {
                Ok(()) => bytes += m.len(),
                Err(e) => note!("warning: {}: {e}", p.display()),
            }
        }
    }
    bytes
}

/// Whether the holder of `lock` may still be running. It counts as dead only on proof: the file
/// says `locked` and no process holds its file lock, or, failing that, the pid it names does not
/// exist. In the second case a reused pid counts as alive.
fn writer_alive(lock: &std::path::Path) -> bool {
    // Read first. On Windows a held lock fails the read, and an unreadable lock proves nothing.
    // `read_artifact` also refuses a link or a FIFO, which the open below then never reaches.
    let Ok(text) = util::read_artifact(lock, 256) else {
        return true;
    };
    // A shared lock, which a holder's exclusive lock refuses and another probe's does not.
    match std::fs::File::open(lock).map(|f| f.try_lock_shared()) {
        // The kernel releases the lock when its holder exits, however it exits.
        Ok(Err(std::fs::TryLockError::WouldBlock)) => return true,
        // `run::lock` adds this line only once it holds the lock.
        Ok(Ok(())) if text.lines().any(|l| l == "locked") => return false,
        _ => {}
    }
    #[cfg(unix)]
    if let Some(pid) = text
        .strip_prefix("pid ")
        .and_then(|s| s.split_whitespace().next()?.parse::<libc::pid_t>().ok())
        .filter(|p| *p > 0)
    {
        // SAFETY: signal 0 sends nothing; it only asks whether `pid` exists.
        return unsafe { libc::kill(pid, 0) } == 0
            || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
    }
    true
}

/// The names in a run directory, one level deep, so a failed removal can say what is gone. They
/// stay `OsString`, so a non-UTF-8 name can be looked up again.
fn entry_names(dir: &std::path::Path) -> Vec<std::ffi::OsString> {
    std::fs::read_dir(dir).map_or_else(
        |_| Vec::new(),
        |es| es.flatten().map(|e| e.file_name()).collect(),
    )
}

/// Which of `before` no longer exists, as warning text: sanitized and bounded, since the names are
/// whatever the directory held.
fn lost(before: &[std::ffi::OsString], dir: &std::path::Path) -> String {
    /// The most names the warning lists.
    const SHOWN: usize = 8;
    let gone: Vec<&std::ffi::OsString> = before
        .iter()
        // Only `NotFound` counts as gone. An entry that cannot be read may still exist.
        .filter(|n| {
            std::fs::symlink_metadata(dir.join(n))
                .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
        })
        .collect();
    if gone.is_empty() {
        return "nothing in it was removed".into();
    }
    let names = gone
        .iter()
        .take(SHOWN)
        .map(|n| util::sanitize(&n.to_string_lossy()))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "{} of its {} entries were removed: {names}{}",
        gone.len(),
        before.len(),
        if gone.len() > SHOWN {
            format!(", and {} more", gone.len() - SHOWN)
        } else {
            String::new()
        }
    )
}

/// The bytes of every regular file under `dir`, the tree `remove_dir_all` deletes. Links are not
/// followed (`DirEntry::metadata` is `lstat`). The walk keeps its stack on the heap, so a deeply
/// nested planted tree cannot overflow the call stack.
fn dir_bytes(dir: &std::path::Path) -> u64 {
    let mut total = 0;
    let mut todo = vec![dir.to_path_buf()];
    while let Some(d) = todo.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            match e.metadata() {
                Ok(m) if m.is_dir() => todo.push(e.path()),
                Ok(m) if m.is_file() => total += m.len(),
                _ => {}
            }
        }
    }
    total
}

/// Saves provider keys read from stdin. argv is not used, because it is world-readable and kept
/// in shell history. Without `--via` it asks for every provider's key at a terminal, where a
/// blank line skips one. With `--via` it sets one provider's key and accepts a pipe.
fn set_key(a: &CouncilArgs) -> Result<i32, String> {
    let only = a
        .via
        .as_deref()
        .map(wire::wire_for)
        .transpose()?
        .map(|w| w.name);
    let where_to = cfg::path().map_or_else(|| "the config".into(), |p| p.display().to_string());
    // Before any prompt, so a dry run does not ask for a key it would discard.
    if a.dry_run {
        let asked: Vec<&str> = wire::TABLE
            .iter()
            .map(|w| w.name)
            .filter(|n| only.is_none_or(|o| o == *n))
            .collect();
        note!("would ask for {} and write {where_to}", asked.join(", "));
        if machine(a) {
            say!(
                "{}",
                serde_json::json!({
                    "dry_run": true,
                    "would_ask": asked,
                    "config": util::sanitize(&where_to),
                })
            );
        }
        return Ok(0);
    }
    let tty = std::io::IsTerminal::is_terminal(&std::io::stdin());
    if only.is_none() && !tty {
        return Err(
            "set-key needs a terminal; pass --via, or set the environment variables".into(),
        );
    }

    let c = cfg::load(None)?;
    note!("Keys are saved to {where_to}.");
    // One guard for all the prompts: dropping it flushes unread input, which would discard a
    // paste meant for the next prompt.
    let hidden = crate::tty::hide();
    if tty && hidden.is_none() {
        note!("(input is visible; set the environment variable to avoid that)");
    }

    let mut accepted: Vec<(&str, String)> = Vec::new();
    let mut bad = false;
    for w in wire::TABLE
        .iter()
        .filter(|w| only.is_none_or(|o| o == w.name))
    {
        let name = w.name;
        note!(
            "\n{name}: {} · {}",
            if cfg::key_for(&c, name).is_some() {
                "already set"
            } else {
                env_of(name)
            },
            w.signup
        );
        std::io::stderr()
            .write_all(b"  paste key (blank to skip): ")
            .ok();
        std::io::stderr().flush().ok();
        // A read error ends the prompts. The keys already accepted are still saved.
        let line = match crate::tty::read_line() {
            Ok(line) => line,
            Err(e) => {
                note!("  not read: {e}");
                bad = true;
                break;
            }
        };
        if hidden.is_some() {
            note!("");
        }
        let key = line.trim().to_string();
        if key.is_empty() {
            continue;
        }
        // A bad key is reported and skipped, so the keys already accepted are still saved.
        if let Err(e) = cfg::check_key(name, &key) {
            note!("  not saved: {e}");
            bad = true;
            continue;
        }
        accepted.push((name, key));
    }

    // An empty pipe to `--via` is an error. At a terminal, a blank line skips the key.
    if accepted.is_empty() && !bad && !tty {
        return Err("no key on stdin; pipe one in, or set the environment variable".into());
    }
    let saved: Vec<&str> = accepted.iter().map(|(name, _)| *name).collect();
    // One write, after the prompts, on a config loaded again: an edit made meanwhile is kept.
    if !accepted.is_empty() {
        let mut c = cfg::load(None)?;
        for (name, key) in accepted {
            *key_slot(&mut c, name)
                .ok_or_else(|| format!("no key slot for {name}; this is a bug in bx"))? = Some(key);
        }
        cfg::save(&c)?;
        note!("\nsaved to {where_to}: {}", saved.join(", "));
        for name in &saved {
            let var = env_of(name);
            if std::env::var(var)
                .ok()
                .and_then(crate::config::trim_non_empty)
                .is_some()
            {
                note!(
                    "  {var} is set and overrides the saved {name} key; unset it to use this one"
                );
            }
        }
    } else {
        note!("\nnothing saved");
    }
    note!("run `bx council doctor` to check");
    if machine(a) {
        say!(
            "{}",
            serde_json::json!({"saved": saved, "config": util::sanitize(&where_to)})
        );
    }
    Ok(if bad { 2 } else { 0 })
}

/// A provider's key field in `council.json`. An unknown name gets `None`, so a provider added to
/// `TABLE` with no arm here cannot overwrite another's key.
fn key_slot<'a>(c: &'a mut cfg::Council, wire: &str) -> Option<&'a mut Option<String>> {
    match wire {
        "openrouter" => Some(&mut c.openrouter_api_key),
        "anthropic" => Some(&mut c.anthropic_api_key),
        "openai" => Some(&mut c.openai_api_key),
        _ => None,
    }
}

/// The setup commands, one string for both output formats.
const SETUP: &str =
    "bx council set-key (provider keys) · bx config set-key <KEY> (Brave Search API key)";

/// What `provider.zdr` still allows on OpenRouter, and the account setting that excludes it.
const STRICT_ZDR: &str = "A self-serve OpenRouter account allows Safety Retention endpoints \
    until you choose \"ZDR only\" in its privacy settings.";

/// Reports keys, panels and paths without sending a request, and exits 2 when the panel a run
/// would use cannot run. Both formats are printed from one gathered state.
fn doctor(a: &CouncilArgs, brave_key: &str) -> Result<i32, String> {
    let c = cfg::load(None)?;
    let via = a.via.as_deref().map(wire::wire_for).transpose()?;
    // "set" means present and well-formed: `doctor` sends no request to try the key.
    let mut keys: Vec<(&str, bool, String)> = Vec::new();
    for w in wire::TABLE.iter().map(|w| w.name) {
        match cfg::key_for(&c, w) {
            None => keys.push((w, false, "not set".into())),
            Some(k) => match cfg::check_key(w, &k) {
                Ok(()) => keys.push((w, true, "set".into())),
                // Shown only, unless the panel uses this provider: then it joins `missing` below.
                Err(e) => keys.push((w, false, e)),
            },
        }
    }
    // The Brave Search API key, as `main.rs` resolved it, without prompting or migrating.
    let brave = match crate::config::trim_non_empty(brave_key.to_string()) {
        None => Err("not set; run `bx config set-key <KEY>`".to_string()),
        Some(k) => crate::config::validate_api_key(&k).map_err(|e| e.to_string()),
    };
    let brave_ok = brave.is_ok();
    keys.push((
        "brave",
        brave_ok,
        brave.err().unwrap_or_else(|| "set".into()),
    ));
    // A config panel replaces the built-in of its name in place; a new name is appended.
    let mut panels: Vec<(String, Vec<String>)> = cfg::DEFAULT_PANELS
        .iter()
        .map(|(n, m)| {
            let members = c.panels.get(*n).cloned();
            let members = members.unwrap_or_else(|| m.iter().map(|s| (*s).to_string()).collect());
            ((*n).to_string(), members)
        })
        .collect();
    for (name, members) in &c.panels {
        if !panels.iter().any(|(n, _)| n == name) {
            panels.push((name.clone(), members.clone()));
        }
    }

    let mut aliases: Vec<String> = cfg::DEFAULT_ALIASES
        .iter()
        .map(|(a, _)| (*a).to_string())
        .chain(c.aliases.keys().cloned())
        .collect();
    aliases.sort_unstable();
    aliases.dedup();
    // Each path comes from the function a run uses.
    let paths = [
        ("config", cfg::path()),
        ("tasks", task::dir()),
        ("runs", state_dir().ok()),
    ];
    let mut missing: Vec<&'static str> = Vec::new();
    // A direct member with no rate, which `plan` refuses: every run has a spending limit.
    let mut unbounded = false;
    let mut members: Vec<(String, &'static str, Option<cfg::Rate>, String)> = Vec::new();
    // The task's `panel:` comes first, as in a run. An error is printed with the report.
    let task = task::resolve(a.task.as_deref().unwrap_or_else(|| cfg::default_task(&c)));
    // Whether the run would search, as `plan` decides it: `--tools`, else the task's `grounded`.
    let grounded = match a.tools.as_deref() {
        Some(tools) => tools == "auto",
        None => task.as_ref().is_ok_and(|t| t.grounded),
    };
    let slugs = task.and_then(|t| panel_slugs(&c, &[], &t.panel));
    // Routed with `--via` and refused for a member named twice, as the run does.
    let routed = slugs
        .as_ref()
        .map_err(String::clone)
        .and_then(|s| Ok(s.iter().zip(routes(&c, s, via)?)));
    let (routed, panel_error) = match routed {
        Ok(r) => (Some(r), None),
        Err(e) => (None, Some(e)),
    };
    for (slug, (w, bare)) in routed.into_iter().flatten() {
        // The rate a run would use: none through OpenRouter, else looked up by `bare`.
        let (w, rate) = (w.name, rate_of(&c, w, bare));
        if !keys.iter().any(|(n, ok, _)| *ok && *n == w) && !missing.contains(&w) {
            missing.push(w);
        }
        let note = match (w, rate) {
            ("openrouter", _) => "OpenRouter reports the cost after each round".to_string(),
            (_, Some(r)) => format!(
                "${}/${} per MTok, cache reads x{}; counted against --max-usd",
                r[0], r[1], r[2]
            ),
            _ => {
                unbounded = true;
                "no rate, so --max-usd cannot count this member and a run refuses it; add a \
                 rate under \"rates\" in council.json"
                    .into()
            }
        };
        members.push((slug.clone(), w, rate, note));
    }
    // The base URL each provider's key is sent to. A refused override makes `doctor` fail only
    // when the panel uses that provider, as a malformed key does.
    let endpoints: Vec<(&wire::Wire, Result<String, String>)> =
        wire::TABLE.iter().map(|w| (*w, cfg::base_url(w))).collect();
    let bad_endpoint = endpoints
        .iter()
        .any(|(w, b)| b.is_err() && members.iter().any(|m| m.1 == w.name));
    // `short` is about the run: a key it does not need may be missing.
    let short = (grounded && !brave_ok)
        || !missing.is_empty()
        || panel_error.is_some()
        || bad_endpoint
        || unbounded;

    if machine(a) {
        say!(
            "{}",
            serde_json::json!({
                "ok": !short,
                "keys": keys.iter().map(|(n, ok, note)| serde_json::json!({
                    "provider": n, "set": ok, "detail": note,
                })).collect::<Vec<_>>(),
                "keys_checked": "the shape only; doctor sends no request",
                "retention": {
                    "zdr": cfg::zdr(&c),
                    "by_transport": wire::TABLE.iter().map(|w| {
                        let r = wire::retention_of(w, cfg::zdr(&c));
                        serde_json::json!({
                            "transport": w.name,
                            "mechanism": r.mechanism,
                            "detail": r.detail,
                        })
                    }).collect::<Vec<_>>(),
                },
                // `null` when `council.json` has no `direct`; `direct_default` then applies.
                "direct": c.direct.as_ref().map(|d|
                    d.iter().map(|v| util::sanitize(v)).collect::<Vec<_>>()),
                "direct_default": cfg::DEFAULT_DIRECT,
                // Strings from `council.json`, sanitized before serializing.
                "aliases": aliases.iter().map(|a| util::sanitize(a)).collect::<Vec<_>>(),
                "panels": panels.iter().map(|(n, m)| serde_json::json!({
                    "name": util::sanitize(n),
                    "members": m.iter().map(|s| util::sanitize(s)).collect::<Vec<_>>(),
                })).collect::<Vec<_>>(),
                "endpoints": endpoints.iter().map(|(w, b)| serde_json::json!({
                    "transport": w.name,
                    "env": w.base_env,
                    "overridden": b.as_deref() != Ok(w.host),
                    "base": b.as_deref().ok().map(util::sanitize),
                    "error": b.as_ref().err().map(|e| util::sanitize(e)),
                })).collect::<Vec<_>>(),
                "loopback_proxy": crate::api::loopback_proxy(),
                "paths": paths.iter().map(|(l, p)| serde_json::json!({
                    "what": l,
                    "path": p.as_ref().map(|p| util::sanitize(&p.display().to_string())),
                })).collect::<Vec<_>>(),
                // Rates are USD per million tokens, and `null` for a member with no rate.
                "panel": members.iter().map(|(slug, w, rate, note)| serde_json::json!({
                    "model": slug, "transport": w, "cost": note,
                    "priced": *w == "openrouter" || rate.is_some(),
                    "bounded_in_advance": rate.is_some(),
                    "rate_in": rate.map(|r| r[0]), "rate_out": rate.map(|r| r[1]),
                    "cache_read_multiplier": rate.map(|r| r[2]),
                })).collect::<Vec<_>>(),
                "missing_keys": missing,
                "panel_error": panel_error.as_deref().map(util::sanitize),
                // The price of one search. `configured` says whether it is `council.json`'s.
                "brave_price_per_call_usd": {
                    "usd": cfg::brave_price(&c),
                    "configured": c.brave_price_per_call_usd.is_some(),
                },
                "setup": short.then_some(SETUP),
            })
        );
        return Ok(if short { 2 } else { 0 });
    }

    for (name, ok, note) in &keys {
        say!(
            "{} {name:<11} {note}",
            if *ok { '\u{2713}' } else { '\u{2717}' }
        );
    }
    say!("  (\"set\" means present and well formed; doctor sends no request)");
    let zdr = cfg::zdr(&c);
    say!(
        "\n  retention   zero data retention (ZDR) {}. What bx sends to each provider:",
        if zdr {
            "requested"
        } else {
            "not requested (\"zdr\": false)"
        }
    );
    for w in wire::TABLE {
        say!("    {:<12}{}", w.name, wire::retention_of(w, zdr).detail);
    }
    if zdr {
        say!("    {STRICT_ZDR}");
    }
    say!(
        "  direct      {}",
        match &c.direct {
            None => format!("{} (default)", cfg::DEFAULT_DIRECT.join(",")),
            Some(d) if d.is_empty() =>
                "none; models go through OpenRouter unless prefixed direct:".to_string(),
            Some(d) => d.join(","),
        }
    );
    say!(
        "  brave       {} per search{}",
        cfg::brave_price(&c).map_or_else(|| "unpriced".to_string(), |p| format!("${p}")),
        if c.brave_price_per_call_usd.is_some() {
            " (from council.json)"
        } else {
            " (list price; set brave_price_per_call_usd for your plan)"
        }
    );
    for (w, b) in &endpoints {
        match b {
            Ok(base) if base == w.host => {}
            Ok(base) => say!("  base URL    {} → {base} ({})", w.name, w.base_env),
            Err(e) => say!("  base URL    {e}"),
        }
    }
    if let Some(p) = crate::api::loopback_proxy() {
        say!("  proxy       every http:// base URL goes through {p} (BX_LOOPBACK_PROXY)");
    }
    say!("  aliases     {}", aliases.join(", "));
    for (name, list) in &panels {
        say!("  @{name:<21} {}", list.join(", "));
    }
    for (label, path) in &paths {
        say!(
            "  {label:<11} {}",
            path.as_ref()
                .map_or_else(|| "unavailable".into(), |p| p.display().to_string())
        );
    }
    say!("");
    for (slug, w, _, note) in &members {
        say!("  {slug:<32} {w:<11} {note}");
    }
    if let Some(e) = &panel_error {
        say!("  panel       {e}");
    }
    if !missing.is_empty() {
        say!(
            "\n  missing     {} (the panel cannot run without {})",
            missing.join(", "),
            if missing.len() == 1 { "it" } else { "them" }
        );
    }
    if short {
        say!("  setup       {SETUP}");
    }
    Ok(if short { 2 } else { 0 })
}

#[cfg(test)]
#[path = "sub_tests.rs"]
mod tests;

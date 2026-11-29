//! Turns flags and config into a plan: lookups, validation, the subject read, the `--out` check,
//! and the only requests sent before a run, the free GETs of `check_models` and `check_credit`.

use serde_json::Value;
use std::path::PathBuf;
use std::time::Duration;

use super::types::Effort;
use super::wire::Served;
use super::{cfg, task, wire};

/// The state root, `$XDG_STATE_HOME/bx/council` on Linux. It holds one directory for each run
/// that had no `--out`, plus `history.jsonl`, `scores.jsonl` and the model-list cache.
pub fn state_dir() -> Result<PathBuf, String> {
    #[cfg(test)]
    if let Some(p) = STATE_DIR_OVERRIDE.with(|o| o.borrow().clone()) {
        return Ok(p);
    }
    // `dirs::state_dir()` is `None` on macOS and Windows, and Windows' `data_dir()` roams.
    dirs::state_dir()
        .or_else(dirs::data_local_dir)
        .map(|d| d.join("bx").join("council"))
        .ok_or_else(|| "cannot determine state directory".into())
}

fn home_dir() -> Option<PathBuf> {
    #[cfg(test)]
    if let Some(p) = HOME_OVERRIDE.with(|o| o.borrow().clone()) {
        return Some(p);
    }
    dirs::home_dir()
}

// Test overrides are per thread: `set_var` races other threads, and XDG is read on Linux only.
#[cfg(test)]
pub(super) type Slot = std::thread::LocalKey<std::cell::RefCell<Option<PathBuf>>>;

#[cfg(test)]
thread_local! {
    static HOME_OVERRIDE: std::cell::RefCell<Option<PathBuf>> =
        const { std::cell::RefCell::new(None) };
    static STATE_DIR_OVERRIDE: std::cell::RefCell<Option<PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

/// Points `slot` at `p` for this thread, until the returned guard drops.
#[cfg(test)]
pub(super) fn override_for_test(slot: &'static Slot, p: &std::path::Path) -> impl Drop {
    struct Reset(&'static Slot);
    impl Drop for Reset {
        fn drop(&mut self) {
            self.0.with(|o| *o.borrow_mut() = None);
        }
    }
    slot.with(|o| *o.borrow_mut() = Some(p.to_path_buf()));
    Reset(slot)
}

#[cfg(test)]
pub(super) fn state_dir_for_test(p: &std::path::Path) -> impl Drop {
    override_for_test(&STATE_DIR_OVERRIDE, p)
}

#[cfg(all(test, unix))]
pub(super) fn home_for_test(p: &std::path::Path) -> impl Drop {
    override_for_test(&HOME_OVERRIDE, p)
}

pub fn panel_slugs(
    c: &cfg::Council,
    cli: &[String],
    from_task: &[String],
) -> Result<Vec<String>, String> {
    let default = ["@default".to_string()];
    let raw = if !cli.is_empty() {
        cli
    } else if !from_task.is_empty() {
        from_task
    } else {
        &default
    };
    // Panels are expanded first, then every entry goes through the alias table, so `opus` in a
    // panel means what `-m opus` means.
    let mut out: Vec<&str> = Vec::new();
    for entry in raw {
        // Trimmed to find the `@` in `-m 'opus, @fast'`.
        let Some(name) = entry.trim().strip_prefix('@') else {
            out.push(entry);
            continue;
        };
        match c.panels.get(name) {
            // An empty or unknown panel is refused: skipped, it would run fewer members than asked.
            Some(p) if p.is_empty() => {
                return Err(format!(
                    "panel '@{name}' in council.json is empty; list its members or delete it"
                ));
            }
            Some(p) => out.extend(p.iter().map(String::as_str)),
            None => out.extend(cfg::builtin_panel(name).ok_or_else(|| {
                let have: std::collections::BTreeSet<&str> = c
                    .panels
                    .keys()
                    .map(String::as_str)
                    .chain(cfg::DEFAULT_PANELS.iter().map(|(n, _)| *n))
                    .collect();
                let have: Vec<String> = have.iter().map(|n| format!("@{n}")).collect();
                format!("unknown panel '@{name}' (one of: {})", have.join(", "))
            })?),
        }
    }
    let out: Vec<String> = out
        .into_iter()
        // Trimmed, for `-m 'opus, glm'` and for a config panel's members.
        .map(|e| cfg::alias(c, e.trim()))
        .collect::<Result<_, _>>()?;
    // Checked after the alias table, so an alias whose value is `@fast` is refused too.
    if let Some(nested) = out.iter().find(|e| e.starts_with('@')) {
        return Err(format!(
            "a panel or an alias cannot name the panel '{}'; list its models",
            shown(nested)
        ));
    }
    // An allowlist, because a model id is sent to the provider, printed in a `hint` that an
    // agent may run, and read back from `history.jsonl` as a borrowed `&str` (so no `\` or `"`).
    // `direct:` and `anthropic/` alone would send `"model": ""`. In `direct:openrouter:x/y` the
    // second prefix would be sent as part of the model id.
    if let Some(bad) = out.iter().find(|s| {
        let bare = super::output::bare_slug(s);
        wire::bare_model(bare).is_empty()
            || super::output::bare_slug(bare).len() != bare.len()
            || !s.chars().all(|c| {
                c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_' | '/' | ':' | '~')
            })
    }) {
        return Err(format!(
            "invalid model id {:?} (no model, two prefixes, or outside A-Z a-z 0-9 and -._/:~)",
            shown(bad)
        ));
    }
    // ZDR does not cover the web plugin `:online` turns on, and members search already.
    if let Some(s) = out.iter().find(|s| s.split(':').any(|v| v == "online")) {
        return Err(format!(
            "`{}` uses OpenRouter's web plugin (`:online`), which is outside zero data \
             retention (ZDR); remove `:online`",
            shown(s)
        ));
    }
    Ok(out)
}

/// The provider and the model id without its prefix. `--via` decides first, then a
/// `direct:`/`openrouter:` prefix, then `council.json`'s `direct`, then `DEFAULT_DIRECT`.
/// `direct:` on a model that no direct provider serves is refused.
pub fn transport_for<'a>(
    c: &cfg::Council,
    slug: &'a str,
    via: Option<&'static wire::Wire>,
) -> Result<(&'static wire::Wire, &'a str), String> {
    // `--via` overrides the provider only, so the prefix is stripped under it too.
    let bare = super::output::bare_slug(slug);
    if let Some(w) = via {
        return Ok((w, bare));
    }
    if slug.starts_with("openrouter:") {
        return Ok((&wire::OPENROUTER, bare));
    }
    // With an empty `direct` list, only a `direct:` prefix reaches a direct provider.
    let direct = |name: &str| match &c.direct {
        None => cfg::DEFAULT_DIRECT.contains(&name),
        Some(list) => list.iter().any(|d| d == name),
    };
    let forced = slug.starts_with("direct:");
    match bare.trim_start_matches('~').split_once('/') {
        Some(("anthropic", _)) if forced || direct("anthropic") => Ok((&wire::ANTHROPIC, bare)),
        Some(("openai", _)) if forced || direct("openai") => Ok((&wire::OPENAI, bare)),
        _ if forced => Err(format!(
            "`{}` has no direct provider (anthropic/ and openai/ models have one); remove \
             `direct:` to use OpenRouter",
            shown(slug)
        )),
        _ => Ok((&wire::OPENROUTER, bare)),
    }
}

/// Each entry's provider and model id, in order. Two entries that reach one provider as the same
/// listed id (`opus` twice, `direct:x/y` beside `x/y`, `x/y:nitro` beside `x/y`) are refused.
pub fn routes<'a>(
    c: &cfg::Council,
    slugs: &'a [String],
    via: Option<&'static wire::Wire>,
) -> Result<Vec<(&'static wire::Wire, &'a str)>, String> {
    let mut out: Vec<(&'static wire::Wire, &'a str)> = Vec::with_capacity(slugs.len());
    let mut listed: Vec<String> = Vec::with_capacity(slugs.len());
    for slug in slugs {
        let (w, bare) = transport_for(c, slug, via)?;
        let id = listed_id(w, bare);
        if let Some(i) = (0..out.len()).find(|&i| out[i].0.name == w.name && listed[i] == id) {
            return Err(format!(
                "`{}` and `{}` are one model (`{}` on {}); name each model once",
                shown(&slugs[i]),
                shown(slug),
                shown(&id),
                w.name
            ));
        }
        out.push((w, bare));
        listed.push(id);
    }
    Ok(out)
}

/// Reads the subject. Refuses an empty one (`"$UNSET"`, an empty file), a single word that names
/// an existing path, a sub-command's name given with `-m`, and, without `-m`, any single ASCII
/// word.
pub fn subject_of(
    arg: Option<&str>,
    max_seconds: u64,
    models_named: bool,
) -> Result<String, String> {
    const MAX: u64 = 1024 * 1024;
    /// The longest the subject read waits. A smaller `--max-seconds` lowers it.
    const MAX_SUBJECT_WAIT: Duration = Duration::from_secs(30);
    let wait = Duration::from_secs(max_seconds).min(MAX_SUBJECT_WAIT);
    let subject = match arg {
        None => {
            return Err("a subject is required (text, @FILE, or -); see `bx council -h`".into());
        }
        Some("-") => read_stdin(MAX, wait)?,
        Some(s) => match (s.strip_prefix('@'), s.trim()) {
            (None, w)
                if models_named
                    && let Some(r) = super::RESERVED.iter().find(|r| r.eq_ignore_ascii_case(w)) =>
            {
                return Err(format!(
                    "`bx council {r}` takes no -m; to pass the word as the subject, use @FILE"
                ));
            }
            // One word naming an existing path is a forgotten `@`, with or without `-m`.
            (None, w)
                if !w.is_empty()
                    && !w.contains(char::is_whitespace)
                    && std::path::Path::new(w).exists() =>
            {
                return Err(format!("`{w}` is a path here; pass @{w} to read the file"));
            }
            // ASCII words only: CJK and other scripts write sentences without spaces.
            (None, w)
                if !models_named && !w.is_empty() && w.bytes().all(|b| b.is_ascii_graphic()) =>
            {
                return Err(one_word(w));
            }
            (None, _) => s.to_string(),
            // A pipe is accepted (`@<(git diff)` is one). `read_capped` counts the bytes it
            // reads, because a FIFO and `/dev/zero` report length 0.
            (Some(path), _) => {
                // Non-blocking, so a FIFO with no writer reads EOF instead of hanging.
                let f = super::util::open_read(std::path::Path::new(path), false).map_err(|e| {
                    let hint = if e.kind() == std::io::ErrorKind::NotFound {
                        "; to pass text that starts with @, use stdin (-)"
                    } else {
                        ""
                    };
                    format!("{path}: {e}{hint}")
                })?;
                let w = Waiting {
                    inner: f,
                    until: std::time::Instant::now() + wait,
                };
                read_capped(w, MAX).map_err(|e| format!("{path}: {e}"))?
            }
        },
    };
    if subject.trim().is_empty() {
        return Err("the subject is empty; pass text, @FILE, or -".into());
    }
    Ok(subject)
}

/// Whose key `text` contains, if any. It scans the Brave Search API key and, for every provider,
/// the environment's key and `council.json`'s, whether or not the panel uses that provider. A
/// key that fails its validation is skipped.
pub fn key_in(c: &cfg::Council, brave_key: &str, text: &str) -> Option<&'static str> {
    if crate::config::validate_api_key(brave_key).is_ok() && text.contains(brave_key) {
        return Some("Brave Search");
    }
    wire::TABLE.iter().map(|w| w.name).find(|n| {
        let mut keys = cfg::keys(c, n).into_iter().flatten();
        keys.any(|k| cfg::check_key(n, &k).is_ok() && text.contains(&k))
    })
}

/// The refusal for a one-word subject. It suggests the sub-command when the word is one in
/// another letter case, and `--help` for `help`.
fn one_word(w: &str) -> String {
    const WORD: &str = "a subject needs more than one word";
    let near = super::RESERVED
        .iter()
        .find(|r| r.eq_ignore_ascii_case(w))
        .map(|r| format!("bx council {r}"))
        .or_else(|| {
            w.eq_ignore_ascii_case("help")
                .then(|| "bx council --help".into())
        });
    match near {
        Some(cmd) => format!("did you mean `{cmd}`? {WORD}"),
        None => format!("{WORD}; quote a sentence, or pass @FILE or -"),
    }
}

/// Reads stdin, waiting as long as `@FILE` does. The read runs on a thread, because a blocking
/// read cannot time out. After a timeout the thread is left running and the caller exits. A
/// terminal is read with no timeout, since a person may be typing.
fn read_stdin(max: u64, wait: Duration) -> Result<String, String> {
    let stdin = std::io::stdin();
    if std::io::IsTerminal::is_terminal(&stdin) {
        return read_capped(stdin.lock(), max).map_err(|e| e.to_string());
    }
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .spawn(move || {
            tx.send(read_capped(std::io::stdin().lock(), max).map_err(|e| e.to_string()))
                .ok();
        })
        .map_err(|e| format!("cannot start a thread to read stdin: {e}"))?;
    match rx.recv_timeout(wait) {
        Ok(read) => read,
        Err(_) => Err(format!(
            "stdin did not end in {}s; its writer is silent or still writing",
            wait.as_secs()
        )),
    }
}

/// Makes a non-blocking reader wait for data, until `until` at the latest. A slow `@<(cmd)`
/// first reads `WouldBlock`, and a silent writer returns it forever. Polling needs no `unsafe`.
struct Waiting<R> {
    inner: R,
    until: std::time::Instant,
}

impl<R: std::io::Read> std::io::Read for Waiting<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        loop {
            match self.inner.read(buf) {
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    if std::time::Instant::now() >= self.until {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            "did not end in time; its writer is silent or still writing",
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                other => return other,
            }
        }
    }
}

/// Reads up to `max` bytes and refuses larger input, since a truncated subject would go unnoticed.
fn read_capped(src: impl std::io::Read, max: u64) -> std::io::Result<String> {
    use std::io::Read;
    let mut buf = Vec::new();
    src.take(max.saturating_add(1)).read_to_end(&mut buf)?;
    // Checked before decoding, since the cut at `max + 1` can split a character.
    if buf.len() as u64 > max {
        return Err(std::io::Error::other(format!(
            "input exceeds maximum size ({max} bytes)"
        )));
    }
    String::from_utf8(buf).map_err(std::io::Error::other)
}

/// Every fixed name a run writes into its directory. A refusal names the first one found.
const ARTIFACTS: [&str; 6] = [
    "manifest.json",
    "brief.md",
    "index.md",
    "status.json",
    "sources.json",
    "trace.jsonl",
];

/// Refuses a directory that holds one of `ARTIFACTS` or a file named like a member's, which a
/// new run would replace, or a lock. With `locked` the caller holds the lock, so it is skipped
/// and the answer is final.
pub(super) fn check_unused(dir: &std::path::Path, locked: bool) -> Result<(), String> {
    let lock = (!locked).then_some(super::run::LOCK);
    let mut entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    // Only a regular file is lost: a link is replaced where it stands, and a directory fails
    // the write.
    let members = entries
        .any(|e| {
            super::sub::seat_named(e.file_name().as_encoded_bytes())
                && e.file_type().is_ok_and(|t| t.is_file())
        })
        .then_some("a member's file");
    match ARTIFACTS
        .into_iter()
        .chain(lock)
        .find(|n| std::fs::symlink_metadata(dir.join(n)).is_ok())
        .or(members)
    {
        Some(name) => Err(format!(
            "--out {} already contains {name}; pass an empty or new directory",
            dir.display()
        )),
        None => Ok(()),
    }
}

/// Resolves `--out` and returns the path it checked, which is the one to write to. Refuses `/`,
/// `$HOME`, anything inside `.git`, a leaf that is a link or not a directory, a directory holding
/// one of `ARTIFACTS` or a lock, a path below a run directory of the state root, and a path
/// `sanitize` would alter. The deepest existing ancestor is canonicalized, so the checks apply
/// to the real path behind any link.
pub fn check_out(p: &std::path::Path) -> Result<PathBuf, String> {
    use std::path::Component;
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("cannot resolve --out: {e}"))?
            .join(p)
    };
    // `..` is resolved lexically, as a shell's `cd` does: the leaf usually does not exist yet.
    let mut real = PathBuf::new();
    for c in abs.components() {
        match c {
            Component::ParentDir => {
                real.pop();
            }
            Component::CurDir => {}
            c => real.push(c),
        }
    }
    // Checked with `lstat`: followed, a planted `run -> /their/dir` would pass every check below.
    if let Ok(m) = std::fs::symlink_metadata(&real) {
        if m.file_type().is_symlink() {
            return Err(format!(
                "--out {} is a symbolic link; pass the directory it names",
                real.display()
            ));
        }
        if !m.is_dir() {
            return Err(format!("--out {} is not a directory", real.display()));
        }
        check_unused(&real, false)?;
    }
    let mut existing = real.clone();
    let mut tail = Vec::new();
    while !existing.exists() {
        match (existing.file_name(), existing.parent()) {
            (Some(name), Some(parent)) => {
                tail.push(name.to_os_string());
                existing = parent.to_path_buf();
            }
            _ => break,
        }
    }
    if !existing.is_dir() {
        return Err(format!(
            "--out {}: {} is not a directory",
            p.display(),
            existing.display()
        ));
    }
    // A failure is an error: a lexical fallback would check a link's name in place of its target.
    let canonical = existing
        .canonicalize()
        .map_err(|e| format!("cannot resolve --out {}: {e}", existing.display()))?;
    real = tail.iter().rev().fold(canonical, |p, name| p.join(name));

    if real.parent().is_none() {
        return Err(format!("refusing to write to {}", real.display()));
    }
    // `prune` removes a whole run directory of the state root, with any run nested in it.
    let nested_in = |root: PathBuf| {
        let mut below = real.strip_prefix(root).ok()?.components();
        let run = below.next()?.as_os_str().to_str()?;
        (super::util::is_run_id(run) && below.next().is_some()).then(|| run.to_string())
    };
    if let Some(run) = state_dir()
        .ok()
        .and_then(|r| r.canonicalize().ok())
        .and_then(nested_in)
    {
        return Err(format!(
            "--out {} is inside the run {run}; pass a directory outside it",
            real.display()
        ));
    }
    // Compared without case, as NTFS and APFS match names.
    if real
        .components()
        .any(|c| c.as_os_str().eq_ignore_ascii_case(".git"))
    {
        return Err(format!(
            "refusing to write inside a .git directory: {}",
            real.display()
        ));
    }
    // Both are canonical, so a verbatim prefix or a symlinked home cannot hide a match.
    let home = home_dir().and_then(|h| h.canonicalize().ok());
    if home.is_some_and(|h| h == real) {
        return Err("refusing to write directly to $HOME".into());
    }
    // Published paths are sanitized, and one `sanitize` alters would name another directory.
    match real.to_str() {
        Some(s) if super::util::sanitize(s) == s => Ok(real),
        _ => Err(format!(
            "--out {} holds invisible, control or non-UTF-8 characters; pass a plain path",
            real.display()
        )),
    }
}

/// `GET /api/v1/key`, which is free. Refuses a rejected key (401), a 402, a management key (it
/// cannot run a model), a key whose limit is used up and a spent budget. The response does not
/// hold the account balance, so a member can still get a 402. A failed request lets the run go
/// on, and so does any other status: the route documents no 403.
pub fn check_credit(base: &str, key: &str) -> Result<(), Refusal> {
    let agent = crate::api::agent(PREFLIGHT_SECS);
    let url = format!("{base}/api/v1/key");
    let headers = [("Authorization", format!("Bearer {key}"))];
    let Ok(r) = crate::api::get_raw(&agent, &url, &headers, 64 * 1024) else {
        return Ok(());
    };
    match r.status {
        401 => Err(Refusal::auth("OpenRouter rejected the API key (401)")),
        402 => Err(Refusal::credit(
            "OpenRouter credit exhausted (402 Payment Required)",
        )),
        200 => {
            let v = crate::query::parse_json(&r.body).unwrap_or(Value::Null);
            let d = &v["data"];
            let spent = |v: &Value| v.as_f64().is_some_and(|rem| rem <= 0.0);
            // `limit` is the key's own. `effective_budget` is whichever budget blocks first.
            if d["is_management_key"] == true {
                Err(Refusal::auth(
                    "the OpenRouter key is a management key, which cannot run a model; use an \
                     API key",
                ))
            } else if d["limit"].is_number() && spent(&d["limit_remaining"]) {
                Err(Refusal::credit(
                    "OpenRouter credit exhausted (limit_remaining is 0)",
                ))
            } else if spent(&d["effective_budget"]["remaining_usd"]) {
                Err(Refusal::credit(
                    "OpenRouter budget is spent (effective_budget.remaining_usd is 0)",
                ))
            } else {
                Ok(())
            }
        }
        _ => Ok(()),
    }
}

const PREFLIGHT_SECS: u64 = 15;

/// A refusal from `plan`, with the exit code of a run whose members fail for the same reason.
pub struct Refusal {
    pub message: String,
    pub exit: i32,
    /// The class of fault, for a machine reader: `auth`, `credit` or `invalid_request`.
    pub kind: &'static str,
}

impl Refusal {
    fn at(exit: i32, kind: &'static str, message: &str) -> Self {
        Refusal {
            message: message.to_string(),
            exit,
            kind,
        }
    }
    fn auth(message: &str) -> Self {
        Self::at(3, "auth", message)
    }
    fn credit(message: &str) -> Self {
        Self::at(8, "credit", message)
    }
}

/// The `kind` of every exit-2 refusal, those raised in `main.rs` included.
pub const INVALID_REQUEST: &str = "invalid_request";

/// Every other refusal from `plan` exits 2: no model was called, and the command has to change.
impl From<String> for Refusal {
    fn from(message: String) -> Self {
        Refusal {
            message,
            exit: 2,
            kind: INVALID_REQUEST,
        }
    }
}

/// Refuses a member its provider would reject, judged against the provider's model list: the
/// model id ([`listed_id`]), the effort, the output limit, and on OpenRouter the `zdr=true`
/// filter. A published output limit below the member's lowers `start_tokens` and `cap`; one
/// below `Wire::min_out` is refused. The `zdr=true` list is public: it does not reflect this
/// account's routing settings, and it lists models served only by Safety Retention endpoints. A
/// list that cannot be read skips the check, except on a 401, which is refused.
pub fn check_models(plan: &mut [Route], zdr: bool, effort: Effort) -> Result<(), Refusal> {
    let agent = crate::api::agent(PREFLIGHT_SECS);
    let mut misses = Vec::new();
    for i in 0..plan.len() {
        let w = plan[i].wire;
        let name = w.name;
        if plan[..i].iter().any(|r| r.wire.name == name) {
            continue;
        }
        let rejected = || Refusal::auth(&format!("{name} rejected the API key (401)"));
        let (key, base) = (plan[i].key.clone(), plan[i].base.clone());
        let mut headers = vec![(w.auth.0, format!("{}{key}", w.auth.1))];
        headers.extend(w.headers.iter().map(|(k, v)| (*k, (*v).to_string())));
        // Only OpenRouter's model list has a ZDR filter.
        let filtered = zdr && name == wire::OPENROUTER.name;
        let mine: Vec<(usize, String)> = plan
            .iter()
            .enumerate()
            .filter(|(_, r)| r.wire.name == name)
            .map(|(j, r)| (j, listed_id(r.wire, &r.bare)))
            .collect();
        // A cached list is used only when it lists every member and refuses none. A refusal
        // always comes from a list fetched now.
        let cache_clears_them = |list: &[Served]| {
            mine.iter().all(|(_, id)| {
                list.iter().find(|s| s.id == *id).is_some_and(|s| {
                    (w.rejects)(s, effort).is_none()
                        && s.max_out.is_none_or(|limit| limit >= w.min_out)
                })
            })
        };
        let mut served = cached_roster(name, &base, &key, filtered).unwrap_or_default();
        let mut public = Vec::new();
        if !cache_clears_them(&served) {
            match roster(&agent, w.served, &base, w.models, &headers, filtered) {
                Ok(mut fresh) if !fresh.is_empty() => {
                    // Fetched now, like `fresh`.
                    let read = w.public.and_then(|_| {
                        let or = &wire::OPENROUTER;
                        let b = cfg::base_url(or).ok()?;
                        roster(&agent, or.served, &b, or.models, &[], false).ok()
                    });
                    let lent = w.public.is_none() || read.is_some();
                    public = read.unwrap_or_default();
                    if let Some(ns) = w.public {
                        wire::lend(ns, &mut fresh, &public);
                    }
                    // A list the public one could not complete is not cached: holding ids only,
                    // it would accept every member for `ROSTER_TTL`.
                    if lent {
                        cache_roster(name, &base, &key, filtered, &fresh);
                    }
                    served = fresh;
                }
                // A 401 would fail every member on this provider at its first round. A 403 is
                // let through: an OpenAI key without the model-list scope can still run a model.
                Err(Some(401)) => return Err(rejected()),
                _ => continue,
            }
        }
        // Fetched only to explain a miss: a model served, but not under ZDR, gets its own message.
        let mut unfiltered = None;
        for (j, want) in &mine {
            let want = want.as_str();
            let found = match served.iter().find(|s| s.id == want) {
                Some(s) => Some(s.clone()),
                // A direct provider's list omits the aliases it resolves, so the id is looked up.
                None if name != wire::OPENROUTER.name => {
                    match model_lookup(&agent, w, &base, &headers, want) {
                        Ok(mut m) => {
                            if let (Some(ns), Some(m)) = (w.public, m.as_mut()) {
                                wire::lend(ns, std::slice::from_mut(m), &public);
                            }
                            m
                        }
                        Err(Some(401)) => return Err(rejected()),
                        // An unreadable response skips this member's check.
                        Err(_) => continue,
                    }
                }
                None => None,
            };
            let Some(model) = found else {
                if filtered {
                    let all = unfiltered.get_or_insert_with(|| {
                        roster(&agent, w.served, &base, w.models, &headers, false)
                            .unwrap_or_default()
                    });
                    if all.iter().any(|s| s.id == want) {
                        misses.push(format!(
                            "  {name} serves `{}` but not under zero data retention (member {}); \
                             drop it, or set \"zdr\": false in council.json",
                            shown(want),
                            shown(&plan[*j].slug)
                        ));
                        continue;
                    }
                }
                // Suggested only when exactly one id matches without separators, case or `vendor/`.
                let near: Vec<&String> = served
                    .iter()
                    .map(|s| &s.id)
                    .filter(|s| loose(s) == loose(want) || wire::bare_model(s) == want)
                    .collect();
                misses.push(format!(
                    "  {name} does not serve `{}` (member {}){}",
                    shown(want),
                    shown(&plan[*j].slug),
                    match near.as_slice() {
                        [one] => format!("; did you mean `{}`?", shown(one)),
                        _ => String::new(),
                    }
                ));
                continue;
            };
            if let Some(limit) = model.max_out {
                let route = &mut plan[*j];
                if limit < route.wire.min_out {
                    misses.push(format!(
                        "  {name} limits `{}` to {limit} output tokens, below the {} this \
                         provider needs (member {})",
                        shown(want),
                        route.wire.min_out,
                        shown(&plan[*j].slug)
                    ));
                    continue;
                }
                route.start_tokens = route.start_tokens.min(limit);
                route.cap = route.cap.min(limit);
            }
            if let Some(why) = (w.rejects)(&model, effort) {
                misses.push(format!(
                    "  {name} serves `{}` but {why} (member {})",
                    shown(want),
                    shown(&plan[*j].slug)
                ));
            }
        }
    }
    if misses.is_empty() {
        return Ok(());
    }
    Err(format!(
        "nothing was sent; {}:\n{}",
        if misses.len() == 1 {
            "one member cannot run as asked"
        } else {
            "these members cannot run as asked"
        },
        misses.join("\n")
    )
    .into())
}

/// How long a cached model list is used: long enough that repeated dry runs fetch it once.
pub(super) const ROSTER_TTL: Duration = Duration::from_secs(6 * 60 * 60);

/// A name from config, `-m` or a model list, sanitized and cut to 120 characters for printing.
fn shown(s: &str) -> String {
    super::util::truncate(&super::util::sanitize(s), 120)
}

/// Shared with `sub::stale_rosters`, which deletes by it.
pub(super) const ROSTER_PREFIX: &str = "roster-";

/// A model list's cache file. Its name carries the provider, a hash of the base URL and the key
/// (another account may be served another list), and whether the list is ZDR-filtered.
fn roster_cache(wire: &str, base: &str, key: &str, zdr_only: bool) -> Option<PathBuf> {
    let name = format!(
        "{ROSTER_PREFIX}{wire}-{}{}.json",
        super::util::sha256_short(format!("{base}\n{key}").as_bytes()),
        if zdr_only { "-zdr" } else { "" }
    );
    Some(state_dir().ok()?.join("cache").join(name))
}

/// A model list cached less than [`ROSTER_TTL`] ago.
fn cached_roster(wire: &str, base: &str, key: &str, zdr_only: bool) -> Option<Vec<Served>> {
    let p = roster_cache(wire, base, key, zdr_only)?;
    if std::fs::metadata(&p)
        .ok()?
        .modified()
        .ok()?
        .elapsed()
        .ok()?
        > ROSTER_TTL
    {
        return None;
    }
    // `read_artifact` refuses a link: bx wrote this name as a regular file.
    serde_json::from_str(&super::util::read_artifact(&p, super::util::MAX_LOCAL_FILE).ok()?).ok()
}

/// A failed write is ignored: the next run fetches the list again. The directory is made with
/// `make_private_dir`, since a run with `--out` can create the state root here.
pub(super) fn cache_roster(wire: &str, base: &str, key: &str, zdr_only: bool, models: &[Served]) {
    let Some(p) = roster_cache(wire, base, key, zdr_only) else {
        return;
    };
    if p.parent()
        .is_some_and(|d| super::run::make_private_dir(d).is_ok())
        && let Ok(body) = serde_json::to_string(models)
    {
        super::output::write_private(&p, &body).ok();
    }
}

/// One provider's model list, with the limits it publishes (OpenAI publishes ids only, so its limits
/// are `None`). At most 8 MiB of the body is read. `Err` holds the status when it is not 200.
fn roster(
    agent: &ureq::Agent,
    read: fn(&Value) -> Option<Served>,
    base: &str,
    path: &str,
    headers: &[(&str, String)],
    zdr_only: bool,
) -> Result<Vec<Served>, Option<u16>> {
    let url = format!("{base}{path}{}", if zdr_only { "?zdr=true" } else { "" });
    let r = crate::api::get_raw(agent, &url, headers, 8 << 20).map_err(|_| None)?;
    // A non-200 is an error even when its body has a `data` array.
    if r.status != 200 {
        return Err(Some(r.status));
    }
    let v = crate::query::parse_json(&r.body).map_err(|_| None)?;
    Ok(v["data"]
        .as_array()
        .ok_or(None)?
        .iter()
        .filter_map(read)
        .collect())
}

/// `GET {models}/{id}`: one model's record, which resolves an alias the list omits. `Ok(None)`
/// is a 404. `Err` is any other failure, with the status when it is not 200, as in [`roster`].
fn model_lookup(
    agent: &ureq::Agent,
    w: &wire::Wire,
    base: &str,
    headers: &[(&str, String)],
    id: &str,
) -> Result<Option<Served>, Option<u16>> {
    let path = w.models.split('?').next().unwrap_or(w.models);
    let url = format!("{base}{path}/{id}");
    let r = crate::api::get_raw(agent, &url, headers, 1 << 20).map_err(|_| None)?;
    match r.status {
        200 => crate::query::parse_json(&r.body)
            .ok()
            .and_then(|v| (w.served)(&v))
            .map(Some)
            .ok_or(None),
        404 => Ok(None),
        s => Err(Some(s)),
    }
}

/// The id as the provider's model list has it: the id sent, on OpenRouter without the routing
/// suffixes (`:nitro`, `:floor`, `:exacto`), which `/models` does not list. Any other suffix
/// (`:free`) stays.
fn listed_id(w: &wire::Wire, bare: &str) -> String {
    let id = (w.id)(bare);
    if w.name != wire::OPENROUTER.name {
        return id.into_owned();
    }
    let mut parts = id.split(':');
    let base = parts.next().unwrap_or(&id);
    parts
        .filter(|v| !["nitro", "floor", "exacto"].contains(v))
        .fold(base.to_string(), |id, v| id + ":" + v)
}

/// An id reduced to its lowercase letters and digits, to match ids that differ only in
/// separators: OpenRouter's `claude-fable-5.1` is Anthropic's `claude-fable-5-1`.
fn loose(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Everything `plan` decided about one member.
pub struct Route {
    /// The model id after alias resolution, prefix included. The run's files report it.
    pub slug: String,
    /// `slug` without its `direct:`/`openrouter:` prefix. `rates` is keyed by it.
    pub bare: String,
    pub wire: &'static wire::Wire,
    pub key: String,
    pub base: String,
    /// The first round's output limit: the task's `max_tokens`, raised to `Wire::min_out`, then
    /// lowered to the limit the provider publishes for this model.
    pub start_tokens: u32,
    /// The highest output limit a truncated round escalates to: `MODEL_MAX_OUT`, or the limit
    /// the provider publishes for this model when that is lower.
    pub cap: u32,
    /// The rate, for a member called directly that has one. See `rate_of`.
    pub rate: Option<cfg::Rate>,
}

/// A member's rate, by `Route::bare`. `None` through OpenRouter, whose endpoints differ in price.
pub fn rate_of(c: &cfg::Council, w: &wire::Wire, bare: &str) -> Option<cfg::Rate> {
    if w.name == wire::OPENROUTER.name {
        return None;
    }
    cfg::rate_for(c, bare)
}

/// A high estimate of the run's cost, and the number of members with no rate, whose model cost
/// it leaves out. It assumes every member uses every round at `cap`, on every attempt. The output
/// part is an upper bound. The input part assumes four bytes per token and one search result per
/// round, and a run can exceed it.
pub fn worst_case(c: &cfg::Council, plan: &[Route], t: &task::Task, brief: &str) -> (f64, usize) {
    let steps = f64::from(t.steps());
    // A 200 that carries an error is billed, then retried.
    let attempts = f64::from(super::member::MAX_RETRIES + 1);
    let seed = (brief.len() / 4) as f64;
    let result = (super::search::MAX_RESULT_CHARS / 4) as f64;
    let rated: Vec<f64> = plan
        .iter()
        .filter_map(|r| {
            let [inp, out, _] = r.rate?;
            // `cap`, because a truncated round escalates to it.
            let per_round = f64::from(r.cap);
            // Each round sends the prompt again, with every earlier reply and search result.
            let input = seed * steps + (per_round + result) * steps * (steps - 1.0) / 2.0;
            // `clamp_completion` accepts up to `cap * PARALLEL_LEGS` output tokens per round.
            let output = per_round * steps * out * super::types::PARALLEL_LEGS as f64;
            // Priced at the cache-write rate (1.25x), which a first round pays on its whole prompt.
            Some(attempts * (input * inp * 1.25 + output) / 1e6)
        })
        .collect();
    let per_call = cfg::brave_price(c).unwrap_or(0.0);
    let brave = per_call * f64::from(t.max_searches) * plan.len() as f64;
    // An empty `sum` is `-0.0`, which prints as `$-0.00`. Adding `brave` makes it `0.0`.
    let total = brave + rated.iter().sum::<f64>();
    (total, plan.len() - rated.len())
}

#[cfg(test)]
#[path = "resolve_tests.rs"]
mod tests;

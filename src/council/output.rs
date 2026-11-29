//! Builds the manifest, `index.md`, the text form, `sources.json`, the transcripts and the history
//! rows, reads the history log, and writes the reply files.
//!
//! The JSON is built with `build_json_body`, which drops `None` fields. `derive(Serialize)` would
//! need an attribute on every optional field.

use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::Path;

use super::types::{Item, Member, Outcome, Reason};
use super::wire;
use crate::query::build_json_body;

pub struct RunInfo {
    pub id: String,
    pub dir: std::path::PathBuf,
    pub task: String,
    pub task_source: String,
    pub prompt_sha: String,
    pub elapsed_ms: u128,
    pub required: usize,
    pub exit: i32,
    /// Writes this run attempted that failed, on any thread.
    pub log_write_errors: u32,
    /// Trace events dropped by the full queue. It is lossy by design, so they are not write errors.
    pub trace_dropped: u32,
    pub brave_usd: Option<f64>,
    /// The run's spending limit.
    pub max_usd: f64,
    /// Whether the run asked for ZDR. Each member records the mechanism its provider applies.
    pub zdr: bool,
    /// `sources.json`, set once it is written. Without it each member's entry carries its URLs.
    pub sources_file: Option<std::path::PathBuf>,
    /// `index.md`, set only once it is written.
    pub index_file: Option<std::path::PathBuf>,
}

/// Rounds a computed cost to the microdollar. The spending limit is not rounded: `{}` prints the
/// shortest decimal that round-trips, so `7` stays `7` and a tiny limit does not print as `0`.
pub(super) fn micro(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

/// Seconds, to one decimal.
fn secs1(d: std::time::Duration) -> f64 {
    (d.as_millis() as f64 / 100.0).round() / 10.0
}

fn usd(v: f64) -> Value {
    json!(micro(v))
}

/// One schema for a member and the run total.
fn tokens(u: &super::types::Usage) -> Value {
    build_json_body(&[
        ("prompt", Some(u.prompt.into())),
        ("completion", Some(u.completion.into())),
        ("reasoning", u.reasoning.map(Into::into)),
        ("cache_read", u.cache_read.map(Into::into)),
        ("cache_write", u.cache_write.map(Into::into)),
    ])
}

/// The share of input tokens read from cache. `None` with no input, which would divide by zero.
fn hit_rate(prompt: u64, cache_read: Option<u64>) -> Option<Value> {
    let read = cache_read?;
    (prompt > 0).then(|| json!(((read as f64 / prompt as f64) * 1000.0).round() / 1000.0))
}

/// One provider's retention entry, as the dry run and the manifest both print it.
pub(super) fn retention_json(w: &'static wire::Wire, zdr: bool) -> Value {
    let r = wire::retention_of(w, zdr);
    json!({"requested_zdr": zdr, "mechanism": r.mechanism})
}

fn member_json(m: &Member, limits: Value, zdr: bool, split: bool) -> Value {
    let (status, reason, error, action, partial) = match &m.outcome {
        Outcome::Delivered { partial_grounding } => {
            ("delivered", None, None, None, Some(*partial_grounding))
        }
        Outcome::Rejected {
            reason,
            error,
            status,
        } => (
            "rejected",
            Some(reason.name()),
            Some(error.clone()),
            Some(reason.action(*status)),
            None,
        ),
    };
    build_json_body(&[
        ("model", Some(m.model.as_str().into())),
        ("served_model", m.served_model.clone().map(Into::into)),
        ("provider", m.provider.clone().map(Into::into)),
        ("transport", Some(m.transport.into())),
        // Looked up by the provider the request went to. `doctor` prints the `detail`.
        (
            "retention",
            wire::wire_for(m.transport)
                .ok()
                .map(|w| retention_json(w, zdr)),
        ),
        ("status", Some(status.into())),
        ("reason", reason.map(Into::into)),
        ("error", error.map(Into::into)),
        ("action", action.map(Into::into)),
        ("partial_grounding", partial.map(Into::into)),
        // Only when the file exists, because every write of it may have failed.
        (
            "file",
            m.path
                .is_file()
                .then(|| super::util::sanitize(&m.path.display().to_string()).into()),
        ),
        // The `.md.partial` beside a reply holds billed text that the reply lacks.
        (
            "draft_file",
            Some(m.path.with_extension("md.partial"))
                .filter(|d| d.is_file())
                .map(|d| super::util::sanitize(&d.display().to_string()).into()),
        ),
        ("chars", Some(m.chars().into())),
        ("rounds", Some(m.rounds.into())),
        ("retries", Some(m.retries.into())),
        ("tokens", Some(tokens(&m.usage))),
        (
            "cache",
            hit_rate(m.usage.prompt, m.usage.cache_read).map(|h| json!({"hit_rate": h})),
        ),
        (
            "cost",
            Some(json!({"llm_usd": m.cost_usd.map(usd), "source": m.cost_source})),
        ),
        (
            "brave",
            // `calls` counts attempts and `sent` counts the searches that were billed.
            Some(json!({"calls": m.searches, "sent": m.brave_calls,
                        "grounded": m.grounded, "errors": m.search_errors})),
        ),
        // The URLs go here only without `sources.json`, because they would fill stdout.
        ("sources", (!split).then(|| m.sources.clone().into())),
        ("sources_count", Some(m.sources.len().into())),
        ("sources_shared", Some(m.sources_shared.into())),
        ("transcript", m.transcript.clone().map(Into::into)),
        ("limits", Some(limits)),
        ("terminated_by", Some(m.terminated_by.into())),
        ("finish_reason", Some(m.finish.into())),
        ("elapsed_ms", Some((m.elapsed.as_millis() as u64).into())),
    ])
}

/// Each key is named for the flag that sets it. `min_reply_chars` has no flag: a task sets it, and
/// it is the threshold behind `no_answer`. The delivery check counts the trimmed reply.
fn limits_json(
    m: &Member,
    max_searches: u32,
    max_steps: u32,
    max_seconds: u64,
    min_reply_chars: usize,
) -> Value {
    json!({
        // `limit` is the output limit at the start, `reached` the highest it was raised to.
        "max_tokens": {"limit": m.max_tokens, "reached": m.max_tokens_reached,
                       "peak_round": m.peak_round, "escalations": m.escalations},
        "max_searches": {"limit": max_searches, "used": m.searches},
        "max_steps": {"limit": max_steps, "used": m.rounds},
        "max_seconds": {"limit": max_seconds, "used": secs1(m.elapsed)},
        "min_reply_chars": {"limit": min_reply_chars},
    })
}

/// Members in requested order, so two runs of one command diff cleanly.
pub fn manifest(
    r: &RunInfo,
    ms: &[Member],
    max_searches: u32,
    max_steps: u32,
    max_seconds: u64,
    min_reply_chars: usize,
) -> Value {
    let delivered = ms.iter().filter(|m| m.outcome.delivered()).count();
    let mut total = super::types::Usage::default();
    for m in ms {
        total.add(&m.usage);
    }
    let known: Vec<f64> = ms.iter().filter_map(|m| m.cost_usd).collect();
    // The sum of the rounded costs, so the parts add up. `publishable_usd` checks it for overflow.
    let total_usd = (!known.is_empty())
        .then(|| known.iter().copied().map(micro).sum::<f64>())
        .and_then(super::cfg::publishable_usd);
    // A member with no cost or a partial one, an overflow or unpriced searches leave it unknown.
    let any_unknown = ms
        .iter()
        .any(|m| m.cost_usd.is_none() || m.cost_source.ends_with("_partial"))
        || (!known.is_empty() && total_usd.is_none())
        || (r.brave_usd.is_none() && ms.iter().any(|m| m.brave_calls > 0));
    let sources: HashSet<&str> = ms
        .iter()
        .flat_map(|m| m.sources.iter().map(String::as_str))
        .collect();

    build_json_body(&[
        // Bumped when a field changes meaning or is removed. Adding a field does not bump it.
        ("schema", Some(2.into())),
        ("run", Some(r.id.as_str().into())),
        ("dir", Some(r.dir.display().to_string().into())),
        (
            "state",
            Some(
                match (delivered, delivered >= r.required) {
                    (_, true) => "ok",
                    (0, _) => "failed",
                    _ => "partial",
                }
                .into(),
            ),
        ),
        ("exit", Some(r.exit.into())),
        ("task", Some(r.task.as_str().into())),
        ("task_source", Some(r.task_source.as_str().into())),
        ("prompt_sha", Some(r.prompt_sha.as_str().into())),
        ("elapsed_ms", Some((r.elapsed_ms as u64).into())),
        (
            "quorum",
            Some(json!({"delivered": delivered, "total": ms.len(),
                        "required": r.required, "ok": delivered >= r.required})),
        ),
        ("hint", Some(hint(r, ms, delivered).into())),
        (
            "index",
            r.index_file
                .as_ref()
                .map(|p| p.display().to_string().into()),
        ),
        (
            "sources_file",
            r.sources_file
                .as_ref()
                .map(|p| p.display().to_string().into()),
        ),
        ("log_write_errors", Some(r.log_write_errors.into())),
        ("trace_dropped", Some(r.trace_dropped.into())),
        (
            "cost",
            Some(json!({
                "llm_usd": total_usd.map(usd),
                "brave_usd": r.brave_usd.map(usd),
                "cost_unknown": any_unknown,
                // Unrounded; see `micro`.
                "max_usd": r.max_usd,
            })),
        ),
        ("cost_source", Some(cost_source(ms).into())),
        ("tokens", Some(tokens(&total))),
        (
            "cache",
            hit_rate(total.prompt, total.cache_read).map(|h| json!({"hit_rate": h})),
        ),
        (
            "rounds",
            Some(ms.iter().map(|m| u64::from(m.rounds)).sum::<u64>().into()),
        ),
        (
            "brave",
            Some(json!({
                "calls": ms.iter().map(|m| m.searches).sum::<u32>(),
                "sent": ms.iter().map(|m| m.brave_calls).sum::<u32>(),
                "grounded": ms.iter().map(|m| m.grounded).sum::<u32>(),
                "errors": ms.iter().map(|m| m.search_errors).sum::<u32>(),
                "unique_urls": sources.len(),
            })),
        ),
        (
            "members",
            Some(Value::Array(
                ms.iter()
                    .map(|m| {
                        let limits =
                            limits_json(m, max_searches, max_steps, max_seconds, min_reply_chars);
                        member_json(m, limits, r.zdr, r.sources_file.is_some())
                    })
                    .collect(),
            )),
        ),
    ])
}

/// The members' common `cost_source`, or `mixed` when they differ.
fn cost_source(ms: &[Member]) -> &'static str {
    match ms.split_first() {
        None => "unknown",
        Some((first, rest)) if rest.iter().all(|m| m.cost_source == first.cost_source) => {
            first.cost_source
        }
        _ => "mixed",
    }
}

/// The field an agent acts on: the count delivered, what to do next, then the `-m` list to retry.
fn hint(r: &RunInfo, ms: &[Member], delivered: usize) -> String {
    let retryable: Vec<&str> = ms
        .iter()
        .filter_map(|m| match &m.outcome {
            Outcome::Rejected { reason, status, .. } if reason.action(*status) == "retry" => {
                Some(m.model.as_str())
            }
            _ => None,
        })
        .collect();
    let mut s = format!("{delivered} of {} delivered.", ms.len());
    if delivered > 0
        && let Some(index) = &r.index_file
    {
        s.push_str(&format!(" Read {} first.", index.display()));
    }
    // Members stopped by the spending limit are named even when the quorum is met. They are left
    // out of the retry list, because the same command would stop at the same limit.
    let capped: Vec<&str> = ms
        .iter()
        .filter_map(|m| match &m.outcome {
            Outcome::Rejected {
                reason: Reason::Cost,
                ..
            } => Some(m.model.as_str()),
            _ => None,
        })
        .collect();
    if !capped.is_empty() {
        s.push_str(&format!(
            " Stopped at --max-usd {}: {}. Raise --max-usd and re-run {}.",
            r.max_usd,
            capped.join(","),
            if capped.len() == 1 { "it" } else { "them" }
        ));
    }
    if !retryable.is_empty() {
        // An unchanged retry would stop at the same time limit.
        if ms.iter().any(
            |m| matches!(&m.outcome, Outcome::Rejected { reason, .. } if *reason == Reason::Budget),
        ) {
            s.push_str(" Raise --max-seconds for any member it stopped.");
        }
        let list = retryable.join(",");
        // Quoted when it starts with `~`, which a shell would expand or refuse.
        let q = if list.starts_with('~') { "\"" } else { "" };
        s.push_str(&format!(" Retry the rest with: -m {q}{list}{q}"));
    }
    // Mixed reasons have no single remedy.
    if ms
        .iter()
        .all(|m| matches!(&m.outcome, Outcome::Rejected { reason, .. } if *reason == Reason::Empty))
    {
        s.push_str(" Every member returned no text; retrying unchanged cannot help.");
    }
    s
}

/// A per-member index, so a reader can choose which replies to open.
pub fn index_md(r: &RunInfo, ms: &[Member]) -> String {
    let mut s = format!("# run {}\n\ntask: {}\n\n", r.id, r.task);
    for m in ms {
        let file = match m.path.file_name() {
            Some(f) if m.path.is_file() => {
                let f = f.to_string_lossy();
                format!("[{f}]({f})")
            }
            _ => "no file".into(),
        };
        match &m.outcome {
            Outcome::Delivered { partial_grounding } => s.push_str(&format!(
                "- **{}** · {} · {} chars · {}/{} searches found results{}\n",
                m.model,
                file,
                m.chars(),
                m.grounded,
                m.searches,
                if *partial_grounding {
                    " · ⚠ some searches failed"
                } else {
                    ""
                }
            )),
            // A rejected member's reply is written too, so it is linked and sized here. The error
            // is provider text, so it goes on one line inside backticks.
            Outcome::Rejected {
                reason,
                error,
                status,
            } => s.push_str(&format!(
                "- ~~`{}`~~ · **{}**: `{}` (`{}`) · {} · {} chars\n",
                m.model,
                reason.name(),
                error.replace(['\n', '\r'], " ").replace('`', "'"),
                reason.action(*status),
                file,
                m.chars()
            )),
        }
    }
    s
}

pub fn text(r: &RunInfo, ms: &[Member]) -> String {
    let delivered = ms.iter().filter(|m| m.outcome.delivered()).count();
    let mut s = format!(
        "council: {delivered}/{} delivered · {}s → {}\n",
        ms.len(),
        r.elapsed_ms / 1000,
        r.dir.display()
    );
    for m in ms {
        s.push_str(&match &m.outcome {
            Outcome::Delivered { .. } => {
                format!("  delivered  {} · {} chars\n", m.model, m.chars())
            }
            Outcome::Rejected { reason, .. } => {
                format!("  rejected   {} · {}\n", m.model, reason.name())
            }
        });
    }
    s
}

/// One `history.jsonl` line per member, appended as each completes.
pub fn history_line(r: &RunInfo, m: &Member) -> Value {
    build_json_body(&[
        // Bumped like the manifest's. A row without it is version 1.
        ("schema", Some(2.into())),
        ("ts", Some(super::util::iso8601_now().into())),
        ("run", Some(r.id.as_str().into())),
        // `--out` can put a run anywhere, so the id alone cannot find it.
        ("dir", Some(r.dir.display().to_string().into())),
        ("task", Some(r.task.as_str().into())),
        ("model", Some(m.model.as_str().into())),
        ("served_model", m.served_model.clone().map(Into::into)),
        ("provider", m.provider.clone().map(Into::into)),
        ("task_source", Some(r.task_source.as_str().into())),
        ("prompt_sha", Some(r.prompt_sha.as_str().into())),
        ("transport", Some(m.transport.into())),
        (
            "status",
            Some(
                if m.outcome.delivered() {
                    "delivered"
                } else {
                    "rejected"
                }
                .into(),
            ),
        ),
        (
            "reason",
            match &m.outcome {
                Outcome::Rejected { reason, .. } => Some(reason.name().into()),
                Outcome::Delivered { .. } => None,
            },
        ),
        ("chars", Some(m.chars().into())),
        ("rounds", Some(m.rounds.into())),
        ("searches", Some(m.searches.into())),
        ("grounded", Some(m.grounded.into())),
        ("cost_usd", m.cost_usd.map(usd)),
        ("cost_source", Some(m.cost_source.into())),
        ("elapsed_s", Some(json!(secs1(m.elapsed)))),
        ("terminated_by", Some(m.terminated_by.into())),
        ("retries", Some(m.retries.into())),
        ("peak_round", Some(m.peak_round.into())),
        ("escalations", Some(m.escalations.into())),
        (
            "cache_hit_rate",
            hit_rate(m.usage.prompt, m.usage.cache_read),
        ),
    ])
}

// ── Reading it back ──────────────────────────────────────────────────
//
// Kept beside `history_line`, so whoever renames a field sees the reader.

pub const HISTORY: &str = "history.jsonl";

/// Verdicts have their own file beside the log.
pub const SCORES: &str = "scores.jsonl";

/// The most a reader takes of either log, from its end, because `prune` never trims them.
pub const MAX_HISTORY: u64 = 2 * 1024 * 1024;

/// One line, borrowed from its buffer. A line whose borrowed field holds a JSON escape fails to
/// parse and is skipped; `panel_slugs` refuses such a model id anyway.
#[derive(serde::Deserialize)]
pub struct Row<'a> {
    pub run: &'a str,
    pub model: &'a str,
    /// Owned, because a frontmatter `name:` may hold an escape. Empty on older rows.
    #[serde(default)]
    pub task: String,
    /// Absent when no price was published.
    #[serde(default)]
    pub cost_usd: Option<f64>,
    #[serde(default)]
    pub cost_source: &'a str,
}

/// Every line that parses; the rest are skipped. `schema` is not read.
pub fn rows(buf: &str) -> Vec<Row<'_>> {
    buf.lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

/// One verdict, joined to its run by `dir`, because two `--out` runs can share a directory name or
/// a run id. `dir` is owned, because a Windows path holds JSON escapes and cannot be borrowed.
#[derive(serde::Deserialize)]
struct Score {
    dir: String,
    useful: bool,
}

/// Verdicts by run directory. The later of two for one run wins: `insert` documents that it
/// replaces the earlier value, and `collect` documents no order.
pub fn scores(buf: &str) -> std::collections::HashMap<String, bool> {
    buf.lines()
        .filter_map(|l| serde_json::from_str::<Score>(l).ok())
        .fold(std::collections::HashMap::new(), |mut m, s| {
            m.insert(s.dir, s.useful);
            m
        })
}

/// A published, complete cost. Partial costs and `unbilled` zeros would pull the statistics down.
fn sample(r: &Row) -> Option<f64> {
    r.cost_usd
        .filter(|_| !r.cost_source.ends_with("_partial") && r.cost_source != "unbilled")
        .and_then(super::cfg::publishable_usd)
}

/// What a set of past runs cost. `n` counts the samples that have a cost.
pub struct Stats {
    pub n: usize,
    pub p50: f64,
    pub p90: f64,
    pub max: f64,
}

/// Nearest rank, so every figure is a cost some run had. The rank is `ceil(p·n)` in integer
/// arithmetic, which a float cast can get one high. `total_cmp` sorts a NaN without a panic.
fn stats(v: &mut [f64]) -> Option<Stats> {
    // With fewer than three samples, p50 is the minimum or the maximum.
    let n = v.len();
    if n < 3 {
        return None;
    }
    v.sort_unstable_by(f64::total_cmp);
    let at = |num: usize, den: usize| v[(num * n).div_ceil(den).max(1) - 1];
    Some(Stats {
        n,
        p50: at(1, 2),
        p90: at(9, 10),
        max: v[n - 1],
    })
}

/// A `slug` without its `openrouter:` or `direct:` prefix, so one model has one key in the history.
/// `Route::bare` comes from it too.
pub(super) fn bare_slug(slug: &str) -> &str {
    slug.strip_prefix("openrouter:")
        .or_else(|| slug.strip_prefix("direct:"))
        .unwrap_or(slug)
}

pub fn per_model(rows: &[Row], slug: &str) -> Option<Stats> {
    let want = bare_slug(slug);
    let mut v: Vec<f64> = rows
        .iter()
        .filter(|r| bare_slug(r.model) == want)
        .filter_map(sample)
        .collect();
    stats(&mut v)
}

/// What past runs of this panel cost. A run counts when it had every planned member with a complete
/// cost, and only the planned members are summed.
pub fn per_run(rows: &[Row], planned: &[&str]) -> Option<Stats> {
    let mut by_run: Vec<&Row> = rows.iter().collect();
    // Sorted, because two concurrent runs interleave their lines.
    by_run.sort_unstable_by_key(|r| r.run);
    let mut v: Vec<f64> = Vec::new();
    let mut taken: Vec<bool> = Vec::new();
    for g in by_run.chunk_by(|a, b| a.run == b.run) {
        // Each planned member takes its own row: two members can name one model on two providers.
        taken.clear();
        taken.resize(g.len(), false);
        let total: Option<f64> = planned
            .iter()
            .map(|m| {
                let i =
                    (0..g.len()).find(|&i| !taken[i] && bare_slug(g[i].model) == bare_slug(m))?;
                taken[i] = true;
                sample(g[i])
            })
            .sum();
        v.extend(total);
    }
    stats(&mut v)
}

/// `sources.json` holds every member's retrieved URLs, which keeps them off stdout. It derives
/// `Serialize` to borrow the URLs; a `Value` would copy them.
#[derive(serde::Serialize)]
struct SourcesDoc<'a> {
    schema: u8,
    run: &'a str,
    members: Vec<MemberSources<'a>>,
}

#[derive(serde::Serialize)]
struct MemberSources<'a> {
    model: &'a str,
    sources: &'a [String],
}

/// Written for every run, even one that retrieved nothing, since the manifest names it.
pub fn sources_json(r: &RunInfo, ms: &[Member]) -> Option<String> {
    let doc = SourcesDoc {
        schema: 1,
        run: &r.id,
        members: ms
            .iter()
            .map(|m| MemberSources {
                model: &m.model,
                sources: &m.sources,
            })
            .collect(),
    };
    // Serialization cannot fail for this shape. If it did, `None` would send the caller to its
    // fallback.
    serde_json::to_string(&doc).ok()
}

/// Counts each member's URLs that another member also retrieved, which does not show agreement.
pub fn mark_shared(ms: &mut [Member]) {
    let sets: Vec<HashSet<&str>> = ms
        .iter()
        .map(|m| m.sources.iter().map(String::as_str).collect())
        .collect();
    let shared: Vec<usize> = (0..ms.len())
        .map(|i| {
            sets[i]
                .iter()
                .filter(|u| {
                    sets.iter()
                        .enumerate()
                        .any(|(j, s)| j != i && s.contains(*u))
                })
                .count()
        })
        .collect();
    for (m, n) in ms.iter_mut().zip(shared) {
        m.sources_shared = n;
    }
}

/// One member's conversation, in order. The model's messages go in as received, less what `scrub`
/// removes, so a transcript can be compared with the bytes sent.
pub fn transcript(model: &str, items: &[Item], secrets: &[String]) -> String {
    // Built as a string, because `json!` would re-parse each `RawValue` and change its bytes.
    let mut out = format!("{{\"model\":{},\"turns\":[", json!(model));
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        match item {
            Item::Seed(t) => out.push_str(&json!({"role": "seed", "text": t}).to_string()),
            Item::Nudge(t) => out.push_str(&json!({"role": "nudge", "text": t}).to_string()),
            Item::Assistant(raw) => {
                out.push_str(r#"{"role":"assistant","content":"#);
                out.push_str(raw.get());
                out.push('}');
            }
            Item::Result { id, body, is_error } => out.push_str(
                &json!({"role": "tool_result", "id": id, "is_error": is_error, "body": body})
                    .to_string(),
            ),
        }
    }
    out.push_str("]}");
    // `serde_json` escapes only C0, `"` and `\`. `scrub` strips raw DEL, C1 and the format
    // characters from the whole document.
    super::util::scrub(&out, secrets)
}

/// Text for the one-line HTML comment header, which `--` could close and a newline would end.
fn one_line(s: &str) -> String {
    s.replace(['\n', '\r'], " ").replace("--", "‑‑")
}

/// The end of a draft's first line. A finished reply's header cannot end this way: a model id holds
/// no space, and a `REJECTED` header ends `) -->`.
const DRAFT: &str = " — DRAFT: this member has not finished -->";

/// Whether a member's file is a draft: the text the member had when its run stopped writing.
pub(super) fn is_draft(body: &str) -> bool {
    body.lines().next().is_some_and(|l| l.ends_with(DRAFT))
}

/// Writes a member's text so far to its reply file, until [`write_member`] replaces it.
pub fn write_draft(path: &Path, model: &str, text: &str) -> Result<(), String> {
    write_private(
        path,
        &format!("<!-- {}{DRAFT}\n\n{text}\n", one_line(model)),
    )
}

/// Writes a member's reply file. A rejected member's reply is written too, because it was billed.
pub fn write_member(m: &Member) -> Result<(), String> {
    let header = match &m.outcome {
        Outcome::Delivered { .. } => format!("<!-- {} -->\n\n", one_line(&m.model)),
        Outcome::Rejected { reason, error, .. } => format!(
            "<!-- {} — REJECTED: {} ({}) -->\n\n",
            one_line(&m.model),
            reason.name(),
            one_line(error)
        ),
    };
    write_private(&m.path, &format!("{header}{}\n", m.text))
}

/// Writes a file with mode `0600` through a uniquely named temp file and a rename. The rename
/// replaces a symlink or a file with a wider mode at `path`, and no reader sees half a document.
pub fn write_private(path: &Path, body: &str) -> Result<(), String> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp = path.with_extension(format!("tmp{}-{stamp}", std::process::id()));

    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    // Returns before the cleanup below, which may delete only a temp file this call created.
    let mut f = o
        .open(&tmp)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    // Synced before the rename, which could otherwise reach the disk before the data.
    if let Err(e) = std::io::Write::write_all(&mut f, body.as_bytes()).and_then(|()| f.sync_all()) {
        std::fs::remove_file(&tmp).ok();
        return Err(format!("{}: {e}", path.display()));
    }
    // A failed rename keeps the temp file, a complete synced copy that may hold a billed reply.
    std::fs::rename(&tmp, path)
        .map_err(|e| format!("{}: {e}; the text is in {}", path.display(), tmp.display()))
}

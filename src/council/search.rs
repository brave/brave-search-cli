//! The only tool, `search`, backed by `POST /res/v1/llm/context`.
//!
//! A failed search is a `Found` variant that renders as a marker for the model, and the caller
//! decides grounding by the variant.

use serde_json::{Value, json};
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU16, Ordering};
use std::time::{Duration, Instant};

use crate::query::build_json_body;

use super::util::{sanitize, truncate};
use crate::api::Resp;

/// A query is cut to these, because the Brave Search API answers an over-long one with a 422.
const MAX_QUERY_CHARS: usize = 600;
const MAX_QUERY_WORDS: usize = 75;
const RESULT_COUNT: u32 = 10;
/// The limit on one search result, in JSON-encoded characters of up to 4 bytes each. The first
/// entry's URL, title and framing can exceed it. A result stays in every later round.
pub(super) const MAX_RESULT_CHARS: usize = 64 * 1024;
/// The most source URLs per member, because they can reach the manifest on stdout.
pub(super) const MAX_SOURCES: usize = 64;
/// Generous for a citation; a longer URL is dropped.
pub(super) const MAX_URL_CHARS: usize = 2_048;
const MAX_TITLE_CHARS: usize = 512;
/// Retries per search, because a wait costs less than an ungrounded reply.
const MAX_SEARCH_RETRIES: u32 = 2;
/// The least time that must remain after a retry's wait, for the search itself.
const SEARCH_GRACE: Duration = Duration::from_secs(5);

/// Snippets read per entry. `cap_snippets` limits their text, and this limits their number.
const MAX_SNIPPETS: usize = 128;

pub struct Tool<'a> {
    pub agent: &'a ureq::Agent,
    pub base: &'a str,
    pub key: &'a str,
    /// `--timeout`, the per-request bound.
    pub timeout: Duration,
    /// The Brave status that made search unavailable, shared by the whole run; 0 while search
    /// works. A refused key or a spent quota answers every later search the same way, so none is
    /// sent after it.
    pub down: &'a AtomicU16,
}

pub enum Found {
    /// Retrieved content, with the URLs it came from.
    Text(String, Vec<String>),
    /// A successful search that returned nothing to read.
    Empty,
    /// A failed search: a network fault or an API error.
    Failed(String),
    /// The key, the plan or the quota was refused: no search can succeed for the rest of the run.
    Unavailable(u16),
}

impl Found {
    /// Takes `self`, because the caller moves the text into the conversation.
    pub fn render(self) -> String {
        match self {
            Found::Text(body, _) => body,
            Found::Empty => "(no results)".into(),
            Found::Failed(m) => m,
            Found::Unavailable(s) => format!(
                "(search unavailable: HTTP {s}; no search can run; answer now from what you have)"
            ),
        }
    }

    pub fn is_error(&self) -> bool {
        matches!(self, Found::Failed(_) | Found::Unavailable(_))
    }
}

/// The query, from the first of `query`, `q` and `search_query` that holds a non-empty string.
/// Other keys are ignored. With none of the three, the `Err` is a marker for the model.
pub fn extract_query(args: &str) -> Result<String, String> {
    // `parse_json`, because under `raw_value` serde_json's own parser rewrites an object keyed by
    // its private token.
    let v = crate::query::parse_json(args.trim())
        .map_err(|_| "(malformed tool arguments; send valid JSON)".to_string())?;
    // Arguments encoded twice arrive as a string holding the object.
    let v = match v {
        Value::String(s) => crate::query::parse_json(&s).unwrap_or(Value::String(s)),
        v => v,
    };
    let obj = v
        .as_object()
        .ok_or("(tool arguments must be a JSON object)")?;
    ["query", "q", "search_query"]
        .iter()
        .find_map(|k| Some(obj.get(*k)?.as_str()?.trim()).filter(|q| !q.is_empty()))
        .map(clamp)
        .ok_or_else(|| r#"(no query; send {"query": "…"})"#.into())
}

fn clamp(q: &str) -> String {
    let words: Vec<&str> = q.split_whitespace().take(MAX_QUERY_WORDS).collect();
    words.join(" ").chars().take(MAX_QUERY_CHARS).collect()
}

impl Tool<'_> {
    /// Each request is bounded by `--timeout` or the member's remaining time, whichever is shorter.
    ///
    /// Returns the result and whether the search is billed: only a 200 is. A request that times out
    /// after the API served it is billed and goes uncounted, at most once per search.
    pub fn search(&self, query: &str, budget_left: Duration) -> (Found, bool) {
        let body = json!({"q": query, "count": RESULT_COUNT}).to_string();
        let headers = [("X-Subscription-Token", self.key.to_string())];
        let url = format!("{}/res/v1/llm/context", self.base);
        let started = Instant::now();
        let mut attempt = 0;
        loop {
            // Checked on every attempt, because another member may have set it during the wait.
            let down = self.down.load(Ordering::Relaxed);
            if down != 0 {
                return (Found::Unavailable(down), false);
            }
            let left = budget_left.saturating_sub(started.elapsed());
            if left.is_zero() {
                return (
                    Found::Failed("(search error: time limit reached)".into()),
                    false,
                );
            }
            let sent = crate::api::post_raw(
                self.agent,
                &url,
                &headers,
                body.as_bytes(),
                super::MAX_BODY,
                self.timeout.min(left),
            );
            // A rate limit, a server fault and a dial that never reached the API are retried. None
            // of them is billed.
            let (marker, asked) = match sent {
                Ok(r) if r.status == 200 && r.oversized => {
                    return (
                        Found::Failed("(search error: response too large)".into()),
                        true,
                    );
                }
                Ok(r) if r.status == 200 => return (render(&r), true),
                Ok(r) if latches(&r) => {
                    self.down.store(r.status, Ordering::Relaxed);
                    return (Found::Unavailable(r.status), false);
                }
                Ok(r) if r.status == 429 || r.status >= 500 => {
                    (format!("(search error HTTP {})", r.status), r.retry_after())
                }
                Ok(r) => {
                    return (
                        Found::Failed(format!("(search error HTTP {})", r.status)),
                        false,
                    );
                }
                Err(e) => {
                    // Uncut, because a cut before redaction could leave part of a secret.
                    let text = e.to_string();
                    let marker = format!("(search error: {})", text.lines().next().unwrap_or(""));
                    if !crate::api::is_retryable(&e) {
                        return (Found::Failed(marker), false);
                    }
                    (marker, None)
                }
            };
            let wait = retry_wait(asked);
            // Measured again, because the request may have used most of the time left.
            if attempt == MAX_SEARCH_RETRIES
                || !worth_waiting(wait, budget_left.saturating_sub(started.elapsed()))
            {
                return (Found::Failed(marker), false);
            }
            std::thread::sleep(wait);
            attempt += 1;
        }
    }
}

/// Whether a response means no later search can succeed: a refused key, a plan without this
/// endpoint, or a spent quota. Statuses 401 to 403 always do. For any other status the error code
/// decides, because a 422 can also be an over-long query.
pub(super) fn latches(r: &Resp) -> bool {
    matches!(r.status, 401..=403)
        || crate::query::parse_json(&r.body).is_ok_and(|v| {
            matches!(
                v["error"]["code"].as_str(),
                Some(
                    "SUBSCRIPTION_TOKEN_INVALID"
                        | "SUBSCRIPTION_NOT_FOUND"
                        | "RESOURCE_NOT_ALLOWED"
                        | "OPTION_NOT_IN_PLAN"
                        | "QUOTA_LIMITED"
                        | "USAGE_LIMIT_EXCEEDED"
                        | "CREDIT_EXHAUSTED"
                )
            )
        })
}

/// The wait the response asked for, or one second without a `Retry-After`, plus up to a second of
/// jitter. The jitter spreads out members that hit a rate limit together.
pub(super) fn retry_wait(asked: Option<Duration>) -> Duration {
    let jitter = std::collections::hash_map::RandomState::new().hash_one(()) % 1000;
    asked
        .unwrap_or(Duration::from_secs(1))
        .saturating_add(Duration::from_millis(jitter))
}

/// Whether a wait leaves time for the search after it: the wait is at most half the time left, and
/// more than `SEARCH_GRACE` remains after it.
pub(super) fn worth_waiting(wait: Duration, left: Duration) -> bool {
    wait.saturating_mul(2) <= left && wait.saturating_add(SEARCH_GRACE) < left
}

/// The `YYYY-MM-DD` entry of `sources[url].age`, which gives one date in several forms. It does not
/// go out of date as "76 days ago" does. Found by shape, at any position.
fn iso_day(age: &Value) -> Option<&str> {
    age.as_array()?.iter().find_map(|v| {
        let s = v.as_str()?;
        let b = s.as_bytes();
        (s.len() == 10
            && b[4] == b'-'
            && b[7] == b'-'
            && b.iter()
                .enumerate()
                .all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit()))
        .then_some(s)
    })
}

/// Applies `neutralise` to every string in a value, keys included. Local results pass through
/// without a schema, so any string can hold a closing tag.
fn clean(v: &mut Value) {
    match v {
        Value::String(s) => *s = neutralise(s),
        Value::Array(a) => a.iter_mut().for_each(clean),
        Value::Object(o) => {
            *o = std::mem::take(o)
                .into_iter()
                .map(|(k, mut v)| {
                    clean(&mut v);
                    (neutralise(&k), v)
                })
                .collect();
        }
        _ => {}
    }
}

/// The length of one character in a JSON string. `sanitize` leaves no control character but `\n`
/// and `\t`, so every escape is two characters.
fn escaped_cost(c: char) -> usize {
    usize::from(matches!(c, '"' | '\\' | '\n' | '\t')) + 1
}

/// The length of a string's content once JSON-encoded.
pub(super) fn encoded_len(s: &str) -> usize {
    s.chars().map(escaped_cost).sum()
}

/// Truncates to `budget` characters as JSON-encoded, then appends the truncation note.
fn cut_encoded(s: &str, budget: usize) -> String {
    let (mut used, mut end) = (0usize, 0usize);
    for (i, ch) in s.char_indices() {
        let cost = escaped_cost(ch);
        if used + cost > budget {
            break;
        }
        used += cost;
        end = i + ch.len_utf8();
    }
    format!("{}{}", &s[..end], super::util::TRUNCATED)
}

/// Keeps snippets up to a total encoded `budget`, cutting at most one. Cutting the strings before
/// they are serialized keeps the JSON valid.
fn cap_snippets(snippets: Vec<String>, budget: usize) -> Vec<String> {
    let mut left = budget;
    let mut out = Vec::new();
    for s in snippets {
        if left == 0 {
            break;
        }
        let n = encoded_len(&s);
        out.push(if n <= left { s } else { cut_encoded(&s, left) });
        left = left.saturating_sub(n);
    }
    out
}

/// The JSON document the model reads: the generic results with each page's date, then the local
/// results. It is wrapped in `<search_results>` and neutralized, because `serde_json` does not
/// escape `/` and a closing tag in a snippet would survive encoding.
pub(super) fn render(r: &Resp) -> Found {
    let Ok(mut v) = crate::query::parse_json(&r.body) else {
        return Found::Failed("(search error: unreadable response)".into());
    };
    // A 200 with no `grounding` came from something else, such as a proxy or a captive portal.
    if !v["grounding"].is_object() {
        return Found::Failed("(search error: response carried no grounding)".into());
    }
    let sources = &v["sources"];
    let mut results = Vec::new();
    let mut urls = Vec::new();
    let mut used = 0;
    for item in v["grounding"]["generic"].as_array().into_iter().flatten() {
        // Raw, for the `sources` lookup, which is keyed by the URL as sent.
        let raw_url = item["url"].as_str().unwrap_or_default();
        // An over-long URL is dropped, because a truncated one cannot be followed. This also bounds
        // `Report::sources`.
        let url = if raw_url.chars().count() <= MAX_URL_CHARS {
            raw_url
        } else {
            ""
        };
        let title = item["title"].as_str().unwrap_or_default();
        let snippets: Vec<String> = item["snippets"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|s| s.as_str())
            .take(MAX_SNIPPETS)
            .map(neutralise)
            .filter(|s| !s.trim().is_empty())
            .collect();
        // An entry needs a snippet, or a URL with a title. A bare URL or title is nothing to read.
        if snippets.is_empty() && (url.is_empty() || title.trim().is_empty()) {
            continue;
        }
        // Each field has its own limit, because the first entry skips the running total.
        let cite = |s: &str, max| truncate(&neutralise(s), max);
        let entry = build_json_body(&[
            (
                "url",
                (!url.is_empty()).then(|| cite(url, MAX_URL_CHARS).into()),
            ),
            (
                "title",
                (!title.is_empty()).then(|| cite(title, MAX_TITLE_CHARS).into()),
            ),
            ("date", iso_day(&sources[raw_url]["age"]).map(Into::into)),
            (
                "snippets",
                Some(cap_snippets(snippets, MAX_RESULT_CHARS).into()),
            ),
        ]);
        let len = entry.to_string().chars().count();
        // The first entry always goes in, so one oversized page does not render as `(no results)`.
        if !results.is_empty() && used + len > MAX_RESULT_CHARS {
            break;
        }
        used += len;
        results.push(entry);
        if !url.is_empty() && urls.len() < MAX_SOURCES {
            urls.push(url.to_string());
        }
    }
    // Empty containers, blank strings and bare scalars ground nothing.
    fn blank(v: &Value) -> bool {
        match v {
            Value::Object(o) => o.values().all(blank),
            Value::Array(a) => a.iter().all(blank),
            Value::String(s) => s.trim().is_empty(),
            Value::Null | Value::Bool(_) | Value::Number(_) => true,
        }
    }
    // Local results pass through with no schema, neutralized, and count against what is left.
    let mut over = false;
    let mut local = |key: &str, shape: fn(&Value) -> bool| {
        let mut x = v["grounding"][key].take();
        clean(&mut x);
        if !shape(&x) || blank(&x) {
            return None;
        }
        let n = x.to_string().chars().count();
        let fits = used + n <= MAX_RESULT_CHARS;
        over |= !fits;
        fits.then(|| {
            used += n;
            x
        })
    };
    let map = local("map", Value::is_array);
    let poi = local("poi", Value::is_object);
    // Checked after the local results, because a place query can return an empty `generic`.
    if results.is_empty() && map.is_none() && poi.is_none() {
        return if over {
            Found::Failed("(search error: response too large)".into())
        } else {
            Found::Empty
        };
    }
    let places = map.iter().flat_map(|m| m.as_array().into_iter().flatten());
    for u in places.chain(&poi).filter_map(|p| p["url"].as_str()) {
        if !u.is_empty() && urls.len() < MAX_SOURCES && u.chars().count() <= MAX_URL_CHARS {
            urls.push(u.to_string());
        }
    }

    let doc = build_json_body(&[
        // Today's date, so the model can turn each `date` into an age.
        ("retrieved", Some(super::util::iso8601_now()[..10].into())),
        (
            "results",
            (!results.is_empty()).then_some(Value::Array(results)),
        ),
        ("map", map),
        ("poi", poi),
    ]);
    Found::Text(format!("<search_results>\n{doc}\n</search_results>"), urls)
}

/// Retrieved text comes from web pages anyone can write, and a closing tag in it would end the
/// `<search_results>` block early. Every `<` whose tag name starts with `search_results`, in any
/// case and after any filler, becomes `&lt;`. Matching by prefix means truncation cannot shorten a
/// longer name into the tag. Newlines stay, because inside a JSON string they are escaped.
fn neutralise(s: &str) -> String {
    const TAG_NAME: &str = "search_results";
    let flat = sanitize(s);
    if !flat.contains('<') {
        return flat;
    }
    let mut out = String::with_capacity(flat.len());
    let mut rest = flat.as_str();
    while let Some(i) = rest.find('<') {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 1..];
        // Only an ASCII name can match, so non-ASCII characters are skipped as filler a model may
        // read past (invisible padding, lookalike slashes). Leading `/`, `\` and whitespace are
        // skipped too: `<\/` is a JSON spelling of `</`.
        let tagged = tail
            .chars()
            .filter(char::is_ascii)
            .skip_while(|c| matches!(c, '/' | '\\') || c.is_whitespace())
            .map(|c| c.to_ascii_lowercase())
            .take(TAG_NAME.len())
            .eq(TAG_NAME.chars());
        // The replacement is visible, because a model may read past an invisible one.
        out.push_str(if tagged { "&lt;" } else { "<" });
        rest = tail;
    }
    out.push_str(rest);
    out
}

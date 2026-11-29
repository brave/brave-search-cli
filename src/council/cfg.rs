//! `council.json`, in the directory [`path`] names. It is a separate file from `config.json`
//! because it is edited by hand and holds the provider keys: a typo in it cannot break
//! `config.json`. [`save`] writes it with mode 0600.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Council {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub openrouter_api_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anthropic_api_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub openai_api_key: Option<String>,
    /// The providers called directly. Absent means [`DEFAULT_DIRECT`]; `[]` means none. A direct
    /// member's cost follows from its rate; through OpenRouter it depends on the endpoint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub direct: Option<Vec<String>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub aliases: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub panels: BTreeMap<String, Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_task: Option<String>,
    /// Read through [`zdr`], because absent means on.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zdr: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_min_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_usd: Option<f64>,
    /// `[input, output]` USD per million tokens, plus an optional cache-read multiplier on
    /// input. Keyed by `Route::bare`. Read through [`rate_for`].
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub rates: BTreeMap<String, Vec<f64>>,
    /// The OpenRouter endpoints a model may be served by, keyed as `rates` is. With none listed,
    /// OpenRouter chooses.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub providers: BTreeMap<String, Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub brave_price_per_call_usd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub referer: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
}

/// Written by hand, because a derived `Debug` would print the keys.
impl std::fmt::Debug for Council {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Council { .. }")
    }
}

/// The task a run uses when neither `--task` nor `default_task` names one.
const DEFAULT_TASK: &str = "ask";

pub fn default_task(c: &Council) -> &str {
    c.default_task.as_deref().unwrap_or(DEFAULT_TASK)
}

/// The providers called directly when `council.json` has no `direct`. `transport_for` and
/// `doctor` share it.
pub const DEFAULT_DIRECT: &[&str] = &["anthropic"];

/// Whether zero data retention (ZDR) is requested: yes unless `"zdr": false`. What each
/// provider's request then carries is its `Retention`, which `bx council doctor` prints.
pub fn zdr(c: &Council) -> bool {
    c.zdr != Some(false)
}

/// `council.json` is in the local config directory. On Windows, `config.json`'s roaming
/// `%APPDATA%` is synced to a server by a domain login, and this file holds keys.
pub fn path() -> Option<PathBuf> {
    dirs::config_local_dir().map(|d| d.join("brave-search").join("council.json"))
}

pub fn load(override_path: Option<&Path>) -> Result<Council, String> {
    let Some(p) = override_path.map(Path::to_path_buf).or_else(path) else {
        return Ok(Council::default());
    };
    // Some Windows editors write a BOM, which serde refuses.
    match super::util::read_local(&p, super::util::MAX_LOCAL_FILE)
        .map(|s| s.trim_start_matches('\u{feff}').to_string())
    {
        Ok(s) if s.trim().is_empty() => Ok(Council::default()),
        // Only the position is printed. serde's message quotes the offending value, which may
        // be a pasted key.
        Ok(s) => {
            let c = serde_json::from_str(&s).map_err(|e| {
                format!(
                    "failed to parse {} at line {} column {}{}",
                    p.display(),
                    e.line(),
                    e.column(),
                    unknown_key(&e.to_string())
                )
            })?;
            check(&c).map_err(|e| format!("{}: {e}", p.display()))?;
            Ok(c)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && override_path.is_none() => {
            Ok(Council::default())
        }
        Err(e) => Err(format!("cannot read {}: {e}", p.display())),
    }
}

/// Refuses values serde accepts that no run can use, or that would change a run's routing or
/// leave part of its cost outside the spending limit.
fn check(c: &Council) -> Result<(), String> {
    let direct: Vec<&str> = super::wire::TABLE
        .iter()
        .map(|w| w.name)
        .filter(|n| *n != super::wire::OPENROUTER.name)
        .collect();
    if let Some(d) = c
        .direct
        .iter()
        .flatten()
        .find(|d| !direct.contains(&d.as_str()))
    {
        return Err(format!(
            "direct: unknown provider \"{}\" (one of: {})",
            super::util::truncate(&super::util::sanitize(d), 40),
            direct.join(", ")
        ));
    }
    if let Some(why) = c.max_usd.and_then(bad_max_usd) {
        return Err(format!("max_usd {why}"));
    }
    // Both are sent as header values.
    for (name, v) in [("referer", &c.referer), ("title", &c.title)] {
        if v.iter().flat_map(|v| v.chars()).any(char::is_control) {
            return Err(format!("{name} contains a control character"));
        }
    }
    // A search with no price does not count toward the spending limit.
    if c.brave_price_per_call_usd
        .is_some_and(|v| publishable_usd(v).is_none_or(|v| v > MAX_RATE_USD))
    {
        return Err(format!(
            "brave_price_per_call_usd must be a USD amount from 0 to {MAX_RATE_USD}"
        ));
    }
    // An unusable rate is refused here. Ignored, it would leave its member with no rate.
    if let Some((slug, _)) = c.rates.iter().find(|(_, v)| rate(v).is_none()) {
        return Err(format!(
            "rates: \"{}\" must be [input, output] or [input, output, cache_read]: USD per \
             million tokens from 0 to {MAX_RATE_USD}, and a cache-read multiplier above 0 and at \
             most 1",
            super::util::truncate(&super::util::sanitize(slug), 120)
        ));
    }
    Ok(())
}

/// The highest spending limit accepted. A larger value is refused as a likely mistake.
const MAX_CAP_USD: f64 = 1_000_000.0;

/// Why a spending limit is refused, if it is. `--max-usd` and `council.json`'s `max_usd` take a
/// number above 0, up to [`MAX_CAP_USD`].
pub fn bad_max_usd(v: f64) -> Option<String> {
    (v.is_nan() || v <= 0.0 || v > MAX_CAP_USD).then(|| {
        let got = if v.abs() > MAX_CAP_USD {
            format!("{v:e}")
        } else {
            v.to_string()
        };
        format!("must be greater than 0 and at most {MAX_CAP_USD}, got {got}")
    })
}

/// Names an unknown top-level key when it is shaped like a field name. Any other is not echoed,
/// as it may be a pasted secret.
fn unknown_key(serde_error: &str) -> String {
    let Some(rest) = serde_error.strip_prefix("unknown field `") else {
        return String::new();
    };
    match rest.split('`').next() {
        Some(k) if k.len() <= 32 && k.bytes().all(|b| b.is_ascii_lowercase() || b == b'_') => {
            format!(": unknown key \"{k}\"")
        }
        _ => ": unknown key".into(),
    }
}

/// Sets the directory to 0700 on every save, since a restored backup can leave it wider.
pub fn save(c: &Council) -> Result<(), String> {
    let p = path().ok_or("cannot determine config directory")?;
    let dir = p.parent().ok_or("config path has no parent")?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
            .map_err(|e| e.to_string())?;
    }
    let body = serde_json::to_string_pretty(c).map_err(|e| e.to_string())?;
    super::output::write_private(&p, &body)
}

// ── Compiled-in defaults ─────────────────────────────────────────────

/// The compiled-in panels, `-m @default` and `-m @fast` (cheaper models). Within a panel, every
/// model comes from a different company.
pub const DEFAULT_PANELS: &[(&str, &[&str])] = &[
    (
        "default",
        &[
            "anthropic/claude-opus-5.5",
            "openai/gpt-6.2-astra",
            "moonshotai/kimi-k3.1-pro",
            "z-ai/glm-5.3",
        ],
    ),
    (
        "fast",
        &[
            "openai/gpt-6-luna",
            "z-ai/glm-5.3-flash",
            // The dated id is the current build. The undated one is older.
            "deepseek/deepseek-v4.1-flash-1017",
            // Through OpenRouter, so `@fast` needs one provider key and no compiled-in rate.
            "openrouter:anthropic/claude-haiku-5.5",
        ],
    ),
];

/// A compiled-in panel by name, so `-m @fast` needs no config file.
pub fn builtin_panel(name: &str) -> Option<&'static [&'static str]> {
    DEFAULT_PANELS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, p)| *p)
}

/// Short names for model ids. `council.json`'s `aliases` are looked up first. The list covers
/// models outside the built-in panels (`sol`, `deepseek`), so naming one needs no full id.
pub const DEFAULT_ALIASES: &[(&str, &str)] = &[
    ("opus", "anthropic/claude-opus-5.5"),
    ("astra", "openai/gpt-6.2-astra"),
    ("sol", "openai/gpt-6.2-sol"),
    ("glm", "z-ai/glm-5.3"),
    ("kimi", "moonshotai/kimi-k3.1-pro"),
    // The undated `v4-pro` id is an older build.
    ("deepseek", "deepseek/deepseek-v4-pro-0813"),
    // The members of `@fast`.
    ("luna", "openai/gpt-6-luna"),
    ("glm-flash", "z-ai/glm-5.3-flash"),
    ("deepseek-flash", "deepseek/deepseek-v4.1-flash-1017"),
    ("haiku", "openrouter:anthropic/claude-haiku-5.5"),
];

/// Compiled-in rates for models called directly. OpenRouter reports each round's cost in
/// `usage.cost`. A rate holds only while the price does not vary with context length.
const FALLBACK_RATES: &[(&str, Rate)] = &[("anthropic/claude-opus-5.5", [4.0, 20.0, 0.05])];

/// `[input, output, cache_read]`: USD per million tokens, and the multiplier on input a cache
/// read is billed at.
pub type Rate = [f64; 3];

/// The cache-read multiplier when a configured rate names none.
const DEFAULT_CACHE_READ: f64 = 0.1;

/// The Brave Search API list price, $5 per 1,000 requests on the Search plan
/// (brave.com/search/api). Free monthly credits are not subtracted, so the reported cost can be
/// higher than the bill.
const FALLBACK_BRAVE_USD: f64 = 0.005;

/// The price of one search. `None` only for a price `load` refuses; a configured `0` is kept.
pub fn brave_price(c: &Council) -> Option<f64> {
    publishable_usd(c.brave_price_per_call_usd.unwrap_or(FALLBACK_BRAVE_USD))
}

/// A USD amount bx can publish. It is finite, non-negative (a negative price would lower the
/// cost counted toward the spending limit) and finite in microdollars: `output::micro` scales by
/// 1e6, and JSON renders an infinity as `null`.
pub fn publishable_usd(v: f64) -> Option<f64> {
    // `-0.0` passes the sign check and prints as `$-0.00`. Adding `0.0` makes it `0.0`.
    (v.is_finite() && v >= 0.0 && (v * 1e6).is_finite()).then_some(v + 0.0)
}

/// The most a configured price may be, per million tokens or per search. It keeps `worst_case`
/// finite and is far above any real price.
const MAX_RATE_USD: f64 = 1e6;

/// A `rates` entry as a [`Rate`], if it is usable; `check` refuses the others at load.
fn rate(v: &[f64]) -> Option<Rate> {
    let r = match *v {
        [i, o] => [i, o, DEFAULT_CACHE_READ],
        [i, o, read] => [i, o, read],
        _ => return None,
    };
    let priced = |v: &f64| publishable_usd(*v).is_some_and(|v| v <= MAX_RATE_USD);
    (r.iter().all(priced) && r[2] > 0.0 && r[2] <= 1.0).then_some(r)
}

/// A slug's rate, configured else compiled-in.
pub fn rate_for(c: &Council, slug: &str) -> Option<Rate> {
    match c.rates.get(slug) {
        Some(v) => rate(v),
        None => FALLBACK_RATES
            .iter()
            .find(|(s, _)| *s == slug)
            .map(|(_, r)| *r),
    }
}

/// The endpoints a model may be served by, if `council.json` lists any. Keyed as [`rate_for`] is.
pub fn providers_for(c: &Council, slug: &str) -> Vec<String> {
    c.providers.get(slug).cloned().unwrap_or_default()
}

/// `entry` with its model resolved through the alias table until no alias matches. The lookup
/// ignores a `direct:`/`openrouter:` prefix. The result keeps the entry's prefix, else the first
/// one an alias value carries. A cycle is an error.
pub fn alias<'a>(c: &'a Council, entry: &'a str) -> Result<String, String> {
    let bare = super::output::bare_slug(entry);
    let mut wire = &entry[..entry.len() - bare.len()];
    let mut model = bare;
    let mut seen = Vec::new();
    while let Some(v) = alias_once(c, model) {
        if seen.contains(&model) {
            return Err(format!("alias '{bare}' loops back to '{model}'"));
        }
        seen.push(model);
        model = super::output::bare_slug(v);
        if wire.is_empty() {
            wire = &v[..v.len() - model.len()];
        }
    }
    Ok(format!("{wire}{model}"))
}

fn alias_once<'a>(c: &'a Council, name: &str) -> Option<&'a str> {
    c.aliases.get(name).map(String::as_str).or_else(|| {
        DEFAULT_ALIASES
            .iter()
            .find(|(a, _)| *a == name)
            .map(|(_, s)| *s)
    })
}

// ── Credentials and endpoints ────────────────────────────────────────

/// Accepts `Wire.host`, or an `http://` loopback URL for a local mock. A process that can set a
/// `BX_COUNCIL_*_BASE_URL` variable can therefore have a provider key sent to a local port.
pub fn check_base_url(w: &super::wire::Wire, url: &str) -> Result<String, String> {
    let url = url.trim_end_matches('/');
    if url == w.host {
        return Ok(url.to_string());
    }
    if let Some(rest) = url.strip_prefix("http://") {
        let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
        // Userinfo hides the host (`http://127.0.0.1@evil.com` is evil.com). After a `?` or `#`,
        // the API path appended to the base would be read as query or fragment. ureq refuses a
        // space or a control character, and would do so on every member's request.
        if !authority.contains('@')
            && !path.contains(['?', '#'])
            && path.bytes().all(|b| b.is_ascii_graphic())
            && let Ok((host, port)) = crate::parse_authority(authority)
        {
            // `localhost` is resolved once and replaced by the literal IP, as `main.rs` does for
            // the Brave base URL. ureq resolves a name on every connect, which allows DNS
            // rebinding.
            let literal = host
                .parse::<std::net::IpAddr>()
                .map(|ip| ip.is_loopback().then(|| authority.to_string()))
                .unwrap_or_else(|_| {
                    host.eq_ignore_ascii_case("localhost")
                        .then(|| crate::resolve_localhost(host, port.unwrap_or(80)).ok())
                        .flatten()
                        .map(|ip| match port {
                            Some(p) => format!("{ip}:{p}"),
                            None => ip,
                        })
                });
            if let Some(authority) = literal {
                let sep = if path.is_empty() { "" } else { "/" };
                return Ok(format!("http://{authority}{sep}{path}"));
            }
        }
    }
    // The URL is not echoed, because its userinfo, path, query or fragment can carry a key.
    Err(format!(
        "{} base URL not allowed\nhint: use {}, or http://localhost:<port>",
        w.name, w.host
    ))
}

/// Reads bx's own variable. The provider SDKs' base-URL variables are ignored, because they are
/// set to send other tools through proxies.
pub fn base_url(w: &super::wire::Wire) -> Result<String, String> {
    match std::env::var(w.base_env)
        .ok()
        .and_then(crate::config::trim_non_empty)
    {
        Some(u) => check_base_url(w, &u).map_err(|e| format!("{}: {e}", w.base_env)),
        None => Ok(w.host.to_string()),
    }
}

/// The environment variable, then `council.json`. No flag takes a key, because argv is
/// world-readable and gets logged.
pub fn key_for(c: &Council, wire: &str) -> Option<String> {
    let [env, saved] = keys(c, wire);
    env.or(saved)
}

/// The environment's key, and the one in `council.json` that it shadows.
pub fn keys(c: &Council, wire: &str) -> [Option<String>; 2] {
    let saved = match wire {
        "anthropic" => &c.anthropic_api_key,
        "openai" => &c.openai_api_key,
        "openrouter" => &c.openrouter_api_key,
        _ => return [None, None],
    };
    [std::env::var(super::wire::env_of(wire)).ok(), saved.clone()]
        .map(|k| k.and_then(crate::config::trim_non_empty))
}

/// Refuses a key that starts with another provider's prefix, before a request sends it to the
/// wrong provider. Also refuses a key that is too short or cannot be a header value.
pub fn check_key(wire: &str, key: &str) -> Result<(), String> {
    // Every other provider's prefix. An unknown name is checked against all of them.
    let wrong = super::wire::TABLE
        .iter()
        .filter(|w| w.name != wire)
        .map(|w| w.key_prefix)
        .find(|p| key.starts_with(p));
    match wrong {
        Some(p) => Err(format!(
            "{wire} key starts with '{p}', which is another provider's prefix"
        )),
        None if key.len() < 8 => Err(format!("{wire} key is too short")),
        // Printable ASCII only, since the key is sent as a header value.
        None if key.chars().any(|c| !c.is_ascii_graphic()) => Err(format!(
            "{wire} key contains a character that cannot appear in a header value"
        )),
        None => Ok(()),
    }
}

#[cfg(test)]
#[path = "cfg_tests.rs"]
mod tests;

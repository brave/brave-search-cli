//! One `static` `Wire` per provider. `build` is the only code that knows a request format and
//! `parse` the only code that knows a response format. The other fields are data.

use serde::Deserialize;
use serde_json::{Value, json, value::RawValue};
use std::borrow::Cow;

use crate::query::{build_json_body, parse_json};

use super::types::{Call, Conv, Effort, Item, Params, Stop, Turn, Usage};
use crate::api::Resp;

/// What a provider's model list says about one model, which the pre-flight checks a request
/// against. Each provider publishes a different document, so each has its own reader.
#[derive(serde::Serialize, serde::Deserialize, Clone, Default)]
pub struct Served {
    pub id: String,
    /// The largest output limit the model accepts, where published.
    #[serde(default)]
    pub max_out: Option<u32>,
    /// The effort levels the model accepts. With `None`, the pre-flight checks no level.
    #[serde(default)]
    pub efforts: Option<Vec<String>>,
    /// Reasoning cannot be turned off, so `effort: "none"` is rejected.
    #[serde(default)]
    pub effort_mandatory: bool,
    /// Whether the model takes `thinking: adaptive`, which every Anthropic request carries. `None`
    /// where unpublished.
    #[serde(default)]
    pub adaptive: Option<bool>,
}

pub struct Wire {
    pub name: &'static str,
    /// The only host `cfg::check_base_url` accepts, besides loopback.
    pub host: &'static str,
    pub path: &'static str,
    /// The model list the pre-flight reads, on the same host.
    pub models: &'static str,
    /// The model id as this provider spells it. The pre-flight checks it and `build` sends it.
    pub id: fn(&str) -> Cow<'_, str>,
    pub tools: &'static str,
    /// The auth header's name and the prefix of its value.
    pub auth: (&'static str, &'static str),
    /// The key's variable, then the base-URL override, the signup page and the key prefix.
    pub env: &'static str,
    pub base_env: &'static str,
    pub signup: &'static str,
    pub key_prefix: &'static str,
    pub headers: &'static [(&'static str, &'static str)],
    /// The smallest output limit sent. Reasoning tokens count against the limit, and OpenAI can use
    /// all of it before any text, so OpenAI's is far higher.
    pub min_out: u32,
    pub effort: fn(Effort) -> Value,
    /// The level `effort` puts on the request, as the dry run shows it.
    pub level: fn(Effort) -> &'static str,
    /// Reads one element of the model list.
    pub served: fn(&Value) -> Option<Served>,
    /// Why this provider will reject this model at this effort, judged by the level `effort` sends.
    pub rejects: fn(&Served, Effort) -> Option<String>,
    /// The OpenRouter namespace whose public model list supplies the output limit and the effort
    /// levels that this provider's own list omits.
    pub public: Option<&'static str>,
    pub build: fn(&Conv, &Params) -> Vec<u8>,
    /// Returns a `Turn` for any response: an unreadable body is classified by its status.
    pub parse: fn(&Resp) -> Turn,
    /// Indexed by `zdr`; see [`retention_of`].
    pub retention: [Retention; 2],
}

/// What one provider's request carries about retention, in one `zdr` state. No request can
/// guarantee that nothing is kept, so no entry claims it. `doctor` prints `detail` and the manifest
/// records `mechanism`, both from this table.
pub struct Retention {
    pub mechanism: &'static str,
    pub detail: &'static str,
}

/// `zdr` off has an entry too: that request also carries a setting (`store: true` on OpenAI).
pub fn retention_of(w: &'static Wire, zdr: bool) -> &'static Retention {
    &w.retention[usize::from(zdr)]
}

pub static OPENROUTER: Wire = Wire {
    name: "openrouter",
    host: "https://openrouter.ai",
    path: "/api/v1/chat/completions",
    models: "/api/v1/models",
    id: |s| Cow::Borrowed(s),
    tools: OR_TOOLS,
    auth: ("Authorization", "Bearer "),
    env: "OPENROUTER_API_KEY",
    base_env: "BX_COUNCIL_OPENROUTER_BASE_URL",
    signup: "https://openrouter.ai/keys",
    key_prefix: "sk-or-v1-",
    headers: &[],
    min_out: 1024,
    effort: reasoning_effort,
    level: effort_on_wire,
    served: or_served,
    rejects: reasoning_rejects,
    public: None,
    build: or_build,
    parse: or_parse,
    retention: [
        Retention {
            mechanism: "provider_default",
            detail: "sends no provider.zdr, so OpenRouter may use any endpoints your account \
                     settings allow. Set \"zdr\": true to send it",
        },
        Retention {
            mechanism: "endpoint_routing",
            detail: "sends provider.zdr: true, so OpenRouter routes only to ZDR endpoints, and \
                     to Safety Retention endpoints if your account allows them. Safety Retention \
                     endpoints may keep prompts and responses to detect, investigate, and \
                     prevent abuse",
        },
    ],
};

pub static ANTHROPIC: Wire = Wire {
    name: "anthropic",
    host: "https://api.anthropic.com",
    path: "/v1/messages",
    models: "/v1/models?limit=1000",
    id: ant_id,
    tools: ANT_TOOLS,
    auth: ("x-api-key", ""),
    env: "ANTHROPIC_API_KEY",
    base_env: "BX_COUNCIL_ANTHROPIC_BASE_URL",
    signup: "https://console.anthropic.com/settings/keys",
    key_prefix: "sk-ant-",
    headers: &[("anthropic-version", "2023-06-01")],
    min_out: 1024,
    effort: ant_effort,
    level: ant_level,
    served: ant_served,
    rejects: ant_rejects,
    public: None,
    build: ant_build,
    parse: ant_parse,
    // `zdr` changes nothing in an Anthropic request.
    retention: [ANT_RETENTION; 2],
};

const ANT_RETENTION: Retention = Retention {
    mechanism: "account_policy",
    detail: "sends no retention setting. Anthropic sets retention for each organization, so your \
             agreement with Anthropic decides",
};

pub static OPENAI: Wire = Wire {
    name: "openai",
    host: "https://api.openai.com",
    path: "/v1/responses",
    models: "/v1/models",
    id: |s| Cow::Borrowed(bare_model(s)),
    tools: OAI_TOOLS,
    auth: ("Authorization", "Bearer "),
    env: "OPENAI_API_KEY",
    base_env: "BX_COUNCIL_OPENAI_BASE_URL",
    signup: "https://platform.openai.com/api-keys",
    key_prefix: "sk-proj-",
    headers: &[],
    min_out: 25_000,
    effort: reasoning_effort,
    level: effort_on_wire,
    served: oai_served,
    rejects: oai_rejects,
    public: Some("openai/"),
    build: oai_build,
    parse: oai_parse,
    retention: [
        Retention {
            mechanism: "store_true",
            detail: "sends store: true, so OpenAI stores the response for at least 30 days \
                     unless your organization has ZDR. Set \"zdr\": true to send store: false",
        },
        Retention {
            mechanism: "store_false",
            detail: "sends store: false, which asks OpenAI not to keep the response as \
                     application state. OpenAI's abuse monitoring logs may still hold prompts \
                     and responses for up to 30 days, unless your organization is approved for \
                     ZDR or Modified Abuse Monitoring",
        },
    ],
};

pub static TABLE: [&Wire; 3] = [&OPENROUTER, &ANTHROPIC, &OPENAI];

pub fn wire_for(name: &str) -> Result<&'static Wire, String> {
    TABLE.into_iter().find(|w| w.name == name).ok_or_else(|| {
        format!(
            "unknown provider '{name}' (expected one of: {})",
            TABLE.map(|w| w.name).join(", ")
        )
    })
}

/// The variable that holds `name`'s key; OpenRouter's for an unknown name.
pub fn env_of(name: &str) -> &'static str {
    wire_for(name).map_or(OPENROUTER.env, |w| w.env)
}

// ── The tool, written once ───────────────────────────────────────────
//
// Macros because `concat!` takes only literals. The description must hold no unescaped `"` or
// `\`; `tool_schemas_are_valid_json_and_share_one_description` checks.

macro_rules! desc {
    () => {
        "Search the web for current, citable evidence. Use a focused natural-language or \
         keyword query of at most 75 words. Returns a JSON block of results, each with its \
         url, title, publication date where the source reported one, and extracted page text. \
         Weigh the dates: an undated or years-old page is weak evidence about current \
         behaviour. Search for what you cannot already justify."
    };
}

macro_rules! params {
    () => {
        r#"{"type":"object","properties":{"query":{"type":"string","description":"Search query. Plain language or keywords; 600 characters and 75 words maximum."}},"required":["query"],"additionalProperties":false}"#
    };
}

const OR_TOOLS: &str = concat!(
    r#"[{"type":"function","function":{"name":"search","description":""#,
    desc!(),
    r#"","parameters":"#,
    params!(),
    r#"}}]"#
);

const ANT_TOOLS: &str = concat!(
    r#"[{"name":"search","description":""#,
    desc!(),
    r#"","input_schema":"#,
    params!(),
    r#"}]"#
);

const OAI_TOOLS: &str = concat!(
    r#"[{"type":"function","name":"search","description":""#,
    desc!(),
    r#"","strict":true,"parameters":"#,
    params!(),
    r#"}]"#
);

// ── What each wire publishes about a model ───────────────────────────

/// OpenRouter: `top_provider.max_completion_tokens` and a `reasoning` object.
fn or_served(m: &Value) -> Option<Served> {
    let reasoning = &m["reasoning"];
    Some(Served {
        id: m["id"].as_str()?.to_string(),
        max_out: m["top_provider"]["max_completion_tokens"]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok()),
        efforts: reasoning["supported_efforts"].as_array().map(|a| {
            a.iter()
                .filter_map(|e| e.as_str().map(str::to_string))
                .collect()
        }),
        effort_mandatory: reasoning["mandatory"].as_bool().unwrap_or(false),
        // An OpenRouter request never carries a `thinking` object.
        adaptive: None,
    })
}

/// Anthropic's entry gives `max_tokens` and `capabilities` (thinking types and effort levels).
fn ant_served(m: &Value) -> Option<Served> {
    let caps = &m["capabilities"];
    let effort = &caps["effort"];
    Some(Served {
        id: m["id"].as_str()?.to_string(),
        max_out: m["max_tokens"].as_u64().and_then(|n| u32::try_from(n).ok()),
        // Each level is a key beside `supported`, with its own `supported` flag. An object that
        // holds only `supported: false` gives an empty list.
        efforts: effort.as_object().map(|o| {
            o.iter()
                .filter(|(k, v)| *k != "supported" && v["supported"].as_bool() == Some(true))
                .map(|(k, _)| k.clone())
                .collect()
        }),
        effort_mandatory: false,
        adaptive: caps["thinking"]["types"]["adaptive"]["supported"].as_bool(),
    })
}

/// OpenAI's list is ids only; [`lend`] fills in the rest from OpenRouter's public entry.
fn oai_served(m: &Value) -> Option<Served> {
    Some(Served {
        id: m["id"].as_str()?.to_string(),
        ..Served::default()
    })
}

/// Copies each model's output limit and efforts from its public entry `{ns}{id}`, where one exists.
pub fn lend(ns: &str, own: &mut [Served], public: &[Served]) {
    for s in own {
        if let Some(p) = public.iter().find(|p| p.id.strip_prefix(ns) == Some(&s.id)) {
            (s.max_out, s.efforts, s.effort_mandatory) =
                (p.max_out, p.efforts.clone(), p.effort_mandatory);
        }
    }
}

/// Checks `asked`, the level the request carries, which can differ from the level typed.
fn effort_unsupported(s: &Served, effort: Effort, asked: &str) -> Option<String> {
    let known = s.efforts.as_ref()?;
    if known.is_empty() {
        return Some("takes no effort level, and bx always sends one to this provider".into());
    }
    (!known.iter().any(|e| e == asked)).then(|| {
        let typed = effort.as_str();
        let via = if typed == asked {
            String::new()
        } else {
            format!(", which `--effort {typed}` sends")
        };
        format!(
            "does not accept `--effort {asked}`{via} (it takes: {})",
            super::util::sanitize(&known.join(", "))
        )
    })
}

/// Judges the `reasoning.effort` that OpenRouter and OpenAI both send.
fn reasoning_rejects(s: &Served, effort: Effort) -> Option<String> {
    // `none` turns reasoning off on OpenRouter, and only `mandatory` rules that out.
    if effort == Effort::Off {
        return s.effort_mandatory.then(|| {
            "reasoning is mandatory on it, so `--effort none` is rejected; pick another effort"
                .to_string()
        });
    }
    effort_unsupported(s, effort, effort_on_wire(effort))
}

/// OpenAI takes `none` as a level, so a lent list without it refuses it too.
fn oai_rejects(s: &Served, effort: Effort) -> Option<String> {
    reasoning_rejects(s, effort).or_else(|| effort_unsupported(s, effort, effort_on_wire(effort)))
}

/// Every Anthropic request carries `thinking: adaptive`, so a model without it is refused.
fn ant_rejects(s: &Served, effort: Effort) -> Option<String> {
    if s.adaptive == Some(false) {
        return Some(
            "does not support adaptive thinking, which bx always requests from this provider. \
             Use `--via openrouter`, or pick a model that does"
                .to_string(),
        );
    }
    effort_unsupported(s, effort, ant_level(effort))
}

// ── Body assembly ────────────────────────────────────────────────────

/// A `slug` without its OpenRouter namespace, which Anthropic and OpenAI answer with a 404.
pub(super) fn bare_model(slug: &str) -> &str {
    slug.rsplit_once('/').map_or(slug, |(_, bare)| bare)
}

/// Anthropic spells `claude-opus-5.5` as `claude-opus-5-5`.
fn ant_id(slug: &str) -> Cow<'_, str> {
    Cow::Owned(bare_model(slug).replace('.', "-"))
}

/// The start of every request body: `v` with the model, the effort fields and the tools added,
/// ending in `array` (`,"messages":[` or `,"input":[`). The caller appends its items and `]}`.
fn open(w: &Wire, p: &Params, mut v: Value, array: &[u8]) -> Vec<u8> {
    if let (Some(obj), Value::Object(e)) = (v.as_object_mut(), (w.effort)(p.effort)) {
        obj.insert("model".into(), (w.id)(&p.model).into());
        obj.extend(e);
    }
    let mut b = v.to_string().into_bytes();
    b.pop();
    if p.tools {
        b.extend_from_slice(br#","tools":"#);
        b.extend_from_slice(w.tools.as_bytes());
    }
    b.extend_from_slice(array);
    b
}

/// OpenRouter's `provider` object, or `None` when the run sets neither ZDR nor endpoints. `only`
/// already restricts routing to the listed endpoints. `allow_fallbacks: false` is not sent, because
/// it allows the primary endpoint only and would limit a list of endpoints to one.
fn provider_route(p: &Params) -> Option<Value> {
    match (p.zdr, p.providers.as_slice()) {
        (false, []) => None,
        (true, []) => Some(json!({"zdr": true})),
        (false, only) => Some(json!({"only": only})),
        (true, only) => Some(json!({"zdr": true, "only": only})),
    }
}

/// Always sent, `none` included, because without the field the model reasons at its default effort.
fn reasoning_effort(e: Effort) -> Value {
    json!({"reasoning": {"effort": effort_on_wire(e)}})
}

/// The effort level sent to OpenRouter and OpenAI ([`ant_level`] for Anthropic). `minimal` goes out
/// as `low`, because few models accept `minimal`.
fn effort_on_wire(e: Effort) -> &'static str {
    match e {
        Effort::Minimal => Effort::Low.as_str(),
        e => e.as_str(),
    }
}

/// Writes a comma before every element but the first.
fn sep(b: &mut Vec<u8>, first: &mut bool) {
    if !std::mem::take(first) {
        b.push(b',');
    }
}

/// Appends one array element.
fn elem(b: &mut Vec<u8>, first: &mut bool, json: &[u8]) {
    sep(b, first);
    b.extend_from_slice(json);
}

/// Appends one array element, serialized straight into the body.
fn push_val(b: &mut Vec<u8>, first: &mut bool, v: &Value) {
    sep(b, first);
    // Writing to a `Vec` cannot fail, and an `unwrap` here could abort a billed run.
    serde_json::to_writer(&mut *b, v).ok();
}

/// A text block, with the cache breakpoint when `cached`. OpenAI caches without one.
fn text_block(text: &str, cached: bool) -> Value {
    let mut v = json!({"type": "text", "text": text});
    if cached {
        v["cache_control"] = json!({"type": "ephemeral"});
    }
    v
}

// ── OpenRouter: POST /api/v1/chat/completions ────────────────────────

fn or_build(c: &Conv, p: &Params) -> Vec<u8> {
    let mark = c.mark_text(p.cache);
    let mut b = open(
        &OPENROUTER,
        p,
        build_json_body(&[
            ("max_completion_tokens", Some(p.max_tokens.into())),
            // Anthropic and OpenAI default to `auto`.
            ("tool_choice", p.tools.then(|| "auto".into())),
            // Asks for one endpoint per member, because a change mid-run loses the cached prefix.
            ("session_id", Some(p.session.as_str().into())),
            // Off, because OpenRouter would otherwise shorten a long prompt without reporting it.
            (
                "plugins",
                Some(json!([{"id": "context-compression", "enabled": false}])),
            ),
            ("provider", provider_route(p)),
        ]),
        br#","messages":["#,
    );
    let mut first = true;
    push_val(
        &mut b,
        &mut first,
        &json!({"role": "system", "content": p.system}),
    );
    for (i, item) in c.items.iter().enumerate() {
        let cached = mark == Some(i);
        match item {
            Item::Seed(s) | Item::Nudge(s) => push_val(
                &mut b,
                &mut first,
                &json!({"role": "user", "content": [text_block(s, cached)]}),
            ),
            Item::Assistant(raw) => elem(&mut b, &mut first, raw.get().as_bytes()),
            Item::Result { id, body, .. } => push_val(
                &mut b,
                &mut first,
                &json!({"role": "tool", "tool_call_id": id, "content": body}),
            ),
        }
    }
    b.extend_from_slice(b"]}");
    b
}

/// Reads `choices[0].message` as raw bytes, to send it back unchanged. `Option` at both levels, so
/// a null choice or one without a `message` does not fail the read.
#[derive(Deserialize)]
struct OrEcho {
    choices: Vec<Option<OrEchoChoice>>,
}
#[derive(Deserialize)]
struct OrEchoChoice {
    message: Option<Box<RawValue>>,
}

/// One message's text; `content` is `string | array | null`. Used for a reply and for the partial
/// content beside an error.
fn text_of(msg: &Value) -> Option<String> {
    let content = &msg["content"];
    str_or(content).or_else(|| {
        let parts = content.as_array()?.iter();
        let joined: String = parts.filter_map(|p| p["text"].as_str()).collect();
        (!joined.is_empty()).then_some(joined)
    })
}

/// A body that could not be read. On a 2xx the generation was billed, so its cost is marked
/// incomplete.
fn unreadable(r: &Resp) -> Turn {
    let why = match (r.oversized, r.truncated) {
        (true, _) => "response body exceeded the size limit; lower --max-tokens",
        (_, true) => "response body was cut off mid-read",
        _ => "unreadable response body",
    };
    let usage = Usage {
        cost_incomplete: (200..300).contains(&r.status),
        ..Usage::default()
    };
    Turn::failed(by_status(r.status, why), r.status, usage)
}

fn or_parse(r: &Resp) -> Turn {
    let Ok(v) = parse_json(&r.body) else {
        return unreadable(r);
    };
    let billed = or_usage(&v["usage"]);
    let fail = |e: &Value| {
        let (stop, status) = or_error(r.status, e);
        Turn::failed(stop, status, billed)
    };
    // An error is an HTTP status, a top-level `error` on a 200, or an `error` in the choice.
    if r.status != 200 {
        return fail(&v["error"]);
    }
    let ch = &v["choices"][0];
    // Only the error in a choice comes with partial content, which is kept as a draft.
    if ch["error"].is_object() {
        return fail(&ch["error"]).salvaged(text_of(&ch["message"]), false);
    }
    if v["error"].is_object() {
        return fail(&v["error"]);
    }
    // A response with no choice is retried. As an empty reply it would be rejected.
    if v["choices"].as_array().is_none_or(|a| a.is_empty()) {
        let stop = Stop::Retry("no choice in the response".into());
        return Turn::failed(stop, r.status, billed);
    }

    let msg = &ch["message"];
    // A refusal has `finish_reason: "stop"`, so `refusal` is read on its own, even beside content.
    let refusal = str_or(&msg["refusal"]);
    let refused = refusal.is_some();
    // `reasoning` only when no other text came, marked so it is not delivered as the reply.
    let answer = text_of(msg).or(refusal);
    let thinking = if answer.is_some() {
        None
    } else {
        str_or(&msg["reasoning"])
    };
    let reasoning_only = thinking.is_some();
    let text = answer.or(thinking);
    let calls: Vec<Call> = msg["tool_calls"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|t| Call {
            id: t["id"].as_str().unwrap_or_default().to_string(),
            name: t["function"]["name"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
            args: arg_string(&t["function"]["arguments"]),
        })
        .collect();
    if !ids_are_usable(&calls) {
        return unanswerable(r, billed, text, reasoning_only);
    }

    // `raw` can be `None` while the calls parse; `drive` answers no call it cannot send back.
    let raw = shaped(
        serde_json::from_slice::<OrEcho>(&r.body)
            .ok()
            .and_then(|e| e.choices.into_iter().next().flatten())
            .and_then(|c| c.message),
        b'{',
    );
    let text = text.unwrap_or_default();
    let (quiet, callless) = (text.is_empty() && calls.is_empty(), calls.is_empty());
    Turn {
        text,
        calls,
        reasoning_only,
        stop: match ch["finish_reason"].as_str().filter(|s| !s.is_empty()) {
            _ if refused => Stop::Refused,
            Some("length") => Stop::Truncated,
            Some("content_filter") => Stop::Refused,
            Some("tool_calls") if callless => Stop::Retry(TOOL_STOP_NO_CALL.into()),
            // The content beside it is partial, so the round is retried.
            Some("error") => Stop::Retry("provider reported finish_reason: error".into()),
            // Many proxies omit `finish_reason`, so its absence retries only an empty response.
            None if quiet => Stop::Retry("choice carried no finish_reason".into()),
            _ => Stop::Done,
        },
        usage: billed,
        raw,
        chain: None,
        status: Some(r.status),
        served_model: v["model"].as_str().map(str::to_string),
        // An undocumented field, read when present.
        provider: v["provider"].as_str().map(str::to_string),
    }
}

/// OpenRouter's `error_type` and `limit_source`, which say more than the HTTP status. The status
/// returned names the class: 402 for spent credits or a spent budget, 429 for the in-flight limit,
/// which clears with time.
fn or_error(http: u16, e: &Value) -> (Stop, u16) {
    let kind = e["metadata"]["error_type"].as_str().unwrap_or_default();
    let msg = err_msg(e, kind);
    // Read first, because these errors carry no type and the in-flight limit arrives as a 402.
    match e["metadata"]["limit_source"].as_str() {
        Some("openrouter_in_flight_budget") => return (Stop::Retry(msg), 429),
        Some(
            "openrouter_credits"
            | "openrouter_key_limit"
            | "openrouter_guardrail_budget"
            | "openrouter_workspace_budget",
        ) => return (Stop::Fatal(msg), 402),
        _ => {}
    }
    // When the failure follows a 200, the body's integer `code` is the status.
    let status = match e["code"].as_u64() {
        Some(c @ 400..=599) if http == 200 => c as u16,
        _ => http,
    };
    let stop = match kind {
        "rate_limit_exceeded"
        | "provider_overloaded"
        | "timeout"
        | "provider_unavailable"
        | "server"
        | "unmapped" => Stop::Retry(msg),
        "payment_required" => return (Stop::Fatal(msg), 402),
        // The request or the key is at fault, so a retry fails the same way.
        "context_length_exceeded"
        | "authentication"
        | "permission_denied"
        | "invalid_request"
        | "invalid_prompt"
        | "not_found"
        | "precondition_failed"
        | "payload_too_large"
        | "unprocessable"
        | "string_too_long"
        | "token_limit_exceeded" => Stop::Fatal(msg),
        "content_policy_violation" | "refusal" => Stop::Refused,
        // On a 200 the reply was cut at the output limit, and a higher limit helps. On a 400 the
        // requested limit itself was refused.
        "max_tokens_exceeded" if http == 200 => Stop::Truncated,
        // A failure after the 200 that names no status is retried.
        _ if status == 200 => Stop::Retry(msg),
        _ => by_status(status, &msg),
    };
    (stop, status)
}

// ── Anthropic: POST /v1/messages ─────────────────────────────────────

fn ant_effort(e: Effort) -> Value {
    json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": ant_level(e)}})
}

/// The level `ant_effort` sends and `ant_rejects` checks. `none` goes out as `low`, because
/// turning thinking off takes `thinking: disabled`, which Opus 5.5 rejects.
fn ant_level(e: Effort) -> &'static str {
    match e {
        Effort::Off => Effort::Low.as_str(),
        e => effort_on_wire(e),
    }
}

fn ant_build(c: &Conv, p: &Params) -> Vec<u8> {
    let mark = c.mark(p.cache);
    let mut b = open(
        &ANTHROPIC,
        p,
        build_json_body(&[
            ("max_tokens", Some(p.max_tokens.into())),
            ("system", Some(json!([text_block(&p.system, false)]))),
        ]),
        br#","messages":["#,
    );
    let mut first = true;
    let mut i = 0;
    while i < c.items.len() {
        match &c.items[i] {
            Item::Seed(s) | Item::Nudge(s) => {
                let v = json!({"role": "user", "content": [text_block(s, mark == Some(i))]});
                push_val(&mut b, &mut first, &v);
                i += 1;
            }
            Item::Assistant(raw) => {
                // The content array goes back as received, inside a wrapper built here.
                elem(&mut b, &mut first, br#"{"role":"assistant","content":"#);
                b.extend_from_slice(raw.get().as_bytes());
                b.push(b'}');
                i += 1;
            }
            // Anthropic requires the results of one assistant message in a single user message.
            Item::Result { .. } => {
                let mut blocks = Vec::new();
                while let Some(Item::Result { id, body, is_error }) = c.items.get(i) {
                    let mut blk = json!({
                        "type": "tool_result", "tool_use_id": id,
                        "content": body, "is_error": is_error,
                    });
                    if mark == Some(i) {
                        blk["cache_control"] = json!({"type": "ephemeral"});
                    }
                    blocks.push(blk);
                    i += 1;
                }
                let v = json!({"role": "user", "content": blocks});
                push_val(&mut b, &mut first, &v);
            }
        }
    }
    b.extend_from_slice(b"]}");
    b
}

#[derive(Deserialize)]
struct AntEcho {
    content: Box<RawValue>,
}

fn ant_parse(r: &Resp) -> Turn {
    let Ok(v) = parse_json(&r.body) else {
        return unreadable(r);
    };
    let billed = ant_usage(&v["usage"]);
    if r.status != 200 || v["type"] == "error" {
        let e = &v["error"];
        let msg = err_msg(e, e["type"].as_str().unwrap_or_default());
        let stop = match e["type"].as_str() {
            Some("overloaded_error" | "api_error" | "rate_limit_error") => Stop::Retry(msg),
            // As for OpenRouter and OpenAI, an unlisted error on a 200 is retried.
            _ if r.status == 200 => Stop::Retry(msg),
            _ => by_status(r.status, &msg),
        };
        return Turn::failed(stop, r.status, billed);
    }

    let mut text = String::new();
    let mut calls = Vec::new();
    for blk in v["content"].as_array().into_iter().flatten() {
        match blk["type"].as_str() {
            Some("text") => text.push_str(blk["text"].as_str().unwrap_or_default()),
            Some("tool_use") => calls.push(Call {
                id: blk["id"].as_str().unwrap_or_default().to_string(),
                name: blk["name"].as_str().unwrap_or_default().to_string(),
                args: blk["input"].to_string(),
            }),
            _ => {}
        }
    }
    if !ids_are_usable(&calls) {
        return unanswerable(r, billed, Some(text), false);
    }

    let (quiet, callless) = (text.is_empty() && calls.is_empty(), calls.is_empty());
    Turn {
        text,
        calls,
        // Thinking blocks are never read into `text`.
        reasoning_only: false,
        stop: match v["stop_reason"].as_str().filter(|s| !s.is_empty()) {
            Some("max_tokens") => Stop::Truncated,
            Some("refusal") => Stop::Refused,
            Some("tool_use") if callless => Stop::Retry(TOOL_STOP_NO_CALL.into()),
            // The input filled the context window, and no output limit changes that.
            Some("model_context_window_exceeded") => Stop::OverContext,
            // Anthropic sends it only for server tools, and `search` is a client tool.
            Some("pause_turn") => Stop::Fatal("turn paused (pause_turn)".into()),
            // A missing `stop_reason` retries only an empty response.
            None if quiet => Stop::Retry("response carried no stop_reason".into()),
            _ => Stop::Done,
        },
        usage: billed,
        raw: shaped(
            serde_json::from_slice::<AntEcho>(&r.body)
                .ok()
                .map(|e| e.content),
            b'[',
        ),
        chain: None,
        status: Some(r.status),
        served_model: v["model"].as_str().map(str::to_string),
        provider: Some("Anthropic".into()),
    }
}

// ── OpenAI: POST /v1/responses ───────────────────────────────────────

fn oai_build(c: &Conv, p: &Params) -> Vec<u8> {
    // A stateless request sends every item and reads neither `sent` nor `chain`. Under `zdr`
    // nothing is stored, so there is no response to chain from.
    let stateless = p.stateless || p.zdr;
    let (from, chain) = if stateless {
        (0, None)
    } else {
        (c.sent, c.chain.as_deref())
    };
    let mut b = open(
        &OPENAI,
        p,
        build_json_body(&[
            ("instructions", Some(p.system.as_str().into())),
            ("max_output_tokens", Some(p.max_tokens.into())),
            ("store", Some((!stateless).into())),
            // Always requested, because after a lost chain a reasoning item from a `store: true`
            // response can be sent again only with its `encrypted_content`.
            ("include", Some(json!(["reasoning.encrypted_content"]))),
            ("previous_response_id", chain.map(Into::into)),
        ]),
        br#","input":["#,
    );
    let mut first = true;
    for item in &c.items[from.min(c.items.len())..] {
        match item {
            Item::Seed(s) | Item::Nudge(s) => push_val(
                &mut b,
                &mut first,
                &json!({"role": "user", "content": [{"type": "input_text", "text": s}]}),
            ),
            // `raw` is the whole `output` array, so its elements go in without a wrapper.
            Item::Assistant(raw) => {
                let inner = raw.get().strip_prefix('[');
                if let Some(inner) = inner.and_then(|s| s.strip_suffix(']')) {
                    elem(&mut b, &mut first, inner.as_bytes());
                }
            }
            Item::Result { id, body, .. } => push_val(
                &mut b,
                &mut first,
                &json!({"type": "function_call_output", "call_id": id, "output": body}),
            ),
        }
    }
    b.extend_from_slice(b"]}");
    b
}

#[derive(Deserialize)]
struct OaiEcho {
    output: Box<RawValue>,
}

fn oai_parse(r: &Resp) -> Turn {
    let Ok(v) = parse_json(&r.body) else {
        return unreadable(r);
    };
    let billed = oai_usage(&v["usage"]);
    let mut text = String::new();
    let mut calls = Vec::new();
    let mut refused = false;
    for it in v["output"].as_array().into_iter().flatten() {
        match it["type"].as_str() {
            // A `commentary` message is a progress note and no part of the reply, so it is skipped.
            Some("message") if it["phase"].as_str() == Some("commentary") => {}
            Some("message") => {
                for blk in it["content"].as_array().into_iter().flatten() {
                    // A `refusal` part comes with `status: "completed"`, so it is checked first.
                    match (blk["refusal"].as_str(), blk["text"].as_str()) {
                        (Some(rf), _) => {
                            refused = true;
                            text.push_str(rf);
                        }
                        (None, Some(t)) => text.push_str(t),
                        _ => {}
                    }
                }
            }
            Some("function_call") => calls.push(Call {
                id: it["call_id"].as_str().unwrap_or_default().to_string(),
                name: it["name"].as_str().unwrap_or_default().to_string(),
                args: arg_string(&it["arguments"]),
            }),
            _ => {}
        }
    }
    // After the output is read, so text billed beside an error still reaches the draft.
    if r.status != 200 || v["error"].is_object() {
        let e = &v["error"];
        let code = e["code"].as_str().unwrap_or_default();
        let msg = err_msg(e, code);
        let (stop, status) = match code {
            // A billing error arrives as a 429 and no retry clears it, so its status is 402. The
            // `insufficient_quota` type means the same whatever the code.
            _ if e["type"] == "insufficient_quota" => (Stop::Fatal(msg), 402),
            "insufficient_quota"
            | "credit_balance_exhausted"
            | "organization_spend_limit_exceeded"
            | "organization_usage_limit_exceeded"
            | "project_spend_limit_exceeded" => (Stop::Fatal(msg), 402),
            // A lost chain is retried as a stateless request.
            "previous_response_not_found" | "server_error" | "rate_limit_exceeded" => {
                (Stop::Retry(msg), r.status)
            }
            // The prompt or the account is at fault, so a retry fails the same way.
            "bio_policy" | "invalid_prompt" | "data_residency_mismatch" => {
                (Stop::Fatal(msg), r.status)
            }
            _ if r.status == 200 => (Stop::Retry(msg), r.status),
            _ => (by_status(r.status, &msg), r.status),
        };
        return Turn::failed(stop, status, billed).salvaged(Some(text), false);
    }
    if !ids_are_usable(&calls) {
        return unanswerable(r, billed, Some(text), false);
    }

    // No default, because `completed` would chain from a malformed 200.
    let status = v["status"].as_str().unwrap_or_default();
    let incomplete = status == "incomplete";
    let reason = v["incomplete_details"]["reason"]
        .as_str()
        .unwrap_or_default();
    let filtered = reason == "content_filter" || refused;
    let quiet = text.is_empty() && calls.is_empty();
    Turn {
        text,
        calls,
        // Reasoning items are never read into `text`.
        reasoning_only: false,
        stop: match status {
            _ if filtered => Stop::Refused,
            // Only this reason is fixed by a higher output limit; any other is retried as is.
            _ if incomplete && reason == "max_output_tokens" => Stop::Truncated,
            _ if incomplete => Stop::Retry(format!("incomplete response ({reason:?})")),
            "completed" => Stop::Done,
            "failed" | "cancelled" => Stop::Fatal(format!("response {status}")),
            // A missing `status` retries only an empty response.
            "" if quiet => Stop::Retry("response carried no status".into()),
            "" => Stop::Done,
            // `queued`, `in_progress` and any other status. `{:?}` quotes it, so it cannot be read
            // as the `(code)` suffix `lost_chain` looks for.
            _ => Stop::Retry(format!("response still {status:?}")),
        },
        usage: billed,
        raw: shaped(
            serde_json::from_slice::<OaiEcho>(&r.body)
                .ok()
                .map(|e| e.output),
            b'[',
        ),
        // Every response has an `id`, and only a completed one can be chained from.
        chain: v["id"]
            .as_str()
            .filter(|_| status == "completed")
            .map(str::to_string),
        status: Some(r.status),
        served_model: v["model"].as_str().map(str::to_string),
        provider: Some("OpenAI".into()),
    }
}

// ── Usage ────────────────────────────────────────────────────────────
//
// Read from every response with a body, errors included, because failed attempts can be billed too.

fn or_usage(u: &Value) -> Usage {
    let (prompt, completion) = (num(&u["prompt_tokens"]), num(&u["completion_tokens"]));
    let cost = money(&u["cost"]);
    let is_byok = u["is_byok"].as_bool();
    // Read only under BYOK. Elsewhere `cost` is the whole cost of the round, and adding the
    // upstream figure would count it twice.
    let upstream =
        money(&u["cost_details"]["upstream_inference_cost"]).filter(|_| is_byok == Some(true));
    Usage {
        prompt,
        completion,
        // Tokens with no cost, or a BYOK round without its upstream cost, make the member's total
        // incomplete, whatever later rounds report.
        cost_incomplete: (cost.is_none() || (is_byok == Some(true) && upstream.is_none()))
            && (prompt > 0 || completion > 0),
        reasoning: opt_num(&u["completion_tokens_details"]["reasoning_tokens"]),
        cache_read: opt_num(&u["prompt_tokens_details"]["cached_tokens"]),
        cache_write: opt_num(&u["prompt_tokens_details"]["cache_write_tokens"]),
        cost,
        is_byok,
        upstream,
        ..Usage::default()
    }
}

fn ant_usage(u: &Value) -> Usage {
    Usage {
        // `input_tokens` excludes cached tokens. OpenRouter and OpenAI report the total.
        prompt: num(&u["input_tokens"])
            .saturating_add(num(&u["cache_read_input_tokens"]))
            .saturating_add(num(&u["cache_creation_input_tokens"])),
        completion: num(&u["output_tokens"]),
        reasoning: opt_num(&u["output_tokens_details"]["thinking_tokens"]),
        cache_read: opt_num(&u["cache_read_input_tokens"]),
        cache_write: opt_num(&u["cache_creation_input_tokens"]),
        // Anthropic reports no cost; `run::price` computes one.
        ..Usage::default()
    }
}

fn oai_usage(u: &Value) -> Usage {
    Usage {
        prompt: num(&u["input_tokens"]),
        completion: num(&u["output_tokens"]),
        reasoning: opt_num(&u["output_tokens_details"]["reasoning_tokens"]),
        cache_read: opt_num(&u["input_tokens_details"]["cached_tokens"]),
        cache_write: opt_num(&u["input_tokens_details"]["cache_write_tokens"]),
        ..Usage::default()
    }
}

// ── Shared readers ───────────────────────────────────────────────────

/// A response whose calls cannot be answered. It was billed, so its text still goes to the draft.
fn unanswerable(r: &Resp, usage: Usage, text: Option<String>, reasoning_only: bool) -> Turn {
    let stop = Stop::Retry("a tool call arrived with no usable id".into());
    Turn::failed(stop, r.status, usage).salvaged(text, reasoning_only)
}

/// The model stopped for a tool call and none arrived, so the text beside it is not a reply.
const TOOL_STOP_NO_CALL: &str = "stopped for a tool call that never arrived";

/// `message (code)`, with `unknown` for an absent code.
fn err_msg(e: &Value, code: &str) -> String {
    format!(
        "{} ({})",
        e["message"].as_str().unwrap_or("provider error"),
        if code.is_empty() { "unknown" } else { code }
    )
}

/// Every call is answered once, by id, so an empty, absent or repeated id makes the next request
/// invalid. A `HashSet`, because one body can hold many thousands of calls.
fn ids_are_usable(calls: &[Call]) -> bool {
    let mut seen = std::collections::HashSet::with_capacity(calls.len());
    calls
        .iter()
        .all(|c| !c.id.is_empty() && seen.insert(c.id.as_str()))
}

/// Keeps the raw message only when it is the JSON type this provider's `build` expects: an object
/// for OpenRouter, an array for Anthropic and OpenAI. `Conv::advance` checks the rest.
fn shaped(raw: Option<Box<RawValue>>, want: u8) -> Option<Box<RawValue>> {
    raw.filter(|r| r.get().as_bytes().first() == Some(&want))
}

/// Classifies an unreadable body or an unlisted error by its status. An unreadable 2xx is `Fatal`,
/// because a retry would be billed for a second generation.
fn by_status(status: u16, msg: &str) -> Stop {
    let m = format!("HTTP {status}: {msg}");
    if super::types::retryable(status) {
        Stop::Retry(m)
    } else {
        Stop::Fatal(m)
    }
}

fn str_or(v: &Value) -> Option<String> {
    v.as_str().filter(|s| !s.is_empty()).map(str::to_string)
}

/// `arguments` as a string. Some endpoints send it as an already parsed object.
fn arg_string(v: &Value) -> String {
    v.as_str().map_or_else(|| v.to_string(), str::to_string)
}

/// A count, also from an integral float (`212.0`), which some providers send.
fn opt_num(v: &Value) -> Option<u64> {
    v.as_u64().or_else(|| {
        // Only below 2^53, where every integer is an exact `f64`. `-1`, `1.5` and `1e100` are not
        // counts.
        v.as_f64()
            .filter(|f| f.is_finite() && *f >= 0.0 && f.fract() == 0.0 && *f < (1u64 << 53) as f64)
            .map(|f| f as u64)
    })
}

/// A cost, or `None` unless it is finite and non-negative.
fn money(v: &Value) -> Option<f64> {
    v.as_f64().filter(|c| c.is_finite() && *c >= 0.0)
}

fn num(v: &Value) -> u64 {
    opt_num(v).unwrap_or(0)
}

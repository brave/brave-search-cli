//! The types shared by the member loop, the delivery check and the three providers.
//!
//! `Item::Assistant` holds the provider's response as raw JSON, because a provider must get it
//! back byte for byte and `serde_json::Value` reorders keys and reformats numbers. The other
//! items are typed.

use serde_json::value::RawValue;
use std::borrow::Cow;
use std::time::Duration;

/// Reasoning effort. `as_str` indexes `ALL`, so the variants must keep `ALL`'s order.
#[derive(Clone, Copy, PartialEq)]
pub enum Effort {
    Off,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl Effort {
    pub const ALL: &'static [&'static str] =
        &["none", "minimal", "low", "medium", "high", "xhigh", "max"];

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "none" => Self::Off,
            "minimal" => Self::Minimal,
            "low" => Self::Low,
            "medium" => Self::Medium,
            "high" => Self::High,
            "xhigh" => Self::XHigh,
            "max" => Self::Max,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        Self::ALL[self as usize]
    }
}

/// Token counts and costs, for one round or summed over a member. A count or price the provider
/// omitted is `None`, except `prompt` and `completion`, which are then 0.
#[derive(Clone, Copy, Default)]
pub struct Usage {
    pub prompt: u64,
    pub completion: u64,
    pub reasoning: Option<u64>,
    pub cache_read: Option<u64>,
    pub cache_write: Option<u64>,
    /// OpenRouter's `usage.cost`, the amount billed to the account.
    pub cost: Option<f64>,
    pub is_byok: Option<bool>,
    pub upstream: Option<f64>,
    /// A billed round reported no price, so the total is incomplete.
    pub cost_incomplete: bool,
    /// A price was clamped by [`Usage::clamp_cost`], so `run::price` reports the cost as unknown.
    pub cost_clamped: bool,
}

impl Usage {
    /// Bounds the reported output tokens at `cap` × [`PARALLEL_LEGS`] before they are summed or
    /// priced. A model that reasons in parallel can bill more than `cap`. Reasoning tokens are
    /// part of the output.
    pub fn clamp_completion(mut self, cap: u32) -> Usage {
        self.completion = self
            .completion
            .min(u64::from(cap).saturating_mul(PARALLEL_LEGS));
        self.reasoning = self.reasoning.map(|r| r.min(self.completion));
        self
    }

    /// Bounds a reported price at [`MAX_TURN_USD`], so a sum of prices stays finite. The token
    /// clamps do not cover it: OpenRouter reports this price, and we do not compute it.
    pub fn clamp_cost(mut self) -> Usage {
        let over = |v: &Option<f64>| v.is_some_and(|v| v > MAX_TURN_USD);
        // `Member::account` still counts the clamped price against `--max-usd`.
        self.cost_clamped |= over(&self.cost) || over(&self.upstream);
        self.cost = self.cost.map(|v| v.min(MAX_TURN_USD));
        self.upstream = self.upstream.map(|v| v.min(MAX_TURN_USD));
        self
    }

    /// Bounds the reported input tokens, which `computed_usd` prices, by `ceiling` bytes: a
    /// conversation has at most one token a byte. The request body is no bound, since a chained
    /// request carries the newest items alone. The cache counts are parts of `prompt`.
    pub fn clamp_prompt(mut self, ceiling: u64) -> Usage {
        self.prompt = self.prompt.min(ceiling);
        self.cache_read = self.cache_read.map(|v| v.min(self.prompt));
        self.cache_write = self.cache_write.map(|v| v.min(self.prompt));
        self
    }

    pub fn add(&mut self, o: &Usage) {
        self.prompt = self.prompt.saturating_add(o.prompt);
        self.completion = self.completion.saturating_add(o.completion);
        for (dst, src) in [
            (&mut self.reasoning, o.reasoning),
            (&mut self.cache_read, o.cache_read),
            (&mut self.cache_write, o.cache_write),
        ] {
            if let Some(v) = src {
                *dst = Some(dst.unwrap_or(0).saturating_add(v));
            }
        }
        for (dst, src) in [(&mut self.cost, o.cost), (&mut self.upstream, o.upstream)] {
            if let Some(v) = src {
                *dst = Some(dst.unwrap_or(0.0) + v);
            }
        }
        // One such round marks the member's total.
        self.cost_incomplete |= o.cost_incomplete;
        self.cost_clamped |= o.cost_clamped;
        // One BYOK round makes the member BYOK.
        self.is_byok = match (self.is_byok, o.is_byok) {
            (Some(a), Some(b)) => Some(a || b),
            (a, b) => a.or(b),
        };
    }

    /// The cost to report. Under BYOK it is OpenRouter's fee (`cost`) plus `upstream`, the amount
    /// billed to the user's own provider key, and `None` unless both are present. Otherwise it is
    /// `cost`.
    pub fn spent(&self) -> Option<f64> {
        match self.is_byok {
            Some(true) => match (self.cost, self.upstream) {
                (Some(fee), Some(inference)) => Some(fee + inference),
                _ => None,
            },
            _ => self.cost,
        }
    }

    /// The amount counted against `--max-usd`. Under BYOK it is whichever of `cost` and
    /// `upstream` was reported, where [`Usage::spent`] needs both.
    pub fn floor(&self) -> Option<f64> {
        match self.is_byok {
            Some(true) => (self.cost.is_some() || self.upstream.is_some())
                .then(|| self.cost.unwrap_or(0.0) + self.upstream.unwrap_or(0.0)),
            _ => self.cost,
        }
    }

    /// Marks the cost incomplete when a round that `generated` text or a tool call reported no
    /// price and a zero input or output count. An absent count parses as zero.
    pub fn metered(mut self, generated: bool) -> Self {
        if generated && (self.prompt == 0 || self.completion == 0) && self.cost.is_none() {
            self.cost_incomplete = true;
        }
        self
    }
}

/// Why a response ended. Only `Done` is finished. `Turn.calls` holds any tool calls.
pub enum Stop {
    Done,
    Truncated,
    /// The input filled the context window, which a higher output limit cannot fix.
    OverContext,
    Refused,
    /// A failure that can pass. The loop sends the request again.
    Retry(String),
    /// A failure that ends the member.
    Fatal(String),
    /// `--max-usd` allowed no further request, so none was sent. Holds `Member::capped`'s reason.
    Capped(&'static str),
}

/// A tool call. `name` is checked, since a model can ask for a tool that does not exist.
pub struct Call {
    pub id: String,
    pub name: String,
    pub args: String,
}

pub struct Turn {
    pub text: String,
    pub calls: Vec<Call>,
    pub stop: Stop,
    pub usage: Usage,
    /// The provider's response, verbatim, for [`Conv::advance`].
    pub raw: Option<Box<RawValue>>,
    /// OpenAI's `response.id`, set only when the response says `completed`.
    pub chain: Option<String>,
    pub served_model: Option<String>,
    pub provider: Option<String>,
    /// The HTTP status, or the status that stands for the failure's class (see
    /// [`Turn::failed`]). The exit code and `action` read it in place of the provider's message.
    pub status: Option<u16>,
    /// `text` came from the reasoning channel. It is kept as a draft and is not a reply.
    pub reasoning_only: bool,
}

impl Turn {
    /// A response with no text, ended by `stop`.
    pub fn stopped(stop: Stop) -> Self {
        Turn {
            text: String::new(),
            calls: Vec::new(),
            stop,
            usage: Usage::default(),
            raw: None,
            chain: None,
            served_model: None,
            provider: None,
            status: None,
            reasoning_only: false,
        }
    }

    /// A failed response from a server. `status` decides the exit code and `action`, so the
    /// caller passes the status of the failure's class when it differs: 402 for a 429 about
    /// billing. `usage` is what the response reported, since an error inside a 200 is billed.
    pub fn failed(stop: Stop, status: u16, usage: Usage) -> Self {
        Turn {
            usage,
            status: Some(status),
            ..Turn::stopped(stop)
        }
    }

    /// Adds the text a failed response carried, to keep as a draft. `reasoning_only` goes with
    /// it, so reasoning text cannot replace a reply.
    pub fn salvaged(mut self, text: Option<String>, reasoning_only: bool) -> Self {
        self.text = text.unwrap_or_default();
        self.reasoning_only = reasoning_only;
        self
    }
}

pub enum Item {
    /// The prompt (task and subject). It is item 0 and never changes, so a provider can cache it.
    Seed(Cow<'static, str>),
    Assistant(Box<RawValue>),
    Result {
        id: String,
        body: String,
        is_error: bool,
    },
    Nudge(Cow<'static, str>),
}

/// The largest response `Conv` stores: half of `MAX_BODY`.
const MAX_ECHO_BYTES: usize = 4 * 1024 * 1024;
const _: () = assert!(super::MAX_BODY > MAX_ECHO_BYTES as u64);

/// How many times its output limit one request may bill. A model that reasons in parallel
/// reports the sum of its threads.
pub const PARALLEL_LEGS: u64 = 8;

/// The highest value accepted for a price a round reports. Under BYOK a round reports two. See
/// [`Usage::clamp_cost`].
const MAX_TURN_USD: f64 = 10_000.0;

/// The most bytes a conversation may hold after the seed. `Member::run` sizes the limit from the
/// steps, the output limit and the searches, which the user sets; this bounds the result.
const MAX_CONV_BYTES: usize = 32 * 1024 * 1024;

/// Whether a provider's response can be sent back: a non-empty JSON object, or a non-empty array
/// of them, within [`MAX_ECHO_BYTES`]. Anything else would fail every later round.
fn usable(t: &str) -> bool {
    let t = t.trim();
    if t.len() > MAX_ECHO_BYTES {
        return false;
    }
    match t.as_bytes().first() {
        Some(b'[') => serde_json::from_str::<Vec<&RawValue>>(t)
            .is_ok_and(|v| !v.is_empty() && v.iter().all(|e| filled_object(e.get()))),
        Some(b'{') => filled_object(t),
        _ => false,
    }
}

/// Whether `t` is a JSON object with at least one key. The parse skips the values.
fn filled_object(t: &str) -> bool {
    // The keys are `String`s, since a `&str` cannot borrow a key that holds an escape.
    serde_json::from_str::<std::collections::BTreeMap<String, serde::de::IgnoredAny>>(t.trim())
        .is_ok_and(|m| !m.is_empty())
}

#[derive(Default)]
pub struct Conv {
    pub items: Vec<Item>,
    /// OpenAI's `previous_response_id`.
    pub chain: Option<String>,
    /// How many items the server already holds. Read only while `!params.stateless`.
    pub sent: usize,
    /// The size of every stored item, in bytes.
    bytes: usize,
    /// The limit on `bytes`, set by `Member::run`. It bounds each round's upload, since every
    /// stored item is sent again each round.
    budget: usize,
}

impl Conv {
    /// Limits `budget` to the seed plus [`MAX_CONV_BYTES`]. The seed counts toward `budget`.
    pub fn new(seed: String, budget: usize) -> Self {
        let ceiling = seed.len().saturating_add(MAX_CONV_BYTES);
        let mut c = Conv {
            budget: budget.min(ceiling),
            ..Conv::default()
        };
        c.push(Item::Seed(Cow::Owned(seed)));
        c
    }

    /// Stores the provider's response if [`usable`]. A `chain` marks every item so far as held by
    /// the server. Returns whether it was stored: no search result may follow one that was not.
    pub fn advance(&mut self, raw: Option<Box<RawValue>>, chain: Option<String>) -> bool {
        let Some(r) = raw.filter(|r| usable(r.get())) else {
            // The server still holds this response and its unanswered tool calls, so the chain
            // is dropped.
            self.go_stateless();
            return false;
        };
        self.push(Item::Assistant(r));
        if chain.is_some() {
            (self.chain, self.sent) = (chain, self.items.len());
        }
        true
    }

    /// Every item is added here, which keeps `bytes` exact.
    pub fn push(&mut self, item: Item) {
        self.bytes = self.bytes.saturating_add(match &item {
            Item::Seed(s) | Item::Nudge(s) => s.len(),
            Item::Assistant(r) => r.get().len(),
            Item::Result { body, .. } => body.len(),
        });
        self.items.push(item);
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Whether the conversation reached its limit. Checked before each round is sent.
    pub fn full(&self) -> bool {
        self.bytes >= self.budget
    }

    /// The bound `Usage::clamp_prompt` uses. A conversation that is sent is smaller than
    /// `budget`; [`MAX_ECHO_BYTES`] is added as a margin.
    pub fn ceiling(&self) -> u64 {
        self.budget.saturating_add(MAX_ECHO_BYTES) as u64
    }

    /// Forgets what the server holds. `chain` and `sent` reset together, since `sent` counts the
    /// items the chain covers.
    pub fn go_stateless(&mut self) {
        self.chain = None;
        self.sent = 0;
    }

    /// The cache breakpoint's index: our newest item, so everything before it is a cache read.
    pub fn mark(&self, on: bool) -> Option<usize> {
        self.items
            .iter()
            .rposition(|i| on && !matches!(i, Item::Assistant(_)))
    }

    /// The same, among the seed and the nudges. A marked search result needs array-shaped `tool`
    /// content, which some OpenRouter endpoints refuse.
    pub fn mark_text(&self, on: bool) -> Option<usize> {
        self.items
            .iter()
            .rposition(|i| on && matches!(i, Item::Seed(_) | Item::Nudge(_)))
    }
}

/// What a request needs besides the conversation.
pub struct Params {
    pub model: String,
    /// `PANEL_FRAMING` and a sentence about search. The task is in `Item::Seed`, which is cached.
    pub system: String,
    pub max_tokens: u32,
    pub effort: Effort,
    pub tools: bool,
    pub cache: bool,
    pub session: String,
    /// Send the whole conversation every round. Set after a lost chain and never cleared.
    pub stateless: bool,
    /// `council.json`'s `zdr`: `provider.zdr` on OpenRouter, `store: false` and no chain on OpenAI.
    pub zdr: bool,
    /// The endpoints pinned for this model, sent as OpenRouter's `only`. Empty lets it choose.
    pub providers: Vec<String>,
}

/// Why a reply was rejected.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reason {
    ProviderError,
    Refused,
    Truncated,
    /// `--max-seconds` ran out. A retry can finish in time.
    Budget,
    /// The panel reached `--max-usd`.
    Cost,
    /// A billed round reported no price, so the member's cost under `--max-usd` is unknown.
    Unpriced,
    /// The conversation reached `Conv`'s byte limit. A full context window is `Truncated`.
    ContextBudget,
    Empty,
    SearchFailed,
    NoAnswer,
    /// The reply could not be written to disk, which sending the request again does not fix.
    WriteFailed,
}

/// Whether the same request can succeed when sent again. `wire::by_status` and
/// [`Reason::action`] both use it.
pub fn retryable(status: u16) -> bool {
    matches!(status, 408 | 409 | 429 | 500..=599)
}

impl Reason {
    pub fn name(self) -> &'static str {
        match self {
            Self::ProviderError => "provider_error",
            Self::Refused => "refused",
            Self::Truncated => "truncated",
            Self::Budget => "budget",
            Self::ContextBudget => "context_budget",
            Self::Cost => "max_usd",
            Self::Unpriced => "unpriced_round",
            Self::Empty => "empty",
            Self::SearchFailed => "search_failed",
            Self::NoAnswer => "no_answer",
            Self::WriteFailed => "write_failed",
        }
    }

    /// What the caller should do next. `output::hint` turns "retry" into a command. For a
    /// provider error the status decides: a 503 can pass, a 401 cannot.
    pub fn action(self, status: Option<u16>) -> &'static str {
        match self {
            // The same request gives the same result.
            Self::Empty
            | Self::Cost
            | Self::Unpriced
            | Self::Truncated
            | Self::WriteFailed
            | Self::Refused => "none",
            Self::ProviderError => match status {
                Some(s) if !retryable(s) => "none",
                _ => "retry",
            },
            // A status here turned search off for the whole run, and a retry meets it again.
            Self::SearchFailed if status.is_some() => "none",
            Self::SearchFailed => "retry",
            Self::Budget | Self::ContextBudget | Self::NoAnswer => "retry",
        }
    }
}

pub enum Outcome {
    Delivered {
        partial_grounding: bool,
    },
    Rejected {
        reason: Reason,
        error: String,
        /// The HTTP status, which decides the exit code. `error` is the provider's text.
        status: Option<u16>,
    },
}

impl Outcome {
    pub fn delivered(&self) -> bool {
        matches!(self, Outcome::Delivered { .. })
    }
}

/// One member's result: a row of the manifest, and what `output` renders.
pub struct Member {
    pub model: String,
    pub served_model: Option<String>,
    pub provider: Option<String>,
    pub transport: &'static str,
    pub outcome: Outcome,
    pub text: String,
    pub path: std::path::PathBuf,
    pub usage: Usage,
    pub cost_usd: Option<f64>,
    /// How `cost_usd` was arrived at: `reported` or `computed` (either `_partial` when a billed
    /// round went unpriced), `byok_upstream`, `unbilled` when nothing was sent, or `unknown`.
    pub cost_source: &'static str,
    pub rounds: u32,
    pub retries: u32,
    pub searches: u32,
    /// The `searches` Brave answered with a 200, which it bills.
    pub brave_calls: u32,
    pub grounded: u32,
    pub search_errors: u32,
    pub sources: Vec<String>,
    pub sources_shared: usize,
    /// Present only when `--trace` wrote one.
    pub transcript: Option<String>,
    pub peak_round: u64,
    pub escalations: u32,
    /// The output limit of the member's first request.
    pub max_tokens: u32,
    /// The highest output limit a request carried.
    pub max_tokens_reached: u32,
    pub write_errors: u32,
    pub elapsed: Duration,
    pub terminated_by: &'static str,
    pub finish: &'static str,
}

impl Member {
    pub fn chars(&self) -> usize {
        self.text.chars().count()
    }
}

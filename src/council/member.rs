//! One member's loop of rounds and searches. A member runs on one thread, one request at a time.
//! `drive`'s numbered steps depend on their order.

use serde_json::json;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use super::search::{Found, Tool, extract_query};
use super::types::{Conv, Item, Params, Stop, Turn, Usage};
use super::wire::Wire;
use super::{Event, MAX_BODY, Trace};

/// The searches run for one response. Each further one gets an error as its result.
const MAX_CALLS_PER_TURN: usize = 8;
/// A response with more tool calls than this ends the member: the next request must carry a
/// result for each.
const MAX_CALLS_ANSWERABLE: usize = MAX_CALLS_PER_TURN * 32;
const MAX_REPROMPTS: u32 = 2;
pub(super) const MAX_RETRIES: u32 = 3;
const BASE_MS: u64 = 500;

#[derive(Default)]
pub struct Report {
    pub text: String,
    pub usage: Usage,
    pub rounds: u32,
    pub retries: u32,
    pub searches: u32,
    /// Searches Brave answered with a 200, which it bills. `searches` counts every attempt.
    pub brave_calls: u32,
    pub grounded: u32,
    pub search_errors: u32,
    /// The `search_errors` whose arguments held no query. No request went to Brave for them.
    pub malformed: u32,
    /// The Brave status that made search unavailable, once a search met it.
    pub search_status: Option<u16>,
    pub sources: Vec<String>,
    pub peak_round: u64,
    pub escalations: u32,
    /// The first request's output limit, after the provider's minimum and the model's maximum.
    pub max_tokens: u32,
    /// The highest output limit a request of this member carried.
    pub max_tokens_reached: u32,
    /// Failed writes of this member's files, added to the run's `log_write_errors`.
    pub write_errors: u32,
    // The next three flags describe the text in hand and are set again whenever it changes.
    /// Whether the text in hand was cut off at the output limit or the context window.
    pub draft_truncated: bool,
    /// Whether the text in hand came from a response that failed or was refused. It is kept on
    /// disk and is not a reply.
    pub draft_provisional: bool,
    /// Whether the text in hand arrived only on the reasoning channel.
    pub draft_reasoning_only: bool,
    /// The length, in characters, of the scrubbed text in `partial`. That file keeps the longest
    /// text, and the text in hand is chosen by kind first, so the two can differ.
    pub flushed: usize,
    /// Whether `partial` holds exactly the text in hand. The caller deletes `partial` only then.
    pub draft_flushed: bool,
    /// Whether the reply's file holds a draft, which then follows the text in hand.
    pub drafted: bool,
    /// Whether this run wrote `transcript`. A file already at that path is from another run.
    pub transcript_written: bool,
    pub fatal: Option<String>,
    /// The status behind `fatal` or a refusal. The exit code reads it.
    pub status: Option<u16>,
    /// Whether the member ends on cut-off text, or with no finished text at a limit no request
    /// can raise.
    pub truncated: bool,
    pub answered: bool,
    pub terminated_by: &'static str,
    pub finish: &'static str,
    pub served_model: Option<String>,
    pub provider: Option<String>,
}

pub struct Member<'a> {
    pub wire: &'static Wire,
    pub params: Params,
    pub agent: &'a ureq::Agent,
    pub url: String,
    pub headers: Vec<(&'static str, String)>,
    pub tool: Tool<'a>,
    pub max_searches: u32,
    pub max_steps: u32,
    pub floor: super::gate::Floor<'a>,
    pub cap: u32,
    pub deadline: Instant,
    pub trace: Trace<'a>,
    /// The file that holds the longest text so far.
    pub partial: PathBuf,
    /// The reply's file. Until the final write it holds the text in hand under a `DRAFT` header
    /// whenever `partial` holds another text, so a killed run loses at most the round in flight.
    pub reply: PathBuf,
    /// Written once, at the end, when `--trace` is on.
    pub transcript: Option<PathBuf>,
    /// Every key this run holds. Each file is redacted against the whole list.
    pub secrets: &'a [String],
    /// `--max-usd`. It limits the whole panel's cost, which `spent` holds in micro-dollars.
    pub max_usd: f64,
    pub spent: &'a std::sync::atomic::AtomicU64,
    /// USD per million input and output tokens, and the cache-read multiplier. `None` on
    /// OpenRouter, which reports a price.
    pub rate: Option<super::cfg::Rate>,
    /// The price of one billed search, which counts against `--max-usd` too.
    pub brave_usd: Option<f64>,
}

/// Dollars as whole micro-dollars. Rounds up, so the counter is never below the cost.
fn micro_usd(v: f64) -> u64 {
    (v * 1e6).ceil().max(0.0) as u64
}

impl Member<'_> {
    /// Runs `drive`, then writes the transcript under `--trace`, however `drive` ended.
    pub fn run(&mut self, seed: String) -> Report {
        // The conversation's byte limit: the seed, one response of `cap` tokens per step at 4
        // bytes a token, and every search result at 4 bytes a character.
        let generations =
            (self.max_steps as usize).saturating_mul((self.cap as usize).saturating_mul(4));
        let results =
            (self.max_searches as usize).saturating_mul(super::search::MAX_RESULT_CHARS * 4);
        let budget = seed
            .len()
            .saturating_add(generations)
            .saturating_add(results);
        let mut conv = Conv::new(seed, budget);
        let mut r = self.drive(&mut conv);
        if let Some(path) = &self.transcript {
            let body = super::output::transcript(&self.trace.model, &conv.items, self.secrets);
            match super::output::write_private(path, &body) {
                Ok(()) => r.transcript_written = true,
                Err(e) => {
                    note!("warning: {e}");
                    r.write_errors += 1;
                }
            }
        }
        r
    }

    fn drive(&mut self, conv: &mut Conv) -> Report {
        let mut r = Report {
            max_tokens: self.params.max_tokens,
            max_tokens_reached: self.params.max_tokens,
            ..Report::default()
        };
        let mut reprompts = 0;
        // Whether the previous round raised `max_tokens`.
        let mut raised = false;

        for step in 1..=self.max_steps {
            if Instant::now() >= self.deadline {
                self.stop(&mut r, "budget", "budget");
                return r;
            }
            // Checked before the request, so no round is sent over the byte limit.
            if conv.full() {
                self.stop(&mut r, "context_budget", "length");
                return r;
            }
            // A member in flight can still pass the spending limit, by one request or one search.
            if let Some(by) = self.capped(&r) {
                self.stop(&mut r, by, "length");
                return r;
            }
            // Set as a round starts, so a limit raised for a round that never starts is left out.
            r.max_tokens_reached = self.params.max_tokens;
            self.trace.emit("round", || {
                json!({"round": step, "max_tokens": self.params.max_tokens,
                       "searches": r.searches, "tools": self.params.tools})
            });

            let turn = self.send(conv, &mut r);
            let after_raise = std::mem::take(&mut raised);
            self.account(&mut r, &turn, conv.ceiling());
            r.served_model = turn.served_model.or(r.served_model.take());
            r.provider = turn.provider.or(r.provider.take());

            // ── 1. keep the text before anything can discard it ──
            // `r.text` is the best draft so far. Step 5 can replace it with the last response.
            // A refused or failed response can carry text too. Only `Done` marks text finished.
            let cut = matches!(turn.stop, Stop::Truncated | Stop::OverContext);
            let done = matches!(turn.stop, Stop::Done);
            let (kept, wrote) = self.keep_draft(&mut r, &turn.text, turn.reasoning_only, !done);
            if kept {
                r.draft_truncated = cut;
                r.draft_provisional = !(cut || done);
                r.draft_reasoning_only = turn.reasoning_only;
            }

            // The input filled the context window, which a higher output limit does not fix.
            if matches!(turn.stop, Stop::OverContext) {
                self.at_ceiling(&mut r, "context_window");
                return r;
            }

            // ── 2. a truncated round, before any search runs ──
            if matches!(turn.stop, Stop::Truncated) {
                if self.params.max_tokens >= self.cap {
                    self.at_ceiling(&mut r, "truncated_at_cap");
                    return r;
                }
                // No round is left to use a higher output limit.
                if step == self.max_steps {
                    self.at_ceiling(&mut r, "max_steps");
                    return r;
                }
                self.params.max_tokens = escalate(self.params.max_tokens, self.cap);
                (r.escalations, raised) = (r.escalations + 1, true);
                self.trace
                    .emit("escalate", || json!({"max_tokens": self.params.max_tokens}));
                continue;
            }
            if let Stop::Capped(by) = turn.stop {
                self.stop(&mut r, by, "length");
                return r;
            }
            if let Stop::Fatal(m) = &turn.stop {
                // A 400 that mentions tokens right after a raise means the model's maximum
                // output is below `cap`, which happens when the model list gave no `max_out`.
                // Any other 400 is the provider's error.
                if after_raise
                    && turn.status == Some(400)
                    && m.to_ascii_lowercase().contains("token")
                {
                    self.at_ceiling(&mut r, "truncated_at_cap");
                    return r;
                }
                // A failure without a status after the deadline is the time limit: the request's
                // timeout is the time the member had left. A failure with a status keeps the
                // provider's cause.
                if turn.status.is_none() && Instant::now() >= self.deadline {
                    self.stop(&mut r, "budget", "budget");
                } else {
                    (r.fatal, r.status, r.terminated_by, r.finish) =
                        (Some(m.clone()), turn.status, "error", "error");
                }
                return r;
            }

            if matches!(turn.stop, Stop::Refused) {
                // `fatal` stays unset, so `gate::evaluate` reports a refusal. The status goes to
                // the manifest; `exit_for` gives a refusal no code of its own.
                (r.status, r.terminated_by, r.finish) = (turn.status, "refused", "content_filter");
                return r;
            }

            // ── 3. append the round to the conversation once, before any search result ──
            // No branch above changes the conversation, so a raised output limit sends it again.
            let echoed = conv.advance(turn.raw, turn.chain);

            // ── 4. searches, with the text already kept ──
            if turn.calls.len() > MAX_CALLS_ANSWERABLE {
                (r.terminated_by, r.finish) = ("too_many_calls", "error");
                r.fatal = Some(format!("{} tool calls in one round", turn.calls.len()));
                return r;
            }
            // Searches run only when the response was stored: a result without the response that
            // asked for it makes the conversation invalid. An unstored response is read as text.
            let calls = echoed && !turn.calls.is_empty();
            // The last step has no round left to read search results, so its text is judged as
            // the reply. With no text the member ends as `max_steps`.
            if calls
                && step == self.max_steps
                && (turn.reasoning_only || turn.text.trim().is_empty())
            {
                break;
            }
            if calls && step < self.max_steps {
                // Every call in the stored response gets exactly one result. A call without one
                // makes the conversation invalid.
                let mut searched = 0;
                for call in &turn.calls {
                    searched += usize::from(call.name == "search");
                    let refused = if call.name != "search" {
                        Some(format!(
                            "(unknown tool '{}'; only 'search' is available; answer now)",
                            super::util::truncate(&super::util::sanitize(&call.name), 40)
                        ))
                    } else if searched > MAX_CALLS_PER_TURN {
                        Some("(too many tool calls in one turn; answer now)".into())
                    } else if r.searches >= self.max_searches {
                        // An error result. Removing the tool would change the cached prefix.
                        Some("(search budget exhausted; answer now)".into())
                    } else if self.capped(&r).is_some() {
                        // No further round is sent, so no model would read the result.
                        Some("(--max-usd reached)".into())
                    } else {
                        None
                    };
                    let (body, is_error) = refused
                        .map_or_else(|| self.execute(call.args.as_str(), &mut r), |s| (s, true));
                    conv.push(Item::Result {
                        id: call.id.clone(),
                        body,
                        is_error,
                    });
                }
                continue;
            }

            // ── 5. which text is the reply ──
            // `keep_draft` left an earlier text in hand when it ranks at least as high. The last
            // response still replaces it when it clears `floor`, which a short "already covered
            // above" does not. Reasoning text replaces no reply. The text replaced is finished
            // too, so the flags stay.
            if (!turn.reasoning_only || r.draft_reasoning_only) && self.floor.cleared(&turn.text) {
                r.draft_flushed = wrote || (r.draft_flushed && r.text == turn.text);
                r.text = turn.text;
            }

            // ── 6. short reply, or an unfinished draft still the best text: re-prompt, bounded ──
            let weak = !self.floor.cleared(&r.text) || r.draft_truncated || r.draft_provisional;
            if weak && reprompts < MAX_REPROMPTS {
                reprompts += 1;
                // The last step has no round to send the nudge in.
                if step < self.max_steps {
                    conv.push(Item::Nudge(
                        "Provide your final answer now. Do not describe what you plan to do."
                            .into(),
                    ));
                }
                continue;
            }

            // ── 7. done ──
            self.publish(&mut r);
            return r;
        }
        self.stop(&mut r, "max_steps", "stop");
        r
    }

    /// Ends the member at one of our limits. A finished draft that clears `floor` is still
    /// delivered. `terminated_by` names the limit in both cases.
    fn stop(&self, r: &mut Report, by: &'static str, finish: &'static str) {
        let publishable = !(r.draft_truncated || r.draft_provisional || r.draft_reasoning_only)
            && self.floor.cleared(&r.text);
        if publishable {
            self.publish(r);
        } else {
            r.finish = finish;
        }
        r.terminated_by = by;
    }

    /// Why `--max-usd` allows no further round, as a `terminated_by` value. Either the panel
    /// reached the limit, or a billed round of this member reported no price and the member has
    /// no rate, so its cost is unknown.
    fn capped(&self, r: &Report) -> Option<&'static str> {
        let spent = self.spent.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
        if spent >= self.max_usd {
            Some("max_usd")
        } else if self.rate.is_none() && r.usage.cost_incomplete {
            Some("unpriced_round")
        } else {
            None
        }
    }

    /// Ends the member after a response hit a limit that cannot be raised. A finished text in
    /// hand, from an earlier round, is the reply. Without one the member ends truncated.
    fn at_ceiling(&self, r: &mut Report, terminated_by: &'static str) {
        if r.draft_truncated || r.draft_provisional || r.text.is_empty() {
            (r.truncated, r.terminated_by, r.finish) = (true, terminated_by, "length");
        } else {
            self.publish(r);
        }
    }

    /// Sets the fields `gate::evaluate` reads from the flags on the text in hand. `answered` is
    /// set only here.
    fn publish(&self, r: &mut Report) {
        (r.truncated, r.finish) = if r.draft_truncated {
            (true, "length")
        } else {
            (false, "stop")
        };
        (r.answered, r.terminated_by) = (true, "answer");
        if r.draft_reasoning_only {
            (r.answered, r.terminated_by) = (false, "reasoning_only");
        }
        // Overrides `reasoning_only`: the failed response is the more specific cause.
        if r.draft_provisional {
            (r.answered, r.terminated_by, r.finish) = (false, "discarded_draft", "error");
        } else if !self.floor.cleared(&r.text) {
            (r.answered, r.terminated_by) = (false, "short_reply");
        }
    }

    /// Sends one round and retries it here, so the caller sees no `Stop::Retry`. When the
    /// retries run out the result is `Fatal`, with the last non-2xx status for `action`.
    fn send(&mut self, conv: &mut Conv, r: &mut Report) -> Turn {
        let (mut attempt, mut counted) = (0, false);
        loop {
            // Every attempt checks the time limit and the spending limit here. The request's
            // timeout is what is left of `--max-seconds`.
            let left = self.deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Turn::stopped(Stop::Fatal("time limit reached".into()));
            }
            if let Some(by) = self.capped(r) {
                return Turn::stopped(Stop::Capped(by));
            }
            // Counted after both checks, so `retries` counts requests that were sent again.
            if attempt > 0 {
                r.retries += 1;
            }
            let body = (self.wire.build)(conv, &self.params);
            let sent =
                crate::api::post_raw(self.agent, &self.url, &self.headers, &body, MAX_BODY, left);
            // A round counts once an attempt may have reached the provider.
            if !counted && !matches!(&sent, Err(e) if !maybe_sent(e)) {
                (counted, r.rounds) = (true, r.rounds + 1);
            }
            let turn = match sent {
                Ok(resp) => {
                    let mut t = (self.wire.parse)(&resp);
                    // A 200 is billed with or without a usage when its body was not read whole
                    // and, for a member with a rate, when it carries text or a tool call.
                    let unread = resp.truncated || resp.oversized;
                    let generated = !(t.text.is_empty() && t.calls.is_empty());
                    if resp.status == 200 && (unread || (generated && self.rate.is_some())) {
                        if t.usage.prompt == 0 && t.usage.completion == 0 {
                            t = self.unreported(t, body.len(), conv.bytes());
                        }
                        // A body cut short gets no status. `drive` then reports the time limit
                        // when the deadline is what cut it.
                        if resp.truncated && matches!(t.stop, Stop::Fatal(_)) {
                            t.status = None;
                        }
                    }
                    match &t.stop {
                        // A retried response is billed and can hold a complete text. Its text
                        // and its cost are kept here, because `drive` sees only the response
                        // that `send` returns.
                        Stop::Retry(m) => {
                            if self.keep_draft(r, &t.text, t.reasoning_only, true).0 {
                                (r.draft_provisional, r.draft_truncated) = (true, false);
                                r.draft_reasoning_only = t.reasoning_only;
                            }
                            self.account(r, &t, conv.ceiling());
                            // A 2xx says nothing about the error in the body, so it is dropped.
                            let status = t.status.filter(|s| !(200..300).contains(s));
                            Err((m.clone(), resp.retry_after(), status))
                        }
                        _ => Ok(t),
                    }
                }
                Err(e) if crate::api::is_retryable(&e) => Err((e.to_string(), None, None)),
                Err(e) if maybe_sent(&e) => Ok(self.unreported(
                    Turn::stopped(Stop::Fatal(e.to_string())),
                    body.len(),
                    conv.bytes(),
                )),
                Err(e) => Ok(Turn::stopped(Stop::Fatal(e.to_string()))),
            };
            let (msg, after, status) = match turn {
                Ok(t) => return t,
                Err(x) => x,
            };

            // Counted first, so a replay after a lost chain is bounded too. A round is at most
            // `MAX_RETRIES + 1` requests, the number `worst_case` prices.
            attempt += 1;
            if attempt > MAX_RETRIES {
                // The status is kept, so a panel that fails on 429 alone exits 4.
                let mut out = Turn::stopped(Stop::Fatal(msg));
                out.status = status;
                return out;
            }

            // OpenAI lost the chain. The whole conversation is sent again, without a wait.
            if self.wire.name == "openai" && lost_chain(&msg) && !self.params.stateless {
                self.params.stateless = true;
                conv.go_stateless();
                continue;
            }
            self.trace
                .emit("retry", || json!({"attempt": attempt, "error": msg}));
            // `Retry-After` is used as sent, since an earlier request gets the same 429. The
            // member ends now when the wait would take half or more of the time left.
            let left = self.deadline.saturating_duration_since(Instant::now());
            let delay = after.unwrap_or_else(|| backoff(attempt));
            if delay.saturating_mul(2) >= left {
                let asked = after.map(|d| format!("asked to wait {}s, ", d.as_secs()));
                let mut out = Turn::stopped(Stop::Fatal(format!(
                    "{msg} ({}{}s of --max-seconds left)",
                    asked.unwrap_or_default(),
                    left.as_secs()
                )));
                out.status = status;
                return out;
            }
            std::thread::sleep(delay);
        }
    }

    /// Runs one search. A failure is returned as the result's text, with the error flag set.
    fn execute(&self, args: &str, r: &mut Report) -> (String, bool) {
        // A malformed request counts as a search and as an error. `malformed` lets
        // `gate::evaluate` tell it from a Brave failure.
        r.searches += 1;
        let query = match extract_query(args) {
            Ok(q) => q,
            Err(sentinel) => {
                (r.search_errors, r.malformed) = (r.search_errors + 1, r.malformed + 1);
                return (sentinel, true);
            }
        };
        let (found, reached_brave) = self.tool.search(
            &query,
            self.deadline.saturating_duration_since(Instant::now()),
        );
        r.brave_calls += u32::from(reached_brave);
        if reached_brave && let Some(p) = self.brave_usd {
            self.bill_usd(p);
        }
        match &found {
            Found::Text(_, urls) => {
                r.grounded += 1;
                // Deduplicated and limited to `MAX_SOURCES` over the whole member.
                for u in urls {
                    if r.sources.len() < super::search::MAX_SOURCES && !r.sources.contains(u) {
                        r.sources.push(u.clone());
                    }
                }
            }
            Found::Empty => {}
            Found::Failed(_) => r.search_errors += 1,
            Found::Unavailable(s) => {
                (r.search_errors, r.search_status) = (r.search_errors + 1, Some(*s));
            }
        }
        let failed = found.is_error();
        let rendered = found.render();
        self.trace.emit(
            "search",
            || json!({"query": query, "chars": rendered.len(), "ok": !failed}),
        );
        (rendered, failed)
    }

    /// Offers `text` as the best draft, and writes it to `partial` when it is the longest text
    /// so far. Called for every response, failed ones included. Returns whether `text` became
    /// the draft, and whether `partial` now holds it, which step 5 needs for `draft_flushed`.
    /// `unfinished` means the response failed or was cut off.
    fn keep_draft(
        &self,
        r: &mut Report,
        text: &str,
        reasoning_only: bool,
        unfinished: bool,
    ) -> (bool, bool) {
        let (new, held) = (text.chars().count(), r.text.chars().count());
        // A reply outranks reasoning text. Then a finished text that clears `floor` outranks any
        // other, then the longer text wins, and of two as long the finished one. A short reply
        // still beats reasoning text, and step 6 asks the model for a longer one.
        let rank = |text: &str, len: usize, scratchpad: bool, unfinished: bool| {
            let cleared = !unfinished && self.floor.cleared(text);
            (!scratchpad, cleared, len, !unfinished)
        };
        let held_unfinished = r.draft_provisional || r.draft_truncated;
        let better = new > 0
            && (held == 0
                || rank(text, new, reasoning_only, unfinished)
                    > rank(&r.text, held, r.draft_reasoning_only, held_unfinished));

        // Drafted first, because `flush` can replace `partial`, the only copy of the text in hand.
        if !better && r.draft_flushed && new > r.flushed {
            self.draft(r, None);
        }
        // `partial` keeps the longest text. The count before scrubbing only skips work: `flush`
        // compares the scrubbed length.
        let body = (new > r.flushed).then(|| super::util::scrub(text, self.secrets));
        let wrote = body.as_deref().is_some_and(|b| self.flush(r, b));
        if !better {
            r.draft_flushed &= !wrote;
            return (false, wrote);
        }
        (r.draft_flushed, r.text) = (wrote, text.to_string());
        // A draft already in the reply's file is replaced even when `partial` holds this text,
        // because a reader opens the reply's file first.
        if !wrote || r.drafted {
            self.draft(r, body);
        }
        (true, wrote)
    }

    /// Writes the text in hand to the reply's file as a draft, which the final write replaces.
    /// `body` is that text scrubbed, when the caller has it.
    fn draft(&self, r: &mut Report, body: Option<String>) {
        let body = body.unwrap_or_else(|| super::util::scrub(&r.text, self.secrets));
        match super::output::write_draft(&self.reply, &self.trace.model, &body) {
            Ok(()) => r.drafted = true,
            Err(e) => self.write_failed(r, &e),
        }
    }

    /// Counts a failed write, and warns for the member's first one.
    fn write_failed(&self, r: &mut Report, e: &str) {
        if r.write_errors == 0 {
            note!("warning: {e}");
        }
        r.write_errors += 1;
    }

    /// Writes `body`, a scrubbed text, to `partial` when it is longer than what is there, and
    /// records the length only once written. Returns whether the file now holds `body`.
    fn flush(&self, r: &mut Report, body: &str) -> bool {
        let len = body.chars().count();
        if len <= r.flushed {
            return false;
        }
        if let Err(e) = super::output::write_private(&self.partial, body) {
            self.write_failed(r, &e);
            return false;
        }
        r.flushed = len;
        true
    }

    /// For a request that may have been billed and reported no usage: marks the cost incomplete
    /// and, for a member with a rate, counts one request against `--max-usd`, with input at one
    /// token a byte and output at the request's output limit. `held` covers the items a chain
    /// holds on the server. A model that bills parallel reasoning can cost more than this.
    fn unreported(&self, mut t: Turn, sent: usize, held: usize) -> Turn {
        t.usage.cost_incomplete = true;
        if let Some(rate) = self.rate {
            let (input, output) = (sent.max(held) as f64, f64::from(self.params.max_tokens));
            self.bill_usd((input * rate[0] + output * rate[1]) / 1e6);
        }
        t
    }

    /// Bounds one response's usage, adds it to the member and counts its cost against
    /// `--max-usd`. The cost is the reported price, or else one computed from the member's rate,
    /// as in `run::price`. Called for retried responses too.
    fn account(&self, r: &mut Report, t: &Turn, ceiling: u64) {
        // Output is bounded by its limit times `PARALLEL_LEGS`, input by the conversation's bytes.
        let u = t
            .usage
            .clamp_completion(self.params.max_tokens)
            .clamp_prompt(ceiling)
            .clamp_cost()
            .metered(!t.text.is_empty() || !t.calls.is_empty());
        r.usage.add(&u);
        r.peak_round = r.peak_round.max(u.completion);
        // A response that reports no input tokens still counts here, where `price` reports its
        // cost as unknown.
        if let Some(usd) = u
            .floor()
            .or_else(|| self.rate.map(|rate| super::run::computed_usd(&u, rate)))
        {
            self.bill_usd(usd);
        }
    }

    /// Adds `usd` to the panel's running cost.
    fn bill_usd(&self, usd: f64) {
        if usd.is_finite() {
            // A saturating add, since a wrapped total would fall back under the spending limit.
            self.spent.update(
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
                |cur| cur.saturating_add(micro_usd(usd)),
            );
        }
    }
}

/// The next `max_tokens` after a truncation: ×1.5, at least +1 (`1 * 3 / 2` is 1), at most `cap`.
pub fn escalate(cur: u32, cap: u32) -> u32 {
    (cur.saturating_mul(3) / 2)
        .max(cur.saturating_add(1))
        .min(cap)
}

/// Whether the provider reported that our `previous_response_id` is gone. Reads the code that
/// ends `wire::err_msg`'s `"{message} ({code})"`, so the message's own text cannot trigger a
/// replay of the whole conversation.
pub(super) fn lost_chain(msg: &str) -> bool {
    msg.ends_with("(previous_response_not_found)")
}

/// Whether a failed request may have reached the provider, which then bills it: a response that
/// is not HTTP, a timeout after the connection was made, or a lost connection. ureq reports a
/// stalled connection attempt as the request's timeout and a dropped TLS handshake as a lost
/// connection, so both count too.
pub(super) fn maybe_sent(e: &ureq::Error) -> bool {
    use std::io::ErrorKind as Kind;
    match e {
        ureq::Error::Protocol(_) => true,
        ureq::Error::Timeout(t) => !matches!(t, ureq::Timeout::Resolve | ureq::Timeout::Connect),
        ureq::Error::Io(e) => matches!(
            e.kind(),
            Kind::UnexpectedEof
                | Kind::ConnectionReset
                | Kind::ConnectionAborted
                | Kind::BrokenPipe
                | Kind::TimedOut
        ),
        _ => false,
    }
}

/// A random wait whose range doubles with each `attempt`, used when the server names no wait.
/// `attempt` is at most `MAX_RETRIES`.
pub(super) fn backoff(attempt: u32) -> Duration {
    // `RandomState::new()` draws new keys, so two threads get different waits.
    use std::hash::BuildHasher;
    let r = std::collections::hash_map::RandomState::new().hash_one(());
    Duration::from_millis(BASE_MS + r % (BASE_MS << attempt))
}

impl Trace<'_> {
    /// `body` runs only when tracing is on.
    pub fn emit(&self, kind: &'static str, body: impl FnOnce() -> serde_json::Value) {
        if let Some(tx) = self.tx {
            let event = Event {
                model: self.model.clone(),
                kind,
                body: body(),
            };
            // `try_send`, so a full queue drops the event. See `Trace::dropped`.
            if tx.try_send(event).is_err() {
                self.dropped
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
}

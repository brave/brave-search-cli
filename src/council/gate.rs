//! The delivery check. `Delivered` means a complete reply of plausible size was written. It says
//! nothing about the reply's quality, which no deterministic check can judge.
//!
//! The checks run in a fixed order: what the provider reported (an error, a refusal, a cut-off
//! reply), then why the loop stopped, then the text. A reply that failed or was cut off is
//! rejected before its text is measured.

use super::member::Report;
use super::types::{Outcome, Reason};

/// Shared by every message that gives this advice.
const REASONING_LEVER: &str = "lower --effort or raise --max-tokens";

/// Whether `c` is a Unicode `Default_Ignorable_Code_Point`, which renders as nothing.
fn default_ignorable(c: char) -> bool {
    matches!(c as u32,
        0x00ad | 0x034f | 0x061c | 0x115f..=0x1160 | 0x17b4..=0x17b5 | 0x180b..=0x180f
        | 0x200b..=0x200f | 0x202a..=0x202e | 0x2060..=0x206f | 0x3164 | 0xfe00..=0xfe0f
        | 0xfeff | 0xffa0 | 0xfff0..=0xfff8 | 0x1bca0..=0x1bca3 | 0x1d173..=0x1d17a
        | 0xe0000..=0xe0fff)
}

/// The length `Floor` measures: characters that render, with a run of whitespace counted as one,
/// so padding adds nothing. `sanitize` leaves some invisible characters in the text.
fn visible_len(text: &str) -> usize {
    let seen = text.trim().chars().filter(|c| !default_ignorable(*c));
    seen.fold((0, false), |(n, gap), c| {
        let ws = c.is_whitespace();
        (n + usize::from(!(ws && gap)), ws)
    })
    .0
}

/// The code fence open at the current Markdown line, as its character and length (CommonMark).
#[derive(Default)]
pub struct Fence(Option<(char, usize)>);

impl Fence {
    /// Takes the next line. Returns its text when it is a `## ` heading outside a fence.
    pub fn heading<'a>(&mut self, line: &'a str) -> Option<&'a str> {
        // Up to three leading spaces on a fence or heading; four is an indented code block.
        let bare = line.trim_start_matches(' ');
        if line.len() - bare.len() > 3 {
            return None;
        }
        let mark = bare.chars().next().filter(|c| matches!(c, '`' | '~'));
        let run = mark.map_or(0, |m| bare.chars().take_while(|c| *c == m).count());
        match (self.0, mark) {
            // Closed by the same character, at least as long, then only spaces or tabs.
            (Some((open, len)), Some(m))
                if m == open
                    && run >= len
                    && bare[run..].bytes().all(|b| matches!(b, b' ' | b'\t')) =>
            {
                self.0 = None;
            }
            // A backtick info string may not hold a backtick, so ```x``` is a code span.
            (None, Some(m)) if run >= 3 && !(m == '`' && bare[run..].contains('`')) => {
                self.0 = Some((m, run));
            }
            _ => {}
        }
        bare.strip_prefix("## ").filter(|_| self.0.is_none())
    }
}

/// Whether heading `h` starts with the title `want`, in any case, with no letter or digit after
/// it. `A. FATALITIES` does not match `A. FATAL`.
fn titled(h: &str, want: &str) -> bool {
    let cut = h.trim_start().split_at_checked(want.len());
    cut.is_some_and(|(head, rest)| {
        head.eq_ignore_ascii_case(want) && !rest.starts_with(char::is_alphanumeric)
    })
}

/// Whether `text` has the task's format: every heading of `want`, in order and outside a code
/// fence, each with a letter or digit on a line under it. "NONE" is enough. Text on the heading
/// line does not count, because the prompt's own heading lines carry text there.
fn follows<'a>(text: &str, mut want: impl Iterator<Item = &'a str>) -> bool {
    let mut next = want.next();
    if next.is_none() {
        return false;
    }
    let mut fence = Fence::default();
    // Whether the open section has text. What precedes the first heading is not a section.
    let mut filled = true;
    for line in text.lines() {
        if fence
            .heading(line)
            .zip(next)
            .is_some_and(|(h, title)| titled(h, title))
        {
            if !filled {
                return false;
            }
            (filled, next) = (false, want.next());
        } else {
            filled |= line.contains(char::is_alphanumeric);
        }
    }
    next.is_none() && filled
}

/// The minimum for a delivered reply: `chars` visible characters, or the headings the task's
/// `body` asks for. A formatted reply that reports nothing is short and still delivered.
#[derive(Clone, Copy)]
pub struct Floor<'a> {
    pub chars: usize,
    pub body: &'a str,
}

impl Floor<'_> {
    /// Whether `text` meets the minimum. The headings are looked for only in a text under `chars`.
    pub fn cleared(&self, text: &str) -> bool {
        visible_len(text) >= self.chars || follows(text, super::task::headings(self.body))
    }
}

/// Decides whether a member's `Report` is delivered. `e.text` must already be redacted and
/// sanitized, since that is the text written and measured.
pub fn evaluate(e: &Report, floor: Floor) -> Outcome {
    let rejected = |reason: Reason, error: String| Outcome::Rejected {
        reason,
        error,
        status: None,
    };

    if let Some(err) = &e.fatal {
        return Outcome::Rejected {
            reason: Reason::ProviderError,
            error: err.clone(),
            status: e.status,
        };
    }
    // Checked before the text, so no later check delivers the text of a refusal.
    if e.terminated_by == "refused" {
        return Outcome::Rejected {
            reason: Reason::Refused,
            error: "provider declined to answer this prompt".into(),
            status: e.status,
        };
    }
    if e.truncated {
        // `Truncated` has the `action` "none", so each message says what to change. Fewer searches
        // shrink the input, so `--max-searches` is named for a full context window.
        let (why, lever) = match e.terminated_by {
            "context_window" => (
                "the conversation filled the model's context window",
                "shorten the subject or lower --max-searches",
            ),
            "max_steps" => (
                "the reply was still cut off on the last round allowed",
                "raise --max-steps or --max-tokens",
            ),
            // The member already ran at its highest output limit, so `--max-tokens` cannot help.
            "truncated_at_cap" => (
                "the reply reached the output limit and was cut off",
                "lower --effort or shorten the subject",
            ),
            _ => (
                "the reply reached the output limit and was cut off",
                REASONING_LEVER,
            ),
        };
        return rejected(Reason::Truncated, format!("{why}; {lever}"));
    }
    // Before the length check, which long reasoning text passes. Decided by the channel the
    // provider sent the text on.
    if e.terminated_by == "reasoning_only" {
        return rejected(
            Reason::NoAnswer,
            format!(
                "the model wrote reasoning and no reply after {} round(s); {REASONING_LEVER}",
                e.rounds
            ),
        );
    }
    // The limits bx sets. Without a reply, the rejection names the limit that stopped the member.
    if let Some((reason, why, lever)) = match e.terminated_by {
        _ if e.answered => None,
        "budget" => Some((Reason::Budget, "--max-seconds elapsed", "")),
        "max_usd" => Some((Reason::Cost, "--max-usd reached", "")),
        // The byte limit grows with the steps and the searches. `--max-tokens` leaves it as is.
        "context_budget" => Some((
            Reason::ContextBudget,
            "conversation outgrew its limit",
            "; raise --max-steps",
        )),
        _ => None,
    } {
        return rejected(reason, format!("{why} after {} round(s){lever}", e.rounds));
    }
    // The spending limit was not reached, so "--max-usd reached" would be false here.
    if !e.answered && e.terminated_by == "unpriced_round" {
        return rejected(
            Reason::Unpriced,
            format!(
                "round {} reported no price, so --max-usd cannot limit this member",
                e.rounds
            ),
        );
    }
    // Before the empty check, because this rejection says what to fix. It applies when there is
    // no reply, every search failed, and at least one failure was not a malformed request from
    // the model. A member that replied is delivered with `partial_grounding`.
    if !e.answered
        && e.searches > 0
        && e.search_errors == e.searches
        && e.search_errors > e.malformed
    {
        let why = match e.search_status {
            Some(429) => "Brave Search API quota exhausted (HTTP 429)".into(),
            Some(402) => "Brave Search API plan out of credit (HTTP 402)".into(),
            Some(s) => format!(
                "Brave Search API refused the key or plan (HTTP {s}); check BRAVE_SEARCH_API_KEY"
            ),
            None => "all failed".into(),
        };
        return Outcome::Rejected {
            reason: Reason::SearchFailed,
            error: format!("{} searches attempted, {why}", e.searches),
            status: e.search_status,
        };
    }
    let published = e.text.trim();
    if published.is_empty() {
        // `NoAnswer` carries the action "retry", and the message names `--max-steps`.
        if e.terminated_by == "max_steps" {
            return rejected(
                Reason::NoAnswer,
                format!("no text after {} round(s); raise --max-steps", e.rounds),
            );
        }
        return rejected(Reason::Empty, "the reply is empty".into());
    }
    if !e.answered || !floor.cleared(published) {
        let (rounds, seen) = (e.rounds, visible_len(published));
        // A member stopped by a limit can hold reasoning text alone. The message then gives the
        // reasoning advice.
        let lever = if e.draft_reasoning_only {
            format!(", all reasoning; {REASONING_LEVER}")
        } else if e.terminated_by == "max_steps" {
            "; raise --max-steps".into()
        } else {
            String::new()
        };
        return rejected(
            Reason::NoAnswer,
            format!("stopped after {rounds} round(s) with {seen} chars{lever}"),
        );
    }
    Outcome::Delivered {
        // Set by failed searches. A search that finds nothing is not a failure.
        partial_grounding: e.search_errors > 0,
    }
}

#[cfg(test)]
#[path = "gate_tests.rs"]
mod tests;

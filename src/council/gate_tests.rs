//! Tests for `gate.rs`, as its child module so they reach its private items.

use super::*;

/// A delivered member's report. Exhaustive, so a new field has to be answered for here.
fn base(text: &str) -> Report {
    Report {
        text: text.to_string(),
        usage: crate::council::types::Usage::default(),
        rounds: 5,
        retries: 0,
        searches: 3,
        brave_calls: 3,
        grounded: 3,
        search_errors: 0,
        malformed: 0,
        search_status: None,
        sources: Vec::new(),
        peak_round: 0,
        escalations: 0,
        max_tokens: 1024,
        max_tokens_reached: 1024,
        write_errors: 0,
        draft_truncated: false,
        draft_provisional: false,
        draft_reasoning_only: false,
        flushed: 0,
        draft_flushed: false,
        drafted: false,
        transcript_written: false,
        fatal: None,
        status: None,
        truncated: false,
        answered: true,
        terminated_by: "answer",
        finish: "stop",
        served_model: None,
        provider: None,
    }
}

/// `Task::default`'s `min_reply_chars`, for a task whose body names no heading.
const FLOOR: Floor = Floor {
    chars: 400,
    body: "",
};

fn reason(e: &Report) -> Option<Reason> {
    match evaluate(e, FLOOR) {
        Outcome::Rejected { reason, .. } => Some(reason),
        Outcome::Delivered { .. } => None,
    }
}

#[test]
fn delivers_a_normal_review() {
    let t = "a".repeat(500);
    assert_eq!(reason(&base(&t)), None);
}

#[test]
fn ordering_puts_transport_before_shape() {
    let mut e = base("");
    e.fatal = Some("502".into());
    e.truncated = true;
    assert_eq!(reason(&e), Some(Reason::ProviderError));
}

#[test]
fn truncation_precedes_emptiness() {
    let mut e = base("");
    e.truncated = true;
    assert_eq!(reason(&e), Some(Reason::Truncated));
}

/// One reason, a lever per ceiling: `action` is "none", so the sentence must name it.
#[test]
fn a_filled_context_window_names_a_different_lever_than_a_filled_output_cap() {
    let msg = |terminated_by| {
        let mut e = base("");
        (e.truncated, e.terminated_by) = (true, terminated_by);
        match evaluate(&e, FLOOR) {
            Outcome::Rejected { reason, error, .. } => {
                assert_eq!(reason, Reason::Truncated);
                error
            }
            Outcome::Delivered { .. } => panic!("a cut-off reply is not a delivery"),
        }
    };
    // Searches cost input: the lever for a filled window, never for a filled output cap.
    let window = msg("context_window");
    assert!(
        window.contains("context window") && window.contains("--max-searches"),
        "{window}"
    );
    let cap = msg("truncated_at_cap");
    assert!(
        cap.contains("output limit") && cap.contains("--effort"),
        "{cap}"
    );
    // Escalation already reached the ceiling: `--max-tokens` has nowhere to go.
    assert!(!cap.contains("--max-tokens"), "{cap}");
    assert!(!cap.contains("--max-searches"), "{cap}");
    let steps = msg("max_steps");
    assert!(steps.contains("--max-steps"), "{steps}");
}

/// A scratchpad is long enough to clear any floor, so the channel decides, ahead of every
/// content check.
#[test]
fn thinking_is_not_an_answer_however_long_it_runs() {
    let mut e = base(&"a".repeat(80_496));
    (e.answered, e.terminated_by) = (false, "reasoning_only");
    assert_eq!(reason(&e), Some(Reason::NoAnswer));
    // Ahead of the search check too: the lever is the effort, not the Brave key.
    let mut errored = base(&"a".repeat(80_496));
    (errored.answered, errored.terminated_by) = (false, "reasoning_only");
    (errored.grounded, errored.search_errors) = (0, errored.searches);
    assert_eq!(reason(&errored), Some(Reason::NoAnswer));
    match evaluate(&errored, FLOOR) {
        Outcome::Rejected { error, .. } => {
            assert!(error.contains("reasoning and no reply"), "{error}")
        }
        Outcome::Delivered { .. } => panic!("published"),
    }
    match evaluate(&e, FLOOR) {
        Outcome::Rejected { error, .. } => {
            assert!(error.contains("reasoning and no reply"), "{error}");
            assert!(error.contains("--effort"), "names no lever: {error}");
        }
        Outcome::Delivered { .. } => panic!("a scratchpad was published as a review"),
    }
    // The same text on the answer channel is delivered.
    let ok = base(&"a".repeat(80_496));
    assert_eq!(reason(&ok), None);
}

/// A member whose every round was thinking, stopped by the step cap, keeps that label but still
/// names the effort lever; a merely short answer does not get it.
#[test]
fn a_scratchpad_no_bound_claimed_still_names_the_lever() {
    let mut e = base(&"a".repeat(20_496));
    (e.answered, e.terminated_by) = (false, "max_steps");
    e.draft_reasoning_only = true;
    e.rounds = 21;
    match evaluate(&e, FLOOR) {
        Outcome::Rejected { reason, error, .. } => {
            assert_eq!(reason, Reason::NoAnswer);
            assert!(error.contains("stopped after 21 round(s)"), "{error}");
            assert!(error.contains("--effort"), "names no lever: {error}");
        }
        Outcome::Delivered { .. } => panic!("a scratchpad was published as a review"),
    }
    let short = base("too short to publish");
    match evaluate(&short, FLOOR) {
        Outcome::Rejected { error, .. } => {
            assert!(error.contains("stopped after 5 round(s)"), "{error}");
            assert!(!error.contains("--effort"), "wrong lever offered: {error}");
        }
        Outcome::Delivered { .. } => panic!("published under the floor"),
    }
}

#[test]
fn zero_searches_by_choice_is_not_a_fault() {
    let t = "a".repeat(500);
    let mut e = base(&t);
    e.searches = 0;
    e.grounded = 0;
    assert_eq!(reason(&e), None);
}

/// Calls that named no query never reached Brave: a member that sent only those failed to
/// answer, not to search.
#[test]
fn a_member_that_only_sent_malformed_calls_is_no_answer_not_search_failed() {
    let mut e = base("partial");
    (e.grounded, e.search_errors, e.answered) = (0, e.searches, false);
    e.malformed = e.searches;
    assert_eq!(reason(&e), Some(Reason::NoAnswer));
}

/// A refused key fails the same on every retry, so it is not retryable and the error names the
/// key. A statusless failure still is.
#[test]
fn every_search_refused_for_the_key_names_it_and_is_not_retryable() {
    let mut e = base("");
    (e.grounded, e.search_errors, e.answered) = (0, e.searches, false);
    e.search_status = Some(401);
    match evaluate(&e, FLOOR) {
        Outcome::Rejected {
            reason,
            error,
            status,
        } => {
            assert_eq!(reason, Reason::SearchFailed);
            assert_eq!(reason.action(status), "none");
            assert!(error.contains("BRAVE_SEARCH_API_KEY"), "{error}");
        }
        Outcome::Delivered { .. } => panic!("nothing was delivered"),
    }
    e.search_status = None;
    let Outcome::Rejected { reason, status, .. } = evaluate(&e, FLOOR) else {
        panic!("nothing was delivered");
    };
    assert_eq!(reason.action(status), "retry");
}

/// A 402 latches for a spent plan, so its error does not send the reader to a key that works;
/// a 403 still names the key.
#[test]
fn a_search_refused_for_credit_does_not_blame_the_key() {
    let mut e = base("");
    (e.grounded, e.search_errors, e.answered) = (0, e.searches, false);
    let error = |e: &Report| match evaluate(e, FLOOR) {
        Outcome::Rejected { error, .. } => error,
        Outcome::Delivered { .. } => panic!("nothing was delivered"),
    };
    e.search_status = Some(402);
    assert!(
        error(&e).contains("out of credit (HTTP 402)"),
        "{}",
        error(&e)
    );
    assert!(!error(&e).contains("BRAVE_SEARCH_API_KEY"), "{}", error(&e));
    e.search_status = Some(403);
    assert!(error(&e).contains("BRAVE_SEARCH_API_KEY"), "{}", error(&e));
}

/// A spent quota latches like a refused key: a re-run meets the same 429, or the 402 Brave
/// answers once the credit is gone. Neither names the key.
#[test]
fn a_spent_brave_quota_is_not_offered_for_retry() {
    for (spent, word) in [(402, "credit"), (429, "quota")] {
        let mut e = base("");
        (e.grounded, e.search_errors, e.answered) = (0, e.searches, false);
        e.search_status = Some(spent);
        let Outcome::Rejected {
            reason,
            error,
            status,
        } = evaluate(&e, FLOOR)
        else {
            panic!("nothing was delivered");
        };
        assert!(
            error.contains(word) && !error.contains("KEY"),
            "{spent}: {error}"
        );
        assert_eq!(reason.action(status), "none");
    }
}

/// Every search failing outranks emptiness, because only it names a repair.
#[test]
fn every_search_failing_outranks_emptiness_because_only_one_of_them_names_a_repair() {
    let mut all_failed = base("");
    (
        all_failed.answered,
        all_failed.search_errors,
        all_failed.grounded,
    ) = (false, 3, 0);
    assert_eq!(reason(&all_failed), Some(Reason::SearchFailed));

    // With nothing attempted, emptiness is all there is to say.
    let mut silent = base("");
    (silent.answered, silent.searches, silent.search_errors) = (false, 0, 0);
    assert_eq!(reason(&silent), Some(Reason::Empty));
}

/// Out of rounds with nothing written is not `Empty`, which says do not retry: `--max-steps`
/// helps.
#[test]
fn a_member_the_step_cap_stopped_with_nothing_written_names_max_steps_and_is_retryable() {
    let mut e = base("");
    (e.answered, e.terminated_by, e.rounds) = (false, "max_steps", 7);
    match evaluate(&e, FLOOR) {
        Outcome::Rejected { reason, error, .. } => {
            assert_eq!(reason, Reason::NoAnswer);
            assert_eq!(reason.action(None), "retry");
            assert!(
                error.contains("7 round(s)") && error.contains("--max-steps"),
                "{error}"
            );
        }
        Outcome::Delivered { .. } => panic!("nothing was delivered"),
    }
}

/// A preamble beside a search is not a review either: the step cap is still the lever.
#[test]
fn a_member_the_step_cap_stopped_holding_only_a_preamble_names_max_steps() {
    let mut e = base("I'll look up the RFC first.");
    (e.answered, e.terminated_by) = (false, "max_steps");
    let Outcome::Rejected { reason, error, .. } = evaluate(&e, FLOOR) else {
        panic!("a preamble was delivered");
    };
    assert_eq!(reason, Reason::NoAnswer);
    assert!(error.contains("raise --max-steps"), "{error}");
}

/// A full review is published even when every search errored; `partial_grounding` says so.
#[test]
fn a_complete_review_is_published_even_when_every_search_failed() {
    let t = "a".repeat(500);
    let mut e = base(&t);
    (e.grounded, e.search_errors) = (0, e.searches);
    assert_eq!(reason(&e), None, "a billed, complete review was discarded");
    assert!(matches!(
        evaluate(&e, FLOOR),
        Outcome::Delivered {
            partial_grounding: true
        }
    ));
}

/// Delivery, not content: tool-call syntax in the reply is text like any other.
#[test]
fn tool_call_markup_in_the_text_is_not_a_rejection() {
    let text = format!(
        "<tool_call>{{\"name\":\"search\"}}</tool_call>\n{}",
        "a".repeat(500)
    );
    assert_eq!(reason(&base(&text)), None);
    // A reply that is only markup still fails on length.
    assert_eq!(
        reason(&base("<tool_call>{}</tool_call>")),
        Some(Reason::NoAnswer)
    );
}

/// *Every* search, not merely one: a mix of outcomes has not shown that searching is broken.
#[test]
fn a_member_with_no_answer_and_only_some_searches_failing_is_not_a_search_failure() {
    let mut e = base("partial");
    (e.searches, e.grounded, e.search_errors, e.answered) = (3, 2, 1, false);
    assert_eq!(reason(&e), Some(Reason::NoAnswer));
    e.search_errors = 3;
    assert_eq!(reason(&e), Some(Reason::SearchFailed));
}

/// Thin evidence is a warning on a delivered review, keyed on searches that failed: an empty
/// result set is a correct answer.
#[test]
fn partial_grounding_flags_failed_searches_and_not_fruitless_ones() {
    let t = "a".repeat(500);
    let mut e = base(&t);
    (e.searches, e.grounded, e.search_errors) = (3, 1, 1);
    assert!(matches!(
        evaluate(&e, FLOOR),
        Outcome::Delivered {
            partial_grounding: true
        }
    ));
    (e.grounded, e.search_errors) = (0, 0);
    assert!(matches!(
        evaluate(&e, FLOOR),
        Outcome::Delivered {
            partial_grounding: false
        }
    ));
}

/// A byte floor would be three times looser for CJK.
#[test]
fn the_floor_counts_characters_not_bytes() {
    // 399 characters, 1,197 bytes: only a character floor rejects it.
    let short = "日".repeat(399);
    assert_eq!(reason(&base(&short)), Some(Reason::NoAnswer));
}

#[test]
fn the_floor_boundary_is_inclusive() {
    for (n, want) in [(399, Some(Reason::NoAnswer)), (400, None), (401, None)] {
        let t = "a".repeat(n);
        assert_eq!(reason(&base(&t)), want, "at {n} chars");
    }
}

/// The floor counts the trimmed text, as emptiness does.
#[test]
fn padding_does_not_carry_a_reply_over_the_floor() {
    let padded = format!("x{}", " ".repeat(399));
    assert_eq!(reason(&base(&padded)), Some(Reason::NoAnswer));
    let Outcome::Rejected { error, .. } = evaluate(&base(&padded), FLOOR) else {
        panic!("padding was delivered as a reply");
    };
    assert!(error.contains("with 1 chars"), "{error}");
}

/// Inside the text, a run of whitespace counts as one character.
#[test]
fn interior_whitespace_does_not_carry_a_reply_over_the_floor() {
    let padded = format!("x{}y", " \n\t".repeat(133));
    let Outcome::Rejected { error, .. } = evaluate(&base(&padded), FLOOR) else {
        panic!("padding was delivered as a reply");
    };
    assert!(error.contains("with 3 chars"), "{error}");
}

/// `sanitize` keeps variation selectors and the Hangul filler; neither is visible alone.
#[test]
fn invisible_characters_do_not_carry_a_reply_over_the_floor() {
    for pad in ['\u{fe0f}', '\u{3164}', '\u{e0100}'] {
        let padded = format!("x{}", pad.to_string().repeat(399));
        assert_eq!(reason(&base(&padded)), Some(Reason::NoAnswer), "{pad:?}");
    }
}

#[test]
fn actions_are_derived_in_one_place() {
    // (reason, manifest `reason`, `action` with no status), in the gate's order. `action` is what
    // an agent acts on, and a retryable reason lands the member in `hint`.
    let table = [
        (Reason::ProviderError, "provider_error", "retry"),
        // The prompt is what was declined, and a retry re-sends the prompt.
        (Reason::Refused, "refused", "none"),
        // The same flags reach the same ceiling.
        (Reason::Truncated, "truncated", "none"),
        (Reason::Budget, "budget", "retry"),
        // A re-run spends the cap again and stops in the same place.
        (Reason::Cost, "max_usd", "none"),
        // The same provider leaves the same round unpriced.
        (Reason::Unpriced, "unpriced_round", "none"),
        (Reason::ContextBudget, "context_budget", "retry"),
        // Nothing the caller can vary makes a reply that arrived empty arrive full.
        (Reason::Empty, "empty", "none"),
        (Reason::SearchFailed, "search_failed", "retry"),
        (Reason::NoAnswer, "no_answer", "retry"),
        // A second generation cannot repair a full disk.
        (Reason::WriteFailed, "write_failed", "none"),
    ];
    for (r, name, action) in table {
        // Exhaustive, so a new variant stops this compiling until it has a row.
        match r {
            Reason::ProviderError
            | Reason::Refused
            | Reason::Truncated
            | Reason::Budget
            | Reason::Cost
            | Reason::Unpriced
            | Reason::ContextBudget
            | Reason::Empty
            | Reason::SearchFailed
            | Reason::NoAnswer
            | Reason::WriteFailed => {}
        }
        assert_eq!((r.name(), r.action(None)), (name, action), "{name}");
    }

    // `ProviderError` covers a 503 a retry may clear and a 401 it never will.
    for (status, want) in [
        (Some(400), "none"), // the request is wrong; sending it again is wrong again
        (Some(401), "none"),
        (Some(402), "none"), // out of credit
        (Some(403), "none"),
        (Some(408), "retry"),
        (Some(429), "retry"),
        (Some(500), "retry"),
        (Some(503), "retry"),
        // A 2xx the wire ended as fatal is an error it classified as permanent (`invalid_prompt`
        // in a body); a 200 cut in transit reaches here with no status. A redirect is not
        // followed, and a re-send meets it again.
        (Some(200), "none"),
        (Some(204), "none"),
        (Some(302), "none"),
        // A transport fault: the request never reached a server.
        (None, "retry"),
    ] {
        assert_eq!(
            Reason::ProviderError.action(status),
            want,
            "HTTP {status:?}"
        );
    }
    // The statusless reasons are decided on their own and ignore it.
    assert_eq!(Reason::Budget.action(Some(401)), "retry");
    assert_eq!(Reason::Cost.action(Some(503)), "none");
}

/// The conversation budget is sized from the step count, so that is the lever to name.
#[test]
fn a_context_budget_rejection_names_max_steps() {
    let mut e = base("");
    (e.answered, e.terminated_by) = (false, "context_budget");
    let Outcome::Rejected { reason, error, .. } = evaluate(&e, FLOOR) else {
        panic!("nothing was delivered");
    };
    assert_eq!(reason, Reason::ContextBudget);
    assert!(error.contains("--max-steps"), "{error}");
}

/// A member the clock stopped is worth retrying, so the clock is judged before the content, whose
/// `Empty` says do not retry.
#[test]
fn a_member_the_budget_stopped_is_retryable_rather_than_written_off() {
    let mut e = base("");
    e.terminated_by = "budget";
    e.answered = false;
    assert_eq!(reason(&e), Some(Reason::Budget));
    assert_eq!(Reason::Budget.action(None), "retry");

    // With a draft the member did not publish, too.
    let long = "a".repeat(500);
    let mut e = base(&long);
    (e.terminated_by, e.answered) = ("budget", false);
    assert_eq!(reason(&e), Some(Reason::Budget));

    // A transport fault still outranks the clock: it names the cause.
    let mut e = base("");
    e.terminated_by = "budget";
    e.fatal = Some("502".into());
    assert_eq!(reason(&e), Some(Reason::ProviderError));
}

/// The body of a built-in.
fn body(task: &str) -> &'static str {
    let found = crate::council::task::BUILTINS.iter().find(|b| b.0 == task);
    found.unwrap().2
}

/// A reply under the floor is delivered when it has every heading the task asks for, in
/// order, each outside a code fence and with text in its section. Any other short reply keeps
/// the floor. One row per way a reply can miss the format.
#[test]
fn a_short_reply_in_the_tasks_format_is_delivered_and_no_other_short_reply_is() {
    let floor = Floor {
        chars: 400,
        body: body("design-review"),
    };
    let cases: &[(&str, &str, bool)] = &[
        (
            "NONE under every heading",
            "## A. FATAL\nNONE\n## B. WRONG\nNONE\n## C. MISSING\nNONE\n## D. SIMPLER\nNONE\n\
             ## E. VERDICT\nShip: nothing found.\n",
            true,
        ),
        (
            "text after the title, a preamble, CRLF, any case, indentation",
            "Reviewed.\r\n  ##   a. fatal — x\r\nnone\r\n## B. Wrong: x\r\nnone\r\n\
             ## C. MISSING - x\r\n0\r\n## D. SIMPLER (x)\r\nnone\r\n   ## E. VERDICT\r\n\r\nship",
            true,
        ),
        (
            "text on the heading lines alone",
            "## A. FATAL — none\n## B. WRONG: none\n## C. MISSING - 0\n## D. SIMPLER (none)\n\
             ## E. VERDICT ship",
            false,
        ),
        (
            "one section with text on its heading line alone",
            "## A. FATAL\nNONE\n## B. WRONG: none\n## C. MISSING\nNONE\n## D. SIMPLER\nNONE\n\
             ## E. VERDICT\nShip.\n",
            false,
        ),
        (
            "a required heading again later is text",
            "## A. FATAL\nx\n## B. WRONG\nx\n## A. FATAL\n## C. MISSING\nx\n## D. SIMPLER\nx\n\
             ## E. VERDICT\nx",
            true,
        ),
        (
            "one heading missing",
            "## A. FATAL\nNONE\n## B. WRONG\nNONE\n## C. MISSING\nNONE\n## E. VERDICT\nShip.\n",
            false,
        ),
        (
            "the last heading missing",
            "## A. FATAL\nNONE\n## B. WRONG\nNONE\n## C. MISSING\nNONE\n## D. SIMPLER\nNONE\n",
            false,
        ),
        (
            "one heading inside a code fence",
            "## A. FATAL\nNONE\n```\n## B. WRONG\nNONE\n```\n## C. MISSING\nNONE\n\
             ## D. SIMPLER\nNONE\n## E. VERDICT\nShip.\n",
            false,
        ),
        (
            "every heading inside one fence",
            "~~~md\n## A. FATAL\nNONE\n## B. WRONG\nNONE\n## C. MISSING\nNONE\n\
             ## D. SIMPLER\nNONE\n## E. VERDICT\nShip.\n~~~\n",
            false,
        ),
        (
            "headings indented as code",
            "\x20   ## A. FATAL\nNONE\n    ## B. WRONG\nNONE\n    ## C. MISSING\nNONE\n\
             \x20   ## D. SIMPLER\nNONE\n    ## E. VERDICT\nShip.\n",
            false,
        ),
        (
            "headings and nothing else",
            "## A. FATAL\n## B. WRONG\n## C. MISSING\n## D. SIMPLER\n## E. VERDICT\n",
            false,
        ),
        (
            "one section empty",
            "## A. FATAL\nNONE\n## B. WRONG\n\n## C. MISSING\nNONE\n## D. SIMPLER\nNONE\n\
             ## E. VERDICT\nShip.\n",
            false,
        ),
        (
            "the last section empty",
            "## A. FATAL\nNONE\n## B. WRONG\nNONE\n## C. MISSING\nNONE\n## D. SIMPLER\nNONE\n\
             ## E. VERDICT\n",
            false,
        ),
        (
            "a section holding only punctuation",
            "## A. FATAL\n—\n## B. WRONG\n-\n## C. MISSING\n...\n## D. SIMPLER\n*\n\
             ## E. VERDICT\n.\n",
            false,
        ),
        (
            "out of order",
            "## B. WRONG\nNONE\n## A. FATAL\nNONE\n## C. MISSING\nNONE\n## D. SIMPLER\nNONE\n\
             ## E. VERDICT\nShip.\n",
            false,
        ),
        (
            "a longer word than the title",
            "## A. FATALITIES\nNONE\n## B. WRONG\nNONE\n## C. MISSING\nNONE\n\
             ## D. SIMPLER\nNONE\n## E. VERDICT\nShip.\n",
            false,
        ),
        (
            "other heading levels, and a title cut inside a character",
            "# A. FATAL\nNONE\n### B. WRONG\nNONE\n## C. MISSIN\u{c9}\nNONE\n\
             ## D. SIMPLER\nNONE\n## E. VERDICT\nShip.\n",
            false,
        ),
    ];
    for (what, text, delivered) in cases {
        assert!(text.chars().count() < 400, "{what}: the case is not short");
        let got = evaluate(&base(text), floor).delivered();
        assert_eq!(got, *delivered, "{what}");
        // The same text for a task that names no heading keeps the floor.
        assert_eq!(reason(&base(text)), Some(Reason::NoAnswer), "{what}");
    }
    // A title cut inside a character, where a byte-offset slice would panic.
    let cut = Floor {
        chars: 400,
        body: "## C. MISSING\n",
    };
    assert!(!evaluate(&base("## C. MISSIN\u{c9}\nNONE"), cut).delivered());
}

/// The heading lines of each built-in prompt, sent back as the reply, are not in the task's format.
/// From `min_reply_chars` up the same text is delivered for its length.
#[test]
fn a_reply_that_copies_the_prompts_heading_lines_is_judged_by_its_length() {
    for (name, _, body) in crate::council::task::BUILTINS {
        let lines = body.lines().filter(|l| l.starts_with("## "));
        let echo = lines.collect::<Vec<_>>().join("\n");
        assert!(echo.contains("## A. "), "{name}: {echo}");
        let seen = visible_len(&echo);
        let over = Floor {
            chars: seen + 1,
            body,
        };
        assert!(!evaluate(&base(&echo), over).delivered(), "{name}");
        let at = Floor { chars: seen, body };
        assert!(evaluate(&base(&echo), at).delivered(), "{name}");
    }
}

/// The format waives only the length. A cut-off reply, a scratchpad and a discarded draft that
/// carry every heading are rejected for what they are.
#[test]
fn the_format_does_not_deliver_a_reply_that_is_cut_off_or_not_an_answer() {
    let floor = Floor {
        chars: 400,
        body: body("design-review"),
    };
    let clean = "## A. FATAL\nNONE\n## B. WRONG\nNONE\n## C. MISSING\nNONE\n\
                 ## D. SIMPLER\nNONE\n## E. VERDICT\nShip: nothing";
    let judged = |change: fn(&mut Report)| {
        let mut e = base(clean);
        change(&mut e);
        match evaluate(&e, floor) {
            Outcome::Rejected { reason, .. } => Some(reason),
            Outcome::Delivered { .. } => None,
        }
    };
    assert_eq!(judged(|_| {}), None);
    assert_eq!(judged(|e| e.truncated = true), Some(Reason::Truncated));
    assert_eq!(
        judged(|e| (e.answered, e.terminated_by) = (false, "reasoning_only")),
        Some(Reason::NoAnswer)
    );
    assert_eq!(
        judged(|e| (e.answered, e.terminated_by) = (false, "discarded_draft")),
        Some(Reason::NoAnswer)
    );
}

/// Every built-in task delivers its own format at any length, and not another task's.
#[test]
fn every_builtin_delivers_a_short_reply_in_its_own_format() {
    let reply_for = |task: &str| -> String {
        crate::council::task::headings(body(task))
            .map(|h| format!("## {h}\nNONE\n"))
            .collect()
    };
    for (name, _, text) in crate::council::task::BUILTINS {
        let floor = Floor {
            chars: 400,
            body: text,
        };
        let own = reply_for(name);
        assert!(!own.is_empty() && own.chars().count() < 400, "{name}");
        assert!(evaluate(&base(&own), floor).delivered(), "{name}");
        let other = reply_for(if *name == "ask" { "decide" } else { "ask" });
        assert!(!evaluate(&base(&other), floor).delivered(), "{name}");
    }
}

/// A member stopped for an unpriced round is told so, and not that the cap was reached. A review
/// it published before the stop is delivered.
#[test]
fn a_member_stopped_for_an_unpriced_round_is_rejected_in_those_words() {
    let mut e = base("half a review");
    (e.answered, e.terminated_by, e.rounds) = (false, "unpriced_round", 2);
    let Outcome::Rejected {
        reason,
        error,
        status,
    } = evaluate(&e, FLOOR)
    else {
        panic!("delivered");
    };
    assert_eq!(reason.name(), "unpriced_round");
    assert_eq!(
        error,
        "round 2 reported no price, so --max-usd cannot limit this member"
    );
    assert_eq!(reason.action(status), "none");

    let long = "a".repeat(500);
    let mut e = base(&long);
    e.terminated_by = "unpriced_round";
    assert!(evaluate(&e, FLOOR).delivered());
}

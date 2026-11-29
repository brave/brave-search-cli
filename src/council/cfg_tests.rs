//! Tests for `cfg.rs`, as a child module so they reach its private items.

use super::*;

use super::super::wire::{ANTHROPIC, OPENAI, OPENROUTER};

#[test]
fn the_allowlist_is_the_wire_host_and_does_not_leak_across_providers() {
    assert!(check_base_url(&ANTHROPIC, "https://openrouter.ai").is_err());
    assert!(check_base_url(&OPENROUTER, "https://openrouter.ai").is_ok());
    assert!(check_base_url(&OPENAI, "https://api.openai.com/").is_ok());
}

#[test]
fn only_loopback_http_is_carved_out() {
    assert!(check_base_url(&OPENROUTER, "http://127.0.0.1:8080").is_ok());
    assert!(check_base_url(&OPENROUTER, "http://localhost:1").is_ok());
    assert!(check_base_url(&OPENROUTER, "http://evil.com").is_err());
    // Authority confusion: the real host is evil.com.
    assert!(check_base_url(&OPENROUTER, "http://127.0.0.1@evil.com").is_err());
    assert!(check_base_url(&OPENROUTER, "https://evil.com").is_err());
    assert!(
        check_base_url(&OPENROUTER, "http://[::1]:9").is_ok(),
        "bracketed IPv6"
    );
    assert!(
        check_base_url(&OPENROUTER, "http://169.254.169.254").is_err(),
        "link-local"
    );
    // The strict parser blocks the classic bypass spellings.
    assert!(
        check_base_url(&OPENROUTER, "http://0177.0.0.1").is_err(),
        "octal"
    );
    assert!(
        check_base_url(&OPENROUTER, "http://2130706433").is_err(),
        "decimal"
    );
    assert!(
        check_base_url(&OPENROUTER, "http://127.0.0.1.nip.io").is_err(),
        "dns bypass"
    );
}

#[test]
fn a_key_in_the_wrong_slot_is_refused_before_it_is_sent() {
    assert!(check_key("openrouter", "sk-ant-abcdefgh").is_err());
    assert!(check_key("anthropic", "sk-or-v1-abcdefgh").is_err());
    assert!(check_key("openai", "sk-ant-abcdefgh").is_err());
    assert!(check_key("anthropic", "sk-ant-abcdefgh").is_ok());
    assert!(check_key("anthropic", "short").is_err());
}

#[test]
fn each_wires_real_key_shape_is_accepted_in_its_own_slot_and_refused_in_the_others() {
    for own in super::super::wire::TABLE {
        let key = format!("{}abcdefgh", own.key_prefix);
        for slot in super::super::wire::TABLE {
            assert_eq!(
                check_key(slot.name, &key).is_ok(),
                slot.name == own.name,
                "{key} in {}",
                slot.name
            );
        }
    }
}

/// serde renders the offending value, and a key pasted into the wrong field is one.
#[test]
fn a_parse_error_locates_itself_without_reprinting_the_value() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("council.json");
    std::fs::write(&p, r#"{"max_usd":"sk-ant-api03-SUPERSECRET"}"#).unwrap();
    let e = load(Some(&p)).unwrap_err();
    assert!(!e.contains("SUPERSECRET"), "{e}");
    assert!(e.contains("line 1"), "{e}");
}

#[test]
fn an_unknown_council_key_is_named_but_a_secret_shaped_one_never_is() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("council.json");
    std::fs::write(&p, r#"{"paneles": {}}"#).unwrap();
    let e = load(Some(&p)).unwrap_err();
    assert!(e.contains("unknown key \"paneles\""), "{e}");
    std::fs::write(&p, r#"{"sk-or-v1-SECRET": 1}"#).unwrap();
    let e = load(Some(&p)).unwrap_err();
    assert!(e.contains("unknown key") && !e.contains("SECRET"), "{e}");
}

/// A misspelt vendor silently sent Opus through the router at another price and retention.
#[test]
fn a_direct_entry_that_names_no_direct_wire_is_refused_at_load() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("council.json");
    for bad in [r#"["Anthropic"]"#, r#"["bedrock"]"#, r#"[" anthropic"]"#] {
        std::fs::write(&p, format!(r#"{{"direct": {bad}}}"#)).unwrap();
        let e = load(Some(&p)).unwrap_err();
        assert!(e.contains("direct: unknown provider"), "{bad}: {e}");
    }
    for ok in [r#"{"direct": []}"#, r#"{"direct": ["openai"]}"#, "{}"] {
        std::fs::write(&p, ok).unwrap();
        assert!(load(Some(&p)).is_ok(), "{ok}");
    }
}

/// An unpriced Brave call is never charged against `--max-usd`, so a typo would uncap the run.
#[test]
fn a_negative_brave_price_in_council_json_is_refused_at_load_not_silently_uncapped() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("council.json");
    for bad in ["-1", "1e303"] {
        std::fs::write(&p, format!(r#"{{"brave_price_per_call_usd": {bad}}}"#)).unwrap();
        let e = load(Some(&p)).unwrap_err();
        assert!(e.contains("brave_price_per_call_usd"), "{bad}: {e}");
    }
    std::fs::write(&p, r#"{"brave_price_per_call_usd": 0}"#).unwrap();
    assert!(load(Some(&p)).is_ok());
}

#[test]
fn a_council_debug_rendering_never_contains_a_key() {
    let c = Council {
        anthropic_api_key: Some("sk-ant-SECRET".into()),
        ..Council::default()
    };
    assert!(!format!("{c:?}").contains("SECRET"));
}

/// Parity with `config.json`: an empty file is the defaults.
#[test]
fn an_empty_council_json_means_the_same_as_an_empty_object() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("council.json");
    std::fs::write(&p, " \n").unwrap();
    assert!(load(Some(&p)).unwrap().max_usd.is_none());
}

#[test]
fn a_council_json_that_opens_with_a_bom_parses_like_one_without() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("council.json");
    std::fs::write(&p, "\u{feff}{\"zdr\": false}").unwrap();
    assert_eq!(load(Some(&p)).unwrap().zdr, Some(false));
}

#[test]
fn a_refused_base_url_never_echoes_any_part_of_itself() {
    for url in [
        "http://user:CANARY1@evil.example",
        "http://u:p@CANARY2@evil.example",
        "https://evil.example/CANARY3",
        "https://evil.example/?key=CANARY4",
        "https://evil.example/#CANARY5",
        "http://CANARY6.example",
    ] {
        let e = check_base_url(&OPENROUTER, url).unwrap_err();
        assert!(!e.contains("CANARY") && !e.contains("evil"), "{url}: {e}");
    }
}

/// A negative or non-finite rate is not a rate: a negative one made the priced worst case
/// negative, which satisfies any `--max-usd`.
#[test]
fn a_rate_that_is_not_a_rate_is_refused() {
    let mut c = Council::default();
    for bad in [
        vec![-1.0, 25.0],
        vec![5.0, -25.0],
        vec![f64::NAN, 1.0],
        vec![f64::INFINITY, 1.0],
    ] {
        c.rates.insert("v/m".into(), bad.clone());
        assert_eq!(rate_for(&c, "v/m"), None, "accepted {bad:?}");
    }
    // Zero is a real rate: a free endpoint is not an unknown one.
    c.rates.insert("v/m".into(), vec![0.0, 0.0]);
    assert_eq!(rate_for(&c, "v/m"), Some([0.0, 0.0, 0.1]));
}

#[test]
fn rates_are_slug_keyed_and_config_overrides_the_fallback() {
    let mut c = Council::default();
    assert_eq!(
        rate_for(&c, "anthropic/claude-opus-5.5"),
        Some([4.0, 20.0, 0.05])
    );
    assert_eq!(rate_for(&c, "openai/gpt-5.6-sol"), None);
    c.rates
        .insert("anthropic/claude-opus-5.5".into(), vec![1.0, 2.0]);
    assert_eq!(
        rate_for(&c, "anthropic/claude-opus-5.5"),
        Some([1.0, 2.0, 0.1])
    );
}

/// The third element prices cache reads per model: a multiplier on input, above 0 and at most 1.
#[test]
fn a_configured_rate_may_carry_a_cache_read_multiplier() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("council.json");
    std::fs::write(
        &p,
        r#"{"rates": {"a/two": [1, 2], "a/three": [1, 2, 0.5]}}"#,
    )
    .unwrap();
    let c = load(Some(&p)).unwrap();
    assert_eq!(rate_for(&c, "a/two"), Some([1.0, 2.0, 0.1]));
    assert_eq!(rate_for(&c, "a/three"), Some([1.0, 2.0, 0.5]));
    let mut c = Council::default();
    for bad in [
        vec![1.0],
        vec![1.0, 2.0, 0.0],
        vec![1.0, 2.0, 1.5],
        vec![1.0, 2.0, 0.1, 0.1],
    ] {
        c.rates.insert("v/m".into(), bad.clone());
        assert_eq!(rate_for(&c, "v/m"), None, "accepted {bad:?}");
    }
}

// Each alias and its model; a value's wire prefix is kept, an entry's wins over it, and a
// name that is no alias passes through.
#[test]
fn the_compiled_in_aliases_name_the_current_models() {
    let c = Council::default();
    for (name, model) in [
        ("opus", "anthropic/claude-opus-5.5"),
        ("astra", "openai/gpt-6.2-astra"),
        ("sol", "openai/gpt-6.2-sol"),
        ("glm", "z-ai/glm-5.3"),
        ("kimi", "moonshotai/kimi-k3.1-pro"),
        ("deepseek", "deepseek/deepseek-v4-pro-0813"),
        ("luna", "openai/gpt-6-luna"),
        ("glm-flash", "z-ai/glm-5.3-flash"),
        ("deepseek-flash", "deepseek/deepseek-v4.1-flash-1017"),
        ("haiku", "openrouter:anthropic/claude-haiku-5.5"),
        ("direct:haiku", "direct:anthropic/claude-haiku-5.5"),
        ("qwen", "qwen"),
        ("minimax", "minimax"),
    ] {
        assert_eq!(alias(&c, name).unwrap(), model, "{name}");
    }
    assert_eq!(DEFAULT_ALIASES.len(), 10);
}

// Both panels, seat by seat.
#[test]
fn the_compiled_in_panels_are_the_ones_decided() {
    let want: &[(&str, &[&str])] = &[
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
                "deepseek/deepseek-v4.1-flash-1017",
                "openrouter:anthropic/claude-haiku-5.5",
            ],
        ),
    ];
    assert_eq!(DEFAULT_PANELS, want);
}

// Unset and set.
#[test]
fn the_default_task_is_ask_unless_council_json_names_one() {
    let mut c = Council::default();
    assert_eq!(default_task(&c), "ask");
    c.default_task = Some("audit".into());
    assert_eq!(default_task(&c), "audit");
}

#[test]
fn an_alias_chain_longer_than_nine_hops_resolves_to_the_model() {
    let mut c = Council::default();
    for i in 0..12 {
        c.aliases.insert(format!("a{i}"), format!("a{}", i + 1));
    }
    c.aliases.insert("a12".into(), "direct:v/model".into());
    assert_eq!(alias(&c, "a0").unwrap(), "direct:v/model");
}

/// Loopback is resolved once and pinned to the literal IP, as the Brave allowlist is: ureq
/// re-resolves a name on every connect.
#[test]
fn the_loopback_carve_out_resolves_and_pins_exactly_as_the_brave_path_does() {
    let w = &super::super::wire::OPENROUTER;
    // Any loopback literal: which one depends on the host's resolver order.
    let localhost = check_base_url(w, "http://localhost:8080").unwrap();
    let pinned: std::net::SocketAddr = localhost.strip_prefix("http://").unwrap().parse().unwrap();
    assert!(
        pinned.ip().is_loopback() && pinned.port() == 8080,
        "{localhost}"
    );
    // A literal is already pinned, v4 and v6.
    for ok in ["http://127.0.0.1:8080", "http://[::1]:8080"] {
        assert_eq!(check_base_url(w, ok).unwrap(), ok);
    }
    for bad in [
        "http://[::1",               // unterminated bracket
        "http://127.0.0.1:0",        // port 0
        "http://127.0.0.1:99999abc", // not a port
        "http://[::1]garbage:8080",  // trailing junk after the bracket
        "http://127.0.0.1:8080?q=1", // query in the authority
        "http://127.0.0.1:8080#f",   // fragment in the authority
        "http://127.0.0.1@evil.com", // userinfo: the real host is evil.com
        "http://localhost.evil.com", // DNS-service bypass
        "http://evil.com",
    ] {
        assert!(check_base_url(w, bad).is_err(), "accepted {bad}");
    }
}

#[test]
fn a_loopback_base_url_with_a_query_or_fragment_is_refused() {
    assert!(check_base_url(&OPENROUTER, "http://127.0.0.1:8080/v1").is_ok());
    for bad in ["http://127.0.0.1:8080/v1?x=1", "http://127.0.0.1:8080/#f"] {
        assert!(check_base_url(&OPENROUTER, bad).is_err(), "accepted {bad}");
    }
}

/// Each clause rejects a finite value that would still corrupt a published figure.
#[test]
fn a_price_is_publishable_only_if_it_survives_the_arithmetic_that_prints_it() {
    assert_eq!(publishable_usd(0.0), Some(0.0), "free is a price");
    assert_eq!(publishable_usd(12.5), Some(12.5));
    // Negative: a negative bound satisfies any `--max-usd`.
    assert_eq!(publishable_usd(-0.01), None);
    assert_eq!(publishable_usd(f64::NAN), None);
    assert_eq!(publishable_usd(f64::INFINITY), None);
    // Finite once scaled: `output::micro` multiplies by 1e6, and infinity renders as `null`.
    assert_eq!(publishable_usd(f64::MAX), None);
    assert!(
        publishable_usd(1e303).is_none(),
        "1e303 * 1e6 overflows to infinity"
    );
    assert_eq!(publishable_usd(1e302), Some(1e302), "1e308 is still finite");
}

/// `council.json` holds keys, so it never lives in Windows' roaming `%APPDATA%`.
#[test]
fn the_key_file_never_lives_in_a_directory_that_roams() {
    let p = path().unwrap();
    assert!(p.ends_with("brave-search/council.json"), "{p:?}");
    assert!(p.starts_with(dirs::config_local_dir().unwrap()), "{p:?}");
    if cfg!(windows) {
        assert!(
            !p.starts_with(dirs::config_dir().unwrap()),
            "the roaming profile is the one answer this must never give: {p:?}"
        );
    }
}

/// The operator's price, else Brave's list price; never the list price in place of a bad value.
#[test]
fn the_brave_price_is_the_operators_then_braves_and_never_a_papered_over_mistake() {
    let mut c = Council::default();
    assert_eq!(brave_price(&c), Some(0.005), "Brave's published list price");

    c.brave_price_per_call_usd = Some(0.009);
    assert_eq!(brave_price(&c), Some(0.009));

    // An explicit zero (free credits, an internal endpoint) is kept.
    c.brave_price_per_call_usd = Some(0.0);
    assert_eq!(brave_price(&c), Some(0.0));

    for bad in [-0.001, f64::NAN, f64::INFINITY, f64::MAX] {
        c.brave_price_per_call_usd = Some(bad);
        assert_eq!(brave_price(&c), None, "{bad} was papered over");
    }
}

/// `-0.0` passes `>= 0.0` and prints as `$-0.00`; it is published as `0`.
#[test]
fn a_negative_zero_price_is_published_as_zero() {
    assert!(publishable_usd(-0.0).is_some_and(f64::is_sign_positive));
    let c = Council {
        brave_price_per_call_usd: Some(-0.0),
        ..Council::default()
    };
    assert!(brave_price(&c).is_some_and(f64::is_sign_positive));
}

/// A space, a tab, DEL and a non-ASCII byte in a loopback path fail in ureq, on every member.
#[test]
fn a_loopback_base_url_with_a_character_no_url_path_holds_is_refused() {
    for bad in ["/a b", "/a\tb", "/a\u{7f}", "/v1/\u{e9}"] {
        let url = format!("http://127.0.0.1:8080{bad}");
        assert!(check_base_url(&OPENROUTER, &url).is_err(), "{bad:?}");
    }
    assert!(check_base_url(&OPENROUTER, "http://127.0.0.1:8080/a-b_c.d/~e%20f").is_ok());
}

/// Above $1M a call, the search budget times the panel overflows the dry run's bound to `null`.
#[test]
fn a_brave_price_above_the_rate_ceiling_is_refused_at_load() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("council.json");
    std::fs::write(&p, r#"{"brave_price_per_call_usd": 1e6}"#).unwrap();
    assert!(load(Some(&p)).is_ok(), "the ceiling itself");
    for bad in ["1000001", "1e300"] {
        std::fs::write(&p, format!(r#"{{"brave_price_per_call_usd": {bad}}}"#)).unwrap();
        let e = load(Some(&p)).unwrap_err();
        assert!(e.contains("brave_price_per_call_usd"), "{bad}: {e}");
    }
}

/// Each way a `rates` entry can be unusable is refused at load, naming the slug: a wrong
/// length, a negative or oversized price, a cache multiplier of 0 or above 1. The bounds load.
#[test]
fn an_unusable_rate_in_council_json_is_refused_at_load() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("council.json");
    for bad in [
        "[1]",
        "[1, 2, 0.1, 0.1]",
        "[-1, 2]",
        "[1, 1000001]",
        "[1, 2, 0]",
        "[1, 2, 1.5]",
    ] {
        std::fs::write(
            &p,
            format!(r#"{{"rates": {{"a/ok": [1, 2], "v/m": {bad}}}}}"#),
        )
        .unwrap();
        let e = load(Some(&p)).unwrap_err();
        assert!(e.contains("rates") && e.contains("v/m"), "{bad}: {e}");
        assert!(!e.contains("a/ok"), "{bad}: {e}");
    }
    std::fs::write(
        &p,
        r#"{"rates": {"a/free": [0, 0], "a/top": [1e6, 1e6, 1]}}"#,
    )
    .unwrap();
    let c = load(Some(&p)).unwrap();
    assert_eq!(rate_for(&c, "a/top"), Some([1e6, 1e6, 1.0]));
}

/// Each wire reads its own key and no other's; a name that is no wire has no key (it used to
/// read OpenRouter's).
#[test]
fn every_provider_has_its_own_key_and_an_unknown_one_has_none() {
    let c = Council {
        openrouter_api_key: Some("or-key".into()),
        anthropic_api_key: Some("ant-key".into()),
        openai_api_key: Some("oai-key".into()),
        ..Council::default()
    };
    // The environment outranks the file, so a wire whose variable is set proves nothing here.
    let unset = |w: &&super::super::wire::Wire| std::env::var_os(w.env).is_none();
    let got: Vec<_> = [&OPENROUTER, &ANTHROPIC, &OPENAI]
        .into_iter()
        .filter(unset)
        .map(|w| (w.name, key_for(&c, w.name)))
        .collect();
    for (name, key) in &got {
        let want = match *name {
            "openrouter" => "or-key",
            "anthropic" => "ant-key",
            _ => "oai-key",
        };
        assert_eq!(key.as_deref(), Some(want), "{name}");
    }
    assert_eq!(
        super::super::wire::TABLE.len(),
        3,
        "a new wire needs a slot"
    );
    if unset(&&OPENROUTER) {
        assert_eq!(key_for(&c, "mistral"), None);
    }
}

/// `load` refuses what every run refuses, so `doctor` and the dry run refuse it too: a `max_usd`
/// of 0, below 0 or above the maximum, and a control character in `title` or `referer`.
#[test]
fn a_config_that_every_run_refuses_is_refused_at_load() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("council.json");
    for (bad, named) in [
        (r#"{"max_usd": 0}"#, "max_usd"),
        (r#"{"max_usd": -1}"#, "max_usd"),
        (r#"{"max_usd": 1000000.5}"#, "max_usd"),
        (r#"{"title": "a\u0000b"}"#, "title"),
        (
            r#"{"referer": "https://x.test/\nX-Injected: 1"}"#,
            "referer",
        ),
    ] {
        std::fs::write(&p, bad).unwrap();
        let e = load(Some(&p)).unwrap_err();
        assert!(e.contains(named), "{bad}: {e}");
    }
    for ok in [
        r#"{"max_usd": 1000000}"#,
        r#"{"max_usd": 0.01, "title": "bx council", "referer": "https://x.test/"}"#,
    ] {
        std::fs::write(&p, ok).unwrap();
        assert!(load(Some(&p)).is_ok(), "{ok}");
    }
}

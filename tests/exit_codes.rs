//! The exit-code contract, pinned end to end.
//!
//! An agent branches on these numbers, so the line between them is part of the interface:
//! 2 means bx could not act on what it was given and never contacted the API, so retrying
//! the same command cannot help. Every case below must therefore fail without a network.

use std::process::Output;

mod common;
use common::{Bounded, bx_in, finish};

/// Runs `bx` fully isolated: a throwaway config, no inherited key, and a base URL that
/// refuses connections, so a case that stopped failing early would exit 5 rather than
/// reach production. The key goes in the environment, not on the command line, so a test
/// may pass its own `--api-key` without clap rejecting a duplicate flag.
fn bx(args: &[&str]) -> Output {
    bx_raw(args, &["--base-url", "http://127.0.0.1:1"])
}

fn bx_raw(args: &[&str], extra: &[&str]) -> Output {
    let cfg = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(cfg.path(), "{}").unwrap();
    let home = tempfile::tempdir().unwrap();
    bx_in(home.path())
        .args(args)
        .args(extra)
        .arg("--config")
        .arg(cfg.path())
        .env("BRAVE_SEARCH_API_KEY", "TEST")
        .bounded_output()
}

#[test]
fn a_rejected_base_url_is_a_usage_error() {
    // Each of these fails validation before any socket is opened.
    for url in [
        "https://evil.example.com",     // not in the allowlist
        "http://192.168.1.1:8080",      // private, not loopback
        "http://169.254.169.254:80",    // cloud metadata
        "https://127.0.0.1:8080",       // https to loopback
        "http://127.0.0.1:0",           // port 0
        "http://127.0.0.1:65536",       // port overflow
        "http://user@127.0.0.1:8080",   // userinfo smuggling
        "http://0177.0.0.1:8080",       // octal SSRF bypass
        "http://127.0.0.1.nip.io:8080", // DNS service bypass
        "http://::1:8080",              // unbracketed IPv6
    ] {
        let out = bx_raw(&["web", "q"], &["--base-url", url]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{url}: {stderr}");
    }
}

/// A `BX_LOOPBACK_PROXY` that is not a bare `http://` loopback address is refused, never
/// ignored: the base URL here refuses connections, so a value that was skipped would exit 5.
#[test]
fn a_loopback_proxy_that_is_not_on_loopback_is_a_usage_error() {
    for value in [
        "http://10.0.2.2:3128",          // a gateway, not loopback
        "http://proxy.example:3128",     // a name
        "https://127.0.0.1:3128",        // https
        "https://api.search.brave.com",  // an allowed base URL is not a proxy
        "socks5://127.0.0.1:1080",       // compiled out
        "http://user:pw@127.0.0.1:3128", // userinfo
        "http://127.0.0.1:3128/x",       // a path
        "127.0.0.1:3128",                // no scheme
        "1",                             // a switch, not an address
        " ",
    ] {
        for command in [&["web", "q"][..], &["council", "doctor"]] {
            let cfg = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(cfg.path(), "{}").unwrap();
            let home = tempfile::tempdir().unwrap();
            let out = bx_in(home.path())
                .args(command)
                .args(["--base-url", "http://127.0.0.1:1", "--config"])
                .arg(cfg.path())
                .env("BRAVE_SEARCH_API_KEY", "TEST")
                .env("BX_LOOPBACK_PROXY", value)
                .bounded_output();
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert_eq!(out.status.code(), Some(2), "{value}: {stderr}");
            let said = [&out.stdout[..], &out.stderr[..]].concat();
            let said = String::from_utf8_lossy(&said);
            assert!(
                said.contains("BX_LOOPBACK_PROXY must be"),
                "{value}: {said}"
            );
            assert!(!said.contains("pw"), "the value was echoed: {said}");
        }
    }
    // Empty is unset: the request is made, and fails on the dead base URL.
    let out = bx_in(tempfile::tempdir().unwrap().path())
        .args(["web", "q", "--base-url", "http://127.0.0.1:1"])
        .env("BRAVE_SEARCH_API_KEY", "TEST")
        .env("BX_LOOPBACK_PROXY", "")
        .bounded_output();
    assert_eq!(out.status.code(), Some(5));
}

#[test]
fn a_bad_flag_value_is_a_usage_error() {
    for args in [
        vec!["web", "q", "--extra", "noequals"],
        vec!["web", "q", "--endpoint", "evil.example.com/collect"],
        vec!["web", "q", "--endpoint", "//evil.example.com"],
        vec!["web", "q", "--endpoint", "/../admin"],
        vec!["web", "q", "--include-site", "bad domain!"],
    ] {
        let out = bx(&args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {stderr}");
    }
}

#[test]
fn a_missing_required_id_is_a_usage_error() {
    // `bx pois` and `bx descriptions` take their IDs positionally, and clap allows zero of
    // them. Sending a request with no ids would just earn a 422, so bx stops first — and
    // that stop is the user's mistake, not the API's answer.
    for cmd in ["pois", "descriptions"] {
        let out = bx(&[cmd]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{cmd}: {stderr}");
        assert!(stderr.contains("at least one POI ID"), "{cmd}: {stderr}");
    }
}

#[test]
fn an_unusable_config_is_a_usage_error() {
    // A config value is an input like any other: `timeout: 0` is unusable, and so is a
    // file that does not parse. Both used to exit 1, which reads as "the API said no".
    // No base URL flag or variable here: either would override the config field under test.
    // The rejected host is RFC 2606 reserved, so a regression cannot reach a real service.
    for contents in [
        "{not json",
        r#"{"timeout":0}"#,
        r#"{"base_url":"http://evil.example.com"}"#,
    ] {
        let cfg = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(cfg.path(), contents).unwrap();
        let home = tempfile::tempdir().unwrap();
        let out = bx_in(home.path())
            .args(["web", "q"])
            .arg("--config")
            .arg(cfg.path())
            .env("BRAVE_SEARCH_API_KEY", "TEST")
            .env_remove("BRAVE_SEARCH_BASE_URL")
            .bounded_output();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{contents}: {stderr}");
    }
}

#[test]
fn unparseable_stdin_is_a_usage_error() {
    use std::io::Write;
    use std::process::Stdio;

    let cfg = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(cfg.path(), "{}").unwrap();
    let home = tempfile::tempdir().unwrap();
    let mut child = bx_in(home.path())
        .args(["answers", "-", "--base-url", "http://127.0.0.1:1"])
        .arg("--config")
        .arg(cfg.path())
        .env("BRAVE_SEARCH_API_KEY", "TEST")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"{not json").unwrap();
    let out = finish(child);

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("invalid JSON on stdin"), "{stderr}");
}

#[test]
fn an_api_key_that_cannot_be_a_header_is_a_usage_error() {
    // Every X-Loc-* value was validated; the token itself never was. Sources are trimmed,
    // so this is an interior control character, which reached ureq and failed there —
    // a bad argument surfacing as exit 5 "server/network error".
    let out = bx(&["web", "q", "--api-key", "bad\nkey"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    // Not clap rejecting the flag, and not a connection failure: our own check.
    assert!(
        stderr.contains("invalid header value for X-Subscription-Token"),
        "{stderr}"
    );
}

#[test]
fn config_subcommands_reject_an_unusable_file_the_same_way() {
    // `bx web` and `bx config show` call the same loader on the same file; they used to
    // disagree about whether that was the API's answer or the user's mistake.
    let cfg = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(cfg.path(), "{not json").unwrap();
    let home = tempfile::tempdir().unwrap();
    let out = bx_in(home.path())
        .args(["config", "show"])
        .arg("--config")
        .arg(cfg.path())
        .bounded_output();
    assert_eq!(
        out.status.code(),
        Some(2),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn incompatible_answers_options_are_a_usage_error() {
    // The server 422s these; rejecting them here turns a wasted round trip and a misleading
    // exit 1 into exit 2. All sixteen combinations are a unit test — this pins the exit code.
    let out = bx(&["answers", "q", "--enable-research", "--enable-citations"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("cannot be used with"), "{stderr}");

    // Citations and entities are the one pair the API accepts; it must still be sent.
    let out = bx(&["answers", "q", "--enable-citations", "--enable-entities"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(5), "{stderr}");
}

#[test]
fn a_reachable_failure_is_not_swept_into_the_usage_code() {
    // The control for every assertion above: exit 2 must mean "nothing was sent", so a
    // command that gets as far as opening a socket has to report something else.
    let out = bx(&["web", "q"]);
    assert_eq!(
        out.status.code(),
        Some(5),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn a_timeout_too_large_for_the_clock_is_rejected() {
    // ureq adds this to an `Instant`; a large enough value panics with exit 101, or
    // SIGABRT in release, neither of which is a documented outcome.
    for bad in ["0", "86401", "18446744073709551615"] {
        let out = bx(&["web", "q", "--timeout", bad]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "--timeout {bad}: {stderr}");
        assert!(stderr.contains("between 1 and 86400"), "{stderr}");
    }
    // The bound is inclusive and must still reach the network.
    let out = bx(&["web", "q", "--timeout", "86400"]);
    assert_eq!(
        out.status.code(),
        Some(5),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The documented key order: `--api-key`, `BRAVE_SEARCH_API_KEY`, `BRAVE_API_KEY`, the config
/// file. An unusable key exits 2 only where it is the one chosen; a usable one reaches the
/// network (exit 5). Each source is tried as the first one set, with the unusable key in it and
/// then in every source after it.
#[test]
fn the_api_key_sources_are_read_in_the_documented_order() {
    const BAD: &str = "bad\u{1}key";
    for (first, first_is_bad) in (0..4).flat_map(|f| [(f, true), (f, false)]) {
        let key = |source: usize| match source {
            s if s < first => None,
            s if (s == first) == first_is_bad => Some(BAD),
            _ => Some("GOOD"),
        };
        let cfg = tempfile::NamedTempFile::new().unwrap();
        let file = key(3).map_or(serde_json::json!({}), |k| serde_json::json!({"api_key": k}));
        std::fs::write(cfg.path(), file.to_string()).unwrap();
        let home = tempfile::tempdir().unwrap();
        let mut bx = bx_in(home.path());
        bx.args(["web", "q", "--base-url", "http://127.0.0.1:1", "--config"])
            .arg(cfg.path());
        if let Some(k) = key(0) {
            bx.args(["--api-key", k]);
        }
        for (source, var) in [(1, "BRAVE_SEARCH_API_KEY"), (2, "BRAVE_API_KEY")] {
            if let Some(k) = key(source) {
                bx.env(var, k);
            }
        }
        let out = bx.bounded_output();
        assert_eq!(
            out.status.code(),
            Some(if first_is_bad { 2 } else { 5 }),
            "first source set: {first}, unusable: {first_is_bad}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// `bx <args>` against the production base URL, with only `env` naming a proxy. Every proxy
/// value in these tests can reach nothing but a listener of the test's own.
fn bx_behind(env: &[(&str, &str)], args: &[&str]) -> Output {
    let home = tempfile::tempdir().unwrap();
    let mut c = bx_in(home.path());
    c.args(args)
        .env("BRAVE_SEARCH_API_KEY", "TEST")
        .env("BRAVE_SEARCH_BASE_URL", "https://api.search.brave.com")
        .env_remove("NO_PROXY");
    for (var, value) in env {
        c.env(var, value);
    }
    c.bounded_output()
}

/// `socks5h` only: ureq dials nothing for it, so a refusal that went missing exits 5. Covers
/// the refusal and its text, a loopback base URL, and the commands that make no request.
#[test]
fn a_socks_proxy_in_the_environment_is_a_usage_error() {
    const SOCKS: &str = "socks5h://user:hunter2@127.0.0.1:1";
    // Upper case, because Windows reports a variable under the first spelling bx looks up.
    let out = bx_behind(&[("HTTPS_PROXY", SOCKS)], &["web", "q"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    assert!(out.stdout.is_empty());
    assert_eq!(
        stderr,
        "error: HTTPS_PROXY names a SOCKS proxy, and SOCKS proxies are not supported; unset \
         HTTPS_PROXY\n"
    );

    // A loopback base URL never uses the environment's proxy: the request is made.
    let out = bx_behind(
        &[("ALL_PROXY", SOCKS)],
        &["web", "q", "--base-url", "http://127.0.0.1:1"],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(5), "{stderr}");

    for args in [&["config", "path"][..], &["council", "ls"], &["--version"]] {
        let out = bx_behind(&[("ALL_PROXY", SOCKS)], args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{args:?}: {stderr}");
    }
    let out = bx_behind(&[("ALL_PROXY", SOCKS)], &["council", "doctor"]);
    let said = [&out.stdout[..], &out.stderr[..]].concat();
    let said = String::from_utf8_lossy(&said);
    assert!(!said.contains("SOCKS"), "doctor makes no request: {said}");
}

/// bx judges the variable ureq selects. For each variable and the one ureq reads after it: an
/// `http://` proxy in the first carries the `https://` request whatever the second holds, and
/// a SOCKS proxy in the first is refused whatever the second holds. Then `http_proxy` alone.
#[cfg(unix)] // Windows folds the two cases of a name into one variable.
#[test]
fn the_proxy_bx_judges_is_the_one_the_request_would_use() {
    use std::io::{BufRead, BufReader, Write};
    const SOCKS: &str = "socks5h://127.0.0.1:1";
    const ORDER: [&str; 6] = [
        "ALL_PROXY",
        "all_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
    ];
    // Refuses every tunnel, and records the request line of each.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy = format!("http://{}", listener.local_addr().unwrap());
    let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let record = asked.clone();
    std::thread::spawn(move || {
        for mut sock in listener.incoming().flatten() {
            let mut head = BufReader::new(sock.try_clone().unwrap()).lines();
            let Some(Ok(first)) = head.next() else {
                continue;
            };
            // To the blank line: a close over unread bytes resets the connection.
            let _ = head.find(|l| l.as_ref().map_or(true, |l| l.is_empty()));
            record.lock().unwrap().push(first);
            let _ = sock.write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n");
        }
    });
    let tunnels = || std::mem::take(&mut *asked.lock().unwrap());

    for pair in ORDER.windows(2) {
        let (first, second) = (pair[0], pair[1]);
        let out = bx_behind(&[(first, &proxy), (second, SOCKS)], &["web", "q"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_ne!(out.status.code(), Some(2), "{first}: {stderr}");
        let tunnels = tunnels();
        assert!(
            !tunnels.is_empty()
                && tunnels
                    .iter()
                    .all(|t| t == "CONNECT api.search.brave.com:443 HTTP/1.1"),
            "{first}: {tunnels:?} {stderr}"
        );

        let out = bx_behind(&[(first, SOCKS), (second, &proxy)], &["web", "q"]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{first}: {stderr}");
        assert!(
            stderr.contains(&format!("error: {first} names")),
            "{stderr}"
        );
    }
    let out = bx_behind(&[("http_proxy", &proxy)], &["web", "q"]);
    assert_ne!(out.status.code(), Some(2));
    assert!(!tunnels().is_empty(), "http_proxy alone was not used");
}

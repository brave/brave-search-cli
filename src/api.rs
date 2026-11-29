use std::io::{self, BufRead, BufReader, Read, Write};
use std::time::Duration;

const USER_AGENT: &str = concat!("bx/", env!("CARGO_PKG_VERSION"));

/// Cap on one SSE line: a peer can withhold the newline forever, so the line buffer needs a
/// bound of its own. Checked between fills, so the real ceiling is this plus one `BufReader`
/// fill — enough for the memory bound, which is the point.
const MAX_SSE_LINE_SIZE: usize = 1024 * 1024; // 1 MB

/// Reads a single line with a size cap. Returns `false` at EOF, discarding (and warning about)
/// a final line that never reached its terminator.
///
/// Uses raw bytes (`Vec<u8>`) because `fill_buf()` can split multi-byte
/// UTF-8 sequences at its 8 KB buffer boundary, which would cause
/// spurious `from_utf8` errors if we validated per chunk.
fn read_line_bounded<R: BufRead>(reader: &mut R, buf: &mut Vec<u8>) -> io::Result<bool> {
    buf.clear();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            // EOF mid-line: SSE never dispatches an unterminated line, and emitting one puts
            // half a JSON document on a stream that promises one per line. Say so rather than
            // lose it quietly — under Content-Length or chunked framing a clean EOF means the
            // body was complete, so this really is a record the server failed to terminate.
            if !buf.is_empty() {
                eprintln!(
                    "warning: discarded {} bytes of an unterminated final line",
                    buf.len()
                );
                buf.clear();
            }
            return Ok(false);
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            buf.extend_from_slice(&available[..pos]);
            reader.consume(pos + 1);
            // Strip trailing \r for \r\n sequences
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            return Ok(true);
        }
        // No newline yet — append whole buffer
        let len = available.len();
        buf.extend_from_slice(available);
        reader.consume(len);
        if buf.len() > MAX_SSE_LINE_SIZE {
            return Err(io::Error::other(format!(
                "SSE line exceeds maximum size ({MAX_SSE_LINE_SIZE} bytes)"
            )));
        }
    }
}

pub(crate) fn agent(timeout_secs: u64) -> ureq::Agent {
    ureq::Agent::new_with_config(
        ureq::config::Config::builder()
            .http_status_as_error(false)
            .max_redirects(0)
            .timeout_global(Some(Duration::from_secs(timeout_secs)))
            .user_agent(USER_AGENT)
            .build(),
    )
}

/// Agent for SSE streaming — research responses run for minutes, so no total deadline.
///
/// `dial_secs` bounds each phase up to the response head; `read_secs` bounds each read, so it
/// limits silence. `recv_body`, `global` and `per_call` stay unset: each bounds the whole response.
fn streaming_agent(dial_secs: u64, read_secs: u64) -> ureq::Agent {
    let dial = Some(Duration::from_secs(dial_secs));
    ureq::Agent::new_with_config(
        ureq::config::Config::builder()
            .http_status_as_error(false)
            .max_redirects(0)
            .timeout_resolve(dial)
            .timeout_connect(dial)
            .timeout_send_request(dial)
            .timeout_send_body(dial)
            .timeout_recv_response(dial)
            .timeout_per_read(Some(Duration::from_secs(read_secs)))
            .user_agent(USER_AGENT)
            .build(),
    )
}

/// The proxy variables, in the order `ureq::Proxy::try_from_env` reads them.
const PROXY_VARS: [&str; 6] = [
    "ALL_PROXY",
    "all_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "http_proxy",
];

/// The proxy variable ureq would use, when it names a SOCKS proxy. ureq takes the first variable
/// that parses, whatever its scheme. This build cannot dial a SOCKS proxy: ureq connects directly
/// past `socks4://` and `socks5://`, and fails every request on `socks4a://` and `socks5h://`.
pub(crate) fn socks_proxy_var(var: impl Fn(&str) -> Option<String>) -> Option<&'static str> {
    use ureq::ProxyProtocol::{Http, Https};
    PROXY_VARS
        .into_iter()
        .find_map(|name| Some((name, ureq::Proxy::new(&var(name)?).ok()?)))
        .filter(|(_, p)| !matches!(p.protocol(), Http | Https))
        .map(|(name, _)| name)
}

/// The refusal for [`socks_proxy_var`]. It leaves out the value, which can hold a password.
pub(crate) fn socks_refusal(var: &str) -> String {
    format!("{var} names a SOCKS proxy, and SOCKS proxies are not supported; unset {var}")
}

/// `BX_LOOPBACK_PROXY`, which `main` sets after checking that it is on loopback.
pub(crate) static LOOPBACK_PROXY: std::sync::OnceLock<ureq::Proxy> = std::sync::OnceLock::new();

/// [`LOOPBACK_PROXY`] as a URL.
pub(crate) fn loopback_proxy() -> Option<String> {
    LOOPBACK_PROXY.get().map(|p| p.uri().to_string())
}

/// A cleartext base URL is always loopback. It is dialed directly or through [`LOOPBACK_PROXY`],
/// because a proxy from the environment would receive the key.
fn direct<B>(req: ureq::RequestBuilder<B>, url: &str) -> ureq::RequestBuilder<B> {
    if url.starts_with("http://") {
        req.config().proxy(LOOPBACK_PROXY.get().cloned()).build()
    } else {
        req
    }
}

/// Maps an HTTP status code to a process exit code.
///   0 = success
///   1 = the request was made; the result is unusable
///   2 = (reserved — clap argument parsing)
///   3 = auth/permission error (401, 403)
///   4 = rate limited (429)
///   5 = server/network error (5xx, timeouts)
pub(crate) fn exit_code_for_status(status: u16) -> i32 {
    match status {
        401 | 403 => 3,
        429 => 4,
        500..=599 => 5,
        _ => 1,
    }
}

/// Formats an API error response for stderr output.
/// Returns the formatted message and the appropriate exit code.
fn format_error(status: u16, body: &str) -> (String, i32) {
    // Only an actual error envelope goes through the envelope formatter: any other JSON — a
    // redirect body, a 4xx from a proxy that does not speak Brave — would come out as
    // "unknown ({status})", which says less than the status alone.
    let mut msg = match crate::query::parse_json(body) {
        Ok(v) if v["error"].is_object() => {
            let code = v["error"]["code"].as_str().unwrap_or("UNKNOWN");
            let detail = v["error"]["detail"].as_str().unwrap_or("");
            if detail.is_empty() {
                format!("{} ({status})", code.to_lowercase().replace('_', " "))
            } else {
                format!(
                    "{} ({status}) — {detail}",
                    code.to_lowercase().replace('_', " ")
                )
            }
        }
        _ => format!("HTTP {status}"),
    };

    match status {
        401 => msg.push_str("\nhint: check your API key with `bx config show-key`"),
        403 => msg.push_str("\nhint: this endpoint may require a different API plan"),
        429 => msg
            .push_str("\nhint: retry after a short delay, or upgrade plan for higher rate limits"),
        _ => {}
    }

    (msg, exit_code_for_status(status))
}

/// Maximum bytes of raw response body to write to stderr on errors.
const MAX_ERROR_BODY_DISPLAY: usize = 1024;
/// Maximum bytes to read for non-streaming API responses.
const MAX_RESPONSE_BODY_SIZE: u64 = 3 * 1024 * 1024; // 3 MB

/// Writes a response body to stderr, truncated for safety.
fn write_body_stderr(body: &str) {
    let stderr = io::stderr();
    let mut err = stderr.lock();
    if body.len() > MAX_ERROR_BODY_DISPLAY {
        err.write_all(&body.as_bytes()[..MAX_ERROR_BODY_DISPLAY])
            .ok();
        let _ = write!(err, "\n... [truncated, {} bytes total]\n", body.len());
    } else {
        err.write_all(body.as_bytes()).ok();
        if !body.ends_with('\n') {
            err.write_all(b"\n").ok();
        }
    }
}

/// True if an I/O error is a ureq timeout. ureq wraps those as `ErrorKind::Other`,
/// so the kind alone cannot distinguish them.
fn is_timeout(e: &io::Error) -> bool {
    e.get_ref()
        .and_then(|inner| inner.downcast_ref::<ureq::Error>())
        .is_some_and(|e| matches!(e, ureq::Error::Timeout(_)))
}

/// Prints an error message + raw body to stderr and exits.
fn write_error_and_exit(status: u16, body: &str) -> ! {
    let (msg, code) = format_error(status, body);
    eprintln!("error: {msg}");
    write_body_stderr(body);
    std::process::exit(code);
}

fn read_body_or_exit(resp: ureq::http::Response<ureq::Body>) -> (u16, String) {
    let status = resp.status().as_u16();
    // +1 works around ureq LimitReader rejecting bodies exactly at the limit
    let body = match resp
        .into_body()
        .into_with_config()
        .limit(MAX_RESPONSE_BODY_SIZE + 1)
        .read_to_string()
    {
        Ok(body) => body,
        Err(e) => {
            // An unreadable body (oversized, or not UTF-8 — ureq decodes lossily only for
            // `text/*`) must not cost the status its exit code: a 401 reported as a network
            // error sends an agent into backoff instead of fixing its key.
            eprintln!("error: failed to read response body: {e}");
            std::process::exit(match status {
                200..=299 => 5,
                _ => exit_code_for_status(status),
            });
        }
    };
    (status, body)
}

/// True if `bytes` is exactly one JSON document. stdout promises one per line, and a first-byte
/// sniff still lets `{oops` — or a proxy's HTML error page inside a 200 — reach an agent's
/// parser. `IgnoredAny` validates without building a `Value`; `from_slice` rejects trailing
/// content, and rejects invalid UTF-8 for free.
fn is_json(bytes: &[u8]) -> bool {
    serde_json::from_slice::<serde::de::IgnoredAny>(bytes).is_ok()
}

fn handle_response(resp: ureq::http::Response<ureq::Body>) {
    let (status, body) = read_body_or_exit(resp);

    // Redirects are not followed, so a 3xx body is never an answer either.
    if !matches!(status, 200..=299) {
        write_error_and_exit(status, &body);
    }

    let trimmed = body.trim();
    if !is_json(trimmed.as_bytes()) {
        eprintln!("error: unexpected non-JSON response");
        write_body_stderr(&body);
        std::process::exit(1);
    }

    // A pretty-printed body still spans several lines — compacting it would mean re-serialising,
    // which this pass-through does not do. A closed reader is a clean stop, hence `let _`.
    let _ = write_record(&mut io::stdout().lock(), trimmed.as_bytes());
}

/// Writes one record and a newline, flushed. Returns `false` if the reader is gone — a clean
/// stop; any other failure is fatal, because output silently lost under exit 0 is the worst
/// thing this CLI can hand an agent.
///
/// The `flush` is a no-op for today's `StdoutLock` (unconditionally a `LineWriter`), but std
/// documents that only for a terminal (rust-lang/rust#60673).
fn write_record(out: &mut impl Write, record: &[u8]) -> bool {
    let written = out
        .write_all(record)
        .and_then(|()| out.write_all(b"\n"))
        .and_then(|()| out.flush());
    match written {
        Ok(()) => true,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => false,
        Err(e) => {
            eprintln!("error: writing to stdout: {e}");
            std::process::exit(1);
        }
    }
}

/// Sends a GET request and prints the response body to stdout.
pub fn get(base_url: &str, path: &str, api_key: &str, timeout: u64) {
    get_with_headers(base_url, path, api_key, &[], timeout);
}

/// Sends a GET request with additional headers.
pub fn get_with_headers(
    base_url: &str,
    path: &str,
    api_key: &str,
    headers: &[(&str, &str)],
    timeout: u64,
) {
    let url = format!("{base_url}{path}");
    let mut req = direct(agent(timeout).get(&url), &url).header("X-Subscription-Token", api_key);
    for &(k, v) in headers {
        req = req.header(k, v);
    }

    match req.call() {
        Ok(resp) => handle_response(resp),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(5);
        }
    }
}

/// Sends a POST request with a JSON body and prints the response to stdout.
pub fn post_json(
    base_url: &str,
    path: &str,
    api_key: &str,
    body: &serde_json::Value,
    headers: &[(&str, &str)],
    timeout: u64,
) {
    let url = format!("{base_url}{path}");
    let mut req = direct(agent(timeout).post(&url), &url)
        .header("X-Subscription-Token", api_key)
        .header("Content-Type", "application/json");
    for &(k, v) in headers {
        req = req.header(k, v);
    }

    let payload = serde_json::to_string(body).expect("failed to serialize JSON body");

    match req.send(payload.as_bytes()) {
        Ok(resp) => handle_response(resp),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(5);
        }
    }
}

/// Payload of an SSE `data:` line; `None` for anything else and for the empty payloads that
/// dispatch no event (WHATWG 9.2.6).
///
/// Two deliberate deviations from the spec, both safe only because payloads are JSON: it trims
/// ASCII whitespace where the spec removes exactly one U+0020, which is what catches a padded
/// `data: [DONE] ` and whitespace-only heartbeats; and it strips a BOM from any line, not once
/// per stream, because a stream-leading BOM would otherwise hide the first record entirely.
fn sse_data(line: &[u8]) -> Option<&[u8]> {
    let line = line.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(line);
    let data = line.strip_prefix(b"data:")?.trim_ascii();
    (!data.is_empty()).then_some(data)
}

/// Sends a POST request with a JSON body and streams the SSE response line-by-line. Each
/// `data:` record is printed to stdout, one JSON document per line. Stops at `data: [DONE]`,
/// and exits 1 if the response carried no records.
///
/// `dial_timeout` bounds getting to the first byte; `read_timeout` bounds silence after that.
pub fn post_json_stream(
    base_url: &str,
    path: &str,
    api_key: &str,
    body: &serde_json::Value,
    dial_timeout: u64,
    read_timeout: u64,
) {
    let url = format!("{base_url}{path}");
    let req = direct(streaming_agent(dial_timeout, read_timeout).post(&url), &url)
        .header("X-Subscription-Token", api_key)
        .header("Content-Type", "application/json");

    let payload = serde_json::to_string(body).expect("failed to serialize JSON body");

    match req.send(payload.as_bytes()) {
        Ok(resp) => {
            let status = resp.status().as_u16();
            // Redirects are not followed, so a 3xx body is not an answer however much it looks
            // like one — and a 3xx carrying `data:` lines used to stream them out under exit 0.
            if !matches!(status, 200..=299) {
                let (_, body) = read_body_or_exit(resp);
                write_error_and_exit(status, &body);
            }

            let (_, body) = resp.into_parts();
            let mut reader = BufReader::new(body.into_reader());
            let mut out = io::stdout().lock();
            let mut line: Vec<u8> = Vec::new();
            let mut emitted = false;

            loop {
                let has_data = match read_line_bounded(&mut reader, &mut line) {
                    Ok(has) => has,
                    Err(e) => {
                        if is_timeout(&e) {
                            eprintln!(
                                "error: no data for {read_timeout}s\n\
                                 hint: research answers pause for minutes — raise --timeout"
                            );
                        } else {
                            eprintln!("error: reading stream: {e}");
                        }
                        std::process::exit(5);
                    }
                };
                if !has_data {
                    break;
                }

                let Some(data) = sse_data(&line) else {
                    continue;
                };
                if data == b"[DONE]" {
                    break;
                }
                if !is_json(data) {
                    eprintln!("error: unexpected non-JSON record in stream");
                    write_body_stderr(&String::from_utf8_lossy(data));
                    std::process::exit(1);
                }
                // A closed reader (`bx answers … | head`): draining the rest burns minutes
                // and quota. Returning also skips the check below, which would be a lie.
                if !write_record(&mut out, data) {
                    return;
                }
                emitted = true;
            }

            // Exit 0 with empty stdout is indistinguishable from an answer that had nothing
            // to say; the status separates a redirect or a 204 from a 200 that ignored
            // `stream`.
            if !emitted {
                eprintln!(
                    "error: HTTP {status} carried no SSE records\n\
                     hint: check --base-url / --endpoint, or retry with --no-stream"
                );
                std::process::exit(1);
            }
        }
        Err(ureq::Error::Timeout(ureq::Timeout::RecvResponse)) => {
            eprintln!("error: no response headers within {dial_timeout}s");
            std::process::exit(5);
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(5);
        }
    }
}

// ── Non-exiting core (used by `council`) ─────────────────────────────
//
// The same HTTP calls with errors returned as values. `process::exit` on one member's 401 would
// discard the other members' replies.

/// A response read whole. Only `Retry-After` is kept, the one header a caller uses.
pub(crate) struct Resp {
    pub status: u16,
    pub body: Vec<u8>,
    retry_after: Option<String>,
    /// The body exceeded the caller's limit and was discarded, so `body` is empty.
    pub oversized: bool,
    /// The read failed. `body` keeps what arrived, because the generation may be billed. `body` can
    /// be complete, when the deadline passed during the final read.
    pub truncated: bool,
}

impl Resp {
    /// Builds one directly, for tests that exercise `parse` without a socket.
    #[cfg(test)]
    pub fn new(status: u16, body: &[u8], headers: &[(&str, &str)]) -> Self {
        Resp {
            status,
            body: body.to_vec(),
            retry_after: headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("retry-after"))
                .map(|(_, v)| (*v).to_string()),
            oversized: false,
            truncated: false,
        }
    }

    /// `Retry-After`, as delta-seconds or as an IMF-fixdate. Any other form, zero, or a date that
    /// is not in the future is `None`, and the caller then uses its own backoff, so clock skew
    /// cannot turn a rate limit into an immediate retry.
    pub fn retry_after(&self) -> Option<Duration> {
        let v = self.retry_after.as_deref()?.trim();
        if let Some(secs) = crate::council::util::unsigned::<u64>(v) {
            return (secs > 0).then(|| Duration::from_secs(secs));
        }
        let at = crate::council::util::http_date(v)?;
        at.checked_sub(crate::council::util::secs_now())
            .filter(|&d| d > 0)
            .map(Duration::from_secs)
    }
}

/// Reads a response whole. A failed body read is not an `Err`: the status line arrived, so the
/// generation may be billed and its status must reach the caller, which classifies a body it cannot
/// read by that status.
fn read_resp(resp: ureq::http::Response<ureq::Body>, limit: u64) -> Resp {
    let status = resp.status().as_u16();
    let retry_after = resp
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let mut body = resp.into_body();
    let mut buf = Vec::new();
    let failed = body
        .with_config()
        // One more byte, as in `read_body_or_exit`.
        .limit(limit.saturating_add(1))
        .reader()
        .read_to_end(&mut buf)
        .err();
    // An oversized body is told apart, because the user can act on it by lowering `--max-tokens`.
    // ureq wraps its own error in the `io::Error`.
    let oversized = failed.as_ref().is_some_and(|e| {
        e.get_ref()
            .and_then(|i| i.downcast_ref::<ureq::Error>())
            .is_some_and(|e| matches!(e, ureq::Error::BodyExceedsLimit(_)))
    });
    if oversized {
        buf.clear();
    }
    Resp {
        status,
        body: buf,
        retry_after,
        oversized,
        truncated: failed.is_some() && !oversized,
    }
}

/// Whether the request failed while dialing, so that a retry cannot be billed twice for one
/// generation.
///
/// ureq reports a failed dial and a connection dropped after generation both as `Io`. The kinds
/// retried are ones a failed dial returns. `NetworkDown` is left out, because Windows documents it
/// for `recv` on a connected socket, and so are TLS errors, because a configuration fault repeats.
pub(crate) fn is_retryable(e: &ureq::Error) -> bool {
    match e {
        ureq::Error::ConnectionFailed | ureq::Error::HostNotFound => true,
        ureq::Error::Io(e) => matches!(
            e.kind(),
            io::ErrorKind::ConnectionRefused
                | io::ErrorKind::HostUnreachable
                | io::ErrorKind::NetworkUnreachable
                | io::ErrorKind::AddrNotAvailable
        ),
        _ => false,
    }
}

pub(crate) fn get_raw(
    agent: &ureq::Agent,
    url: &str,
    headers: &[(&str, String)],
    limit: u64,
) -> Result<Resp, ureq::Error> {
    let mut req = direct(agent.get(url), url);
    for (k, v) in headers {
        req = req.header(*k, v);
    }
    Ok(read_resp(req.call()?, limit))
}

/// POSTs `body`. `recv` bounds the whole call, a slowly arriving body included, and replaces the
/// agent's `timeout_global`.
pub(crate) fn post_raw(
    agent: &ureq::Agent,
    url: &str,
    headers: &[(&str, String)],
    body: &[u8],
    limit: u64,
    recv: Duration,
) -> Result<Resp, ureq::Error> {
    let mut req = direct(agent.post(url), url)
        .config()
        .timeout_global(Some(recv))
        .build()
        .header("Content-Type", "application/json");
    for (k, v) in headers {
        req = req.header(*k, v);
    }
    Ok(read_resp(req.send(body)?, limit))
}

#[cfg(test)]
#[path = "api_tests.rs"]
mod tests;

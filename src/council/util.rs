//! Pure helpers, time, and the bounded file readers. No HTTP. `api` uses the calendar below too, to
//! read a `Retry-After` date.

use std::borrow::Cow;
use std::time::{SystemTime, UNIX_EPOCH};

/// Replaces every exact occurrence of a secret with `***`, overlapping matches as one, and borrows
/// when nothing matches. Redact before truncating, because a cut key no longer matches.
///
/// Secrets under 4 characters are skipped. An empty one would match everywhere, and from 4 up `***`
/// is shorter than what it replaces, which `keep_draft` relies on.
pub fn redact<'a>(s: &'a str, secrets: &[String]) -> Cow<'a, str> {
    let mut hits: Vec<(usize, usize)> = Vec::new();
    let mut find = |key: &str| {
        let mut from = 0;
        while let Some(i) = s[from..].find(key) {
            let at = from + i;
            hits.push((at, at + key.len()));
            // One character on, so a key overlapping a copy of itself is found too.
            from = at + key.chars().next().map_or(1, char::len_utf8);
        }
    };
    for k in secrets.iter().filter(|k| k.chars().count() >= 4) {
        find(k);
        // JSON-escaped too, because traces and transcripts are redacted after serialization.
        if k.contains(|c: char| c < ' ' || matches!(c, '"' | '\\')) {
            let json = serde_json::to_string(k).unwrap_or_default();
            // Exactly the two delimiters, because a key ending in `"` serializes as `"abc\""`.
            find(json.get(1..json.len().saturating_sub(1)).unwrap_or(k));
        }
    }
    if hits.is_empty() {
        return Cow::Borrowed(s);
    }
    hits.sort_unstable();
    let mut out = String::with_capacity(s.len());
    let (mut done, mut i) = (0, 0);
    while i < hits.len() {
        let (mut start, mut end) = hits[i];
        while i < hits.len() && hits[i].0 <= end {
            end = end.max(hits[i].1);
            i += 1;
        }
        // A match that starts inside a JSON escape (`\n` before a key starting with `n`) takes the
        // backslash too, because `\***` is invalid JSON.
        if s[..start].bytes().rev().take_while(|&b| b == b'\\').count() % 2 == 1 {
            start -= 1;
        }
        out.push_str(&s[done..start]);
        out.push_str("***");
        done = end;
    }
    out.push_str(&s[done..]);
    Cow::Owned(out)
}

/// `sanitize`, with every secret redacted. Secrets are redacted before `sanitize`, because
/// `sanitize` removes the character after an ESC and that can be the first of a key, and again
/// after, because a character `sanitize` removed can have stood inside a key.
///
/// Four cases are not redacted: a key whose start an escape sequence takes while another removed
/// character splits the rest; a key split by a character `sanitize` keeps (ZWJ, a space); a
/// re-encoded key; and the rest of a secret that contains a shorter secret and is split after it.
pub fn scrub(s: &str, secrets: &[String]) -> String {
    let clean = sanitize(&redact(s, secrets));
    if let Cow::Owned(redacted) = redact(&clean, secrets) {
        return redacted;
    }
    clean
}

/// The note appended to cut text.
pub const TRUNCATED: &str = "… [truncated]";

/// Truncates to `max` characters and appends [`TRUNCATED`].
pub fn truncate(s: &str, max: usize) -> String {
    match s.char_indices().nth(max) {
        None => s.to_string(),
        Some((cut, _)) => format!("{}{TRUNCATED}", &s[..cut]),
    }
}

/// Strips ANSI escapes and every [`stripped`] character from text bound for a terminal or a log.
pub fn sanitize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\u{1b}' => {
                // Only CSI is parsed. Other escapes lose ESC and one character; the rest is text.
                if chars.next_if_eq(&'[').is_some() {
                    // ECMA-48 §5.4: bytes `0x20`..`0x3f`, then one final byte `@`..`~`. Terminals
                    // ignore NUL and DEL mid-sequence, so the scan does too.
                    while chars
                        .next_if(|c| matches!(c, '\u{20}'..='\u{3f}' | '\0' | '\u{7f}'))
                        .is_some()
                    {}
                    chars.next_if(|c| matches!(c, '\u{40}'..='\u{7e}'));
                } else {
                    // Only printable ASCII continues an escape; keep a `\n` or `é` after it.
                    chars.next_if(|c| matches!(c, '\u{20}'..='\u{7e}'));
                }
            }
            c if stripped(c) => {}
            c => out.push(c),
        }
    }
    out
}

/// The characters `sanitize` drops anywhere in a string. `is_control` covers C0, DEL and C1 (U+009B
/// is a one-character CSI); `\n` and `\t` stay. Also dropped are the line separators, which can
/// show as a line break; the bidi overrides, isolates and marks, which reorder text; the soft
/// hyphen, the zero-width space and other invisible format characters; and the Tags block,
/// invisible ASCII a model can read (dropping it breaks the subdivision flags). ZWJ, ZWNJ, the
/// variation selectors (a run of which can carry bytes), U+2061-4 and the Hangul fillers stay,
/// because real text uses them.
fn stripped(c: char) -> bool {
    !matches!(c, '\n' | '\t')
        && (c.is_control()
            || matches!(c as u32,
                0x00ad | 0x034f | 0x061c | 0x180e | 0x200b | 0x200e | 0x200f | 0x2028 | 0x2029
                | 0x202a..=0x202e | 0x2060 | 0x2066..=0x206f | 0xfeff | 0xfff9..=0xfffb
                | 0xe0000..=0xe007f))
}

/// A model id as a file name: every character outside `[A-Za-z0-9._-]` becomes `_`, and the result
/// is cut at 80 characters. Two ids can give one name, so the caller prefixes the member's index.
/// `:` is replaced because on NTFS `a:free` opens an alternate data stream.
pub fn slugify(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .take(80)
        .collect()
}

/// Parses a number written as digits only. `parse` alone also accepts a leading `+`.
pub fn unsigned<T: std::str::FromStr>(s: &str) -> Option<T> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

// ── Time ─────────────────────────────────────────────────────────────

pub fn secs_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Civil date from a Unix day number (Howard Hinnant's `civil_from_days`).
fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// The inverse of `civil` (Howard Hinnant's `days_from_civil`). The arithmetic is checked, because
/// the year comes from a provider's `Retry-After`.
fn days_from_civil(y: i64, m: u32, d: u32) -> Option<i64> {
    let y = y.checked_sub(i64::from(m <= 2))?;
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = i64::from((m + 9) % 12);
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era.checked_mul(146_097)?
        .checked_add(doe)?
        .checked_sub(719_468)
}

/// Days in a month, so `http_date` can refuse a date that does not exist.
fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ => {
            28 + u32::from(
                y.rem_euclid(4) == 0 && (y.rem_euclid(100) != 0 || y.rem_euclid(400) == 0),
            )
        }
    }
}

/// An IMF-fixdate (`Wed, 21 Oct 2026 07:28:00 GMT`), the form RFC 9110 requires senders to use,
/// as Unix seconds. The obsolete forms are `None`.
pub fn http_date(s: &str) -> Option<u64> {
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let (_, rest) = s.trim().split_once(", ")?;
    let mut f = rest.split(' ');
    let (day, mon, year, time, zone) = (f.next()?, f.next()?, f.next()?, f.next()?, f.next()?);
    if zone != "GMT" || f.next().is_some() {
        return None;
    }
    let mut hms = time.split(':');
    let (h, mi, sec) = (hms.next()?, hms.next()?, hms.next()?);
    if hms.next().is_some() {
        return None;
    }
    let m = MONTHS.iter().position(|x| *x == mon)? as u32 + 1;
    // `31 Feb` and `07:60:00` are refused.
    let (day, year) = (unsigned::<u32>(day)?, unsigned::<i64>(year)?);
    if !(1..=days_in_month(year, m)).contains(&day) {
        return None;
    }
    let (h, mi, sec) = (
        unsigned::<u32>(h)?,
        unsigned::<u32>(mi)?,
        unsigned::<u32>(sec)?,
    );
    if h > 23 || mi > 59 || sec > 60 {
        return None;
    }
    let days = days_from_civil(year, m, day)?;
    let secs = i64::from(3600 * h + 60 * mi + sec);
    days.checked_mul(86_400)?.checked_add(secs)?.try_into().ok()
}

fn parts(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    let (y, mo, d) = civil(days);
    (
        y,
        mo,
        d,
        (rem / 3600) as u32,
        (rem % 3600 / 60) as u32,
        (rem % 60) as u32,
    )
}

/// UTC timestamp, `2026-09-03T11:57:39Z`.
pub fn iso8601(secs: u64) -> String {
    let (y, mo, d, h, mi, s) = parts(secs);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}Z")
}

pub fn iso8601_now() -> String {
    iso8601(secs_now())
}

/// Whether a directory name has `run_id`'s form. `prune` deletes only what this accepts.
pub fn is_run_id(name: &str) -> bool {
    let b = name.as_bytes();
    b.len() == 22
        && b[8] == b'-'
        && b[15] == b'-'
        && b[..8].iter().all(u8::is_ascii_digit)
        && b[9..15].iter().all(u8::is_ascii_digit)
        && b[16..]
            .iter()
            .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
}

/// `<YYYYmmdd-HHMMSS>-<6 hex>`. The suffix makes a collision within one second unlikely, and
/// `fresh_run_dir` draws again on `AlreadyExists`.
pub fn run_id() -> String {
    let (y, mo, d, h, mi, s) = parts(secs_now());
    // `RandomState::new()` draws new SipHash keys on every call, which is the entropy.
    use std::hash::BuildHasher;
    let x = std::collections::hash_map::RandomState::new().hash_one(());
    format!(
        "{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}-{:06x}",
        x & 0xff_ffff
    )
}

// ── SHA-256 ──────────────────────────────────────────────────────────

/// First 8 bytes of SHA-256 as hex, which `sha256sum brief.md | cut -c1-16` reproduces without bx.
pub fn sha256_short(data: &[u8]) -> String {
    let d = ring::digest::digest(&ring::digest::SHA256, data);
    d.as_ref()[..8].iter().map(|b| format!("{b:02x}")).collect()
}

/// The largest file bx reads back, in bytes.
pub const MAX_LOCAL_FILE: u64 = 8 * 1024 * 1024;

/// The tail of a file, and whether it is the whole file. If not, `observed` covers the tail only.
#[derive(Default, Debug)]
pub struct Tail {
    pub text: String,
    pub whole: bool,
}

/// The last `max` bytes of an append-only log, starting at a line boundary. [`read_local`] would
/// refuse `history.jsonl` once it outgrew the limit, and `prune` never trims that file.
///
/// The open handle is checked and a link is refused, as in the `O_NOFOLLOW` writer. The partial
/// first line is dropped as bytes, because a seek can land mid-character.
pub fn read_tail(path: &std::path::Path, max: u64) -> std::io::Result<Tail> {
    use std::io::{Read, Seek};
    let mut f = open_read(path, true)?;
    let meta = judged(&f, true)?;
    // Reads one byte before the tail, to tell whether the tail starts on a line boundary.
    let from = meta.len().saturating_sub(max);
    f.seek(std::io::SeekFrom::Start(from.saturating_sub(1)))?;
    let mut buf = Vec::with_capacity(meta.len().min(max) as usize + 1);
    // Stops at the length `judged` reported, so later appends are not read. A half-written last
    // line costs one row.
    f.take(meta.len() - from.saturating_sub(1))
        .read_to_end(&mut buf)?;
    if from > 0 {
        let cut = match buf.first() {
            Some(b'\n') => 1,
            // With no newline, one record is longer than `max` and no whole line exists.
            _ => buf
                .iter()
                .position(|b| *b == b'\n')
                .map_or(buf.len(), |i| i + 1),
        };
        buf.drain(..cut);
    }
    // Invalid UTF-8 is decoded lossily, which damages only the records that hold it.
    Ok(Tail {
        text: String::from_utf8(buf)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()),
        whole: from == 0,
    })
}

/// Opens for reading, and under `no_follow` refuses a symlink at the last component. `O_NONBLOCK`
/// keeps a FIFO with no writer from blocking the `open`. The caller then checks the descriptor,
/// because `lstat` followed by `open` resolves the name twice.
pub fn open_read(path: &std::path::Path, no_follow: bool) -> std::io::Result<std::fs::File> {
    let mut o = std::fs::OpenOptions::new();
    o.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.custom_flags(libc::O_NONBLOCK | if no_follow { libc::O_NOFOLLOW } else { 0 });
    }
    // `BACKUP_SEMANTICS` lets a directory open, so `judged` refuses it as "not a regular file".
    // `OPEN_REPARSE_POINT` is the Windows counterpart of `O_NOFOLLOW`.
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        let reparse = if no_follow { 0x0020_0000 } else { 0 };
        o.custom_flags(0x0200_0000 | reparse); // FILE_FLAG_BACKUP_SEMANTICS
    }
    o.open(path)
}

/// Checks an open file before it is read. It must be a regular file and, under `no_follow`, have no
/// second hard link, which `O_NOFOLLOW` does not catch. The test is `nlink > 1` because a file
/// replaced by a rename while open has zero links and is still a complete snapshot. The link check
/// is Unix only: the Windows link count is not in stable Rust.
fn judged(f: &std::fs::File, no_follow: bool) -> std::io::Result<std::fs::Metadata> {
    let meta = f.metadata()?;
    if !meta.is_file() {
        return Err(std::io::Error::other("not a regular file"));
    }
    #[cfg(unix)]
    if no_follow {
        use std::os::unix::fs::MetadataExt;
        if meta.nlink() > 1 {
            return Err(std::io::Error::other("not an exclusively-linked file"));
        }
    }
    #[cfg(not(unix))]
    let _ = no_follow;
    Ok(meta)
}

/// The bytes of a regular file, at most `max`. A FIFO or `/dev/zero` in its place is refused, so it
/// cannot block or exhaust the run. Sized from `stat`, because `Take` gives `read_to_end` no hint.
fn read_under(path: &std::path::Path, max: u64, no_follow: bool) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let f = open_read(path, no_follow)?;
    let meta = judged(&f, no_follow)?;
    let mut buf = Vec::with_capacity(meta.len().min(max) as usize + 1);
    f.take(max.saturating_add(1)).read_to_end(&mut buf)?;
    if buf.len() as u64 > max {
        return Err(std::io::Error::other(format!(
            "file exceeds maximum size ({max} bytes)"
        )));
    }
    Ok(buf)
}

fn utf8(b: Vec<u8>) -> std::io::Result<String> {
    String::from_utf8(b).map_err(|_| std::io::Error::other("not valid UTF-8"))
}

/// Text of a file the user chose: `council.json` or a task. Links are followed, because dotfile
/// managers install links.
pub fn read_local(path: &std::path::Path, max: u64) -> std::io::Result<String> {
    utf8(read_under(path, max, false)?)
}

/// Text of a file inside a run directory. bx created every name there, so a link was put there by
/// someone else, and `O_NOFOLLOW` refuses it in the `open` itself, with no `lstat` race.
pub fn read_artifact(path: &std::path::Path, max: u64) -> std::io::Result<String> {
    utf8(read_artifact_bytes(path, max)?)
}

/// [`read_artifact`] as bytes, because a `brief.md` that is not UTF-8 still has a fingerprint.
pub fn read_artifact_bytes(path: &std::path::Path, max: u64) -> std::io::Result<Vec<u8>> {
    read_under(path, max, true)
}

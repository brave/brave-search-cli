//! Reads a pasted secret, hidden on a Unix terminal.

/// The limit on a key line, in bytes.
const MAX_KEY_LINE: u64 = 4096;

/// One line of stdin, read up to `MAX_KEY_LINE` bytes so that input with no newline cannot exhaust
/// memory. A line that reaches the limit is refused, because it may be cut short.
pub fn read_line() -> std::io::Result<String> {
    let mut line = String::new();
    let mut stdin = std::io::Read::take(std::io::stdin().lock(), MAX_KEY_LINE);
    if std::io::BufRead::read_line(&mut stdin, &mut line)? as u64 == MAX_KEY_LINE {
        return Err(std::io::Error::other("the line is too long for a key"));
    }
    Ok(line)
}

/// The guard `hide` returns. Dropping it restores the terminal, and so does a signal that would
/// end the process with echo still off.
#[cfg(unix)]
pub struct Hidden {
    old: [Option<libc::sigaction>; SIGNALS.len()],
}

/// Has no values, because off Unix `hide` always returns `None`.
#[cfg(not(unix))]
pub enum Hidden {}

#[cfg(unix)]
static SAVED: std::sync::OnceLock<libc::termios> = std::sync::OnceLock::new();

/// SIGABRT is listed because `panic = "abort"` skips `Drop`. SIGTSTP is ignored while input is
/// hidden, because bash and zsh turn echo back on for a stopped job and leave it on after `fg`.
#[cfg(unix)]
const SIGNALS: [libc::c_int; 6] = [
    libc::SIGINT,
    libc::SIGTERM,
    libc::SIGHUP,
    libc::SIGQUIT,
    libc::SIGABRT,
    libc::SIGTSTP,
];

/// Restores the terminal and discards unread input, or the rest of a multi-line paste would run as
/// shell commands. `TCSAFLUSH` does both but first waits for output to drain.
#[cfg(unix)]
fn restore() {
    if let Some(t) = SAVED.get() {
        // SAFETY: both calls are async-signal-safe, and `t` is a valid `termios`.
        unsafe {
            libc::tcflush(0, libc::TCIFLUSH);
            libc::tcsetattr(0, libc::TCSANOW, t);
        }
    }
}

#[cfg(unix)]
extern "C" fn on_signal(sig: libc::c_int) {
    restore();
    // SAFETY: `SA_RESETHAND` restored the default action, so `sig` ends the process as it would
    // have; the full `sa_mask` keeps it blocked until this handler returns.
    unsafe { libc::raise(sig) };
}

#[cfg(unix)]
fn put_back(old: &[Option<libc::sigaction>; SIGNALS.len()]) {
    for (sig, prev) in SIGNALS.iter().zip(old) {
        if let Some(p) = prev {
            // SAFETY: `p` is the disposition `sigaction` reported for `sig`.
            unsafe { libc::sigaction(*sig, p, std::ptr::null_mut()) };
        }
    }
}

/// Turns echo off on a terminal stdin until the guard drops. `None` leaves input visible.
#[cfg(unix)]
pub fn hide() -> Option<Hidden> {
    if !std::io::IsTerminal::is_terminal(&std::io::stdin()) {
        return None;
    }
    // In a background job the terminal modes are the shell line editor's, and `restore` would later
    // set those. Stop until `fg`, as the read would. A job that cannot stop, or that `bg`
    // continues, leaves input visible. -1 means stdin is not the controlling terminal, so no job
    // control.
    // SAFETY: neither call takes a pointer.
    let background = || unsafe { ![-1, libc::getpgrp()].contains(&libc::tcgetpgrp(0)) };
    if background() {
        // SAFETY: stops this process until it is continued.
        unsafe { libc::raise(libc::SIGTTIN) };
        if background() {
            return None;
        }
    }
    // Zeroed, because musl's `tcgetattr` does not write the fields the kernel's struct lacks.
    // SAFETY: all-zero is a valid `termios`.
    let mut t: libc::termios = unsafe { std::mem::zeroed() };
    // SAFETY: `t` is a valid `termios` to fill.
    if unsafe { libc::tcgetattr(0, &mut t) } != 0 {
        return None;
    }
    let saved = *SAVED.get_or_init(|| t);
    // The handlers are installed before echo goes off, so no signal ends the process with echo off.
    // An ignored signal stays ignored, so a process under `nohup` still survives a hangup.
    let mut old = [None; SIGNALS.len()];
    for (sig, slot) in SIGNALS.iter().zip(&mut old) {
        // SAFETY: a zeroed `sigaction` is valid, and the calls read and write only `prev` and `sa`.
        unsafe {
            let mut prev: libc::sigaction = std::mem::zeroed();
            if libc::sigaction(*sig, std::ptr::null(), &mut prev) != 0
                || prev.sa_sigaction == libc::SIG_IGN
            {
                continue;
            }
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = if *sig == libc::SIGTSTP {
                libc::SIG_IGN
            } else {
                on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t
            };
            sa.sa_flags = libc::SA_RESETHAND;
            libc::sigfillset(&mut sa.sa_mask);
            if libc::sigaction(*sig, &sa, std::ptr::null_mut()) == 0 {
                *slot = Some(prev);
            }
        }
    }
    let mut quiet = saved;
    quiet.c_lflag &= !(libc::ECHO | libc::ECHONL);
    // `TCSANOW`, because `TCSAFLUSH` would discard a key pasted before the prompt appeared.
    // SAFETY: `quiet` is a valid `termios`.
    if unsafe { libc::tcsetattr(0, libc::TCSANOW, &quiet) } != 0 {
        put_back(&old);
        return None;
    }
    Some(Hidden { old })
}

#[cfg(not(unix))]
pub fn hide() -> Option<Hidden> {
    None
}

#[cfg(unix)]
impl Drop for Hidden {
    fn drop(&mut self) {
        restore();
        put_back(&self.old);
    }
}

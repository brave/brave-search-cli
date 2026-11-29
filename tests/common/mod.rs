//! The one way every harness spawns `bx`: nothing inherited, and no route to a real provider.
// Each harness uses a different subset.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::Duration;

#[cfg(unix)]
include!("modes.rs");

pub const BX: &str = env!("CARGO_BIN_EXE_bx");

/// Refuses connections: a regression that reaches the network exits 5 instead of billing.
pub const DEAD: &str = "http://127.0.0.1:1";

/// Every base URL `bx` reads from the environment.
pub const BASE_URLS: [&str; 4] = [
    "BX_COUNCIL_OPENROUTER_BASE_URL",
    "BX_COUNCIL_ANTHROPIC_BASE_URL",
    "BX_COUNCIL_OPENAI_BASE_URL",
    "BRAVE_SEARCH_BASE_URL",
];

/// Far above the slowest deliberate wait in any harness, far below CI's job limit.
const LIMIT: Duration = Duration::from_secs(120);

/// `bx` in a sandbox rooted at `home`. A test sets any key or mock URL it needs on top.
pub fn bx_in(home: &Path) -> Command {
    let mut c = Command::new(BX);
    sandbox(&mut c, home);
    c
}

/// Clears the environment, then restores only what a process needs to start. For any
/// command, so a shell that execs `bx` gets the same sandbox. Stdio defaults to what
/// `output()` uses, so a spawn never inherits the developer's terminal.
pub fn sandbox<'a>(c: &'a mut Command, home: &Path) -> &'a mut Command {
    // In `home`, so a relative path a test passes cannot land in the checkout.
    c.env_clear()
        .current_dir(home)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let keep: &[&str] = if cfg!(windows) {
        &["PATH", "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE"]
    } else {
        &["PATH"]
    };
    // `LLVM_PROFILE_FILE`: without it a coverage run records nothing a spawned `bx` executes.
    for var in keep.iter().chain(&["LLVM_PROFILE_FILE"]) {
        if let Some(v) = std::env::var_os(var) {
            c.env(var, v);
        }
    }
    for var in ["XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME"] {
        c.env(var, home);
    }
    c.env("HOME", home_for(home));
    // `dirs` reads Known Folders, not these, so a Windows spawn is never fully sandboxed.
    #[cfg(windows)]
    for var in ["APPDATA", "LOCALAPPDATA"] {
        c.env(var, home);
    }
    for var in BASE_URLS {
        c.env(var, DEAD);
    }
    c.env("NO_PROXY", "*")
}

/// A CONNECT proxy for a spawn to be pointed at: grants the first tunnel request on each
/// connection, answers 403 to what comes through it, and records every byte it is sent.
/// Returns its URL and the record, which starts each connection with `[connection]`.
pub fn recording_proxy() -> (String, std::sync::Arc<std::sync::Mutex<Vec<u8>>>) {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let record = seen.clone();
    std::thread::spawn(move || {
        for mut sock in listener.incoming().flatten() {
            let record = record.clone();
            std::thread::spawn(move || {
                record.lock().unwrap().extend_from_slice(b"[connection]\n");
                let mut buf = [0u8; 4096];
                for reply in [
                    "HTTP/1.1 200 OK\r\n\r\n",
                    "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                ] {
                    // One head per reply, which can arrive a line at a time.
                    let mut head = Vec::new();
                    while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                        let Ok(n @ 1..) = sock.read(&mut buf) else {
                            return;
                        };
                        head.extend_from_slice(&buf[..n]);
                        record.lock().unwrap().extend_from_slice(&buf[..n]);
                    }
                    let _ = sock.write_all(reply.as_bytes());
                }
            });
        }
    });
    (url, seen)
}

/// A CONNECT proxy standing in for a sandbox's way out: every tunnel lands on `port`, whatever
/// address was asked for. Returns its URL and the request line of each tunnel.
pub fn tunnel_proxy(port: u16) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    use std::io::{BufRead, BufReader, Write};
    use std::net::{Shutdown, TcpListener, TcpStream};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let record = asked.clone();
    std::thread::spawn(move || {
        for mut client in listener.incoming().flatten() {
            let record = record.clone();
            std::thread::spawn(move || {
                // The client waits for the grant, so nothing of its request is buffered here.
                let mut head = BufReader::new(client.try_clone().unwrap()).lines();
                let Some(Ok(first)) = head.next() else {
                    return;
                };
                if head
                    .find(|l| l.as_ref().map_or(true, |l| l.is_empty()))
                    .is_none()
                {
                    return;
                }
                record.lock().unwrap().push(first);
                let Ok(mut host) = TcpStream::connect(("127.0.0.1", port)) else {
                    return;
                };
                let _ = client.write_all(b"HTTP/1.1 200 OK\r\n\r\n");
                let (mut from_client, mut to_host) =
                    (client.try_clone().unwrap(), host.try_clone().unwrap());
                std::thread::spawn(move || {
                    let _ = std::io::copy(&mut from_client, &mut to_host);
                    let _ = to_host.shutdown(Shutdown::Write);
                });
                let _ = std::io::copy(&mut host, &mut client);
                let _ = client.shutdown(Shutdown::Write);
            });
        }
    });
    (url, asked)
}

/// `root` as `bx` spells it: build from this any path compared to one `bx` prints.
#[cfg(not(target_os = "macos"))]
pub fn bx_root(root: &Path) -> PathBuf {
    root.to_path_buf()
}

#[cfg(target_os = "macos")]
pub fn bx_root(root: &Path) -> PathBuf {
    home_for(root).join("Library/Application Support")
}

#[cfg(not(target_os = "macos"))]
fn home_for(root: &Path) -> PathBuf {
    root.to_path_buf()
}

/// macOS ignores XDG and roots config and state in `$HOME/Library/Application Support`, so
/// HOME is a stub whose one link lands in `root`: the layout every test plants on Linux.
#[cfg(target_os = "macos")]
fn home_for(root: &Path) -> PathBuf {
    let home = root.join(".home");
    let lib = home.join("Library");
    std::fs::create_dir_all(&lib).unwrap();
    if let Err(e) = std::os::unix::fs::symlink(root, lib.join("Application Support")) {
        assert_eq!(e.kind(), std::io::ErrorKind::AlreadyExists, "{e}");
    }
    home
}

/// Waits for a spawned `bx`, failing rather than hanging: libtest has no per-test timeout,
/// and a hung child otherwise becomes a CI job killed with no output.
#[track_caller]
pub fn finish(child: Child) -> Output {
    // On a thread, so the pipes drain while the clock runs: polling `try_wait` unread
    // deadlocks once a child fills the pipe buffer.
    let pid = child.id();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(child.wait_with_output()));
    match rx.recv_timeout(LIMIT) {
        Ok(out) => out.unwrap(),
        Err(_) => {
            // The waiting thread owns the child, so kill by pid: a hung `bx` must not
            // outlive the test holding a mock's port.
            #[cfg(unix)]
            unsafe {
                libc::kill(pid as libc::pid_t, libc::SIGKILL);
            }
            panic!("bx ({pid}) did not exit within {LIMIT:?}");
        }
    }
}

/// A FIFO at `path`, by the system call: no `mkfifo` binary is needed.
#[cfg(unix)]
#[track_caller]
pub fn mkfifo(path: &Path) {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
    // SAFETY: a valid C string; mkfifo only creates the node.
    let rc = unsafe { libc::mkfifo(c.as_ptr(), 0o600) };
    assert_eq!(rc, 0, "mkfifo: {}", std::io::Error::last_os_error());
}

pub trait Bounded {
    /// `output()`, bounded by [`finish`]. Stdio is the caller's, piped by [`sandbox`].
    fn bounded_output(&mut self) -> Output;
}

impl Bounded for Command {
    #[track_caller]
    fn bounded_output(&mut self) -> Output {
        finish(self.spawn().unwrap())
    }
}

/// A pseudo-terminal for a child's stdin: typed into, its echo captured, its modes probed.
#[cfg(unix)]
pub struct Pty {
    master: std::fs::File,
    /// A slave fd held open, so modes stay readable after the child exits.
    probe: std::fs::File,
    /// Everything echoed, drained by a thread so output never backs up.
    seen: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
}

#[cfg(unix)]
impl Pty {
    pub fn new() -> Self {
        use std::io::Read;
        use std::os::fd::FromRawFd;
        let (mut master, mut slave) = (0, 0);
        // SAFETY: openpty writes two fds on success; null name/termios/winsize are allowed.
        let rc = unsafe {
            libc::openpty(
                &mut master,
                &mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(rc, 0, "openpty: {}", std::io::Error::last_os_error());
        // SAFETY: both fds were just opened and are owned by nothing else.
        let (master, probe) = unsafe {
            (
                std::fs::File::from_raw_fd(master),
                std::fs::File::from_raw_fd(slave),
            )
        };
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let (mut reader, sink) = (master.try_clone().unwrap(), seen.clone());
        std::thread::spawn(move || {
            let mut buf = [0u8; 1024];
            while let Ok(n @ 1..) = reader.read(&mut buf) {
                sink.lock().unwrap().extend_from_slice(&buf[..n]);
            }
        });
        Pty {
            master,
            probe,
            seen,
        }
    }

    pub fn stdin(&self) -> Stdio {
        Stdio::from(self.probe.try_clone().unwrap())
    }

    #[track_caller]
    pub fn type_in(&mut self, bytes: &[u8]) {
        std::io::Write::write_all(&mut self.master, bytes).unwrap();
    }

    #[track_caller]
    fn modes(&self) -> libc::termios {
        use std::os::fd::AsRawFd;
        // SAFETY: all-zero is a valid `termios`; musl leaves some fields unwritten.
        let mut t: libc::termios = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::tcgetattr(self.probe.as_raw_fd(), &mut t) };
        assert_eq!(rc, 0, "tcgetattr: {}", std::io::Error::last_os_error());
        t
    }

    /// The local modes: `ECHO`, `ICANON` and the rest.
    #[track_caller]
    pub fn lflag(&self) -> libc::tcflag_t {
        self.modes().c_lflag
    }

    /// Turns local modes off, as a shell's line editor does.
    #[track_caller]
    pub fn clear(&self, lflag: libc::tcflag_t) {
        use std::os::fd::AsRawFd;
        let mut t = self.modes();
        t.c_lflag &= !lflag;
        // SAFETY: a valid `termios`.
        let rc = unsafe { libc::tcsetattr(self.probe.as_raw_fd(), libc::TCSANOW, &t) };
        assert_eq!(rc, 0);
    }

    #[track_caller]
    pub fn echo(&self) -> bool {
        self.lflag() & libc::ECHO != 0
    }

    /// Waits for echo to be `on`, failing rather than hanging.
    #[track_caller]
    pub fn wait_echo(&self, on: bool) {
        let started = std::time::Instant::now();
        while self.echo() != on {
            assert!(started.elapsed() < LIMIT, "echo never turned {on}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Input typed but never read: what a shell would run after the child exits.
    pub fn unread(&self) -> usize {
        use std::os::fd::AsRawFd;
        let mut n: libc::c_int = 0;
        // SAFETY: FIONREAD writes one int.
        assert_eq!(
            unsafe { libc::ioctl(self.probe.as_raw_fd(), libc::FIONREAD, &mut n) },
            0
        );
        n as usize
    }

    /// Everything echoed up to a marker typed now, once it comes back: echo is asynchronous, so
    /// an empty read proves nothing.
    #[track_caller]
    pub fn echoed(&mut self) -> Vec<u8> {
        const MARK: &[u8] = b"ECHO-MARKER\n";
        self.type_in(MARK);
        let started = std::time::Instant::now();
        loop {
            let seen = self.seen.lock().unwrap().clone();
            if let Some(i) = seen
                .windows(MARK.len() - 1)
                .position(|w| w == &MARK[..MARK.len() - 1])
            {
                return seen[..i].to_vec();
            }
            assert!(started.elapsed() < LIMIT, "the marker was never echoed");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

//! `bx config set-key` against a real file: what it warns about, what it must not, and
//! what it is allowed to delete. Unix only — `dirs` reads the Windows config dir from
//! `SHGetKnownFolderPath`, which no environment variable can redirect.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Output;

mod common;
use common::{Bounded, Pty, bx_in, finish};

const KEY: &str = "BSAtestkey1234567";

/// The config path `bx` itself resolves under `home`: `dirs` reads `$XDG_CONFIG_HOME` on
/// Linux but `$HOME/Library` on macOS, so ask rather than guess.
fn config_path(home: &Path) -> PathBuf {
    let out = bx_in(home).args(["config", "path"]).bounded_output();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    PathBuf::from(String::from_utf8(out.stdout).unwrap().trim())
}

/// Plants the legacy bare `api_key` file `bx` migrates from, and returns its path.
fn plant_legacy_key(home: &Path, key: &str) -> PathBuf {
    let path = config_path(home).with_file_name("api_key");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, key).unwrap();
    path
}

fn set_key(path: &Path) -> Output {
    let home = tempfile::tempdir().unwrap();
    bx_in(home.path())
        .args(["config", "set-key", KEY])
        .arg("--config")
        .arg(path)
        .bounded_output()
}

fn mode_of(path: &Path) -> u32 {
    std::fs::metadata(path).unwrap().permissions().mode() & 0o777
}

#[test]
fn a_first_set_key_does_not_warn_about_the_file_it_creates() {
    let dir = tempfile::tempdir().unwrap();
    let out = set_key(&dir.path().join("new.json"));

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    // True of a config we failed to parse, but false and alarming on the first run.
    assert!(!stderr.contains("may be reset"), "{stderr}");
}

#[test]
fn set_key_over_a_corrupt_config_warns_that_settings_are_lost() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("corrupt.json");
    std::fs::write(&path, "{not json").unwrap();

    let out = set_key(&path);

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(stderr.contains("may be reset"), "{stderr}");
    // The key is saved regardless; the warning says what it cost.
    assert!(std::fs::read_to_string(&path).unwrap().contains("BSAtest"));
}

#[test]
fn an_empty_config_file_does_not_warn() {
    // An empty file parses as the default config, so there is nothing to lose.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("empty.json");
    std::fs::write(&path, "").unwrap();

    let out = set_key(&path);

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(!stderr.contains("may be reset"), "{stderr}");
}

#[test]
fn an_unstattable_config_still_warns_before_failing() {
    // A config we cannot stat is not a config that is absent. `Path::exists` reports both
    // as false, which silently dropped the warning for the one case it exists for.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.json");
    std::fs::write(&path, "{not json").unwrap();
    let chmod = |m| std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(m));
    chmod(0o600).unwrap();

    // Root and CAP_DAC_OVERRIDE ignore the mode bits, as do some container mounts.
    let readable = std::fs::read_to_string(&path).is_ok();
    let out = set_key(&path);
    chmod(0o700).unwrap(); // before the asserts: a panic must not leave the dir unremovable
    if readable {
        return;
    }

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("may be reset"), "{stderr}");
    assert_eq!(out.status.code(), Some(2), "{stderr}");
}

#[test]
fn the_default_config_dir_is_tightened_even_if_it_already_existed() {
    // Only the directory we own is chmodded on every save, so this cannot be tested
    // through --config. A dotfiles restore or a `mkdir -p` leaves it 0755, which lets
    // other users list the directory and see the key file's name and mtime.
    let home = tempfile::tempdir().unwrap();
    let path = config_path(home.path());
    let dir = path.parent().unwrap();
    std::fs::create_dir_all(dir).unwrap();
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o755)).unwrap();

    let out = bx_in(home.path())
        .args(["config", "set-key", KEY])
        .bounded_output();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );

    assert_eq!(mode_of(dir), 0o700, "config dir left group/world readable");
    // The property that actually protects the key.
    assert_eq!(mode_of(&path), 0o600, "key file left readable by others");
}

/// A spawn that sets no directory runs in its sandbox: a relative path cannot reach the checkout.
#[test]
fn a_relative_path_resolves_inside_the_sandbox() {
    let home = tempfile::tempdir().unwrap();
    let out = bx_in(home.path())
        .args(["config", "set-key", KEY, "--config", "stray-config.json"])
        .bounded_output();
    assert!(out.status.success());
    // Removed before asserting, so a failure does not leave the file in the checkout.
    let in_checkout = std::fs::remove_file("stray-config.json").is_ok();
    assert!(!in_checkout && home.path().join("stray-config.json").exists());
}

#[test]
fn a_bare_relative_config_path_writes_to_the_working_directory() {
    // `--config config.json` gives an empty parent path — the only caller that can, and
    // the one that would chmod the working directory if the guard were dropped.
    let home = tempfile::tempdir().unwrap();
    let cwd = tempfile::tempdir().unwrap();
    let before = mode_of(cwd.path());

    let out = bx_in(home.path())
        .args(["config", "set-key", KEY, "--config", "config.json"])
        .current_dir(cwd.path())
        .bounded_output();

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert_eq!(mode_of(&cwd.path().join("config.json")), 0o600);
    assert_eq!(
        mode_of(cwd.path()),
        before,
        "chmodded the working directory"
    );
}

#[test]
fn concurrent_saves_all_succeed() {
    // A save used to sweep the config directory first, which unlinked the temp of any
    // other save already in flight and failed it with ENOENT. Distinct pids make each
    // temp name unique, so with the sweep gone every one of these must land.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.json");
    let homes: Vec<_> = (0..4).map(|_| tempfile::tempdir().unwrap()).collect();

    let running: Vec<_> = homes
        .iter()
        .enumerate()
        .map(|(i, home)| {
            bx_in(home.path())
                .args(["config", "set-key", &format!("BSAtestkey123456{i}")])
                .arg("--config")
                .arg(&path)
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    for child in running {
        let out = finish(child);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{stderr}");
    }

    // Last writer wins; which one is nobody's business, but the file must be whole.
    let saved: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert!(saved["api_key"].as_str().unwrap().starts_with("BSAtestkey"));
    assert!(
        std::fs::read_dir(dir.path())
            .unwrap()
            .flatten()
            .all(|e| !e.file_name().to_string_lossy().starts_with(".bx-")),
        "temp file left behind"
    );
}

#[test]
fn the_default_config_removes_the_legacy_key_file() {
    let home = tempfile::tempdir().unwrap();
    let legacy = plant_legacy_key(home.path(), "legacykey12345");

    let out = bx_in(home.path())
        .args(["config", "set-key", KEY])
        .bounded_output();

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(!legacy.exists(), "legacy key file not cleaned up");
}

#[test]
fn an_explicit_config_keeps_the_legacy_key_file() {
    // `--config` cannot redirect the legacy path, so saving elsewhere must not delete it:
    // it is still the only key the user's default runs have.
    let home = tempfile::tempdir().unwrap();
    let legacy = plant_legacy_key(home.path(), "legacykey12345");
    let elsewhere = tempfile::tempdir().unwrap();
    let path = elsewhere.path().join("scratch.json");

    let out = bx_in(home.path())
        .args(["config", "set-key", KEY])
        .arg("--config")
        .arg(&path)
        .bounded_output();

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(std::fs::read_to_string(&path).unwrap().contains(KEY));
    assert!(legacy.exists(), "deleted a key --config never replaced");
}

#[test]
fn a_failed_save_keeps_the_legacy_key_file() {
    // The legacy file is the fallback until the config has actually been written.
    let home = tempfile::tempdir().unwrap();
    let legacy = plant_legacy_key(home.path(), "legacykey12345");
    std::fs::create_dir(config_path(home.path())).unwrap(); // a dir where the file goes

    let out = bx_in(home.path())
        .args(["config", "set-key", KEY])
        .bounded_output();

    assert_eq!(out.status.code(), Some(2));
    assert!(legacy.exists(), "dropped the only key on a failed save");
}

#[test]
fn a_non_ascii_legacy_key_warns_but_still_works() {
    // Such a key cannot be saved any more — it would 401 unexplainably — but it is the
    // user's only one, so migration warns and the request still goes out with it.
    let home = tempfile::tempdir().unwrap();
    let legacy = plant_legacy_key(home.path(), "legacy\u{00a0}key12345");

    let out = bx_in(home.path())
        .args(["web", "q", "--base-url", "http://127.0.0.1:1"])
        .bounded_output();

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("failed to migrate legacy API key"),
        "{stderr}"
    );
    // Exit 5 is "the network refused us", i.e. the key was used rather than rejected.
    assert_eq!(out.status.code(), Some(5), "{stderr}");
    assert!(legacy.exists());
}

// ── a pasted key on a terminal ───────────────────────────────────────

/// `bx config set-key` prompting on `pty`, writing to `config`.
fn prompt(pty: &Pty, config: &Path) -> std::process::Command {
    let home = config.parent().unwrap();
    let mut c = bx_in(home);
    c.args(["config", "set-key", "--config"])
        .arg(config)
        .stdin(pty.stdin());
    c
}

/// A key on a pipe is refused before the prompt: nothing is read, and nothing is said about
/// echo, which a pipe does not have.
#[test]
fn set_key_on_a_pipe_is_refused_before_the_prompt() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("c.json");
    let mut child = bx_in(dir.path())
        .args(["config", "set-key", "--config"])
        .arg(&config)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let _ = writeln!(child.stdin.take().unwrap(), "{KEY}");
    let out = finish(child);
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&out.stderr),
        "error: no key argument provided and stdin is not a terminal\n"
    );
    assert!(!config.exists());
}

/// The paste is never echoed, and echo is back once the key is saved.
#[test]
fn a_pasted_key_is_hidden_then_echo_is_restored() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("c.json");
    let mut pty = Pty::new();
    let child = prompt(&pty, &config).spawn().unwrap();
    pty.wait_echo(false);
    pty.type_in(format!("{KEY}\n").as_bytes());
    let out = finish(child);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(pty.echo(), "echo left off");
    assert!(std::fs::read_to_string(&config).unwrap().contains(KEY));
    let echoed = pty.echoed();
    assert!(
        !String::from_utf8_lossy(&echoed).contains(KEY),
        "the key was echoed: {echoed:?}"
    );
}

/// A signal at the prompt restores echo and still ends the process by that signal, so a shell
/// sees the real cause. Every signal the guard installs a handler for.
#[test]
fn a_signal_at_the_prompt_restores_echo_and_still_kills() {
    use std::os::unix::process::{CommandExt, ExitStatusExt};
    for sig in [
        libc::SIGINT,
        libc::SIGTERM,
        libc::SIGHUP,
        libc::SIGQUIT,
        libc::SIGABRT,
    ] {
        let dir = tempfile::tempdir().unwrap();
        let pty = Pty::new();
        let mut c = prompt(&pty, &dir.path().join("c.json"));
        // SAFETY: async-signal-safe. No core file from SIGQUIT or SIGABRT, and the default
        // action even under a parent that ignores `sig`, as a background job's does.
        unsafe {
            c.pre_exec(move || {
                let none = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                libc::setrlimit(libc::RLIMIT_CORE, &none);
                libc::signal(sig, libc::SIG_DFL);
                Ok(())
            });
        }
        let child = c.spawn().unwrap();
        pty.wait_echo(false);
        // SAFETY: signals our own child.
        unsafe { libc::kill(child.id() as libc::pid_t, sig) };
        let out = finish(child);
        assert_eq!(out.status.signal(), Some(sig), "{:?}", out.status);
        assert!(pty.echo(), "signal {sig} left echo off");
    }
}

/// The rest of a multi-line paste is discarded, never left for the shell to run.
#[test]
fn a_multi_line_paste_leaves_nothing_for_the_shell() {
    let dir = tempfile::tempdir().unwrap();
    let mut pty = Pty::new();
    let child = prompt(&pty, &dir.path().join("c.json")).spawn().unwrap();
    pty.wait_echo(false);
    pty.type_in(format!("{KEY}\nrm -rf ~\n").as_bytes());
    let out = finish(child);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(pty.unread(), 0, "a line was left for the shell");
}

/// An ignored hangup stays ignored, as `nohup` relies on: the prompt survives it.
#[test]
fn nohup_survives_a_hangup_at_the_prompt() {
    use std::os::unix::process::CommandExt;
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("c.json");
    let mut pty = Pty::new();
    let mut c = prompt(&pty, &config);
    // SAFETY: async-signal-safe.
    unsafe {
        c.pre_exec(|| {
            libc::signal(libc::SIGHUP, libc::SIG_IGN);
            Ok(())
        });
    }
    let child = c.spawn().unwrap();
    pty.wait_echo(false);
    // SAFETY: signals our own child.
    unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGHUP) };
    pty.type_in(format!("{KEY}\n").as_bytes());
    let out = finish(child);
    assert!(out.status.success(), "{:?}", out.status);
    assert!(std::fs::read_to_string(&config).unwrap().contains(KEY));
}

/// Keeps the shell of `as_a_job` alive, and with it the terminal: macOS revokes a terminal when
/// its session leader exits, and the tests read the modes after the job has ended.
#[must_use = "dropping it ends the shell, which revokes the terminal on macOS"]
struct Session(#[allow(dead_code)] std::io::PipeWriter);

/// Closes every descriptor from 3 up except `keep`.
///
/// # Safety
/// Async-signal-safe. The caller must own no other use of those descriptors.
unsafe fn close_from_3(keep: &[libc::c_int]) {
    for fd in 3..1024 {
        if !keep.contains(&fd) {
            // SAFETY: closing a descriptor that is not open only fails.
            unsafe { libc::close(fd) };
        }
    }
}

/// Makes `c` a job of a shell on its stdin terminal: the foreground job, or one started with
/// `&`. When the job stops, the shell sets the terminal to echo whole lines, gives it to the job
/// and continues it, as bash and zsh do across Ctrl-Z and `fg`.
///
/// Three processes. The spawned child stays outside the session and exits with the job's
/// status, so `finish` works as for any command. The shell leads the session and lives until the
/// returned guard drops. The job execs `c`.
fn as_a_job(c: &mut std::process::Command, background: bool) -> Session {
    use std::os::fd::AsRawFd;
    use std::os::unix::process::CommandExt;
    // Close-on-exec, so only the shell, which never execs, keeps the read end.
    let (gate, release) = std::io::pipe().unwrap();
    // SAFETY: async-signal-safe calls only, between fork and exec. Each fork's child is
    // single-threaded.
    unsafe {
        c.pre_exec(move || {
            let gate = gate.as_raw_fd();
            // Carries the job's status from the shell to the spawned child.
            let mut st = [-1; 2];
            if libc::pipe(st.as_mut_ptr()) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            libc::fcntl(st[0], libc::F_SETFD, libc::FD_CLOEXEC);
            libc::fcntl(st[1], libc::F_SETFD, libc::FD_CLOEXEC);
            match libc::fork() {
                -1 => return Err(std::io::Error::last_os_error()),
                0 => {}
                _ => {
                    // The spawned child. 98 means the shell died without a status.
                    close_from_3(&[st[0]]);
                    let mut code = 98u8;
                    libc::read(st[0], (&raw mut code).cast(), 1);
                    libc::_exit(libc::c_int::from(code));
                }
            }
            // The shell.
            libc::close(st[0]);
            libc::setsid();
            libc::ioctl(0, libc::TIOCSCTTY as _, 0);
            let job = libc::fork();
            if job < 0 {
                libc::_exit(96);
            }
            if job == 0 {
                libc::setpgid(0, 0);
                while !background && libc::tcgetpgrp(0) != libc::getpid() {
                    libc::sched_yield();
                }
                return Ok(());
            }
            // `spawn` returns once every copy of its exec-error pipe is closed, and `finish`
            // once every copy of stdout and stderr is.
            close_from_3(&[st[1], gate]);
            libc::close(1);
            libc::close(2);
            // The shell changes the terminal from the background.
            libc::signal(libc::SIGTTOU, libc::SIG_IGN);
            libc::setpgid(job, job);
            if !background {
                libc::tcsetpgrp(0, job);
            }
            let mut status = 0;
            // 97: the wait failed. 99: a signal ended the job.
            let code: u8 = loop {
                if libc::waitpid(job, &mut status, libc::WUNTRACED) != job {
                    break 97;
                }
                if !libc::WIFSTOPPED(status) {
                    break if libc::WIFEXITED(status) {
                        libc::WEXITSTATUS(status) as u8
                    } else {
                        99
                    };
                }
                let mut t: libc::termios = std::mem::zeroed();
                libc::tcgetattr(0, &mut t);
                t.c_lflag |= libc::ECHO | libc::ICANON;
                libc::tcsetattr(0, libc::TCSANOW, &t);
                libc::tcsetpgrp(0, job);
                libc::kill(job, libc::SIGCONT);
            };
            libc::write(st[1], (&raw const code).cast(), 1);
            libc::close(st[1]);
            // Until the guard drops or the test process dies, which both end the pipe.
            let mut byte = 0u8;
            while libc::read(gate, (&raw mut byte).cast(), 1) > 0 {}
            libc::_exit(0)
        });
    }
    Session(release)
}

/// Ctrl-Z at the prompt does not stop it, so no shell turns echo back on before the key is
/// typed.
#[test]
fn a_suspend_key_at_the_prompt_does_not_unhide_the_key() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("c.json");
    let mut pty = Pty::new();
    let mut c = prompt(&pty, &config);
    let _session = as_a_job(&mut c, false);
    let child = c.spawn().unwrap();
    pty.wait_echo(false);
    pty.type_in(b"\x1a");
    // A stopped prompt has echo back within this; one that ignores the key never does.
    for _ in 0..50 {
        if pty.echo() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    pty.type_in(format!("{KEY}\n").as_bytes());
    let out = finish(child);
    assert!(
        out.status.success(),
        "{:?} {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(std::fs::read_to_string(&config).unwrap().contains(KEY));
    let echoed = pty.echoed();
    assert!(
        !String::from_utf8_lossy(&echoed).contains(KEY),
        "the key was echoed: {echoed:?}"
    );
}

/// `bx config set-key &`, then `fg`: the prompt starts while the shell's line editor holds the
/// terminal. It waits for the terminal, hides the key, and leaves the modes `fg` set.
#[test]
fn a_prompt_started_in_the_background_hides_the_key_once_it_has_the_terminal() {
    const BOTH: libc::tcflag_t = libc::ECHO | libc::ICANON;
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("c.json");
    let mut pty = Pty::new();
    pty.clear(BOTH);
    let mut c = prompt(&pty, &config);
    let _session = as_a_job(&mut c, true);
    let child = c.spawn().unwrap();
    // Hidden in the foreground within this; a prompt that kept the editor's modes never is.
    for _ in 0..500 {
        if pty.lflag() & BOTH == libc::ICANON {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    pty.type_in(format!("{KEY}\n").as_bytes());
    let out = finish(child);
    assert!(
        out.status.success(),
        "{:?} {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(std::fs::read_to_string(&config).unwrap().contains(KEY));
    assert_eq!(pty.lflag() & BOTH, BOTH, "the editor's modes were restored");
    let echoed = pty.echoed();
    assert!(
        !String::from_utf8_lossy(&echoed).contains(KEY),
        "the key was echoed: {echoed:?}"
    );
}

/// A background prompt that cannot be stopped (`SIGTTIN` ignored) never gets the terminal: it
/// says the input is visible and leaves the modes alone, and its read fails as the kernel rules.
#[test]
fn a_background_prompt_that_cannot_stop_leaves_the_terminal_alone() {
    use std::os::unix::process::CommandExt;
    const BOTH: libc::tcflag_t = libc::ECHO | libc::ICANON;
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("c.json");
    let mut pty = Pty::new();
    pty.clear(BOTH);
    // Typed ahead: a prompt that took the terminal would read it and exit 0.
    pty.type_in(format!("{KEY}\n").as_bytes());
    let mut c = prompt(&pty, &config);
    let _session = as_a_job(&mut c, true);
    // SAFETY: async-signal-safe; runs in the job, after `as_a_job`'s fork.
    unsafe {
        c.pre_exec(|| {
            libc::signal(libc::SIGTTIN, libc::SIG_IGN);
            Ok(())
        });
    }
    let out = finish(c.spawn().unwrap());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("(input will be visible"), "{stderr}");
    assert!(!config.exists());
    assert_eq!(pty.lflag() & BOTH, 0, "the terminal's modes were changed");
}

/// A terminal out of canonical mode delivers a line of any length. One that fills the limit is
/// refused and nothing is saved.
#[test]
fn a_line_too_long_to_be_a_key_is_refused_at_the_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("c.json");
    let mut pty = Pty::new();
    pty.clear(libc::ICANON);
    let child = prompt(&pty, &config).spawn().unwrap();
    pty.wait_echo(false);
    pty.type_in(format!("{}\n", "a".repeat(4200)).as_bytes());
    let out = finish(child);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("too long for a key"), "{stderr}");
    assert!(!config.exists());
    assert!(pty.echo(), "echo left off");
}

/// `bx council set-key` uses the same prompt. In the same background job it says the input is
/// visible, saves nothing and leaves the terminal's modes alone.
#[test]
fn a_background_council_prompt_that_cannot_stop_says_the_input_is_visible() {
    use std::os::unix::process::CommandExt;
    const BOTH: libc::tcflag_t = libc::ECHO | libc::ICANON;
    let dir = tempfile::tempdir().unwrap();
    let mut pty = Pty::new();
    pty.clear(BOTH);
    pty.type_in(b"sk-proj-typedahead000000000000\n");
    let mut c = bx_in(dir.path());
    c.args(["council", "set-key", "--via", "openai"])
        .stdin(pty.stdin());
    let _session = as_a_job(&mut c, true);
    // SAFETY: async-signal-safe; runs in the job, after `as_a_job`'s fork.
    unsafe {
        c.pre_exec(|| {
            libc::signal(libc::SIGTTIN, libc::SIG_IGN);
            Ok(())
        });
    }
    let out = finish(c.spawn().unwrap());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("(input is visible"), "{stderr}");
    assert!(!dir.path().join("brave-search/council.json").exists());
    assert_eq!(pty.lflag() & BOTH, 0, "the terminal's modes were changed");
}

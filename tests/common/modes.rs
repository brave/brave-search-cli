// The policy for a test that plants a file mode to cause a failure. Its own file, so the unit
// tests share it by `include!`.

/// Whether a file mode can deny this process. Root reads, writes and unlinks through any mode,
/// so such a test has nothing to observe: it prints one `skipped:` line and returns.
pub fn modes_bind() -> bool {
    use std::os::unix::fs::PermissionsExt;
    let probe = tempfile::NamedTempFile::new().unwrap();
    std::fs::set_permissions(probe.path(), std::fs::Permissions::from_mode(0o000)).unwrap();
    let bind = std::fs::File::open(probe.path()).is_err();
    if !bind {
        eprintln!("skipped: file modes do not bind this process (root?)");
    }
    bind
}

//! The repository is public and its examples are generic (AGENTS.md,
//! invariant 20). These checks catch two common shapes of deployment-specific
//! data in tracked files: private (RFC 1918) IPv4 addresses and home
//! directories of a real user. They cannot catch everything (entity ids,
//! host names, ids from someone's services); review still has to.

use std::path::Path;
use std::process::Command;

/// Tracked files that are not checked: release-please's history and the
/// licence text.
const SKIPPED: &[&str] = &["CHANGELOG.md", "LICENSE"];

/// `(file, address)` pairs allowed to hold a private address, each with a
/// comment saying why. Keep this tiny: examples use the documentation ranges
/// (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24, RFC 5737) or host names
/// like `mac.local` instead.
const PRIVATE_IPV4_ALLOWED: &[(&str, &str)] = &[];

/// The only user name allowed in example home directories
/// (`/Users/you/...`, `/home/you/...`).
const PLACEHOLDER_USER: &str = "you";

/// The tracked files (relative paths), or `None` when git is not available
/// (outside CI only: a source tarball has no `.git`).
fn tracked_files(root: &Path) -> Option<Vec<String>> {
    let out = Command::new("git")
        .args(["ls-files", "-z"])
        .current_dir(root)
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    Some(
        out.stdout
            .split(|b| *b == 0)
            .filter(|p| !p.is_empty())
            .map(|p| String::from_utf8_lossy(p).into_owned())
            .collect(),
    )
}

/// Dotted quads in the RFC 1918 ranges (10/8, 172.16/12 and 192.168/16;
/// written short here so this file passes its own check).
fn private_ipv4_addresses(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    for word in text.split(|c: char| !(c.is_ascii_digit() || c == '.')) {
        let word = word.trim_matches('.');
        let octets: Vec<u8> = word
            .split('.')
            .map_while(|p| {
                (!p.is_empty() && p.len() <= 3)
                    .then(|| p.parse().ok())
                    .flatten()
            })
            .collect();
        if octets.len() != 4 || word.split('.').count() != 4 {
            continue;
        }
        let private = match octets[..] {
            [10, ..] => true,
            [172, b, ..] => (16..=31).contains(&b),
            [192, 168, ..] => true,
            _ => false,
        };
        if private {
            found.push(word.to_string());
        }
    }
    found
}

/// Home directories (`/Users/<name>/`, `/home/<name>/`) of anyone but the
/// placeholder user.
fn personal_home_paths(text: &str) -> Vec<String> {
    let name_char = |c: char| c.is_ascii_alphanumeric() || "._-".contains(c);
    let mut found = Vec::new();
    for prefix in ["/Users/", "/home/"] {
        for (at, _) in text.match_indices(prefix) {
            let rest = &text[at + prefix.len()..];
            let name: String = rest.chars().take_while(|c| name_char(*c)).collect();
            if !name.is_empty() && rest[name.len()..].starts_with('/') && name != PLACEHOLDER_USER {
                found.push(format!("{prefix}{name}/"));
            }
        }
    }
    found
}

#[test]
fn detectors_work() {
    // Built at run time so this file passes its own check.
    let ten = format!("{}.1.2.3", 10);
    let one72 = format!("{}.31.0.9", 172);
    let one92 = format!("{}.168.0.1", 192);
    let text = format!("a {ten}:80, b http://{one72}/x and {one92}.");
    assert_eq!(private_ipv4_addresses(&text), vec![ten, one72, one92]);
    // Public, documentation and other addresses, versions and longer runs.
    assert!(
        private_ipv4_addresses(
            "172.32.0.1 172.15.0.1 192.0.2.10 198.51.100.7 8.8.8.8 v1.2.3 1.10.1.1.1 999.1.1.1"
        )
        .is_empty()
    );

    let someone = format!("/{}/{}/models", "Users", "someone");
    let other = format!("~ and /{}/{}/src", "home", "other.name");
    assert_eq!(
        personal_home_paths(&format!("{someone} {other}")),
        vec![
            format!("/{}/someone/", "Users"),
            format!("/{}/other.name/", "home")
        ]
    );
    assert!(
        personal_home_paths("/Users/you/models /home/you/x /Users/<user>/ /home/ $HOME").is_empty()
    );
}

#[test]
fn tracked_files_hold_no_private_addresses_or_home_paths() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let Some(files) = tracked_files(root) else {
        assert!(
            std::env::var_os("CI").is_none(),
            "git ls-files failed in CI: the check would not run"
        );
        eprintln!("git ls-files failed; not a checkout, skipping");
        return;
    };
    assert!(files.len() > 10, "too few tracked files: {files:?}");
    let mut problems = Vec::new();
    for file in &files {
        if SKIPPED.contains(&file.as_str()) {
            continue;
        }
        // Binary files (the test recording) are not text.
        let Ok(text) = std::fs::read_to_string(root.join(file)) else {
            continue;
        };
        for ip in private_ipv4_addresses(&text) {
            if !PRIVATE_IPV4_ALLOWED.contains(&(file.as_str(), ip.as_str())) {
                problems.push(format!(
                    "{file}: private address {ip} (use 192.0.2.x or a host name)"
                ));
            }
        }
        for path in personal_home_paths(&text) {
            problems.push(format!(
                "{file}: home directory {path} (use /Users/{PLACEHOLDER_USER}/ or \
                 /home/{PLACEHOLDER_USER}/)"
            ));
        }
    }
    assert!(
        problems.is_empty(),
        "the repository is public; keep examples generic (AGENTS.md, \
         invariant 20):\n{}",
        problems.join("\n")
    );
}

//! The build script of this crate, run in a small crate of its own.

use std::path::Path;
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Git sets these for its hooks. They would lead `git` out of the test's own
/// repository.
const REPOSITORY_VARIABLES: [&str; 6] = [
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_NAMESPACE",
];

fn stdout(command: &mut Command) -> String {
    for name in REPOSITORY_VARIABLES {
        command.env_remove(name);
    }
    let output = command.output().expect("start the command");
    assert!(
        output.status.success(),
        "{command:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().to_string()
}

fn git(checkout: &Path, arguments: &[&str]) -> String {
    stdout(
        Command::new("git")
            .current_dir(checkout)
            .args(["-c", "user.name=test", "-c", "user.email=test@localhost"])
            .args(["-c", "commit.gpgsign=false"])
            .args(arguments),
    )
}

fn built_sha(checkout: &Path) -> String {
    stdout(Command::new(env!("CARGO")).current_dir(checkout).args([
        "run",
        "--quiet",
        "--offline",
        "--target-dir",
        "target",
    ]))
}

#[test]
fn a_commit_on_a_packed_branch_changes_the_recorded_commit() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let checkout =
        std::env::temp_dir().join(format!("build-git-sha-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(checkout.join("src")).unwrap();
    for (name, text) in [
        (
            "Cargo.toml",
            "[package]\nname = \"probe\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
             [features]\ncapnp-wire = []\n\n[workspace]\n",
        ),
        (
            "src/main.rs",
            "fn main() { println!(\"{}\", env!(\"SPECTRAL_INSTANTON_GIT_SHA\")); }\n",
        ),
        ("build.rs", include_str!("../build.rs")),
    ] {
        std::fs::write(checkout.join(name), text).unwrap();
    }
    git(&checkout, &["init", "--quiet"]);
    git(&checkout, &["checkout", "--quiet", "-b", "topic/packed"]);
    git(&checkout, &["add", "Cargo.toml", "src", "build.rs"]);
    git(&checkout, &["commit", "--quiet", "-m", "first"]);
    git(&checkout, &["pack-refs", "--all"]);
    let first = git(&checkout, &["rev-parse", "HEAD"]);
    assert_eq!(built_sha(&checkout), first);

    // Cargo compares modification times, some file systems keep seconds.
    std::thread::sleep(Duration::from_millis(1100));
    git(
        &checkout,
        &["commit", "--quiet", "--allow-empty", "-m", "second"],
    );
    let second = git(&checkout, &["rev-parse", "HEAD"]);
    assert_ne!(first, second);
    assert_eq!(built_sha(&checkout), second);

    std::fs::remove_dir_all(checkout).unwrap();
}

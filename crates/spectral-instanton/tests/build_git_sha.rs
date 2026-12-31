//! The build script of this crate, run in a small crate of its own.

use std::path::{Path, PathBuf};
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

/// The commit that the program of a checkout prints. `cargo test` hands the path
/// of its own checkout on, and that would hide the one of the test's checkout.
fn built_sha(checkout: &Path, target: &Path) -> String {
    stdout(
        Command::new(env!("CARGO"))
            .current_dir(checkout.join("crate"))
            .env_remove("SPECTRAL_INSTANTON_CHECKOUT")
            .args(["run", "--quiet", "--offline", "--target-dir"])
            .arg(target),
    )
}

/// A folder with a repository in `first`, whose only commit has a crate with
/// this build script. The crate lies below the root of the repository, as this
/// one does: Cargo tells two checkouts apart by files inside the package.
fn probe() -> (PathBuf, PathBuf) {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let folder = std::env::temp_dir().join(format!("build-git-sha-{}-{nonce}", std::process::id()));
    let checkout = folder.join("first");
    let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.cargo/config.toml");
    let config =
        std::fs::read_to_string(config).expect("the Cargo configuration of the repository");
    for (name, text) in [
        (
            "crate/Cargo.toml",
            "[package]\nname = \"probe\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
             [features]\ncapnp-wire = []\n\n[workspace]\n",
        ),
        (
            "crate/src/main.rs",
            "fn main() { println!(\"{}\", env!(\"SPECTRAL_INSTANTON_GIT_SHA\")); }\n",
        ),
        ("crate/build.rs", include_str!("../build.rs")),
        (".cargo/config.toml", &config),
    ] {
        let file = checkout.join(name);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    }
    git(&checkout, &["init", "--quiet"]);
    git(&checkout, &["checkout", "--quiet", "-b", "topic/packed"]);
    git(&checkout, &["add", "crate", ".cargo"]);
    git(&checkout, &["commit", "--quiet", "-m", "first"]);
    (folder, checkout)
}

/// An empty commit, a second after the last build: Cargo compares modification
/// times, and some file systems keep only seconds.
fn commit_again(checkout: &Path) -> String {
    std::thread::sleep(Duration::from_millis(1100));
    git(
        checkout,
        &["commit", "--quiet", "--allow-empty", "-m", "second"],
    );
    git(checkout, &["rev-parse", "HEAD"])
}

#[test]
fn a_commit_on_a_packed_branch_changes_the_recorded_commit() {
    let (folder, checkout) = probe();
    let target = folder.join("target");
    git(&checkout, &["pack-refs", "--all"]);
    let first = git(&checkout, &["rev-parse", "HEAD"]);
    assert_eq!(built_sha(&checkout, &target), first);

    let second = commit_again(&checkout);
    assert_ne!(first, second);
    assert_eq!(built_sha(&checkout, &target), second);

    std::fs::remove_dir_all(folder).unwrap();
}

#[test]
fn checkouts_with_one_target_directory_record_their_own_commits() {
    let (folder, checkout) = probe();
    let target = folder.join("target");
    let other = folder.join("second");
    git(
        &checkout,
        &[
            "worktree",
            "add",
            "--quiet",
            "--detach",
            other.to_str().unwrap(),
        ],
    );
    let first = git(&checkout, &["rev-parse", "HEAD"]);
    let second = commit_again(&other);
    assert_ne!(first, second);
    // Every file of both checkouts is older than the first build.
    std::thread::sleep(Duration::from_millis(1100));
    for _ in 0..2 {
        assert_eq!(built_sha(&checkout, &target), first);
        assert_eq!(built_sha(&other, &target), second);
    }

    std::fs::remove_dir_all(folder).unwrap();
}

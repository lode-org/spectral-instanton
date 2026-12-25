# Contributing to spectral-instanton

Bug reports, fixes and pages for the manual are welcome.
Report a security problem as [SECURITY.md](SECURITY.md) describes, not in a public issue.

## Check a change

```sh
cargo fmt --check
cargo clippy --locked --all-targets
cargo test --release --locked
```

## Send a change

The [guide that all sister projects share](https://github.com/stackhands/.github/blob/main/CONTRIBUTING.md) describes branches, commit messages, changelog fragments and the checks of a pull request.

Changelog fragments go to `newsfragments`.

The [release guide](https://github.com/stackhands/.github/blob/main/RELEASING.md) describes how a new version comes out.

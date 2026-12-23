# Security Policy

## Supported versions

| Version | Supported |
|---------|-----------|
| Newest `vX.Y.Z` tag on `main` | Yes |
| Older tags | No, please upgrade to the newest tag |

The crates are used from this repository and are not published on a package
registry. A fix is released as a new tag and described in
[CHANGELOG.md](CHANGELOG.md).

## Reporting a vulnerability

Please do not open a public issue for a vulnerability that is not fixed. Write
to the maintainer, Rohit Goswami, at rgoswami@ieee.org.

Include the tag or commit, the steps that show the problem, its effect, and a
fix if you have one.

## Scope

In scope: memory errors that the safe Rust interface or the Python module can
reach, and errors in the `unsafe` code around LAPACK, DLPack tensors and the
shared libraries that are loaded at run time.

A configuration file is trusted like a program. It can name shared libraries
(`library`, `engine` and `capi` in the `[pes]` tables), which are loaded and run
with the rights of the user, and the research programs start the commands and
the engines given on their command line. Do not run a configuration from a
source you do not trust. That such a file can run code is not a vulnerability.

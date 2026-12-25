# Richardson instanton survey

Survey cutoff: 19 November 2026.

This directory audits whether the `cold-shooting` implementation goes beyond
the instanton regimes treated by Jeremy O. Richardson and collaborators. It
separates four claims that must not be conflated:

1. an equation or physical regime exists in the literature;
2. this repository contains the required numerical infrastructure;
3. this repository implements the complete rate or splitting expression; and
4. that implementation has been validated against an independent referee.

The survey contains:

- `bibliography.md`: DOI-identified papers, regime, equations, saddle-point
  construction, validation systems, and reported exact-quantum comparisons;
- `gap-matrix.md`: repository symbols and evidence mapped to each regime;
- `implementation-plans.md`: ranked gaps and fair validation protocols; and
- `source-ledger.md`: claim-level locations in primary sources, including
  explicit `unverified` labels where the source could not be inspected.

Root `refs.bib` contains entries for all 50 DOI-bearing works in the survey.

## Evidence rules

- A DOI identifies a work but does not verify an equation, page, table, or
  numerical claim.
- Every literature number must carry a DOI and a page, equation, figure, or
  table locator. Numbers lacking both are omitted or marked `unverified`.
- Repository measurements are identified as repository evidence, not
  attributed to a paper.
- “Exact quantum” is reserved for a converged solution of a stated model
  Hamiltonian. Analytic semiclassical, finite-bead, cross-implementation, and
  internal-consistency checks are labelled separately.
- “Implemented” requires an externally reachable rate or splitting path, not
  merely a PES abstraction, optimizer, determinant routine, or test fixture.
- “Beyond Richardson” requires a fair head-to-head comparison in the same
  normalization, Hamiltonian, PES information model, convergence target, and
  hardware policy. A spectral representation alone is not proof.

## Executive finding

The branch implements dealiased cosine and chirped paths for leading
canonical single-surface instantons, matrix-free fluctuation machinery, a
separate finite-bead RPI implementation, an exact one-dimensional Eckart
referee, and an unconditional surrogate-orbit driver with feature-gated GPR
adapters.

It also has golden-rule and arbitrary-coupling nonadiabatic rates, a uniform
rate through the crossover for the Eckart barrier and the first correction to
the ring-polymer instanton (RPI+PC). These were added after the survey and are
checked on models, see `gap-matrix.md`.

It does **not** go beyond Richardson in every physical regime. Microcanonical
rates of molecules, the multidimensional all-temperature uniform formula,
general molecular splittings, branch-point and conical-intersection theory, and
condensed-phase baths are absent.

## Search limitation

The requested bulk deep-research command was unavailable in the build
environment (`parallel-cli: command not found`). The survey therefore used
targeted web search, publisher/institutional metadata, accessible primary full
text, and reference-list cross-checks. Equation and numerical fields that
could not be checked in primary text remain explicitly `unverified`; the
corpus is not a formal bibliometric proof.

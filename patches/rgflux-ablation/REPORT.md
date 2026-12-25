# rgflux-ablation

Base `b9cd74257827916ebcdbfc276b69b95be6dad87d`, the head of `origin/feat/plane-chains`. Thirteen patches, `0001` through `0013`.

## Decision

No start rule is admissible. A rule is admissible when, on every deciding cell of surfaces 1, 2, 5 and 6, each force column and each torque column of the accepted runs has 95% Student coverage at least 0.90 and a root-mean-square miss at most 1.2 times the mean reported error. Degrees of freedom come from `chain_samples`. An exact zero miss and an exact zero error count as ratio 1 and coverage 1. Surfaces 3 and 4 are printed and do not decide.

The table is what this command printed, 1000 seeds a cell, the crate defaults for records, burn-in, step and stride, four chains:

```
cargo test --release --offline --test equilibration_repair -- --ignored --nocapture --test-threads=8
```

The search (V0) fails five deciding columns and is the closest: tilt `a=4 b=0.5` torque 0.914264 / 0.831341; tilt `a=4 b=1.5` torque 1.331934 / 0.906504; tilt `a=8 b=1.5` force 1.390630 / 0.967314 and torque 2.061214 / 0.396323; wide `a=4` torque 0.802197 / 0.899894. Mirror pairs (V1) fail nine deciding columns, including the symmetric barrier. A repeated start (V2) fails seventeen. Mirror pairs whose warm-up tail enters the comparison (V3) fail nine. The default stays `ChainRule::Search` (`src/ohtst/sample.rs:78`).

The other three rules stay on `ChainRule` so `start_rule_table` reprints every cell. `drive_chains` (`src/ohtst/sample.rs:3226`) is therefore still the search. No constant was added to carry the cells the search misses. A well that no chain enters is not seen by any comparison of the chains; name it in `starts` (`src/ohtst/sample.rs:1822`). The tilted barrier is that limit.

## What changed

- A metric uses the same chain count as unit mass. `planned_chains` (`src/ohtst/sample.rs:2850`) had returned one chain whenever a metric was set. The eight-seed probe recorded in patch 0002 left the virial mean on the target for the search, a long warm-up, a matched short step and GHMC, and the correlation time fell when the metric was carried. Removing the early return is the repair.
- `time_ordered` (`src/ohtst/sample.rs:2737`) places the first half of every chain before the second half. The force test is one comparison, `pooled_force_report` (`src/ohtst/sample.rs:2799`). The torque uses the same order, and the report stores that test. `windowed_effective_count` (`src/ohtst/sample.rs:2759`) is the discard `equilibrate` maximizes. The effective count is the sum of those counts, so a short chain whose full-series time hits the lag cap is kept when the window clears the block floor.
- The centroid uses the whole zero-lugsail factor, the same factor as the force and the torque (`src/ohtst/sample.rs:2706`). The 48-seed test writes its band as the central 0.99 of `sqrt(chi-square / n)`.
- With `burn_in == 0`, `sample_plane` requires `N / tau >= 2 k^2` with `k = 4`, the split-half multiple (`src/ohtst/sample.rs:3804`). The bound uses each chain's own time. The engine path still uses twelve correlation times, or twenty-four when the estimated time is at least four records (`src/ohtst/sample.rs:2247`).
- Rank-normalized R-hat is removed. `integrated_correlation` (`src/ohtst/convergence.rs:59`) calls `rgsaddle::stats::autocorr_time`. On the series in `the_shared_autocorrelation_matches_the_local_sum` the sums agree, including a two-level series of 40 records whose time is 6.815527358721208 and whose autocorrelation is still positive at the lag cap. The shared function does not return that flag, so the flag stays beside the call.
- The C API drop-result test warms one step (`src/capi/ohtst.rs:1021`). Four records and no warm-up fail the half-error bound, so that first sample would not be a result to drop.

## Breaking changes

`cargo semver-checks --baseline-rev v3.0.0 --default-features`, and the same command with `--features capi,rgpot,rgpot-session`, each report 235 checks passed, 44 skipped, and no semver update required. `ChainRule` is a new public enum on the non-exhaustive config. The tool's own default feature set also enables `lammpc`, which did not build here because that library is absent. That attempt is not a semver result.

## Gates

- `cargo fmt --all -- --check`: pass.
- `cargo clippy --locked --all-targets -- -D warnings` on stable: pass.
- `cargo clippy --locked --all-targets --features capi,rgpot,rgpot-session -- -D warnings` on stable: pass.
- Those two clippy commands with `RUSTUP_TOOLCHAIN=1.89.0`: pass.
- `cargo test --locked`: 781 passed, 0 failed, 54 ignored, summed from the test-result lines.
- `cargo test --locked --features capi,rgpot,rgpot-session`: 841 passed, 0 failed, 62 ignored, summed the same way.
- The ignored equilibration command above: 7 passed, 0 failed, 0 ignored, 8 filtered out. On that run the slow torque, 4998 accepted seeds, had ratio 0.9917286390793724.
- `ci/check_rustdoc.sh`: pass.
- `ci/check_links.py`: pass. It reported the docs and 87 DOIs.
- `docs/check_paths.py`: pass.
- `ci/check_dependency_pins.py`: fail, and the pins are unchanged. rgmin and rgsaddle at the pinned versions ask for another rgsafemath-core.

## Table

Columns after the role: refused share, force ratio, force coverage, torque ratio, torque coverage, centroid ratio, centroid coverage, mean surface calls. `decide` is a cell the bar applies to.

barrier a=2        V0 decide 0.041000 0.997992 0.946820 1.048426 0.905109 0.997992 0.946820 11543.073
barrier a=2        V1 decide 0.002000 1.055679 0.927856 1.053245 0.892786 1.055679 0.927856 12006.000
barrier a=2        V2 decide 0.003000 1.078470 0.930792 1.056289 0.888666 1.078470 0.930792 12004.000
barrier a=2        V3 decide 0.002000 1.054683 0.927856 1.057891 0.892786 1.054683 0.927856 12006.000
barrier a=4        V0 decide 0.191000 0.852059 0.939431 0.794423 0.907293 0.852059 0.939431 11231.618
barrier a=4        V1 decide 0.010000 0.838088 0.930303 0.816429 0.903030 0.838088 0.930303 12006.000
barrier a=4        V2 decide 0.010000 0.975073 0.914141 0.962064 0.897980 0.975073 0.914141 12004.000
barrier a=4        V3 decide 0.010000 0.834772 0.930303 0.886091 0.902020 0.834772 0.930303 12006.000
barrier a=6        V0 decide 0.045000 0.613920 0.982199 0.670378 0.953927 0.613920 0.982199 11769.941
barrier a=6        V1 decide 0.001000 0.411710 0.983984 0.673858 0.905906 0.411710 0.983984 12006.000
barrier a=6        V2 decide 0.000000 0.850880 0.901000 1.155921 0.885000 0.850880 0.901000 12004.000
barrier a=6        V3 decide 0.001000 0.412651 0.982983 0.819182 0.902903 0.412651 0.982983 12006.000
barrier a=8        V0 decide 0.010000 0.585403 0.993939 0.652756 0.993939 0.585403 0.993939 11978.338
barrier a=8        V1 decide 0.001000 0.183732 0.998999 0.883238 0.834835 0.183732 0.998999 12006.000
barrier a=8        V2 decide 0.000000 0.820211 0.895000 1.365989 0.830000 0.820211 0.895000 12004.000
barrier a=8        V3 decide 0.001000 0.183636 0.998999 1.139805 0.834835 0.183636 0.998999 12006.000
barrier a=12       V0 decide 0.000000 0.603590 0.999000 0.657715 1.000000 0.603590 0.999000 12022.461
barrier a=12       V1 decide 0.000000 0.025601 1.000000 1.509595 0.660000 0.025601 1.000000 12006.000
barrier a=12       V2 decide 0.000000 0.871262 0.878000 1.452642 0.760000 0.871262 0.878000 12004.000
barrier a=12       V3 decide 0.000000 0.025597 1.000000 1.550827 0.660000 0.025597 1.000000 12006.000
tilt a=4 b=0.5     V0 decide 0.247000 0.842348 0.969456 0.914264 0.831341 0.842348 0.969456 11320.960
tilt a=4 b=0.5     V1 decide 0.013000 0.951367 0.906788 1.068704 0.839919 0.951367 0.906788 12006.000
tilt a=4 b=0.5     V2 decide 0.009000 0.970493 0.898083 1.087116 0.829465 0.970493 0.898083 12004.000
tilt a=4 b=0.5     V3 decide 0.013000 0.943699 0.906788 1.148910 0.827761 0.943699 0.906788 12006.000
tilt a=4 b=1.5     V0 decide 0.754000 1.104089 0.971545 1.331934 0.906504 1.104089 0.971545 11800.285
tilt a=4 b=1.5     V1 decide 0.000000 1.296502 0.724000 1.377729 0.719000 1.296502 0.724000 12006.000
tilt a=4 b=1.5     V2 decide 0.001000 1.299522 0.727728 1.377820 0.716717 1.299522 0.727728 12004.000
tilt a=4 b=1.5     V3 decide 0.000000 1.311187 0.723000 1.382412 0.716000 1.311187 0.723000 12006.000
tilt a=8 b=0.5     V0 decide 0.003000 0.910524 0.996991 0.594036 0.964895 0.910524 0.996991 11975.291
tilt a=8 b=0.5     V1 decide 0.001000 0.630379 0.986987 1.392721 0.332332 0.630379 0.986987 12006.000
tilt a=8 b=0.5     V2 decide 0.000000 1.055225 0.880000 1.063004 0.575000 1.055225 0.880000 12004.000
tilt a=8 b=0.5     V3 decide 0.001000 0.630161 0.986987 2.251743 0.313313 0.630161 0.986987 12006.000
tilt a=8 b=1.5     V0 decide 0.021000 1.390630 0.967314 2.061214 0.396323 1.390630 0.967314 11958.554
tilt a=8 b=1.5     V1 decide 0.000000 1.146764 0.942000 2.345827 0.514000 1.146764 0.942000 12006.000
tilt a=8 b=1.5     V2 decide 0.000000 1.468768 0.836000 2.061554 0.528000 1.468768 0.836000 12004.000
tilt a=8 b=1.5     V3 decide 0.000000 1.146439 0.942000 2.446945 0.502000 1.146439 0.942000 12006.000
shift a=4          V0 report 0.102000 0.952018 0.912027 0.928334 0.890869 0.952018 0.912027 11193.157
shift a=4          V1 report 0.021000 1.039464 0.908069 0.947910 0.919305 1.039464 0.908069 12006.000
shift a=4          V2 report 0.019000 1.085501 0.904179 1.033435 0.905199 1.085501 0.904179 12004.000
shift a=4          V3 report 0.021000 1.054775 0.905005 0.957013 0.923391 1.054775 0.905005 12006.000
shift a=8          V0 report 0.004000 1.149916 0.975904 0.646736 0.980924 1.149916 0.975904 11976.371
shift a=8          V1 report 0.000000 10.940518 0.146000 9.609916 0.177000 10.940518 0.146000 12006.000
shift a=8          V2 report 0.001000 10.477587 0.146146 9.146025 0.188188 10.477587 0.146146 12004.000
shift a=8          V3 report 0.000000 11.367303 0.145000 9.947379 0.177000 11.367303 0.145000 12006.000
sextic B=3         V0 report 0.028000 1.020163 0.944444 1.107387 0.915638 1.020163 0.944444 11345.824
sextic B=3         V1 report 0.005000 1.056991 0.934673 1.114598 0.906533 1.056991 0.934673 12006.000
sextic B=3         V2 report 0.003000 1.096036 0.914744 1.135792 0.893681 1.096036 0.914744 12004.000
sextic B=3         V3 report 0.005000 1.053621 0.932663 1.114681 0.906533 1.053621 0.932663 12006.000
sextic B=6         V0 report 0.006000 1.052633 0.982897 2.751689 0.556338 1.052633 0.982897 11532.383
sextic B=6         V1 report 0.001000 0.980934 0.984985 3.025258 0.495495 0.980934 0.984985 12006.000
sextic B=6         V2 report 0.003000 1.138426 0.986961 3.074040 0.515547 1.138426 0.986961 12004.000
sextic B=6         V3 report 0.001000 1.011037 0.981982 3.041067 0.491491 1.011037 0.981982 12006.000
wide a=4           V0 decide 0.061000 0.836240 0.945687 0.802197 0.899894 0.836240 0.945687 11818.716
wide a=4           V1 decide 0.001000 0.880816 0.932933 0.854132 0.911912 0.880816 0.932933 12006.000
wide a=4           V2 decide 0.010000 0.991648 0.912121 0.939368 0.909091 0.991648 0.912121 12004.000
wide a=4           V3 decide 0.001000 0.879831 0.933934 0.928235 0.910911 0.879831 0.933934 12006.000
wide a=8           V0 decide 0.009000 0.602739 0.997982 0.653228 0.989909 0.602739 0.997982 12002.784
wide a=8           V1 decide 0.002000 0.179628 1.000000 0.870270 0.723447 0.179628 1.000000 12006.000
wide a=8           V2 decide 0.001000 0.847858 0.876877 1.496158 0.777778 0.847858 0.876877 12004.000
wide a=8           V3 decide 0.002000 0.179601 1.000000 1.137240 0.723447 0.179601 1.000000 12006.000
isotropic 3        V0 decide 0.000000 1.000000 1.000000 1.000000 1.000000 0.978258 0.943000 11666.706
isotropic 3        V1 decide 0.000000 1.000000 1.000000 1.000000 1.000000 0.979762 0.951000 12006.000
isotropic 3        V2 decide 0.000000 1.000000 1.000000 1.000000 1.000000 0.976192 0.957000 12004.000
isotropic 3        V3 decide 0.000000 1.000000 1.000000 1.000000 1.000000 0.979762 0.951000 12006.000
isotropic 12       V0 decide 0.000000 1.000000 1.000000 1.000000 1.000000 0.961929 0.960000 12014.986
isotropic 12       V1 decide 0.000000 1.000000 1.000000 1.000000 1.000000 0.966927 0.950000 12006.000
isotropic 12       V2 decide 0.000000 1.000000 1.000000 1.000000 1.000000 0.993151 0.957000 12004.000
isotropic 12       V3 decide 0.000000 1.000000 1.000000 1.000000 1.000000 0.966927 0.950000 12006.000
isotropic 60       V0 decide 0.000000 1.000000 1.000000 1.000000 1.000000 0.982321 0.957000 12015.000
isotropic 60       V1 decide 0.000000 1.000000 1.000000 1.000000 1.000000 0.941617 0.957000 12006.000
isotropic 60       V2 decide 0.000000 1.000000 1.000000 1.000000 1.000000 0.959159 0.959000 12004.000
isotropic 60       V3 decide 0.000000 1.000000 1.000000 1.000000 1.000000 0.940881 0.957000 12006.000
slow chain         V0 decide 0.001000 0.962622 0.954955 0.989791 0.954955 0.962622 0.954955 11558.664
slow chain         V1 decide 0.000000 1.007549 0.955000 0.990519 0.943000 1.007549 0.955000 12006.000
slow chain         V2 decide 0.000000 1.008615 0.955000 1.014702 0.946000 1.008615 0.955000 12004.000
slow chain         V3 decide 0.000000 1.007549 0.955000 0.991511 0.943000 1.007549 0.955000 12006.000

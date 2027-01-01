# Cold-ladder checkpoint

Two writers share the SICD magic and the checkpoint refusals.

`write_cold_ladder_checkpoint` replaces one file with the finite rates already
in hand. `read_cold_ladder_checkpoint` returns that prefix. It does not solve
a missing station, and a refused station is not sealed.

`cold_ladder_checkpoint` solves an ordered list of inverse temperatures and
replaces one file after every station. `cold_ladder_resume` reads that file,
returns every stored station, and solves only the stations that are missing.
A refused station is stored as that error. It does not stop the ladder, and
the next recycled or tangent station starts without a seed.

## Prefix file

The path is checked before the replacement. A directory, an empty path, or a
missing parent is a value error and writes nothing. The replacement is a new
sibling opened with `O_EXCL`. A failed write removes that sibling. The named
path appears only after the bytes are in place.

### SICD version 2

The file is little-endian.

| bytes | field |
| --- | --- |
| 4 | magic `SICD` |
| 4 | version, `u32`, value 2 |
| 4 | ISO-HDLC CRC-32 of the version bytes followed by the payload |
| rest | payload |

A short file is truncated. A wrong magic, a version other than 2, 11, 13, 15, 17 or 19,
and a checksum that does not cover the version word and the payload are refused.
Flipping the version word without rebuilding the checksum is a checksum
error. The check value of the ASCII string `123456789` is `0xCBF43926`, a
regression pin of that CRC, not a rate referee.

The payload records the model digest, the masses, the saddle, the saddle
energy, the molecule and periodic flags, the cold options (including the
Jacobi-flow flag), the route, every beta, and one row per stored station.
Bit 0 of the Jacobi-flow byte is that gate and bit 1 is `feast_hill`.
A byte of 0 or 1 resumes on the dense Hill spectrum, and any bit above bit 1 is refused.
A stored rate includes the index products and the optional Jacobi flow.
A row tag of 0 is a finite rate. Any other row tag is refused. A rate that
carries a Dirichlet-to-Neumann record is refused and the named file is left
in place. Version 1 is a different payload and is refused.

A non-finite caller temperature, mass, saddle, or saddle energy is
`SiError::NonFinite`. A non-finite stored rate is
`NumericRefusal::NonFiniteStoredRate`. A different digest is
`CheckpointRefusal::Model`. A different mass, saddle, energy, frame flag, or
option value, compared bit for bit, is `CheckpointRefusal::System`. A
different route or temperature list is a value error. A declared vector,
byte string, Newton trace, or row count is multiplied by its stride and
compared with the unread bytes before any buffer is reserved. That failure
is `CheckpointRefusal::Corrupt`. The count is not passed to
`Vec::with_capacity`.

The stored `bar` is the value that was written. This file does not recompute
it and does not certify `ln kappa`.

Version 11 stores the time map, the amplitude mode, and its coefficient after
the curvature tag and again in each rate body. Version 2 has neither record
and resumes on the analytic chirp with a zero amplitude. Version 13 adds the
optional continuum estimate at the end of each rate body; a rate read from
version 2 or 11 has none. Version 15 adds, after that estimate, whether the
orbit counts as straight; a rate read from an earlier version doesn't say.
Version 17 adds, after that flag, how close the orbit is to meeting another one,
`ColdRate::meeting`; a rate read from an earlier version has none. Version 19 is
the version that is written. It ends each rate with the
[tagged parts](#tagged-parts). Versions 3 through 10, 12, 14, 16, 18 and 20 belong
to the ladder codec below and are refused by this reader.

## Ladder resume

`ColdOptions` applies on every route. `certify.strict` selects the orbit
tolerance, and `grid_map` selects the chirp refit used by a tangent step.
A recycled rung keeps the chirp map stored on its seed. The default map
is the kinetic-moment fit.

The path is checked before the first station. A directory, a missing parent,
or a snapshot step past the last station is a value error and writes nothing.
A refused tangent ladder still writes a snapshot of an earlier station, as
the prefix of refused rows through that station.
The replacement file is a new sibling opened with `O_EXCL`. A failed write
removes that sibling. The named path appears only after the bytes are in
place.

### SICD versions 3 through 10, 12, 14, 16, 18, and 20

The file is little-endian.

| bytes | field |
| --- | --- |
| 4 | magic `SICD` |
| 4 | version, `u32`. Version 20 is written. Versions 3 through 10, 12, 14, 16, and 18 are still read. |
| 4 | CRC-32 of the version bytes followed by the payload |
| rest | payload |

A short file is truncated. A wrong magic, a version other than 3 through 10, 12, 14, 16,
18, or 20, and a checksum that does not cover the version word and the payload are
refused. A count of Schur values, Newton iterates, stored vectors, prediction
points, or station rows is multiplied by its element size with `checked_mul`
before the reader allocates. A product that overflows or does not fit in the
remaining bytes is `SiError::Checkpoint(CheckpointRefusal::Corrupt)`.
Flipping the version word without rebuilding the checksum is a checksum
error.

The payload records the model digest, the masses, the saddle, the saddle energy `e_ts`, the molecule
flag, and, in version 7, the periodic flag. Versions 3 through 6 have no
periodic flag and resume a free system. The payload then records the cold
options, the route, every beta, one row per solved station, and the error rows. Version 6
stores the fluctuation route after the determinant. Version 5 stores the
fluctuation determinant after the strict flag and resumes on shooting.
Versions 3 and 4 have no determinant byte and resume on the uniform Stormer
determinant. Version 7 stores the Fairgrieve-Jepson estimator flag after the
fluctuation byte, then the principal-axis flag, then the slope-rung flag.
Versions 3 through 6 have none of those bytes and resume with them off. Version 8
stores the curvature tag after the slope-rung flag. Versions 3 through 7 resume
on the surface curvature. A row tag of 0 is a rate. The rate's Newton trace grows in version 7 by the
coefficient step norms, the Krylov solver tag, and the Krylov residual.
Versions 3 through 6 leave those fields unset. The rate then stores a flag and,
when set, the Dirichlet-to-Neumann record (`raw`, the estimate, the degree and
gauge numbers, the inertia counts, and the two Schur spectra). Version 7
continues with the Hessian condition, the kink Schur complement, and the three
optional sector-conditioning values. Versions 3 through 6 read those as `0.0`
and `None`. Version 8 then stores the index product count, the optional index
margin, the spectrum bar, and the carried fallback. Versions 3 through 7 leave
those unset. Version 9 stores the Jacobi-flow gate in bit 1 of the certify
byte (bit 0 remains the strict flag, bit 2 is `feast_hill`, and any bit above
bit 2 is refused) and, after the
carried fallback, the projected index products, the optional flow index, and
the optional flow products. Versions 3 through 8 resume with that gate off and
those fields unset. Version 10 stores the time map, the amplitude mode, and
its coefficient after the curvature tag and again in each rate body. Version 9
has neither record. Version 12 stores what version 10 stores, and its
Dirichlet-to-Neumann record adds the sampling, zero-mode and roundoff parts of
the estimate and the residual and curvature error of each kind of zero mode.
The gauged Schur complement is one logarithm there; the earlier versions store
its eigenvalues, are read as their logarithm, and leave the added numbers zero.
Version 14 stores what version 12 stores and, after each rate, its optional
continuum estimate. A rate read from an earlier version has none. Version 16
stores what version 14 stores and, after each rate, whether its orbit counts as
straight. A rate read from an earlier version doesn't say. Version 18 stores
what version 16 stores and, after each rate, its optional `ColdRate::meeting`. A
rate read from an earlier version has none. Version 20 stores what version 18
stores and ends each rate with the [tagged parts](#tagged-parts).
An acc1x refusal is error tag 51. An ambiguous crossing,
an instanton Morse certificate, a Morse drift, and an index disagreement are
error tags 52, 53, 54, and 55. A shape refusal, a Cholesky refusal, a
preconditioner refusal, and a Krylov refusal are error tags 56, 57, 58, and
59. A non-monotonic instanton rate, an unsettled curvature, a DFT socket
timeout, a DFT response past its limit, a reactant rigid-mode count, and an
inconsistent transition-state product are error tags 60, 61, 62, 63, 64, and
65. A coincident free geometry and a frame mismatch are error tags 66 and
67. A grid ceiling is error tag 68. A prefactor refusal is error tag 69. A cosine gate, a kink tail, a cosine limit, and an unstable reactant are error tags 70, 71, 72, and 73. An inconsistent curvature, a curvature budget, and an unpriced column roundoff are error tags 74, 75, and 76. An unresolved Hill mode and an uncertified nodal model are error tags 84 and 85. An uncertified sector column is sector tag 3. Version 3 tag 7 is a runtime string. Index tag 7 stores the expected and found
counts and, in version 9, the optional flow, projected products, and flow
products; older files read those three as unset. A row tag of
1 is an error. Golden-rule refusals are error tag 13; a vanishing coupling
is golden tag 15. Zero-mode, singular-determinant, and non-finite refusals
are error tags 36, 37, and 38. Sector, unresolved-kink-sign, and conditioning
SVD refusals are error tags 39, 40, and 41. The perturbatively corrected
ring-polymer instanton refusal is error tag 42. Rigid-rank, rotational-rank,
non-finite inertia, and an unrepresentable inertia floor are error tags 43,
44, 45, and 46. The two-loop refusal and the finite-difference jet refusal
are error tags 47 and 48. An unresolved spectrum is error tag 49. An asymmetric operator is error tag 50. Grid-map tag 2 is the nearest-pole width.
Coupled tag 2 is retired with the certified
Morse refusal and does not read back.

Resume refuses a different digest, system, option pair, or route. A file
left by a crash contains the stations whose replacement finished. The next
resume continues from that prefix.

## Tagged parts

From versions 19 and 20 on, both files end each rate with the same list: its
length in bytes as `u64`, and then one entry for each part.

| bytes | field |
| --- | --- |
| 1 | tag |
| 8 | length of the value, `u64` |
| length | value, empty where the part holds none |

| tag | part | value |
| --- | --- | --- |
| 1 | `product_change` | byte 0 and one `f64`, or byte 1 and why the measurement failed, in UTF-8 |
| 2 | `energy_bar` | one `f64` |
| 3 | `force_noise` | `size`, `allowed` and `target`, each `f64` |
| 4 | `measured_noise` | as tag 3 |
| 5 | `from_saddle` | one `f64` |
| 6 | `curvature_jumps` | one `f64` for each jump of the curvature on the orbit |
| 7 | `unstable_bar` | one `f64` |
| 8 | `corner_forces` | one `u64` |
| 9 | `at_corner` | one byte, 1 for yes and 0 for no |

The writer stores every part that it knows, also an empty one. So an empty value
says that the rate has no such part, and a missing tag says that the part was
never saved. A reader has to keep the two apart wherever a part changes how a
rate is to be read: a rate whose part was never saved can be refused, solved
again, or say that the part is unknown. All files before versions 19 and 20 lack
every tag.

A rate without tag 1 comes back with an error as its `product_change`, which
says that the file is older than this measurement. Without it the rate would
look as if nothing were left out of its `bar`. Tags 2, 3 and 4 only name what
`bar` already holds, and come back as `None`. Without tag 6 the list of jumps is
empty, and a corner is searched for only on the lines past the turning points.

A rate without tag 5 comes back with zero. Then an integral over a soft motion can count
a jump of the energy between the orbit and the saddle twice, and its bar is too wide.

Without tag 7 the `bar` of a rate by shooting leaves out what the orbit's own unstable
mode adds, and nothing in the file says how much that is. The prefix reader refuses such
a rate. Resume keeps the refusals in front of the first one and solves that station and
all later ones again, at their full cost.

Without tags 8 and 9 the rate and its bar are the same. The estimate of the step error can
then take more points, and a row beside a corner says that its forces are noisy.

A tag that the reader doesn't know is refused with its number, because the rate
could depend on it. A repeated tag, an entry that does not fit the list, and a
value of the wrong length are `CheckpointRefusal::Corrupt`.

A new field of a rate takes the next free tag and no new version. A tag is never
given to another field. `parts::write` names every field of `ColdRate`, so that
a new one does not compile before it has a tag or is left out on purpose, as the
Hessians at the nodes of the orbit are.

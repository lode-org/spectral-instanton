The copy of the fixed-energy factor in `chirped_hill` is gone.
That module now re-exports `goswami_factor`, `goswami_factor_two_moment` and `deep_tunnelling_endpoint_tail` from rginstanton.
It also re-exports `GoswamiInput`, `GoswamiFactor`, `OrbitFamily` and `TurningQuadrature`.
These functions return `rginstanton::SaddleError`, and `OrbitFamily` has no `BelowThreshold` or `AboveBarrier`, which the factor never returned.
Without endpoint tails, a returned factor changes only in its last digits away from the top.
Close to the top, the cutoff of the anharmonic weight moves from `zeta > 1e-12` to `zeta > 2^-39` (about `1.82e-12`).
On a thin barrier the factor refuses a cosine that underflows to zero, where it returned an infinite shift before.
With endpoint tails the action of a tail on a straight ramp doubles, the factor adds the tails to the moment `I_3`, and a curved well makes the tails longer, where it made them shorter before.
Without a positive `floor_gradient`, the tail refuses a well that reaches the turning point with no slope or never reaches it.

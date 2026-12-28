//! The shift of the two jumps of an orbit against each other, solved by itself.
//!
//! Between two wells of equal energy that shift costs almost nothing: its
//! stiffness falls exponentially with `β`. The path moves along a curve when the
//! jumps shift. A Newton step of length `δ` leaves the curve by `δ²`, and the
//! force that this makes along the shift, over the small stiffness, can be a
//! longer step than `δ`. Newton steps then converge only from a distance that
//! vanishes with the stiffness, and a change of the basis or of the temperature
//! leaves the path further away than that.
//!
//! Here the shift is given and the path is stationary in all else, which is
//! stiff. What is left is the force along the shift as a function of one
//! variable.

use super::{norm2, scaled, Pes, Search, SiError, FIRST_STEP};

/// Most values of the shift.
const SHIFTS: usize = 40;

/// Length of a step in all else below which the path is stationary there. The
/// stiffness of the shift is the small difference of large curvatures, and a
/// path that is not quite relaxed can give it the wrong sign.
const RELAXED: f64 = 1e-8;

impl<P: Pes> Search<'_, '_, '_, '_, P> {
    /// Goes to the stationary path near this one along [`Search::shift`], until
    /// a step is shorter than `shortest`.
    pub(super) fn settle_shift(&mut self, shortest: f64) -> Result<(), SiError> {
        let mut longest = FIRST_STEP;
        // Where the last step started, the step, and its length.
        let mut last: Option<(_, Vec<f64>, f64)> = None;
        for _ in 0..SHIFTS {
            let along = self.shift()?;
            if let Err(error) = self.correct(RELAXED, Some(&along)) {
                let Some((from, step, size)) = last.take() else {
                    return Err(error);
                };
                longest = 0.5 * size;
                if longest <= shortest {
                    return Err(error);
                }
                self.back_to(&from)?;
                let step = scaled(&step, 0.5);
                self.go_to(self.moved(&step))?;
                last = Some((from, step, longest));
                continue;
            }
            self.measure()?;
            let (there, _) = self.amplitude(&along)?;
            // The orbit is a maximum of the action along the shift.
            let change = there.slope / there.curvature.abs();
            let size = change.abs() * norm2(&there.tangent) / self.unit;
            if !size.is_finite() {
                break;
            }
            let part = if size > longest { longest / size } else { 1.0 };
            let from = self.at();
            let step = scaled(&there.tangent, part * change);
            self.go_to(self.moved(&step))?;
            if size <= shortest {
                return Ok(());
            }
            longest = (2.0 * longest).min(FIRST_STEP);
            last = Some((from, step, part * size));
        }
        Err(SiError::runtime(
            "the shift of the jumps against each other did not settle",
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::super::super::{found_or_on_the_surface, ColdOptions, ColdRate, ColdSystem};
    use super::super::may_have_missed;
    use super::*;
    use crate::orbit_hessians::Missed;
    use crate::pes::{DirectionalProduct, PesDeriv};

    /// Two wells of equal energy at `x = ±a`, with a valley between them that no
    /// reflection maps onto itself: `v (1 − x²/a²)² + k (y − b x − c x²)²/2`.
    #[derive(Clone, Copy)]
    struct Skew {
        v: f64,
        a: f64,
        k: f64,
        b: f64,
        c: f64,
    }

    const MASSES: [f64; 2] = [1837.15, 1837.15];

    impl Skew {
        fn at(&self, r: &[f64]) -> (f64, [f64; 2], [f64; 4]) {
            let (x, a2) = (r[0], self.a * self.a);
            let (well, off) = (1.0 - x * x / a2, r[1] - (self.b + self.c * x) * x);
            let lean = self.b + 2.0 * self.c * x;
            (
                self.v * well * well + 0.5 * self.k * off * off,
                [
                    -4.0 * self.v * well * x / a2 - self.k * off * lean,
                    self.k * off,
                ],
                [
                    4.0 * self.v * (3.0 * x * x / a2 - 1.0) / a2
                        + self.k * (lean * lean - 2.0 * self.c * off),
                    -self.k * lean,
                    -self.k * lean,
                    self.k,
                ],
            )
        }

        fn rate(self, ratio: f64, missed: Missed) -> Result<ColdRate, SiError> {
            // The saddle has the curvature `−4 v / a²` along a direction that
            // the valley turns away from `x`.
            let [xx, xy, _, yy] = self.at(&[0.0, 0.0]).2;
            let half = 0.5 * (xx - yy);
            let lowest = 0.5 * (xx + yy) - (half * half + xy * xy).sqrt();
            let omega_b = (-lowest / MASSES[0]).sqrt();
            let system = ColdSystem {
                masses: &MASSES,
                x_ts: &[0.0, 0.0],
                e_ts: self.v,
                molecule: false,
                periodic: false,
            };
            found_or_on_the_surface(
                &mut { self },
                &system,
                ratio * 2.0 * PI / omega_b,
                ColdOptions::default(),
                Default::default(),
                missed,
                |_, _, _| Ok(()),
            )
        }
    }

    impl Pes for Skew {
        fn evaluate(&mut self, xs: &[f64], n: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let points: Vec<_> = xs[..n * n_dof]
                .chunks_exact(n_dof)
                .map(|r| self.at(r))
                .collect();
            PesDeriv {
                energy: points.iter().map(|point| point.0).collect(),
                gradient: (deriv >= 1).then(|| points.iter().flat_map(|p| p.1).collect()),
                hessian: (deriv >= 2).then(|| points.iter().flat_map(|p| p.2).collect()),
            }
        }

        fn directional(&mut self, r: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
            let times = |h: [f64; 4]| vec![h[0] * v[0] + h[1] * v[1], h[2] * v[0] + h[3] * v[1]];
            // The Hessian is a quadratic polynomial, so its differences are exact.
            let [down, rest, up] = [-0.5, 0.0, 0.5]
                .map(|step| times(self.at(&[r[0] + step * v[0], r[1] + step * v[1]]).2));
            let largest = [&down, &rest, &up]
                .into_iter()
                .flatten()
                .fold(self.k, |most: f64, value| most.max(value.abs()));
            Ok(DirectionalProduct {
                cubic: (0..2).map(|i| up[i] - down[i]).collect(),
                quartic: (0..2)
                    .map(|i| 4.0 * (up[i] + down[i] - 2.0 * rest[i]))
                    .collect(),
                value: rest,
                ops: 40,
                scale: largest,
            })
        }

        fn has_directional_second_derivative(&self) -> bool {
            true
        }
    }

    /// The Newton steps of the search do not settle on the colder of these paths.
    /// The actions are those of a ring of beads of another program, with 256 and
    /// 512 beads and the limit of both.
    #[test]
    fn jumps_that_shift_almost_freely_come_to_rest() {
        let surface = Skew {
            v: 0.01,
            a: 0.8,
            k: 0.05,
            b: 1.0,
            c: 0.5,
        };
        for (ratio, action) in [(5.0, -49.46687), (6.0, -62.89669)] {
            let refused = surface
                .rate(ratio, Missed::Refused)
                .expect_err("the continuation stops above this temperature");
            assert!(may_have_missed(&refused), "{ratio}: {refused}");
            let rate = surface.rate(ratio, Missed::Searched).expect("orbit");
            assert_eq!(rate.index_one_count, 1, "{ratio}");
            assert!(
                (rate.action - action).abs() < 1e-4,
                "{ratio}: {}",
                rate.action
            );
        }
    }
}

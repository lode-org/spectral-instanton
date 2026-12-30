//! Size of the noise in the forces of an engine, from its answers on one short line.
//!
//! The shape of a narrow barrier changes the gradients from one place to the next as much as
//! noise does, and so does a kink of the surface. Both are fitted first, and the noise is what
//! the fit leaves.

use crate::error::SiError;
use crate::linalg;

/// Degrees of the polynomials for the shape of a surface along the line. The second one is for a
/// barrier about as narrow as the line is long.
const SHAPE_DEGREES: [usize; 2] = [8, 12];
/// The same for a surface with a kink.
const KINK_DEGREE: usize = 10;
/// How much less than the first of [`SHAPE_DEGREES`] another shape has to leave. Noise alone does
/// not give that, so noise is not taken for a shape.
const CLEARLY_LESS: f64 = 4.0;

/// A polynomial of `degree` at `nodes` even places. With a kink after the node `after`, the values
/// beyond it have one of `beyond` more.
struct Shape {
    degree: usize,
    kink: Option<Kink>,
}

#[derive(Clone, Copy)]
struct Kink {
    after: usize,
    beyond: i32,
}

impl Shape {
    /// What it leaves of `values`, one row for each of `nodes` places. This is the error of one
    /// value if the shape is right.
    fn leaves(&self, values: &[f64], nodes: usize) -> Result<f64, SiError> {
        let half = (nodes - 1) as f64 / 2.0;
        let mut columns = Vec::new();
        for node in 0..nodes {
            let place = node as f64 / half - 1.0;
            columns.extend((0..=self.degree as i32).map(|power| place.powi(power)));
            if let Some(Kink { after, beyond }) = self.kink {
                let past = node.saturating_sub(after) as f64 / half;
                columns.extend((0..=beyond).map(|power| match node > after {
                    true => past.powi(power),
                    false => 0.0,
                }));
            }
        }
        let (basis, rank) = linalg::orthonormal_span(&columns, nodes, columns.len() / nodes)?;
        let width = values.len() / nodes;
        let mut squares = 0.0;
        for k in 0..width {
            let mut left: Vec<f64> = values.iter().skip(k).step_by(width).copied().collect();
            for j in 0..rank {
                let known = || basis.iter().skip(j).step_by(rank);
                let part: f64 = left.iter().zip(known()).map(|(a, b)| a * b).sum();
                (left.iter_mut().zip(known())).for_each(|(value, known)| *value -= part * known);
            }
            squares += left.iter().map(|value| value * value).sum::<f64>();
        }
        Ok((squares / ((nodes - rank) * width) as f64).sqrt())
    }
}

/// Error of one component of the gradients of `course`, energies and gradients at 17 even places.
///
/// A kink of the surface is in the energies too. A step in the gradients alone comes from an
/// engine that needs another cycle from some place on, and counts as noise.
pub(super) fn noise_on(course: &[(f64, Vec<f64>)]) -> Result<f64, SiError> {
    let nodes = course.len();
    let gradients: Vec<f64> = course
        .iter()
        .flat_map(|(_, slopes)| slopes.clone())
        .collect();
    let energies: Vec<f64> = course
        .iter()
        .map(|(energy, _)| energy - course[0].0)
        .collect();
    let smooth = |degree| Shape { degree, kink: None };
    let kinked = |degree, after, beyond| Shape {
        degree,
        kink: Some(Kink { after, beyond }),
    };

    let plain = smooth(SHAPE_DEGREES[0]).leaves(&gradients, nodes)?;
    let narrow = smooth(SHAPE_DEGREES[1]).leaves(&gradients, nodes)?;
    let without = if CLEARLY_LESS * narrow < plain {
        narrow
    } else {
        plain
    };
    let mut best = (f64::INFINITY, 0);
    for after in 0..nodes - 1 {
        let left = kinked(KINK_DEGREE, after, 1).leaves(&gradients, nodes)?;
        if left < best.0 {
            best = (left, after);
        }
    }
    let (with, after) = best;
    if CLEARLY_LESS * with >= without {
        return Ok(without);
    }
    let known = smooth(SHAPE_DEGREES[1]).leaves(&energies, nodes)?;
    for after in after.saturating_sub(1)..(after + 2).min(nodes - 1) {
        // An energy is one degree above its slope, on both sides of the kink.
        if CLEARLY_LESS * kinked(KINK_DEGREE + 1, after, 2).leaves(&energies, nodes)? < known {
            return Ok(with);
        }
    }
    Ok(without)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers from a normal distribution, the same in every run.
    struct Random(u64);

    impl Random {
        fn share(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1_u64 << 53) as f64
        }

        fn normal(&mut self) -> f64 {
            let [radius, angle] = [0; 2].map(|_| self.share());
            (-2.0 * (1.0 - radius).ln()).sqrt() * (std::f64::consts::TAU * angle).cos()
        }
    }

    /// Two atoms on a barrier of 0.05 hartree and the given width in bohr. The slope has a kink
    /// at `at`. The forces have `noise`, and a step of `step` at the same place that no energy
    /// shows.
    struct Line {
        width: f64,
        middle: f64,
        kink: f64,
        step: f64,
        at: f64,
        noise: f64,
    }

    impl Line {
        fn noise_found(&self, random: &mut Random) -> f64 {
            let course: Vec<_> = (-8..=8)
                .map(|node| {
                    let place = 1.25e-3 * f64::from(node);
                    let past = (place - self.at).max(0.0);
                    let u = (self.middle + place) / self.width;
                    let top = 0.05 / u.cosh().powi(2);
                    let beyond = f64::from(u8::from(past > 0.0));
                    let slope = -2.0 / self.width * u.tanh() * top + self.kink * beyond;
                    let share = 0.5_f64.sqrt();
                    let gradient = [slope * share, 0.0, 0.0, -slope * share, 0.0, 0.0]
                        .map(|slope| slope + self.step * beyond + self.noise * random.normal());
                    (top + self.kink * past, gradient.to_vec())
                })
                .collect();
            noise_on(&course).expect("noise")
        }
    }

    const WIDTHS: [f64; 5] = [0.021, 0.026, 0.033, 0.05, 1.0];

    /// Neither the shape of a narrow barrier nor a kink is noise. On the narrowest one a weak kink
    /// is not always found, and passes for noise of up to 4e-7. That makes a bar too wide.
    #[test]
    fn a_narrow_barrier_and_a_kink_are_no_noise() {
        let mut random = Random(7);
        for width in WIDTHS {
            for kink in [0.0, 3.3e-6, 2.0e-5, 1.0e-4] {
                let limit = if kink > 0.0 && width == WIDTHS[0] {
                    5.0e-7
                } else {
                    2.0e-7
                };
                for _ in 0..40 {
                    let line = Line {
                        width,
                        middle: 1.5 * width * random.share(),
                        kink,
                        step: 0.0,
                        at: 0.01 * (2.0 * random.share() - 1.0),
                        noise: 0.0,
                    };
                    let found = line.noise_found(&mut random);
                    assert!(found < limit, "{width} {kink:e} {}: {found:e}", line.at);
                }
            }
        }
    }

    /// The noise is found on such lines too, and never much too small.
    #[test]
    fn a_narrow_barrier_and_a_kink_hide_no_noise() {
        let mut random = Random(11);
        for width in WIDTHS {
            for kink in [0.0, 3.3e-6, 2.0e-5, 1.0e-4] {
                for step in [0.0, 1.0e-5] {
                    for noise in [3.0e-7, 1.0e-6, 1.0e-5] {
                        for _ in 0..40 {
                            let line = Line {
                                width,
                                middle: 1.5 * width * random.share(),
                                kink,
                                step,
                                at: 0.01 * (2.0 * random.share() - 1.0),
                                noise,
                            };
                            let ratio = line.noise_found(&mut random) / noise;
                            assert!(ratio > 0.5, "{width} {kink:e} {step:e} {noise:e}: {ratio}");
                            if kink == 0.0 && step == 0.0 {
                                assert!(ratio < 5.0, "{width} {noise:e}: {ratio}");
                            }
                        }
                    }
                }
            }
        }
    }
}

//! The branches of the generalized flux and the bounds of their vertices.

use std::fmt;

/// Operator at one of the two flux vertices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flux {
    /// Nuclear flux on a diabatic state, at `+x_alpha` for the reactant state 0
    /// and at `-x_alpha` for the product state 1.
    Nuclear(usize),
    /// Electronic flux between the states inside `[-x_alpha, x_alpha]`.
    Electronic,
}

/// One product of flux operators and projections in the generalized rate.
///
/// The vertices are visited in the order flux, reactant projection, flux,
/// product projection. The reactant projection keeps state 0 for
/// `x <= x_alpha` and state 1 for `x <= -x_alpha`. The product projection keeps
/// state 0 for `x >= x_alpha` and state 1 for `x >= -x_alpha`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Branch {
    pub flux: [Flux; 2],
    /// Diabatic states of the reactant and of the product projection.
    pub projection: [usize; 2],
}

/// Symmetry that makes the branches of two pairs of flux operators equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Symmetry {
    /// Every pair is evaluated.
    None,
    /// The transpose of the trace exchanges the two flux operators. It leaves
    /// the value of a branch unchanged for every model.
    Transposition,
    /// Also the reflection `x -> -x` of a symmetric model. It exchanges the
    /// states, the two projections and the imaginary times of reactant and
    /// product, and maps the four branches of a pair to those of another one.
    Reflection,
}

/// Range of one vertex of the ring, a single point for a nuclear flux.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Bounds {
    pub(super) low: f64,
    pub(super) high: f64,
}

impl Bounds {
    pub(super) fn is_pinned(&self) -> bool {
        self.low == self.high
    }

    pub(super) fn nearest(&self, x: f64) -> f64 {
        x.clamp(self.low, self.high)
    }
}

impl Flux {
    const ALL: [Self; 3] = [Self::Nuclear(0), Self::Nuclear(1), Self::Electronic];

    fn reflected(self) -> Self {
        match self {
            Self::Nuclear(state) => Self::Nuclear(1 - state),
            Self::Electronic => Self::Electronic,
        }
    }

    /// One of every set of pairs that `symmetry` makes equal, and the size of the
    /// set.
    pub(super) fn pairs(symmetry: Symmetry) -> Vec<([Self; 2], usize)> {
        let mut out: Vec<([Self; 2], usize)> = Vec::new();
        for first in Self::ALL {
            for second in Self::ALL {
                let pair = [first, second];
                let mirror = pair.map(Self::reflected);
                let images = match symmetry {
                    Symmetry::None => vec![pair],
                    Symmetry::Transposition => vec![pair, [second, first]],
                    Symmetry::Reflection => {
                        vec![pair, [second, first], mirror, [mirror[1], mirror[0]]]
                    }
                };
                match out.iter_mut().find(|(seen, _)| images.contains(seen)) {
                    Some((_, count)) => *count += 1,
                    None => out.push((pair, 1)),
                }
            }
        }
        out
    }
}

impl Branch {
    /// The branch whose projections keep the diabatic states of their own wells.
    pub(super) fn of_wells(flux: [Flux; 2]) -> Self {
        Self {
            flux,
            projection: [0, 1],
        }
    }

    /// The four branches with these flux operators.
    pub(super) fn with_flux(flux: [Flux; 2]) -> [Self; 4] {
        [[0, 1], [0, 0], [1, 1], [1, 0]].map(|projection| Self { flux, projection })
    }

    /// The branch that stays on one diabatic state, for two nuclear flux operators
    /// on this state.
    pub(super) fn on_one_state(flux: [Flux; 2]) -> Option<Self> {
        match flux {
            [Flux::Nuclear(a), Flux::Nuclear(b)] if a == b => Some(Self {
                flux,
                projection: [a; 2],
            }),
            _ => None,
        }
    }

    /// Bounds of the vertices flux, reactant, flux, product.
    pub(super) fn bounds(&self, x_alpha: f64) -> [Bounds; 4] {
        let edge = |state: usize| if state == 0 { x_alpha } else { -x_alpha };
        let flux = |flux| match flux {
            Flux::Nuclear(state) => Bounds {
                low: edge(state),
                high: edge(state),
            },
            Flux::Electronic => Bounds {
                low: -x_alpha,
                high: x_alpha,
            },
        };
        [
            flux(self.flux[0]),
            Bounds {
                low: f64::NEG_INFINITY,
                high: edge(self.projection[0]),
            },
            flux(self.flux[1]),
            Bounds {
                low: edge(self.projection[1]),
                high: f64::INFINITY,
            },
        ]
    }

    /// Whether the reactant and the product projection keep the diabatic state
    /// of their own well.
    pub(super) fn own_states(&self) -> [bool; 2] {
        [self.projection[0] == 0, self.projection[1] == 1]
    }

    /// Number of electronic flux operators.
    pub(super) fn electronic(&self) -> usize {
        self.flux.iter().filter(|&&f| f == Flux::Electronic).count()
    }

    /// Whether the interval of an electronic flux is empty at `x_alpha`.
    pub(super) fn vanishes(&self, x_alpha: f64) -> bool {
        x_alpha == 0.0 && self.electronic() > 0
    }
}

impl fmt::Display for Branch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = |flux| match flux {
            Flux::Nuclear(state) => format!("n{state}"),
            Flux::Electronic => "e".to_owned(),
        };
        write!(
            f,
            "{}-{}-{}-{}",
            name(self.flux[0]),
            self.projection[0],
            name(self.flux[1]),
            self.projection[1]
        )
    }
}

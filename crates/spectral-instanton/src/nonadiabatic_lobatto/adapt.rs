//! Elements of a path that are short where the path needs it.
//!
//! A stiff mode leaves the turning point only close to the hop: with the frequency
//! `omega` and the panel time `T` it is `cosh(omega (T - t)) / cosh(omega T)` at the time
//! `t` from the hop, also with the negative time of the inverted regime. At low temperature
//! this is a thin layer in the first element of each panel, and elements of one length
//! spend most of their nodes on the part where nothing moves.
//!
//! The kinetic part of the action is a sum of squares of the Legendre bubbles, so the share
//! of the two highest degrees of an element is what the next degrees would add in order of
//! magnitude. The elements with a large share are split. In the element at the hop the
//! layer is at one end, and it is split into 1/9, 2/9 and 6/9 of its length. The others are
//! halved.

use super::mesh::{weighted_square, Shares};
use super::{LobattoGoldenOptions, LobattoGoldenOrbit};

/// Share of the highest degrees, relative to the largest one, from which an element is
/// split.
const MARKED: f64 = 0.01;
/// Parts of the element at the hop, from the hop outward.
const AT_HOP: [f64; 3] = [1.0 / 9.0, 2.0 / 9.0, 6.0 / 9.0];

/// Lengths of the elements of both panels as parts of the panel, from the hop outward.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ElementLengths([Shares; 2]);

impl ElementLengths {
    /// The elements of `options`.
    pub fn of(options: &LobattoGoldenOptions) -> Self {
        Self(options.shares())
    }

    /// The elements that `path` is on.
    pub fn of_path(path: &LobattoGoldenOrbit) -> Self {
        Self(path.mesh.shares.clone())
    }

    /// Value of [`LobattoGoldenOptions::element_shares`].
    pub fn shares(&self) -> [Shares; 2] {
        self.0.clone()
    }

    /// Number of elements of both panels together.
    pub fn count(&self) -> usize {
        self.0.iter().map(Vec::len).sum()
    }

    /// Shorter elements where `path`, which is on these, needs them. Without a path they
    /// are at the hop.
    pub fn finer(&self, path: Option<&LobattoGoldenOrbit>) -> Self {
        let marked: [Vec<bool>; 2] = match path.map(LobattoGoldenOrbit::highest_degrees) {
            Some(tails) => {
                let largest = tails.iter().flatten().fold(0.0_f64, |a, b| a.max(*b));
                tails.map(|panel| panel.iter().map(|t| *t >= MARKED * largest).collect())
            }
            None => self
                .0
                .each_ref()
                .map(|panel| (0..panel.len()).map(|element| element == 0).collect()),
        };
        Self([0, 1].map(|alpha| split(&self.0[alpha], &marked[alpha])))
    }
}

fn split(panel: &[f64], marked: &[bool]) -> Shares {
    let mut parts = Vec::with_capacity(2 * panel.len() + 1);
    for (element, (&length, &marked)) in panel.iter().zip(marked).enumerate() {
        match (marked, element) {
            (false, _) => parts.push(length),
            (true, 0) => parts.extend(AT_HOP.map(|part| part * length)),
            (true, _) => parts.extend([0.5 * length; 2]),
        }
    }
    parts
}

impl LobattoGoldenOrbit {
    /// Kinetic action of the two highest degrees of every element, over `hbar`.
    fn highest_degrees(&self) -> [Vec<f64>; 2] {
        let (dim, degree) = (self.mesh.layout.dim, self.mesh.layout.degree);
        [0, 1].map(|alpha| {
            (0..self.mesh.layout.elements[alpha])
                .map(|element| {
                    let (length, _) =
                        self.mesh
                            .element_length(&self.dofs, self.period, alpha, element);
                    let offsets = self.mesh.layout.element_offsets(alpha, element);
                    let squares = offsets[degree - 1..]
                        .iter()
                        .map(|&at| weighted_square(&self.masses, &self.dofs[at..at + dim]));
                    2.0 * squares.sum::<f64>() / (length.abs() * self.hbar)
                })
                .collect()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marked_elements_are_split_and_the_panel_keeps_its_length() {
        let panel = split(&[0.5, 0.25, 0.25], &[true, false, true]);
        let expected = [0.5 / 9.0, 1.0 / 9.0, 3.0 / 9.0, 0.25, 0.125, 0.125];
        assert_eq!(panel.len(), expected.len());
        for (found, expected) in panel.iter().zip(expected) {
            assert!((found - expected).abs() < 1e-15);
        }
    }

    #[test]
    fn without_a_path_the_elements_at_the_hop_are_split() {
        let finer = ElementLengths::of(&LobattoGoldenOptions::default()).finer(None);
        assert_eq!(finer.count(), 8);
        for panel in finer.shares() {
            assert_eq!(panel, split(&[0.5, 0.5], &[true, false]));
            assert!((panel.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        }
    }
}

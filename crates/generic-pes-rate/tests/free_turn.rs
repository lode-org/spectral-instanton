//! A molecule in front of a surface that can turn freely in its well.

use generic_pes_rate::{
    collapsed_reactant, cosine_warm_start, rate_from_well, refine_index1, GenericPesError,
    Jacobian, Pes, PesOut, Ring,
};

const MASS: f64 = 1837.0;
const BOND: f64 = 1.4;
const CM: f64 = 1.0 / 219_474.631_363;

/// Two atoms. Their centre climbs a cubic barrier along the third axis, and
/// close to it the surface turns the bond along the first axis.
struct Surface {
    /// Wavenumber with which the well holds the bond along the first axis.
    held: f64,
    /// Added to one half of each Hessian.
    noise: f64,
}

impl Surface {
    fn stiffness() -> f64 {
        2.0 * MASS * (1000.0 * CM).powi(2)
    }

    fn cubic() -> f64 {
        (Self::stiffness().powi(3) / (54.0 * 0.02)).sqrt()
    }

    fn top() -> f64 {
        Self::stiffness() / (3.0 * Self::cubic())
    }

    fn one(&self, x: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        let centre: Vec<f64> = (0..3).map(|c| 0.5 * (x[c] + x[3 + c])).collect();
        let r: Vec<f64> = (0..3).map(|c| x[3 + c] - x[c]).collect();
        let length = r.iter().map(|c| c * c).sum::<f64>().sqrt();
        let (k, cubic, stiff) = (Self::stiffness(), Self::cubic(), 0.35);
        let q = centre[2];
        let s = (q - 0.1).max(0.0);
        let well = 0.5 * MASS * (self.held * CM).powi(2);
        let hold = [0.02 * s.powi(3) + well, 0.06 * s * s, 0.12 * s];
        let across = 0.5 * (r[1] * r[1] + r[2] * r[2]);

        // Derivatives by the centre and the bond, six in all.
        let mut g = [0.0; 6];
        let mut h = [[0.0; 6]; 6];
        let stretch = length - BOND;
        let energy = 0.5 * k * centre.iter().map(|c| c * c).sum::<f64>() - cubic * q.powi(3)
            + 0.5 * stiff * stretch * stretch
            + hold[0] * across;
        for c in 0..3 {
            g[c] = k * centre[c];
            h[c][c] = k;
            g[3 + c] = stiff * stretch * r[c] / length;
            for d in 0..3 {
                let same = f64::from(c == d);
                let along = r[c] * r[d] / (length * length);
                h[3 + c][3 + d] = stiff * (along + stretch / length * (same - along));
            }
        }
        g[2] += -3.0 * cubic * q * q + hold[1] * across;
        h[2][2] += -6.0 * cubic * q + hold[2] * across;
        for c in 1..3 {
            g[3 + c] += hold[0] * r[c];
            h[3 + c][3 + c] += hold[0];
            h[2][3 + c] += hold[1] * r[c];
            h[3 + c][2] += hold[1] * r[c];
        }

        let share = |i: usize| [(i % 3, 0.5), (3 + i % 3, if i < 3 { -1.0 } else { 1.0 })];
        let gradient = (0..6)
            .map(|i| share(i).iter().map(|(a, f)| f * g[*a]).sum())
            .collect();
        let hessian = (0..36)
            .map(|ij| {
                let (left, right) = (share(ij / 6), share(ij % 6));
                left.iter()
                    .flat_map(|(a, f)| right.iter().map(move |(b, e)| f * e * h[*a][*b]))
                    .sum()
            })
            .collect();
        (energy, gradient, hessian)
    }
}

impl Pes for Surface {
    fn evaluate(&mut self, x: &[f64], beads: usize, dof: usize, _derivatives: u8) -> PesOut {
        let mut out = PesOut {
            energy: Vec::new(),
            gradient: Vec::new(),
            hessian: Vec::new(),
        };
        for x in x.chunks_exact(dof).take(beads) {
            let (energy, gradient, hessian) = self.one(x);
            out.energy.push(energy);
            out.gradient.extend(gradient);
            let upper = |k: usize| f64::from(k / dof < k % dof);
            out.hessian
                .extend((0..).zip(hessian).map(|(k, h)| h + self.noise * upper(k)));
        }
        out
    }
}

fn molecule(height: f64) -> Vec<f64> {
    vec![-0.5 * BOND, 0.0, height, 0.5 * BOND, 0.0, height]
}

fn orbit(surface: &mut Surface) -> Ring {
    let beta = 1.0 / (generic_pes_rate::KB_HARTREE * 205.0);
    let up = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    [0.3, 0.5, 0.7, 0.9]
        .iter()
        .find_map(|amplitude| {
            let start = molecule(Surface::top());
            let mut ring = cosine_warm_start(&start, &up, *amplitude, beta, 32, &[MASS; 6]);
            refine_index1(&mut ring, surface, &[], 1e-9).ok()?;
            let moves = ring
                .x
                .chunks(6)
                .any(|bead| (bead[2] - ring.x[2]).abs() > 0.1);
            moves.then_some(ring)
        })
        .expect("an orbit below the crossover")
}

#[test]
fn a_molecule_that_turns_freely_gets_no_rate() {
    let mut surface = Surface {
        held: 0.0,
        noise: 0.0,
    };
    let orbit = orbit(&mut surface);
    let off = [0.3, -0.5, 0.2, -0.4, 0.6, 0.3];
    for distance in [0.0, 1e-10, 1e-8, 1e-6, 1e-4] {
        let x: Vec<f64> = molecule(0.0)
            .iter()
            .zip(off)
            .map(|(x, d)| x + distance * d)
            .collect();
        let well = collapsed_reactant(&orbit, &x);
        let jacobian = Jacobian::SqrtS0OverTwoPi;
        let rate = rate_from_well(&orbit, &well, &mut surface, &[], &[], jacobian, None);
        assert!(
            matches!(&rate, Err(GenericPesError::RegularizedPivot(why))
                if why.contains("atoms 1, 2 turn freely")),
            "{distance:e} off the minimum: {rate:?}"
        );
    }
}

#[test]
fn a_molecule_that_is_held_weakly_keeps_its_rate() {
    let mut surface = Surface {
        held: 1.0,
        noise: 0.0,
    };
    let orbit = orbit(&mut surface);
    let well = collapsed_reactant(&orbit, &molecule(0.0));
    let jacobian = Jacobian::SqrtS0OverTwoPi;
    let rate = rate_from_well(&orbit, &well, &mut surface, &[], &[], jacobian, None).unwrap();
    assert!(rate.log_k_au.unwrap().is_finite());
}

#[test]
fn a_hessian_that_is_too_noisy_is_named_as_the_reason() {
    let mut surface = Surface {
        held: 10.0,
        noise: 0.0,
    };
    let orbit = orbit(&mut surface);
    let well = collapsed_reactant(&orbit, &molecule(0.0));
    let mut rate = |noise| {
        surface.noise = noise;
        let jacobian = Jacobian::SqrtS0OverTwoPi;
        rate_from_well(&orbit, &well, &mut surface, &[], &[], jacobian, None)
    };
    assert!(rate(0.0).is_ok());
    let refused = rate(1e-5);
    assert!(
        matches!(&refused, Err(GenericPesError::RegularizedPivot(why))
            if why.contains("the Hessian is too noisy") && why.contains("exact second derivatives")),
        "{refused:?}"
    );
}

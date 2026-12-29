use super::super::floor::floor;
use super::*;
use crate::pes::PesDeriv;
use crate::uniform_rate::hills::{action, Across, Passage, Profile};

/// Barriers of 20 and 28 with the width 1 in a valley of two dimensions.
#[derive(Clone, Copy)]
enum Valley {
    /// A circle with this radius. The barriers are 4.5 apart on it.
    Circle(f64),
    /// A straight line with this stiffness across the second barrier, 6 behind the first.
    Line(f64),
}

const HILL: f64 = 28.0;

impl Valley {
    fn at(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let hump = |height: f64, u: f64| {
            let part = height / u.cosh().powi(2);
            [part, -2.0 * part * u.tanh()]
        };
        match *self {
            Self::Circle(radius) => {
                let (r, s) = (x[0].hypot(x[1]), radius * x[1].atan2(x[0]));
                let ([a, da], [b, db]) = (hump(20.0, s + 2.25), hump(HILL, s - 2.25));
                let (out, turn) = (80.0 * (r - radius), (da + db) * radius / r);
                let [ex, ey] = [x[0] / r, x[1] / r];
                let energy = a + b + 40.0 * (r - radius).powi(2);
                (energy, vec![out * ex - turn * ey, out * ey + turn * ex])
            }
            Self::Line(top) => {
                let ([a, da], [b, db]) = (hump(20.0, x[0]), hump(HILL, x[0] - 6.0));
                let share = (top - 80.0) / HILL;
                let stiff = 80.0 + share * b;
                let y = x[1];
                let energy = a + b + 0.5 * stiff * y * y + 40.0 * y.powi(4);
                let gradient = vec![
                    da + db + 0.5 * share * db * y * y,
                    stiff * y + 160.0 * y.powi(3),
                ];
                (energy, gradient)
            }
        }
    }

    fn hessian(&self, x: &[f64]) -> Vec<f64> {
        let step = 1.0e-5;
        let mut out = vec![0.0; 4];
        for i in 0..2 {
            let moved = |by: f64| {
                let mut x = x.to_vec();
                x[i] += by;
                self.at(&x).1
            };
            let (up, down) = (moved(step), moved(-step));
            for j in 0..2 {
                out[i * 2 + j] = (up[j] - down[j]) / (2.0 * step);
            }
        }
        out
    }

    /// The path over the hill at the energy 8 and the action on its floor.
    fn cut(self) -> (Cut, f64) {
        let (cut, _) = self.at_energy(8.0);
        // `2∫√(2(28/cosh² s - 8)) ds`.
        (
            cut,
            2.0 * 2.0_f64.sqrt() * PI * (HILL.sqrt() - 8.0_f64.sqrt()),
        )
    }

    /// The path over the hill at an energy, and the energy on the floor.
    fn at_energy(mut self, energy: f64) -> (Cut, Profile) {
        let (saddle, mode, hill) = match self {
            Self::Circle(radius) => {
                let angle = -2.25 / radius;
                let (x, y) = (radius * angle.cos(), radius * angle.sin());
                (vec![x, y], vec![-angle.sin(), angle.cos()], 4.5)
            }
            Self::Line(_) => (vec![0.0, 0.0], vec![1.0, 0.0], 6.0),
        };
        let system = ColdSystem {
            masses: &[1.0, 1.0],
            x_ts: &saddle,
            e_ts: 20.0,
            molecule: false,
            periodic: false,
        };
        let size = Size {
            barrier: 20.0,
            width: 1.0,
        };
        let motion = ExternalMotion::None;
        let hessian = self.hessian(&saddle);
        let floor = floor(&mut self, &system, motion, &hessian, None, &mode, size).unwrap();
        // The floor is a chain of chords, so the hill is not quite where it is in the model.
        let mut top = hill;
        for k in -40..=40 {
            let s = hill + 0.01 * f64::from(k);
            if self.at(&floor.smooth(s).0).0 > self.at(&floor.smooth(top).0).0 {
                top = s;
            }
        }
        let hill = top;
        let flanks = [-1.0, 1.0].map(|side: f64| {
            let (mut inside, mut outside) = (0.0, 1.7);
            for _ in 0..40 {
                let middle = 0.5 * (inside + outside);
                if self.at(&floor.smooth(hill + side * middle).0).0 > energy {
                    inside = middle;
                } else {
                    outside = middle;
                }
            }
            hill + side * inside
        });
        let three = [flanks[0], hill, flanks[1]].map(|s| (s, self.hessian(&floor.smooth(s).0)));
        let cut = cut(
            &mut self,
            &system,
            motion,
            size,
            &floor,
            flanks,
            |_| 0.0,
            &three,
            energy,
            None,
        );
        let stations: Vec<[f64; 3]> = (0..90)
            .map(|k| {
                let s = 0.1 * f64::from(k);
                let (q, along) = floor.smooth(s);
                let (value, gradient) = self.at(&q);
                [s, value, dot(&gradient, &along)]
            })
            .collect();
        (cut.unwrap(), Profile::new(&stations, false))
    }
}

impl Pes for Valley {
    fn evaluate(&mut self, xs: &[f64], _: usize, n_dof: usize, _: u8) -> PesDeriv {
        let (energy, gradients): (Vec<_>, Vec<_>) = xs.chunks(n_dof).map(|x| self.at(x)).unzip();
        PesDeriv {
            energy,
            gradient: Some(gradients.concat()),
            hessian: None,
        }
    }
}

#[test]
fn the_path_over_a_hill_in_a_bend_cuts_the_corner() {
    let (cut, floor) = Valley::Circle(1.6).cut();
    // Relaxed with 320 intervals outside this program.
    let (exact, on_floor) = (20.647, 21.886);
    assert!((floor - on_floor).abs() < 1.0e-3, "{floor}");
    let (action, weaker) = cut.integral(&|_| 0.0, 8.0, 1);
    assert_eq!(cut.doubt, None);
    assert!((action - exact).abs() < 0.12, "{action}");
    assert!(weaker > 0.0);
    // The next path starts from this one, with its ends too.
    let ends = [0, cut.nodes.len() - 1];
    assert_eq!(
        ends.map(|k| cut.off(cut.nodes[k].s)),
        ends.map(|k| cut.off[k].clone())
    );
    let [known, unsure] = cut.action(|_| 0.0, 8.0);
    assert!((known - (action - weaker)).abs() < 1.0e-12);
    assert!(unsure < 0.5, "{unsure}");
}

#[test]
fn a_path_is_followed_a_little_below_its_energy() {
    let valley = Valley::Circle(1.6);
    let ((cut, profile), (deeper, _)) = (valley.at_energy(8.0), valley.at_energy(7.0));
    let hill = profile.hills(20.0)[0];
    let of = |cuts: &[Cut]| {
        let passage = Passage {
            hill,
            across: Across::Constant(0.0),
            cuts,
            apart: 0.0,
        };
        action(&profile, passage, 7.0)
    };
    let (followed, relaxed, floor) = (of(&[cut]), of(&[deeper]), of(&[]));
    assert!(floor - relaxed > 1.0, "{floor} {relaxed}");
    assert!((followed - relaxed).abs() < 0.15, "{followed} {relaxed}");
}

#[test]
fn a_straight_valley_has_no_shorter_path() {
    let (cut, floor) = Valley::Line(80.0).cut();
    let [action, unsure] = cut.action(|_| 0.0, 8.0);
    assert_eq!(cut.doubt, None);
    assert!((action - floor).abs() < 0.12, "{action} {floor}");
    assert!((action - floor).abs() < unsure, "{unsure}");
}

#[test]
fn two_shorter_paths_beside_a_ridge_are_in_doubt() {
    let (cut, _) = Valley::Line(-120.0).cut();
    assert!(cut.doubt.is_some_and(|doubt| doubt.contains("two paths")));
}

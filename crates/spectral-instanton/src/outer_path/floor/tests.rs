use super::*;
use crate::pes::PesDeriv;

/// Barriers at 0 and 6 on a valley whose bottom is `y = bend·tanh(x)`, which goes
/// up to a wall where `wall` is not zero.
struct Valley {
    second: f64,
    bend: f64,
    wall: f64,
    calls: usize,
}

impl Valley {
    fn at(&self, x: f64, y: f64) -> (f64, [f64; 2]) {
        let hump = |height: f64, at: f64| {
            let part = height / (x - at).cosh().powi(2);
            (part, -2.0 * part * (x - at).tanh())
        };
        let ((a, da), (b, db)) = (hump(1.0, 0.0), hump(self.second, 6.0));
        let off = y - self.bend * x.tanh();
        let turned = self.bend / x.cosh().powi(2);
        let up = self.wall * x.powi(4);
        (
            a + b + 2.0 * off * off + up,
            [
                da + db - 4.0 * off * turned + 4.0 * self.wall * x.powi(3),
                4.0 * off,
            ],
        )
    }
}

impl Pes for Valley {
    fn evaluate(&mut self, xs: &[f64], n_points: usize, n_dof: usize, order: u8) -> PesDeriv {
        let mut out = PesDeriv {
            energy: Vec::new(),
            gradient: (order > 0).then(Vec::new),
            hessian: None,
        };
        for point in xs.chunks_exact(n_dof).take(n_points) {
            self.calls += 1;
            let (energy, gradient) = self.at(point[0], point[1]);
            out.energy.push(energy);
            if let Some(all) = &mut out.gradient {
                all.extend(gradient);
            }
        }
        out
    }
}

fn run(valley: &mut Valley, start: Option<&[f64]>) -> Floor {
    let system = ColdSystem {
        masses: &[1.0, 1.0],
        x_ts: &[0.0, 0.0],
        e_ts: 1.0,
        molecule: false,
        periodic: false,
    };
    let bend = valley.bend;
    let hessian = [-2.0 + 4.0 * bend * bend, -4.0 * bend, -4.0 * bend, 4.0];
    let size = Size {
        barrier: 1.0,
        width: 1.0,
    };
    let mode = normalized(vec![1.0, bend]);
    floor(
        valley,
        &system,
        ExternalMotion::None,
        &hessian,
        start,
        &mode,
        size,
    )
    .unwrap()
}

#[test]
fn the_floor_follows_a_bent_valley_over_the_next_hill() {
    for start in [None, Some(&[1.5, 0.3][..])] {
        let mut valley = Valley {
            second: 1.4,
            bend: 0.8,
            wall: 0.0,
            calls: 0,
        };
        let found = run(&mut valley, start);
        assert_eq!(found.ending, Ending::Flat);
        let top = (found.places.iter())
            .map(|place| place.energy)
            .fold(0.0, f64::max);
        assert!((top - 1.4).abs() < 0.1, "{top}");
        for place in &found.places {
            let off = place.q[1] - 0.8 * place.q[0].tanh();
            assert!(2.0 * off * off < 2.0e-2, "{place:?}");
        }
        assert!(valley.calls < 5 * found.places.len(), "{}", valley.calls);
    }
}

#[test]
fn it_ends_at_a_wall() {
    let mut valley = Valley {
        second: 0.0,
        bend: 0.0,
        wall: 1.0e-3,
        calls: 0,
    };
    let found = run(&mut valley, None);
    assert_eq!(found.ending, Ending::Wall);
}

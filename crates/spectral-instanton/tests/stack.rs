use minimage::Cell;
use spectral_instanton::{
    action_solver_step, action_tolerance, cartesian_lbfgs_steps, choose_action_stepper,
    displacement, exact_sum, halo, halo_width, hilbert_key, lowest_mode, mesh_cut, partition,
    prepare_cell, relax_minimum, ring_neighbours, rows_for_budget, saddle_index, shifted_pairs,
    si_graphs, tabulated_cosine, ActionStepper, BatchMetrics, CcTable, DoubleWell, Method,
    PartRequest, Pes, RgpotForcePes, RgpotGate, SiError, SiGraph, TemperatureClimb, VerletSkin,
};

/// Rounding of a length built from coordinates of size `scale`.
fn rounding(scale: f64) -> f64 {
    f64::EPSILON * scale.abs()
}

#[test]
fn ortho_displacement_keeps_the_negative_half() {
    let cell = prepare_cell(Cell::ortho(10.0, 10.0, 10.0).unwrap()).unwrap();
    let edge = 10.0;
    let d = displacement(&cell, [0.0, 0.0, 0.0], [9.2, 0.0, 0.0]);
    assert!((d[0] + 0.8).abs() <= rounding(edge), "{d:?}");
    let half = displacement(&cell, [0.0, 0.0, 0.0], [5.0, 0.0, 0.0]);
    assert!((half[0] + 5.0).abs() <= rounding(edge), "{half:?}");
}

/// Shortest `q + S - p` over the images of a skewed cell, by exhaustion.
fn nearest_by_search(h: [[f64; 3]; 3], p: [f64; 3], q: [f64; 3]) -> f64 {
    let mut best = f64::INFINITY;
    for a in -4..=4 {
        for b in -4..=4 {
            for c in -4..=4 {
                let d: f64 = (0..3)
                    .map(|k| {
                        let s = f64::from(a) * h[0][k] + f64::from(b) * h[1][k];
                        (q[k] + s + f64::from(c) * h[2][k] - p[k]).powi(2)
                    })
                    .sum();
                best = best.min(d.sqrt());
            }
        }
    }
    best
}

#[test]
fn a_skewed_cell_gives_the_nearest_image_and_every_neighbour() {
    let hexagonal = Cell::from_con_box([10.0, 10.0, 12.0], [90.0, 90.0, 60.0]).unwrap();
    let primitive = Cell::from_vectors([0.0, 5.0, 5.0], [5.0, 0.0, 5.0], [5.0, 5.0, 0.0], [0.0; 3]);
    for raw in [hexagonal, primitive.unwrap()] {
        let cell = prepare_cell(raw).unwrap();
        let xyz: Vec<[f64; 3]> = [
            [0.0, 0.0, 0.0],
            [0.4, 0.4, 0.1],
            [0.49, 0.45, 0.48],
            [0.9, 0.2, 0.6],
        ]
        .iter()
        .map(|s| raw.cartesian(*s))
        .collect();
        let cutoff = 6.0;
        let rows = shifted_pairs(&cell, &xyz, cutoff).unwrap();
        for i in 0..xyz.len() {
            for j in i + 1..xyz.len() {
                let nearest = nearest_by_search(raw.h(), xyz[i], xyz[j]);
                let d = displacement(&cell, xyz[i], xyz[j]);
                let length = d.iter().map(|v| v * v).sum::<f64>().sqrt();
                assert!((length - nearest).abs() < 1e-12, "{length} {nearest}");
                let row = rows
                    .iter()
                    .filter(|row| (row.i.min(row.j), row.i.max(row.j)) == (i, j))
                    .map(|row| row.dist2.sqrt())
                    .fold(f64::INFINITY, f64::min);
                assert_eq!(row.is_finite(), nearest < cutoff);
                assert!(!row.is_finite() || (row - nearest).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn linkcell_row_is_not_wrapped_twice() {
    let cell = prepare_cell(Cell::ortho(10.0, 10.0, 10.0).unwrap()).unwrap();
    let xyz = [[0.0, 0.0, 0.0], [9.2, 0.0, 0.0]];
    let rows = shifted_pairs(&cell, &xyz, 1.0).unwrap();
    assert_eq!(rows.len(), 1);
    let edge = 10.0;
    assert!(
        (rows[0].dist2 - 0.64).abs() <= rounding(edge * edge),
        "{}",
        rows[0].dist2
    );
    let shift = cell.lattice_shift(rows[0].shift[0], rows[0].shift[1], rows[0].shift[2]);
    let again = cell.dist2_shifted(xyz[rows[0].i], xyz[rows[0].j], shift);
    assert!((again - rows[0].dist2).abs() <= rounding(edge * edge));
}

#[test]
fn rgpot_gradient_is_minus_the_force() {
    let mut pes = RgpotForcePes::new(|_xs: &[f64], n: usize, d: usize| {
        let mut force = vec![0.0; n * d];
        force[0] = 1.5;
        (vec![0.25; n], force)
    });
    let got = pes.evaluate(&[0.0], 1, 1, 1);
    assert_eq!(got.energy[0], 0.25);
    assert_eq!(got.gradient.unwrap()[0], -1.5);
    let energy_only = pes.evaluate(&[0.0], 1, 1, 0);
    assert!(energy_only.gradient.is_none());
    assert!(energy_only.hessian.is_none());
    let again = pes.evaluate(&[0.0], 1, 1, 1);
    assert_eq!(again.gradient.unwrap()[0], -1.5);
    assert_eq!(
        pes.calls(),
        1,
        "a repeated geometry is one rgpot evaluation"
    );
}

#[test]
fn hvp_is_the_supplied_product() {
    let mut gate = RgpotGate::new(|x: &[f64]| {
        let g: Vec<f64> = x.iter().map(|v| 2.0 * v).collect();
        Ok((x.iter().map(|v| v * v).sum(), g))
    });
    gate.set_product(|_x, v| Ok(v.iter().map(|component| 2.0 * component).collect()));
    let x = [1.0, 0.0, 0.0];
    let v = [0.0, 1.0, 0.0];
    let _ = gate.one(&x).unwrap();
    let before = gate.calls();
    let product = gate.hvp(&x, &v).unwrap();
    assert_eq!(
        gate.calls(),
        before,
        "the product closure does not evaluate the force"
    );
    let curvature = 2.0;
    assert!(
        (product[1] - curvature).abs() <= rounding(curvature),
        "{product:?}"
    );
    assert!(
        product[0].abs() <= rounding(curvature) && product[2].abs() <= rounding(curvature),
        "{product:?}"
    );
}

#[test]
fn lanczos_index_is_one_negative_curvature() {
    let mut gate = RgpotGate::new(|x: &[f64]| {
        let energy = -x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
        let gradient = vec![-2.0 * x[0], 2.0 * x[1], 2.0 * x[2]];
        Ok((energy, gradient))
    });
    gate.set_product(|_x, v| Ok(vec![-2.0 * v[0], 2.0 * v[1], 2.0 * v[2]]));
    let (gate, report) = saddle_index(gate, &[0.0, 0.0, 0.0]).unwrap();
    assert!(
        report.is_first_order(),
        "negatives {} values {:?}",
        report.negative,
        report.values
    );
    let (_gate, mode, curvature) = lowest_mode(gate, &[0.1, 0.0, 0.0]).unwrap();
    assert!(curvature < 0.0, "{curvature}");
    let dominant = mode
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .map(|(i, _)| i);
    assert_eq!(dominant, Some(0), "{mode:?}");
}

#[test]
fn warm_lbfgs_lowers_the_well_in_one_session() {
    let mut well = DoubleWell::new(1.0);
    let gate = RgpotGate::new(move |x: &[f64]| {
        let got = well.evaluate(x, 1, x.len(), 1);
        let gradient = match got.gradient {
            Some(gradient) => gradient,
            None => return Err(SiError::runtime("the well returned no gradient")),
        };
        let energy = match got.energy.first() {
            Some(value) => *value,
            None => return Err(SiError::runtime("the well returned no energy")),
        };
        Ok((energy, gradient))
    });
    let (_gate, _x, report, builds) = relax_minimum(
        gate,
        &[1.0, 0.0, 0.0],
        spectral_instanton::ExternalMotion::None,
    )
    .unwrap();
    assert_eq!(builds, 1);
    let before = {
        let mut well = DoubleWell::new(1.0);
        well.evaluate(&[1.0, 0.0, 0.0], 1, 3, 0).energy[0]
    };
    assert!(report.value < before);
}

#[test]
fn mass_weighted_climb_meets_the_action_tolerance() {
    let masses = [4.0, 9.0, 16.0];
    let mut coeff = vec![0.0; 6];
    coeff[3] = 0.3;
    let mut gate = RgpotGate::new(|x: &[f64]| Ok((0.0, vec![0.0; x.len()])));
    gate.set_product(|_x, v| Ok(vec![0.0; v.len()]));
    let mut climb = TemperatureClimb::new(
        gate,
        &masses,
        spectral_instanton::ExternalMotion::None,
        0.0,
        coeff,
        2,
        &[],
    );
    let report = climb.at_beta(2.0).unwrap();
    assert!(report.grad_norm <= action_tolerance());
}

#[test]
fn cartesian_lbfgs_lowers_the_double_well() {
    let pes = DoubleWell::new(1.0);
    let x0 = 1.0;
    let mut before = pes.clone();
    let e0 = before.evaluate(&[x0], 1, 1, 0).energy[0];
    let (_pes, x, reports) = cartesian_lbfgs_steps(pes, &[x0], 4).unwrap();
    assert!(!reports.is_empty());
    let mut after = DoubleWell::new(1.0);
    let e1 = after.evaluate(&x, 1, 1, 0).energy[0];
    assert!(e1 < e0, "energy {e0} -> {e1}, x {x:?}");
}

#[test]
fn hilbert_share_partitions_two_ranks() {
    assert_eq!(hilbert_key(0, 0, 0, 1), 0);
    let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
    let xyz = [[1.0, 1.0, 1.0], [8.0, 8.0, 8.0]];
    let cutoff = 4.0;
    let two = PartRequest {
        parts: 2,
        method: Method::Hilbert,
        balance: None,
        device: false,
    };
    let assign = partition(&xyz, &cell, cutoff, None, None, two).unwrap();
    let cut = mesh_cut(&xyz, &cell, cutoff, None, None, two).unwrap();
    assert_eq!(assign, cut.assign);
    let width = halo_width(0.0, 1, cut.grid.bin_width).unwrap();
    assert_eq!(width, [0, 0, 0]);
    assert!(halo(&cut.grid, &cut.assign, 0, width).unwrap().is_empty());
    let mut owned = vec![Vec::new(), Vec::new()];
    for (atom, &bin) in cut.point_cell.iter().enumerate() {
        let rank = cut.assign[bin as usize] as usize;
        owned[rank].push(atom);
    }
    let mut flat: Vec<usize> = owned.into_iter().flatten().collect();
    flat.sort_unstable();
    assert_eq!(flat, vec![0, 1]);
    let one = PartRequest { parts: 1, ..two };
    let all = mesh_cut(&xyz, &cell, cutoff, None, None, one).unwrap();
    assert!(all
        .point_cell
        .iter()
        .all(|bin| all.assign[*bin as usize] == 0));
    let local: Vec<usize> = (0..xyz.len())
        .filter(|atom| all.assign[all.point_cell[*atom] as usize] == 0)
        .collect();
    assert_eq!(local, vec![0, 1]);
}

#[test]
fn action_stepper_follows_the_stack_and_lowers_the_well() {
    assert_eq!(choose_action_stepper(4, false), ActionStepper::Lbfgs);
    assert_eq!(choose_action_stepper(0, false), ActionStepper::Fire);
    assert_eq!(choose_action_stepper(3, true), ActionStepper::NewtonPcg);
    let pes = DoubleWell::new(1.0);
    let mut probe = pes.clone();
    let e0 = probe.evaluate(&[1.0], 1, 1, 0).energy[0];
    let (_pes, coeff, _) = action_solver_step(pes, &[1.0], 1, 1.0, &[1.0], 0.0, 2, false).unwrap();
    let mut after = DoubleWell::new(1.0);
    let e1 = after.evaluate(&coeff, 1, 1, 0).energy[0];
    assert!(e1 < e0, "{e0} -> {e1} coeff {coeff:?}");
}

#[test]
fn skin_vector_is_one_lattice_shift() {
    let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
    let mut skin = VerletSkin::new(cell, 1.0, 0.5).unwrap();
    let xyz = [[0.0, 0.0, 0.0], [9.2, 0.0, 0.0]];
    let (cols, vectors) = skin.update(&xyz).unwrap();
    assert_eq!(cols.len(), 1);
    assert!(!skin.needs_rebuild(&xyz));
    let i = cols.i[0] as usize;
    let j = cols.j[0] as usize;
    let s = skin
        .cell()
        .lattice_shift(cols.shift[0][0], cols.shift[0][1], cols.shift[0][2]);
    let once = [
        xyz[j][0] + s[0] - xyz[i][0],
        xyz[j][1] + s[1] - xyz[i][1],
        xyz[j][2] + s[2] - xyz[i][2],
    ];
    let edge = 10.0;
    assert!((vectors[0][0] - once[0]).abs() <= rounding(edge));
    assert!((cols.dist2[0] - 0.64).abs() <= rounding(edge * edge));
    let moved = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]];
    assert!(skin.needs_rebuild(&moved));
}

#[test]
fn ring_list_omits_the_instanton_springs() {
    let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
    let xyz = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [1.1, 0.0, 0.0],
    ];
    let ring = ring_neighbours(&xyz, 2, cell, 2.0, 0.2).unwrap();
    assert_eq!(ring.beads(), 2);
    assert_eq!(ring.atoms(), 2);
    for (i, j) in ring.sparsity() {
        assert_ne!(i, j);
    }
}

#[test]
fn tabulated_grid_matches_a_fresh_cosine() -> Result<(), Box<dyn std::error::Error>> {
    let table = CcTable::tabulate(8, 2.0)?;
    let fresh = tabulated_cosine(&table, 3);
    for (theta, got) in table.theta.iter().zip(&fresh) {
        assert!((got - (3.0 * theta).cos()).abs() <= rounding(1.0));
    }
    let sum = exact_sum(&[1.0, 2.0, 3.0]);
    assert!((sum - 6.0).abs() <= rounding(6.0));
    assert_eq!(
        si_graphs(),
        [SiGraph::Quadrature, SiGraph::BeadArc, SiGraph::HillFace]
    );
    assert_eq!(BatchMetrics::serial_host().device_total(), 0.0);
    assert_eq!(rows_for_budget(100, 250), 2);
    Ok(())
}

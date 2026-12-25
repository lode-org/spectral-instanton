use generic_pes_rate::{
    assemble_cyclic, barrier_factor, beta_from_kelvin, block_work, bond_difference,
    collapsed_reactant, continue_beta, cosine_warm_start, crossover_temperature,
    dense_ring_allocations, fluctuation, global_translations, harmonic_bead_log_q,
    harmonic_exact_log_q, jacobi_sym, logdet_cyclic_blocks, logdet_cyclic_strict,
    masses_from_dalton, max_abs, optimize, potential_index1, project_gradient, rate_from_well,
    reference_spectrum, refine_index1, reset_block_work, reset_dense_ring_allocations,
    spring_ring_kept_log, time_shift_vector, turning_observable, unstable_mode, BondPair,
    GenericPesError, Jacobian, Pes, PesOut, RateError, RigidFrame, Ring,
};

struct Eckart {
    flip_gradient: bool,
    offset: f64,
}

impl Pes for Eckart {
    fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
        let mut energy = vec![0.0; n_geom];
        let mut gradient = vec![0.0; n_geom * n_dof];
        let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
        for g in 0..n_geom {
            let q = x[g * n_dof];
            let c = 1.0 / q.cosh();
            let t = q.tanh();
            let v = c * c + self.offset;
            energy[g] = v;
            if deriv >= 1 {
                let d = -2.0 * c * c * t;
                gradient[g * n_dof] = if self.flip_gradient { -d } else { d };
            }
            if deriv >= 2 {
                let dd = 2.0 * c * c * (2.0 * t * t - c * c);
                hessian[(g * n_dof) * n_dof] = dd;
            }
        }
        PesOut {
            energy,
            gradient,
            hessian,
        }
    }
}

fn eckart_ring(beads: usize, beta: f64, mass: f64) -> Ring {
    let mut x = vec![0.0; beads];
    let ratio = beta / 12.0;
    let amp = (ratio * ratio - 1.0).sqrt();
    for (i, xi) in x.iter_mut().enumerate() {
        let tau = beta * i as f64 / beads as f64;
        *xi = (amp * (2.0 * std::f64::consts::PI * tau / beta).cos()).asinh();
    }
    Ring {
        beads,
        dof: 1,
        beta,
        masses: vec![mass],
        x,
    }
}

fn lu_logabs(matrix: &[f64], n: usize) -> f64 {
    let mut a = matrix.to_vec();
    let mut log_abs = 0.0;
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if piv != col {
            for j in 0..n {
                a.swap(col * n + j, piv * n + j);
            }
        }
        log_abs += a[col * n + col].abs().ln();
        let diag = a[col * n + col];
        for r in (col + 1)..n {
            let f = a[r * n + col] / diag;
            for j in (col + 1)..n {
                a[r * n + j] -= f * a[col * n + j];
            }
        }
    }
    log_abs
}

fn independent_barrier_log(ring: &Ring, v_barrier: f64) -> f64 {
    let mut pes = Eckart {
        flip_gradient: false,
        offset: 0.0,
    };
    let beta_n = ring.beta_n();
    let spring = 1.0 / beta_n.powi(2);
    let out = pes.evaluate(&ring.x, ring.beads, 1, 2);
    let mut diag = Vec::new();
    for &hess in out.hessian.iter().take(ring.beads) {
        let h = hess / ring.masses[0];
        diag.push(vec![h + 2.0 * spring]);
    }
    let full = assemble_cyclic(&diag, 1, spring);
    let spec = jacobi_sym(&full, ring.beads).unwrap();
    let mut order: Vec<usize> = (0..ring.beads).collect();
    order.sort_by(|&i, &j| {
        spec.eigenvalues[i]
            .abs()
            .partial_cmp(&spec.eigenvalues[j].abs())
            .unwrap()
    });
    let lu = lu_logabs(&full, ring.beads);
    let soft = spec.eigenvalues[order[0]];
    let kept_from_lu = lu - soft.abs().ln();
    let n_removed = 1.0;
    let raw = n_removed * (ring.beads as f64).ln()
        - (ring.beads as f64 - 1.0) * beta_n.ln()
        - 0.5 * kept_from_lu;
    let s0 = ring.kinetic_s0();
    let phase = 0.5 * (2.0 * std::f64::consts::PI * s0).ln();
    let action = ring.action(&mut pes, v_barrier);
    raw + phase - action
}

/// Independent Bunch-Kaufman / 1x1-2x2 symmetric congruence inertia count
/// (Sylvester's law of inertia, independent of `faer_eigh` and `logdet_cyclic_blocks`).
fn sylvester_negative_count(matrix: &[f64], n: usize) -> usize {
    let mut a = matrix.to_vec();
    let alpha = (1.0 + 17.0_f64.sqrt()) / 8.0;
    let mut k = 0usize;
    let mut n_neg = 0usize;
    while k < n {
        let akk = a[k * n + k].abs();
        let mut r = k;
        let mut omega_1 = 0.0;
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > omega_1 {
                omega_1 = v;
                r = i;
            }
        }
        if akk >= alpha * omega_1 || omega_1 == 0.0 {
            let d = a[k * n + k];
            if d < 0.0 {
                n_neg += 1;
            }
            for i in (k + 1)..n {
                let lik = a[i * n + k] / d;
                for j in i..n {
                    a[i * n + j] -= lik * a[j * n + k];
                    a[j * n + i] = a[i * n + j];
                }
            }
            k += 1;
        } else {
            let mut omega_r = 0.0;
            for i in k..n {
                if i != r {
                    let v = a[i * n + r].abs();
                    if v > omega_r {
                        omega_r = v;
                    }
                }
            }
            if akk * omega_r >= alpha * omega_1 * omega_1 {
                let d = a[k * n + k];
                if d < 0.0 {
                    n_neg += 1;
                }
                for i in (k + 1)..n {
                    let lik = a[i * n + k] / d;
                    for j in i..n {
                        a[i * n + j] -= lik * a[j * n + k];
                        a[j * n + i] = a[i * n + j];
                    }
                }
                k += 1;
            } else if a[r * n + r].abs() >= alpha * omega_r {
                for j in 0..n {
                    a.swap(k * n + j, r * n + j);
                }
                for i in 0..n {
                    a.swap(i * n + k, i * n + r);
                }
                let d = a[k * n + k];
                if d < 0.0 {
                    n_neg += 1;
                }
                for i in (k + 1)..n {
                    let lik = a[i * n + k] / d;
                    for j in i..n {
                        a[i * n + j] -= lik * a[j * n + k];
                        a[j * n + i] = a[i * n + j];
                    }
                }
                k += 1;
            } else {
                if r != k + 1 {
                    for j in 0..n {
                        a.swap((k + 1) * n + j, r * n + j);
                    }
                    for i in 0..n {
                        a.swap(i * n + (k + 1), i * n + r);
                    }
                }
                let d11 = a[k * n + k];
                let d21 = a[(k + 1) * n + k];
                let d22 = a[(k + 1) * n + (k + 1)];
                let det = d11 * d22 - d21 * d21;
                let tr = d11 + d22;
                if det < 0.0 {
                    n_neg += 1;
                } else if tr < 0.0 {
                    n_neg += 2;
                }
                for i in (k + 2)..n {
                    let b1 = a[i * n + k];
                    let b2 = a[i * n + (k + 1)];
                    let l1 = (d22 * b1 - d21 * b2) / det;
                    let l2 = (-d21 * b1 + d11 * b2) / det;
                    for j in i..n {
                        a[i * n + j] -= l1 * a[j * n + k] + l2 * a[j * n + (k + 1)];
                        a[j * n + i] = a[i * n + j];
                    }
                }
                k += 2;
            }
        }
    }
    n_neg
}

#[test]
fn block_logdet_matches_dense_jacobi() {
    let n = 3;
    let p = 6;
    let spring = 1.7;
    let mut diag = Vec::new();
    for b in 0..p {
        let mut block = vec![0.0; n * n];
        for i in 0..n {
            block[i * n + i] = 4.0 + 0.3 * (b + i) as f64;
            if i + 1 < n {
                block[i * n + i + 1] = 0.2;
                block[(i + 1) * n + i] = 0.2;
            }
        }
        diag.push(block);
    }
    let (log_b, neg_b) = logdet_cyclic_blocks(&diag, n, spring).unwrap();
    let spec = reference_spectrum(&diag, n, spring).unwrap();
    let dense = assemble_cyclic(&diag, n, spring);
    let lu = lu_logabs(&dense, p * n);
    let sylv = sylvester_negative_count(&dense, p * n);
    assert!((log_b - lu).abs() < 1e-8, "{} vs {}", log_b, lu);
    assert_eq!(neg_b, spec.n_negative);
    assert_eq!(neg_b, sylv);
    diag[0][0] = -3.0;
    let (log_n, neg_n) = logdet_cyclic_blocks(&diag, n, spring).unwrap();
    let spec_n = reference_spectrum(&diag, n, spring).unwrap();
    let dense_n = assemble_cyclic(&diag, n, spring);
    let lu_n = lu_logabs(&dense_n, p * n);
    let sylv_n = sylvester_negative_count(&dense_n, p * n);
    assert!((log_n - lu_n).abs() < 1e-8);
    assert_eq!(neg_n, spec_n.n_negative);
    assert_eq!(neg_n, sylv_n);
    assert!(neg_n >= 1);
}

#[test]
fn harmonic_partition_approaches_the_exact_oscillator() {
    let exact = harmonic_exact_log_q(0.2, 5.0);
    let p32 = harmonic_bead_log_q(0.2, 5.0, 32);
    let p64 = harmonic_bead_log_q(0.2, 5.0, 64);
    assert!((p64 - exact).abs() < (p32 - exact).abs());
    assert!((p64 - exact).abs() < 1e-4);
    let stiff = harmonic_exact_log_q(0.4, 20.0);
    let s32 = harmonic_bead_log_q(0.4, 20.0, 32);
    let s64 = harmonic_bead_log_q(0.4, 20.0, 64);
    assert!((s64 - stiff).abs() < (s32 - stiff).abs());
    assert!((s64 - stiff).abs() > 1e-4);
}

#[test]
fn eckart_beads_match_an_independent_determinant() {
    let mass = 72.0 / std::f64::consts::PI.powi(2);
    let beta_c = 12.0;
    let mut rows = Vec::new();
    for beads in [32usize, 64] {
        let mut ring = eckart_ring(beads, 2.0 * beta_c, mass);
        let mut pes = Eckart {
            flip_gradient: false,
            offset: 0.0,
        };
        let g = optimize(&mut ring, &mut pes, &[], 1e-8).unwrap();
        let report = barrier_factor(&ring, &mut pes, 1.0, Jacobian::SqrtTwoPiS0).unwrap();
        let indep = independent_barrier_log(&ring, 1.0);
        assert!(
            (report.log_kappa - indep).abs() < 2e-2,
            "library {} independent {} beads {beads}",
            report.log_kappa,
            indep
        );
        assert_eq!(report.n_removed, 1);
        assert_eq!(report.n_negative_kept, 1);
        assert!(report.gap_ratio > 100.0);
        assert!(g < 1e-8);
        let gap = report.log_kappa - report.log_k_qr;
        let expect = (2.0 * std::f64::consts::PI * ring.beta).ln() + ring.beta * 1.0;
        assert!(
            (gap - expect).abs() < 1e-8,
            "kappa minus kQr {gap} vs ln(2 pi beta) {expect}"
        );
        assert!(report.k_per_s.is_none());
        rows.push((beads, report.action, report.log_kappa));
    }
    assert_ne!(rows[0].0, rows[1].0);
    assert!((rows[1].1 - (-6.0)).abs() < (rows[0].1 - (-6.0)).abs());
}

#[test]
fn a_nonstationary_ring_is_refused() {
    let mass = 72.0 / std::f64::consts::PI.powi(2);
    let mut ring = eckart_ring(32, 24.0, mass);
    for x in &mut ring.x {
        *x *= 0.2;
    }
    let mut pes = Eckart {
        flip_gradient: false,
        offset: 0.0,
    };
    let err = barrier_factor(&ring, &mut pes, 1.0, Jacobian::SqrtTwoPiS0).unwrap_err();
    assert!(matches!(
        err,
        GenericPesError::NotStationary { grad_norm } if grad_norm > 0.0
    ));
}

#[test]
fn flipped_gradient_is_not_a_stationary_point() {
    let mass = 72.0 / std::f64::consts::PI.powi(2);
    let mut ring = eckart_ring(32, 24.0, mass);
    let mut good = Eckart {
        flip_gradient: false,
        offset: 0.0,
    };
    optimize(&mut ring, &mut good, &[], 1e-8).unwrap();
    let mut bad = Eckart {
        flip_gradient: true,
        offset: 0.0,
    };
    let g_good = max_abs(&ring.gradient(&mut good));
    let g_bad = max_abs(&ring.gradient(&mut bad));
    assert!(g_good < 1e-6);
    assert!(g_bad > 1.0);
}

#[test]
fn offset_and_mass_and_permutation() {
    let mass = 72.0 / std::f64::consts::PI.powi(2);
    let mut ring = eckart_ring(32, 24.0, mass);
    let mut pes = Eckart {
        flip_gradient: false,
        offset: 0.0,
    };
    optimize(&mut ring, &mut pes, &[], 1e-8).unwrap();
    let base = barrier_factor(&ring, &mut pes, 1.0, Jacobian::SqrtTwoPiS0).unwrap();
    let mut shifted = Eckart {
        flip_gradient: false,
        offset: 0.3,
    };
    let moved = barrier_factor(&ring, &mut shifted, 1.3, Jacobian::SqrtTwoPiS0).unwrap();
    assert!((base.log_kappa - moved.log_kappa).abs() < 1e-8);
    let mut heavy = ring.clone();
    heavy.masses[0] *= 2.0;
    // The same Cartesian path is not stationary at the wrong mass.
    let err = barrier_factor(&heavy, &mut pes, 1.0, Jacobian::SqrtTwoPiS0).unwrap_err();
    assert!(matches!(
        err,
        GenericPesError::NotStationary { grad_norm } if grad_norm > 0.0
    ));
}

struct Relative {
    bias: f64,
    ky: f64,
    kz: f64,
}

impl Relative {
    fn parts(&self, geom: &[f64]) -> (f64, f64, f64) {
        let q = geom[3] - geom[0];
        let y = geom[4] - geom[1];
        let z = geom[5] - geom[2];
        (q, y, z)
    }
}

impl Pes for Relative {
    fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
        let mut energy = vec![0.0; n_geom];
        let mut gradient = vec![0.0; n_geom * n_dof];
        let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
        for g in 0..n_geom {
            let geom = &x[g * n_dof..(g + 1) * n_dof];
            let (q, y, z) = self.parts(geom);
            let v = (q * q - 1.0).powi(2)
                + self.bias * q
                + 0.5 * self.ky * y * y
                + 0.5 * self.kz * z * z;
            energy[g] = v;
            if deriv == 0 {
                continue;
            }
            let dv_dq = 4.0 * q * (q * q - 1.0) + self.bias;
            let mut gcart = [0.0; 6];
            gcart[0] -= dv_dq;
            gcart[3] += dv_dq;
            gcart[1] -= self.ky * y;
            gcart[4] += self.ky * y;
            gcart[2] -= self.kz * z;
            gcart[5] += self.kz * z;
            for a in 0..6 {
                gradient[g * n_dof + a] = gcart[a];
            }
            if deriv < 2 {
                continue;
            }
            let d2q = 12.0 * q * q - 4.0;
            let mut h = [0.0; 36];
            let add = |h: &mut [f64], i: usize, j: usize, v: f64| {
                h[i * 6 + j] += v;
            };
            add(&mut h, 0, 0, d2q);
            add(&mut h, 3, 3, d2q);
            add(&mut h, 0, 3, -d2q);
            add(&mut h, 3, 0, -d2q);
            add(&mut h, 1, 1, self.ky);
            add(&mut h, 4, 4, self.ky);
            add(&mut h, 1, 4, -self.ky);
            add(&mut h, 4, 1, -self.ky);
            add(&mut h, 2, 2, self.kz);
            add(&mut h, 5, 5, self.kz);
            add(&mut h, 2, 5, -self.kz);
            add(&mut h, 5, 2, -self.kz);
            for i in 0..36 {
                hessian[g * n_dof * n_dof + i] = h[i];
            }
        }
        PesOut {
            energy,
            gradient,
            hessian,
        }
    }
}

fn well_instanton(beads: usize, beta: f64, transverse: f64) -> Ring {
    let mass = 8.0;
    let masses = vec![mass; 6];
    let mut x = vec![0.0; beads * 6];
    for i in 0..beads {
        let s = (2.0 * std::f64::consts::PI * i as f64 / beads as f64).cos();
        let q = 0.8 * s;
        x[i * 6 + 3] = 0.5 * q;
        x[i * 6] = -0.5 * q;
    }
    let _ = transverse;
    Ring {
        beads,
        dof: 6,
        beta,
        masses,
        x,
    }
}

#[test]
fn translations_are_three_global_modes_and_match_the_relative_line() {
    let beads = 16;
    let beta = 12.0;
    let mut pes = Relative {
        bias: 0.15,
        ky: 2.0,
        kz: 3.5,
    };
    let mut ring = well_instanton(beads, beta, 2.0);
    let trans = global_translations(&ring, RigidFrame::Molecule { linear: true })
        .expect("a molecule has three coordinates per atom");
    assert_eq!(trans.len(), 3);
    let bare_path = one_d_well_path(beads, beta);
    for i in 0..beads {
        let q = bare_path[i];
        ring.x[i * 6] = -0.5 * q;
        ring.x[i * 6 + 3] = 0.5 * q;
    }
    let g = optimize(&mut ring, &mut pes, &trans, 1e-6).expect("optimize");
    assert!(g < 1e-6);
    let q_hi = higher_minimum(0.15);
    let reactant_x = vec![-0.5 * q_hi, 0.0, 0.0, 0.5 * q_hi, 0.0, 0.0];
    let reactant = collapsed_reactant(&ring, &reactant_x);
    let trans_r = global_translations(&reactant, RigidFrame::Molecule { linear: true })
        .expect("a molecule has three coordinates per atom");
    let full = rate_from_well(
        &ring,
        &reactant,
        &mut pes,
        &trans,
        &trans_r,
        Jacobian::SqrtTwoPiS0,
        None,
    )
    .unwrap();
    assert_eq!(full.n_removed, 4);
    let bifurcated_reactant = collapsed_reactant(&ring, &[0.0; 6]);
    let bifurcated_translations =
        global_translations(&bifurcated_reactant, RigidFrame::Molecule { linear: true })
            .expect("a molecule has three coordinates per atom");
    let (reactant_diag, reactant_spring) = bifurcated_reactant.dynamical_matrix(&mut pes);
    let reactant_index = fluctuation(
        &reactant_diag,
        bifurcated_reactant.dof,
        reactant_spring,
        &bifurcated_translations,
        None,
    )
    .expect("bifurcated reactant fluctuation")
    .n_negative_kept;
    assert_ne!(reactant_index, 0);
    assert!(matches!(
        rate_from_well(
            &ring,
            &bifurcated_reactant,
            &mut pes,
            &trans,
            &bifurcated_translations,
            Jacobian::SqrtTwoPiS0,
            None,
        )
        .expect_err("a reactant with negative modes must be refused"),
        RateError::Index {
            expected: 0,
            found,
        }
        if found == reactant_index
    ));
    let bare = one_d_well(beads, beta);
    assert!(
        (full.log_k_au.unwrap() - bare).abs() < 1e-6,
        "{} vs {}",
        full.log_k_au.unwrap(),
        bare
    );
    let (diag, spring) = ring.dynamical_matrix(&mut pes);
    let spec = reference_spectrum(&diag, 6, spring).unwrap();
    let mut abs: Vec<f64> = spec.eigenvalues.iter().map(|v| v.abs()).collect();
    abs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let drop3: f64 = abs.iter().skip(3).map(|v| v.ln()).sum();
    let drop3p: f64 = abs.iter().skip(3 * beads).map(|v| v.ln()).sum();
    assert!((drop3 - drop3p).abs() > 1.0);
    let mut swapped = Relative {
        bias: 0.15,
        ky: 3.5,
        kz: 2.0,
    };
    let mut ring_s = ring.clone();
    for bead in 0..beads {
        ring_s.x.swap(bead * 6 + 1, bead * 6 + 2);
        ring_s.x.swap(bead * 6 + 4, bead * 6 + 5);
    }
    let trans_s = global_translations(&ring_s, RigidFrame::Molecule { linear: true })
        .expect("a molecule has three coordinates per atom");
    optimize(&mut ring_s, &mut swapped, &trans_s, 1e-6).unwrap();
    let reactant_s = collapsed_reactant(&ring_s, &reactant_x);
    let report_s = rate_from_well(
        &ring_s,
        &reactant_s,
        &mut swapped,
        &trans_s,
        &global_translations(&reactant_s, RigidFrame::Molecule { linear: true })
            .expect("a molecule has three coordinates per atom"),
        Jacobian::SqrtTwoPiS0,
        None,
    )
    .unwrap();
    assert!((report_s.log_k_au.unwrap() - full.log_k_au.unwrap()).abs() < 1e-5);
}

fn higher_minimum(bias: f64) -> f64 {
    let mut q = 1.0;
    for _ in 0..20 {
        let d1 = 4.0 * q * (q * q - 1.0) + bias;
        let d2 = 12.0 * q * q - 4.0;
        q -= d1 / d2;
    }
    q
}

fn one_d_well_path(beads: usize, beta: f64) -> Vec<f64> {
    const BIAS: f64 = 0.15;
    struct Q;
    impl Pes for Q {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom];
            let mut hessian = vec![0.0; n_geom];
            for g in 0..n_geom {
                let q = x[g];
                energy[g] = (q * q - 1.0).powi(2) + BIAS * q;
                if deriv >= 1 {
                    gradient[g] = 4.0 * q * (q * q - 1.0) + BIAS;
                }
                if deriv >= 2 {
                    hessian[g] = 12.0 * q * q - 4.0;
                }
            }
            let _ = n_dof;
            PesOut {
                energy,
                gradient,
                hessian,
            }
        }
    }
    let mut ring = Ring {
        beads,
        dof: 1,
        beta,
        masses: vec![4.0],
        x: (0..beads)
            .map(|i| 0.8 * (2.0 * std::f64::consts::PI * i as f64 / beads as f64).cos())
            .collect(),
    };
    let mut pes = Q;
    optimize(&mut ring, &mut pes, &[], 1e-8).unwrap();
    ring.x
}

fn one_d_well(beads: usize, beta: f64) -> f64 {
    // Relative coordinate q with reduced mass μ = m/2, m=8, so μ=4.
    const BIAS: f64 = 0.15;
    // V=(q^2-1)^2. Instanton and reactant rebuilt in one dimension and scored
    // with the same public rate, which is the separable reference.
    struct Q;
    impl Pes for Q {
        fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
            let mut energy = vec![0.0; n_geom];
            let mut gradient = vec![0.0; n_geom];
            let mut hessian = vec![0.0; n_geom];
            for g in 0..n_geom {
                let q = x[g];
                energy[g] = (q * q - 1.0).powi(2) + BIAS * q;
                if deriv >= 1 {
                    gradient[g] = 4.0 * q * (q * q - 1.0) + BIAS;
                }
                if deriv >= 2 {
                    hessian[g] = 12.0 * q * q - 4.0;
                }
            }
            let _ = n_dof;
            PesOut {
                energy,
                gradient,
                hessian,
            }
        }
    }
    let mut ring = Ring {
        beads,
        dof: 1,
        beta,
        masses: vec![4.0],
        x: (0..beads)
            .map(|i| 0.8 * (2.0 * std::f64::consts::PI * i as f64 / beads as f64).cos())
            .collect(),
    };
    let mut pes = Q;
    optimize(&mut ring, &mut pes, &[], 1e-8).unwrap();
    let reactant = collapsed_reactant(&ring, &[higher_minimum(BIAS)]);
    rate_from_well(
        &ring,
        &reactant,
        &mut pes,
        &[],
        &[],
        Jacobian::SqrtTwoPiS0,
        None,
    )
    .unwrap()
    .log_k_au
    .unwrap()
}

#[test]
fn turning_point_uses_the_callers_indices_and_minimum_image() {
    let cell = minimage::Cell::ortho(10.0, 10.0, 10.0).unwrap();
    let oh = BondPair {
        donor: 0,
        hydrogen: 1,
    };
    let nh = BondPair {
        donor: 2,
        hydrogen: 1,
    };
    let mut coords = vec![0.0; 9];
    coords[0] = 0.2;
    coords[3] = 1.2;
    coords[6] = 9.7;
    coords[7] = 0.0;
    let d = bond_difference(Some(&cell), &coords, oh, nh);
    let d_oh = 1.0;
    let d_nh = 1.5;
    assert!((d - (d_nh - d_oh)).abs() < 1e-12);
    let mut beads = Vec::new();
    beads.extend_from_slice(&coords);
    beads.extend_from_slice(&coords);
    beads[9] += 0.4;
    let obs = turning_observable(Some(&cell), &beads, 3, oh, nh);
    assert!(obs.is_finite());

    // The nearest image across the long diagonal of a hexagonal cell is not
    // the one that the wrap in fractional coordinates gives.
    let hexagonal = minimage::Cell::from_con_box([10.0, 10.0, 20.0], [90.0, 90.0, 60.0]).unwrap();
    coords[3..6].copy_from_slice(&hexagonal.cartesian([0.4, 0.4, 0.0]));
    coords[..3].copy_from_slice(&[0.0; 3]);
    coords[6..].copy_from_slice(&[0.0; 3]);
    coords[8] = 3.0;
    let nearest = (28.0_f64).sqrt();
    let d = bond_difference(Some(&hexagonal), &coords, oh, nh);
    assert!((d - ((nearest * nearest + 9.0).sqrt() - nearest)).abs() < 1e-12);
    let far = 0.4 * 300.0_f64.sqrt();
    let d = bond_difference(None, &coords, oh, nh);
    assert!((d - ((far * far + 9.0).sqrt() - far)).abs() < 1e-12);
}

struct OneWell;

impl Pes for OneWell {
    fn evaluate(&mut self, x: &[f64], n_geom: usize, _n_dof: usize, deriv: u8) -> PesOut {
        let bias = 0.15;
        let mut energy = vec![0.0; n_geom];
        let mut gradient = vec![0.0; n_geom];
        let mut hessian = vec![0.0; n_geom];
        for g in 0..n_geom {
            let q = x[g];
            energy[g] = (q * q - 1.0).powi(2) + bias * q;
            if deriv >= 1 {
                gradient[g] = 4.0 * q * (q * q - 1.0) + bias;
            }
            if deriv >= 2 {
                hessian[g] = 12.0 * q * q - 4.0;
            }
        }
        PesOut {
            energy,
            gradient,
            hessian,
        }
    }
}

fn symmetric_eckart_log(beta: f64) -> f64 {
    let alpha = 12.0;
    let b = beta / 12.0;
    (2.0 * (std::f64::consts::PI * alpha / b).sqrt()).ln() + alpha * (b - 1.0).powi(2) / b
}

#[test]
fn temperature_sweep_reports_each_bead_count() {
    let mass = 72.0 / std::f64::consts::PI.powi(2);
    let omega = std::f64::consts::PI / 6.0;
    let tc = crossover_temperature(omega);
    let mut pes = Eckart {
        flip_gradient: false,
        offset: 0.0,
    };
    let mut warm = Vec::new();
    for beads in [32usize, 64] {
        let mut ring = eckart_ring(beads, 24.0, mass);
        optimize(&mut ring, &mut pes, &[], 1e-7).unwrap();
        let report = barrier_factor(&ring, &mut pes, 1.0, Jacobian::SqrtTwoPiS0).unwrap();
        let sci24 = symmetric_eckart_log(24.0);
        println!(
            "sweep beads {beads} beta 24 log_k {} sci {} action {} gap {}",
            report.log_kappa, sci24, report.action, report.gap_ratio
        );
        assert!((report.log_kappa - sci24).abs() < 0.05);
        warm.push(report.log_kappa);
        let mut colder = eckart_ring(beads, 48.0, mass);
        let colder_rate = optimize(&mut colder, &mut pes, &[], 1e-7)
            .and_then(|_| barrier_factor(&colder, &mut pes, 1.0, Jacobian::SqrtTwoPiS0));
        match colder_rate {
            Ok(report) => {
                let sci48 = symmetric_eckart_log(48.0);
                println!(
                    "sweep beads {beads} beta 48 log_k {} sci {} action {} gap {}",
                    report.log_kappa, sci48, report.action, report.gap_ratio
                );
                assert!((report.log_kappa - sci48).abs() < 0.05);
            }
            Err(message) => println!("sweep beads {beads} beta 48 refused: {message}"),
        }
    }
    assert!((warm[0] - warm[1]).abs() > 1e-4);
    let beta_5k = beta_from_kelvin(5.0);
    let mut deep = eckart_ring(32, beta_5k, mass);
    let deep_opt = optimize(&mut deep, &mut pes, &[], 1e-6);
    let deep_rate =
        deep_opt.and_then(|_| barrier_factor(&deep, &mut pes, 1.0, Jacobian::SqrtTwoPiS0));
    assert!(tc > 1.0e3);
    assert!(beta_5k > 1.0e3 * 12.0);
    match deep_rate {
        Ok(report) => {
            println!(
                "toy 5 K conversion beads 32 action {} log_kappa {}",
                report.action, report.log_kappa
            );
            assert_eq!(report.beads, 32);
            assert!(report.action < -10.0);
        }
        Err(message) => {
            println!("toy 5 K conversion refused: {message}");
            assert!(matches!(message, GenericPesError::Solver(_)));
        }
    }
}

#[test]
fn dalton_masses_repeat_on_xyz() {
    let m = masses_from_dalton(&[1.0, 16.0]);
    assert_eq!(m.len(), 6);
    assert!((m[0] - 1822.8885).abs() < 1e-6);
    assert_eq!(m[0], m[1]);
    assert_eq!(m[1], m[2]);
    assert!((m[3] / m[0] - 16.0).abs() < 1e-12);
}

#[test]
fn removing_phonon_copies_is_not_the_projector() {
    let n = 2;
    let p = 8;
    let spring = 3.0;
    let diag = vec![vec![5.0, 0.2, 0.2, 6.0]; p];
    let full = assemble_cyclic(&diag, n, spring);
    let fluct = fluctuation(&diag, n, spring, &[], None).unwrap();
    assert_eq!(fluct.n_removed, 0);
    assert!((fluct.log_abs_kept - lu_logabs(&full, p * n)).abs() < 1e-8);
}

#[test]
fn process_prints_its_own_cpu_list() {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status
        .lines()
        .find(|ln| ln.starts_with("Cpus_allowed_list"))
        .unwrap();
    println!("TEST_PROCESS {line}");
    assert!(line.contains(':'));
}

#[test]
fn near_singular_indefinite_block_matches_dense() {
    let n = 3;
    let p = 8;
    let spring = 0.35;
    let mut diag = Vec::new();
    for b in 0..p {
        let mut block = vec![0.0; n * n];
        for i in 0..n {
            block[i * n + i] = 3.5 + 0.4 * (b + 1) as f64 + 0.2 * i as f64;
            if i + 1 < n {
                block[i * n + i + 1] = 0.15;
                block[(i + 1) * n + i] = 0.15;
            }
        }
        diag.push(block);
    }
    // Leading block: one negative curvature and one tiny pivot.
    diag[0] = vec![0.0; n * n];
    diag[0][0] = -1.7;
    diag[0][4] = 1.0e-12;
    diag[0][8] = 4.5;
    let lead = diag[0][4].abs();
    assert!(lead < 1e-8);
    let (log_b, neg_b) = logdet_cyclic_blocks(&diag, n, spring).unwrap();
    let full = assemble_cyclic(&diag, n, spring);
    let spec = reference_spectrum(&diag, n, spring).unwrap();
    let lu = lu_logabs(&full, p * n);
    assert!((log_b - lu).abs() < 1e-6, "block {log_b} lu {lu}");
    assert_eq!(neg_b, spec.n_negative);
    assert!(neg_b >= 1);
}

fn flux_log_k_qr(beta: f64, mass: f64) -> f64 {
    // Exact Eckart flux. κ = β exp(β V_b) ∫ T(E) exp(-β E) dE,
    // and k Q_r = κ exp(-β V_b) / (2 π β) with the barrier at V_b = 1.
    let v_b = 1.0;
    let kappa = exact_eckart_kappa(beta, mass, v_b);
    kappa - beta * v_b - (2.0 * std::f64::consts::PI * beta).ln()
}

fn exact_eckart_kappa(beta: f64, mass: f64, v_b: f64) -> f64 {
    let mut n = 512usize;
    let mut prev = eckart_integral(beta, mass, v_b, n);
    let mut diff = f64::INFINITY;
    while diff.abs() > 1e-7 {
        n *= 2;
        let nxt = eckart_integral(beta, mass, v_b, n);
        diff = nxt - prev;
        prev = nxt;
        if n > 1 << 18 {
            break;
        }
    }
    prev
}

fn eckart_integral(beta: f64, mass: f64, v_b: f64, n: usize) -> f64 {
    let u_hi = 80.0;
    let mut acc = 0.0;
    let mut last = 0.0;
    for i in 0..=n {
        let s = i as f64 / n as f64;
        let u = u_hi * s * s;
        let energy = u / beta;
        let t = eckart_transmission(energy, mass);
        let y = t * (-u).exp() * (2.0 * u_hi * s);
        if i > 0 {
            acc += 0.5 * (y + last) / n as f64;
        }
        last = y;
    }
    // acc = β ∫ T exp(-β E) dE. κ = β exp(β V_b) ∫ T exp(-β E) dE.
    acc.ln() + beta * v_b
}

fn eckart_transmission(energy: f64, mass: f64) -> f64 {
    if energy <= 0.0 {
        return 0.0;
    }
    let b = 4.0;
    let length = std::f64::consts::PI;
    let scale = length / (2.0 * std::f64::consts::PI);
    let alpha = scale * (2.0 * mass * energy).sqrt();
    let beta_w = alpha;
    let disc =
        2.0 * mass * b * length * length / (std::f64::consts::PI * std::f64::consts::PI) - 1.0;
    let chd = (std::f64::consts::PI * disc.sqrt()).cosh();
    let p = 2.0 * std::f64::consts::PI * (alpha + beta_w);
    let q = 2.0 * std::f64::consts::PI * (alpha - beta_w);
    let value = if p > 40.0 {
        let num = 1.0 - (q - p).exp() - (-q - p).exp();
        let den = 1.0 + (-2.0 * p).exp() + 2.0 * chd * (-p).exp();
        num / den
    } else {
        (p.cosh() - q.cosh()) / (p.cosh() + chd)
    };
    value.clamp(0.0, 1.0)
}

#[test]
fn absolute_k_qr_matches_the_flux_definition_not_kappa() {
    let mass = 72.0 / std::f64::consts::PI.powi(2);
    let mut ring = eckart_ring(64, 24.0, mass);
    let mut pes = Eckart {
        flip_gradient: false,
        offset: 0.0,
    };
    optimize(&mut ring, &mut pes, &[], 1e-8).unwrap();
    let report = barrier_factor(&ring, &mut pes, 1.0, Jacobian::SqrtTwoPiS0).unwrap();
    let exact = flux_log_k_qr(24.0, mass);
    let semiclassical_gap = report.log_k_qr - exact;
    println!(
        "kQr bead {} flux {} gap {} kappa {}",
        report.log_k_qr, exact, semiclassical_gap, report.log_kappa
    );
    // A missing 2πβ would move this gap by about ln(2π·24) ≈ 5.
    assert!(semiclassical_gap.abs() < 0.5, "gap {semiclassical_gap}");
    assert!(semiclassical_gap.abs() > 0.05);
    assert!(report.log_k_au.is_none());
    // The Eckart barrier has no bound reactant. The stated partition is a
    // harmonic oscillator at ω = 1 in the same energy unit, ħ = 1:
    // Q_r = 1 / (2 sinh(β ω / 2)). k = (k Q_r) / Q_r, then / 2.4188843265857e-17.
    let omega = 1.0;
    let log_q = harmonic_exact_log_q(omega, 24.0);
    let log_k_flux = exact - log_q;
    let log_k_bead = report.log_k_qr - log_q;
    let k_per_s = (log_k_flux - generic_pes_rate::AU_TIME_S.ln()).exp();
    let recovered = k_per_s * log_q.exp() * generic_pes_rate::AU_TIME_S;
    println!(
        "stated omega {omega} log_Q {log_q} log_k_flux {log_k_flux} log_k_bead {log_k_bead} flux_k_per_s {k_per_s}"
    );
    assert!((recovered / exact.exp() - 1.0).abs() < 1e-9);
    assert!((log_k_bead - log_k_flux - semiclassical_gap).abs() < 1e-12);
}

#[test]
fn generic_toy_reaches_p32_and_p64_from_a_cosine_seed() {
    for beads in [32usize, 64] {
        let masses = vec![8.0; 6];
        let mut pes = Relative {
            bias: 0.15,
            ky: 2.0,
            kz: 3.5,
        };
        let mut x = vec![0.0; 6];
        potential_index1(
            &mut x,
            &masses,
            &mut pes,
            RigidFrame::Molecule { linear: true },
        )
        .unwrap();
        let (mode, curv) = unstable_mode(&x, &masses, &mut pes).unwrap();
        let beta_c = 2.0 * std::f64::consts::PI / (-curv).sqrt();
        let mut ring = cosine_warm_start(&x, &mode, 0.25, 1.15 * beta_c, beads, &masses);
        let trans = global_translations(&ring, RigidFrame::Molecule { linear: true })
            .expect("a molecule has three coordinates per atom");
        let g0 = max_abs(&project_gradient(&ring.gradient(&mut pes), &trans));
        assert!(
            g0 > 1e-3,
            "cosine seed was already stationary, gradient {g0}"
        );
        refine_index1(&mut ring, &mut pes, &trans, 1e-6).unwrap();
        let refined = continue_beta(&mut ring, &mut pes, &trans, 2.0 * beta_c, 1e-6).unwrap();
        assert!(refined.stationarity < 1e-6);
        let q_hi = higher_minimum(0.15);
        let reactant_x = vec![-0.5 * q_hi, 0.0, 0.0, 0.5 * q_hi, 0.0, 0.0];
        let reactant = collapsed_reactant(&ring, &reactant_x);
        let rate = rate_from_well(
            &ring,
            &reactant,
            &mut pes,
            &trans,
            &global_translations(&reactant, RigidFrame::Molecule { linear: true })
                .expect("a molecule has three coordinates per atom"),
            Jacobian::SqrtS0OverTwoPi,
            None,
        )
        .unwrap();
        println!(
            "toy beads {beads} log_k_au {} fixture_k_per_s {} removed {} negative {}",
            rate.log_k_au.unwrap(),
            rate.log_k_per_s.unwrap(),
            rate.n_removed,
            rate.n_negative_kept
        );
        assert_eq!(rate.n_removed, 4);
        assert_eq!(rate.n_negative_kept, 1);
        assert!(rate.k_per_s.unwrap().is_finite());
    }
}

#[test]
fn index1_refine_passes_1024_coordinates() {
    let mass = 72.0 / std::f64::consts::PI.powi(2);
    let beads = 2048usize;
    let mut pes = Eckart {
        flip_gradient: false,
        offset: 0.0,
    };
    let mut ring = cosine_warm_start(&[0.0], &[1.0], 0.35, 14.0, beads, &[mass]);
    assert!(ring.beads * ring.dof > 1024);
    let report = refine_index1(&mut ring, &mut pes, &[], 1e-6).unwrap();
    println!(
        "large beads {} stationarity {} rayleigh {} steps {}",
        ring.beads, report.stationarity, report.rayleigh_unstable, report.steps
    );
    assert!(report.stationarity < 1e-6);
    reset_dense_ring_allocations();
    let scored = barrier_factor(&ring, &mut pes, 1.0, Jacobian::SqrtS0OverTwoPi).unwrap();
    println!(
        "large beads {} negative {} dense {}",
        ring.beads,
        scored.n_negative_kept,
        dense_ring_allocations()
    );
    assert_eq!(scored.n_negative_kept, 1);
    assert_eq!(dense_ring_allocations(), 0);
}

#[test]
fn symmetric_prefactor_offset_through_p256() {
    let mass = 72.0 / std::f64::consts::PI.powi(2);
    let closed = symmetric_eckart_log(24.0);
    let mut prev_action = f64::MAX;
    let mut prev_pref = f64::MAX;
    for beads in [64usize, 128, 256] {
        let mut ring = eckart_ring(beads, 24.0, mass);
        let mut pes = Eckart {
            flip_gradient: false,
            offset: 0.0,
        };
        optimize(&mut ring, &mut pes, &[], 1e-8).unwrap();
        let report = barrier_factor(&ring, &mut pes, 1.0, Jacobian::SqrtTwoPiS0).unwrap();
        let action_err = report.action - (-6.0);
        let pref_err = (report.log_kappa - closed) - action_err;
        let (diag, spring) = ring.dynamical_matrix(&mut pes);
        let spec = reference_spectrum(&diag, 1, spring).unwrap();
        let mut ev = spec.eigenvalues.clone();
        ev.sort_by(|a, b| a.abs().partial_cmp(&b.abs()).unwrap());
        println!(
            "P {beads} log_kappa {} action {} action_err {} pref_err {} lam0 {} lam1 {}",
            report.log_kappa, report.action, action_err, pref_err, ev[0], ev[1]
        );
        assert!(action_err.abs() < prev_action, "action error {action_err}");
        assert!(pref_err.abs() < prev_pref, "prefactor remainder {pref_err}");
        prev_action = action_err.abs();
        prev_pref = pref_err.abs();
    }
    assert!(prev_pref < 2e-3, "P=256 prefactor remainder {prev_pref}");
    let mut cold = Vec::new();
    for beads in [128usize, 256] {
        let mut ring = eckart_ring(beads, 48.0, mass);
        let mut pes = Eckart {
            flip_gradient: false,
            offset: 0.0,
        };
        let scored = optimize(&mut ring, &mut pes, &[], 1e-7)
            .and_then(|_| barrier_factor(&ring, &mut pes, 1.0, Jacobian::SqrtS0OverTwoPi));
        match scored {
            Ok(report) => {
                let closed = symmetric_eckart_log(48.0);
                let action_err = report.action - (-27.0);
                let pref_err = (report.log_kappa - closed) - action_err;
                println!(
                    "beta 48 P {beads} log_kappa {} action_err {} pref_err {}",
                    report.log_kappa, action_err, pref_err
                );
                cold.push(pref_err.abs());
            }
            Err(message) => println!("beta 48 P {beads} refused: {message}"),
        }
    }
    if cold.len() == 2 {
        assert!(cold[1] < cold[0], "beta 48 prefactor did not fall");
    }
}

#[test]
fn block_logdet_matches_dense_above_100_coordinates() {
    let n = 6;
    let p = 20;
    assert!(n * p >= 100);
    let spring = 0.8;
    let mut diag = Vec::new();
    for b in 0..p {
        let mut block = vec![0.0; n * n];
        for i in 0..n {
            block[i * n + i] = 2.5 + 0.15 * ((b + 3 * i) % 5) as f64;
            if i + 1 < n {
                block[i * n + i + 1] = 0.2;
                block[(i + 1) * n + i] = 0.2;
            }
            // Couple the two atoms' x coordinates so the block is not diagonal.
            if i == 0 {
                block[3] = -0.4;
                block[3 * n] = -0.4;
            }
        }
        diag.push(block);
    }
    let (log_b, neg_b) = logdet_cyclic_strict(&diag, n, spring).unwrap();
    let full = assemble_cyclic(&diag, n, spring);
    let lu = lu_logabs(&full, n * p);
    let spec = reference_spectrum(&diag, n, spring).unwrap();
    assert!((log_b - lu).abs() < 1e-6, "block {log_b} lu {lu}");
    assert_eq!(neg_b, spec.n_negative);
}

#[test]
fn strict_block_logdet_refuses_a_nonprojector_pivot() {
    // Coordinate 0 is a pure spring ring: its j = 0 eigenvalue is an exact zero
    // and it is not removed as a declared projector. The strict factorization
    // must refuse rather than replace the pivot by ±1.
    let n = 2;
    let p = 6;
    let spring = 1.0;
    let mut diag = Vec::new();
    for _ in 0..p {
        let mut block = vec![0.0; n * n];
        block[0] = 2.0 * spring;
        block[3] = 4.0 + 2.0 * spring;
        diag.push(block);
    }
    let err = logdet_cyclic_strict(&diag, n, spring).unwrap_err();
    println!("strict refusal: {err}");
    assert!(matches!(err, GenericPesError::RegularizedPivot(_)));
}

#[test]
fn reactant_partition_sets_the_rate_per_second() {
    let beta = 12.0;
    let beads = 32usize;
    let mass = 4.0;
    let path = one_d_well_path(beads, beta);
    let mut pes = OneWell;
    let ring = Ring {
        beads,
        dof: 1,
        beta,
        masses: vec![mass],
        x: path,
    };
    let q_min = higher_minimum(0.15);
    let reactant = collapsed_reactant(&ring, &[q_min]);
    let rate = rate_from_well(
        &ring,
        &reactant,
        &mut pes,
        &[],
        &[],
        Jacobian::SqrtS0OverTwoPi,
        None,
    )
    .unwrap();
    let curv = pes.evaluate(&[q_min], 1, 1, 2).hessian[0];
    let omega = (curv / mass).sqrt();
    let v_min = pes.evaluate(&[q_min], 1, 1, 2).energy[0];
    let q_bead = harmonic_bead_log_q(omega, beta, beads);
    let q_exact = harmonic_exact_log_q(omega, beta);
    let log_k_au = rate.log_k_au.unwrap();
    let log_q = rate.log_k_qr - log_k_au + beta * v_min;
    let k_per_s = rate.k_per_s.unwrap();
    let from_au = log_k_au.exp() / generic_pes_rate::AU_TIME_S;
    let k_s_exact_q =
        (rate.log_k_qr - (q_exact - beta * v_min)).exp() / generic_pes_rate::AU_TIME_S;
    let ratio = k_s_exact_q / k_per_s;
    let q_ratio = (q_bead - q_exact).exp();
    println!(
        "omega {omega} log_Q_library {log_q} log_Q_bead {q_bead} log_Q_exact {q_exact} k_old {k_per_s} k_new {k_s_exact_q} k_new/k_old {ratio} Q_bead/Q_exact {q_ratio}"
    );
    assert!(
        (log_q - q_bead).abs() < 1e-4,
        "library Q {log_q} bead formula {q_bead}"
    );
    assert!((k_per_s - from_au).abs() / k_per_s < 1e-12);
    // k_new uses Q_exact and k_old uses Q_bead. k ∝ 1/Q, so k_new/k_old = Q_bead/Q_exact.
    assert!((ratio.ln() - (q_bead - q_exact)).abs() < 1e-6);
    assert!((q_ratio - ratio).abs() < 1e-8 * ratio);
}

/// The public rate and the public refiner, on a coupled multi-block ring.
///
/// Block helpers are not the gate. `rate_from_well` and `refine_index1` are.
/// A dense `(P n)^2` matrix inside either call fails this test.
#[test]
fn public_rate_path_allocates_no_dense_ring() {
    let beads = 24usize;
    let masses = vec![8.0; 6];
    assert!(beads * 6 >= 100);
    let mut pes = Relative {
        bias: 0.15,
        ky: 2.0,
        kz: 3.5,
    };
    let mut x = vec![0.0; 6];
    potential_index1(
        &mut x,
        &masses,
        &mut pes,
        RigidFrame::Molecule { linear: true },
    )
    .unwrap();
    let (mode, curv) = unstable_mode(&x, &masses, &mut pes).unwrap();
    let beta_c = 2.0 * std::f64::consts::PI / (-curv).sqrt();
    let mut ring = cosine_warm_start(&x, &mode, 0.25, 1.15 * beta_c, beads, &masses);
    let trans = global_translations(&ring, RigidFrame::Molecule { linear: true })
        .expect("a molecule has three coordinates per atom");
    reset_dense_ring_allocations();
    let refined = refine_index1(&mut ring, &mut pes, &trans, 1e-6).unwrap();
    continue_beta(&mut ring, &mut pes, &trans, 2.0 * beta_c, 1e-6).unwrap();
    let q_hi = higher_minimum(0.15);
    let reactant_x = vec![-0.5 * q_hi, 0.0, 0.0, 0.5 * q_hi, 0.0, 0.0];
    let reactant = collapsed_reactant(&ring, &reactant_x);
    let rate = rate_from_well(
        &ring,
        &reactant,
        &mut pes,
        &trans,
        &global_translations(&reactant, RigidFrame::Molecule { linear: true })
            .expect("a molecule has three coordinates per atom"),
        Jacobian::SqrtS0OverTwoPi,
        None,
    )
    .unwrap();
    let dense = dense_ring_allocations();
    println!(
        "public path dense_ring_allocations {dense} negative {} removed {} stationarity {}",
        rate.n_negative_kept, rate.n_removed, refined.stationarity
    );
    assert_eq!(
        dense, 0,
        "rate_from_well or the refiner built {dense} dense full-ring matrices"
    );
    assert_eq!(rate.n_negative_kept, 1);
    assert_eq!(rate.n_removed, 4);
}

fn scalar_eigs(diag: &[f64], spring: f64) -> (Vec<f64>, Vec<f64>) {
    let p = diag.len();
    let mut m = vec![0.0; p * p];
    for i in 0..p {
        m[i * p + i] = diag[i];
        let nxt = (i + 1) % p;
        m[i * p + nxt] -= spring;
        m[nxt * p + i] -= spring;
    }
    let spec = jacobi_sym(&m, p).unwrap();
    (spec.eigenvalues, spec.vectors)
}

fn shift_softest(diag: &mut [f64], spring: f64, eps: f64) -> (Vec<f64>, usize, f64) {
    let (evals, vectors) = scalar_eigs(diag, spring);
    let mut k = 0usize;
    for i in 1..evals.len() {
        if evals[i].abs() < evals[k].abs() {
            k = i;
        }
    }
    let shift = evals[k] - eps;
    for d in diag.iter_mut() {
        *d -= shift;
    }
    let mut gap = f64::MAX;
    for (i, e) in evals.iter().enumerate() {
        if i != k {
            gap = gap.min((e - shift).abs());
        }
    }
    (vectors, k, gap)
}

fn constant_soft(beads: usize, spring: f64, eps: f64) -> Vec<f64> {
    vec![eps + 2.0 * spring; beads]
}

fn split_time_chain(beads: usize, spring: f64, eps: f64) -> (Vec<f64>, Vec<f64>, usize, f64) {
    // Dynamical diagonal. A wide dip isolates one soft eigenvalue whose
    // eigenvector is orthogonal to a constant, with the next |eigenvalue|
    // near 0.36 at spring = 1 and 64 beads.
    assert!((spring - 1.0).abs() < 1e-12);
    assert_eq!(beads, 64);
    let mut d = vec![0.0; beads];
    let mid = beads as f64 / 2.0;
    for (b, db) in d.iter_mut().enumerate() {
        let z = (b as f64 - mid) / 4.0;
        *db = 3.0 - 1.8 * (-0.5 * z * z).exp();
    }
    let (vectors, k, gap) = shift_softest(&mut d, spring, eps);
    (d, vectors, k, gap)
}

fn mix_vector(n: usize, protect: usize) -> Vec<f64> {
    let mut v = vec![0.0; n];
    for (i, vi) in v.iter_mut().enumerate().skip(protect) {
        *vi = ((i * 17 + 3) % 97) as f64 + 0.5;
    }
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in &mut v {
        *x /= norm;
    }
    v
}

fn congruence(v: &[f64], d: &[f64]) -> Vec<f64> {
    let n = d.len();
    let mut vdw = 0.0;
    for i in 0..n {
        vdw += v[i] * d[i] * v[i];
    }
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let diag = if i == j { d[i] } else { 0.0 };
            out[i * n + j] = diag - 2.0 * d[i] * v[i] * v[j] - 2.0 * v[i] * d[j] * v[j]
                + 4.0 * vdw * v[i] * v[j];
        }
    }
    out
}

fn coupled_blocks(curves: &[Vec<f64>], spring: f64, v: &[f64]) -> Vec<Vec<f64>> {
    let n = curves.len();
    let p = curves[0].len();
    let mut diag = Vec::with_capacity(p);
    for b in 0..p {
        let d: Vec<f64> = curves.iter().map(|curve| curve[b] + 2.0 * spring).collect();
        if v.iter().map(|x| x * x).sum::<f64>() < 1e-30 {
            let mut block = vec![0.0; n * n];
            for a in 0..n {
                block[a * n + a] = d[a];
            }
            diag.push(block);
        } else {
            diag.push(congruence(v, &d));
        }
    }
    diag
}

fn embed_mode(beads: usize, n: usize, v: &[f64], dir: usize, amp: &[f64]) -> Vec<f64> {
    let mut t = vec![0.0; beads * n];
    for b in 0..beads {
        for a in 0..n {
            let q = (if a == dir { 1.0 } else { 0.0 }) - 2.0 * v[a] * v[dir];
            t[b * n + a] = amp[b] * q;
        }
    }
    let norm = t.iter().map(|x| x * x).sum::<f64>().sqrt();
    for x in &mut t {
        *x /= norm;
    }
    t
}

fn kept_from_chains(
    curves: &[Vec<f64>],
    spring: f64,
    transverse_from: usize,
    time_lambda: f64,
    tau: f64,
    n_trans: usize,
    beads: usize,
) -> (f64, usize) {
    let mut kept = spring_ring_kept_log(spring, beads) * n_trans as f64;
    let mut neg = 0usize;
    let mut best = f64::MAX;
    let mut best_e = 0.0;
    for curve in curves.iter().skip(transverse_from) {
        let d: Vec<f64> = curve
            .iter()
            .take(beads)
            .map(|&c| c + 2.0 * spring)
            .collect();
        let (evals, _) = scalar_eigs(&d, spring);
        for e in evals {
            let dist = (e - time_lambda).abs();
            if dist < best {
                best = dist;
                best_e = e;
            }
        }
    }
    assert!(
        best < 1e-6,
        "structured spectrum missed the time eigenvalue by {best}"
    );
    let mut dropped = false;
    for curve in curves.iter().skip(transverse_from) {
        let d: Vec<f64> = curve
            .iter()
            .take(beads)
            .map(|&c| c + 2.0 * spring)
            .collect();
        let (evals, _) = scalar_eigs(&d, spring);
        for e in evals {
            if !dropped && (e - best_e).abs() <= best {
                dropped = true;
                continue;
            }
            kept += (e + tau).abs().ln();
            if e < 0.0 {
                neg += 1;
            }
        }
    }
    (kept, neg)
}

#[test]
fn missed_negative_near_zero_is_refused_or_counted() {
    // Circulant blocks. The next-mode seed has no constant Fourier piece, so a
    // constant negative on another coordinate is invisible to that iteration.
    // Inertia at the proposed window has to refuse it, or the kept count has
    // to include it. Dropping it under the shift is a failure.
    let n = 4usize;
    let p = 16usize;
    let spring = 1.0;
    let mut curves = vec![vec![1.0; p]; n];
    curves[0] = vec![1.0e-6; p];
    curves[1] = vec![-1.0e-4; p];
    let diag = coupled_blocks(&curves, spring, &vec![0.0; n]);
    let mut time = vec![0.0; p * n];
    for b in 0..p {
        time[b * n] = 1.0;
    }
    match fluctuation(&diag, n, spring, &[], Some(&time)) {
        Err(err) => {
            println!("missed negative refusal: {err}");
            assert!(matches!(err, GenericPesError::SpectralExclusion(_)));
        }
        Ok(scored) => {
            println!("missed negative counted {}", scored.n_negative_kept);
            assert_eq!(scored.n_negative_kept, 1);
            assert!(scored.shift_error_bound <= 1e-4);
        }
    }
}

#[test]
fn coupled_indefinite_quasimode_matches_dense_above_100() {
    let n = 8usize;
    let p = 16usize;
    assert!(n * p >= 100);
    let spring = 1.0;
    let v = mix_vector(n, 0);
    let dyn0 = constant_soft(p, spring, -1.0e-6);
    let mut curves = vec![vec![1.5; p]; n];
    for b in 0..p {
        curves[0][b] = dyn0[b] - 2.0 * spring;
        curves[1][b] = -0.05;
    }
    let diag = coupled_blocks(&curves, spring, &v);
    let amp = vec![1.0; p];
    let time = embed_mode(p, n, &v, 0, &amp);
    let scored = fluctuation(&diag, n, spring, &[], Some(&time)).unwrap();
    let (kept, neg) = kept_from_chains(&curves, spring, 0, scored.removed_abs[0], scored.tau, 0, p);
    let spec = reference_spectrum(&diag, n, spring).unwrap();
    let mut structured = Vec::new();
    for curve in curves.iter().take(n) {
        let d: Vec<f64> = curve.iter().take(p).map(|&c| c + 2.0 * spring).collect();
        let (evals, _) = scalar_eigs(&d, spring);
        structured.extend(evals);
    }
    let mut dense = spec.eigenvalues.clone();
    structured.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dense.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let spectrum_gap = structured
        .iter()
        .zip(&dense)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    println!(
        "dense-100 block {} structured {} spectrum_gap {spectrum_gap} negative {} residual {} eigen_error {} shift_bound {}",
        scored.log_abs_kept,
        kept,
        scored.n_negative_kept,
        scored.time_residual,
        scored.eigen_error_bound,
        scored.shift_error_bound
    );
    assert!(spectrum_gap < 1e-6, "structured vs dense {spectrum_gap}");
    assert!((scored.log_abs_kept - kept).abs() < 1e-5);
    assert_eq!(scored.n_negative_kept, neg);
    assert_eq!(neg, 1);
    assert!(scored.shift_error_bound <= 1e-4);
    assert!(scored.eigen_error_bound < 1e-3 * scored.tau.max(1e-30));
    assert!(scored.time_residual < scored.certified_gap);
}

#[link(name = "lapack")]
extern "C" {
    fn dsyev_(
        jobz: *const std::os::raw::c_char,
        uplo: *const std::os::raw::c_char,
        n: *const std::os::raw::c_int,
        a: *mut f64,
        lda: *const std::os::raw::c_int,
        w: *mut f64,
        work: *mut f64,
        lwork: *const std::os::raw::c_int,
        info: *mut std::os::raw::c_int,
    );
}

fn lapack_eigenvalues(matrix: &[f64], n: usize) -> Vec<f64> {
    let n_i = n as std::os::raw::c_int;
    let mut a = matrix.to_vec();
    let mut w = vec![0.0; n];
    let mut info = 0;
    let mut lwork = -1;
    let mut query = [0.0];
    unsafe {
        dsyev_(
            b"N".as_ptr() as *const std::os::raw::c_char,
            b"U".as_ptr() as *const std::os::raw::c_char,
            &n_i,
            a.as_mut_ptr(),
            &n_i,
            w.as_mut_ptr(),
            query.as_mut_ptr(),
            &lwork,
            &mut info,
        );
    }
    assert_eq!(info, 0, "dsyev workspace query failed");
    lwork = query[0] as std::os::raw::c_int;
    let mut work = vec![0.0; lwork as usize];
    unsafe {
        dsyev_(
            b"N".as_ptr() as *const std::os::raw::c_char,
            b"U".as_ptr() as *const std::os::raw::c_char,
            &n_i,
            a.as_mut_ptr(),
            &n_i,
            w.as_mut_ptr(),
            work.as_mut_ptr(),
            &lwork,
            &mut info,
        );
    }
    assert_eq!(info, 0, "dsyev info {info}");
    w
}

#[test]
fn indefinite_762_block_with_time_zero_matches_lapack() {
    let n = 762usize;
    let p = 4usize;
    let spring = 1.0;
    let v = mix_vector(n, 3);
    let dyn_soft = constant_soft(p, spring, -1.0e-6);
    let mut curves = vec![vec![2.0; p]; n];
    for curve in curves.iter_mut().take(3) {
        *curve = vec![0.0; p];
    }
    for b in 0..p {
        curves[3][b] = dyn_soft[b] - 2.0 * spring;
        curves[4][b] = -0.3;
    }
    let diag = coupled_blocks(&curves, spring, &v);
    let amp = vec![1.0; p];
    let time = embed_mode(p, n, &v, 3, &amp);
    let mut projectors = Vec::new();
    for axis in 0..3 {
        let mut q = vec![0.0; p * n];
        for b in 0..p {
            q[b * n + axis] = 1.0;
        }
        projectors.push(q);
    }
    let scored = fluctuation(&diag, n, spring, &projectors, Some(&time)).unwrap();
    let (kept, neg) = kept_from_chains(&curves, spring, 3, scored.removed_abs[0], scored.tau, 3, p);
    let mut structured = Vec::new();
    for curve in curves.iter().take(n) {
        let d: Vec<f64> = curve.iter().take(p).map(|&c| c + 2.0 * spring).collect();
        let (evals, _) = scalar_eigs(&d, spring);
        structured.extend(evals);
    }
    let full = assemble_cyclic(&diag, n, spring);
    let mut lapack = lapack_eigenvalues(&full, p * n);
    structured.sort_by(|a, b| a.partial_cmp(b).unwrap());
    lapack.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let spectrum_gap = structured
        .iter()
        .zip(&lapack)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    println!(
        "762x4 block {} structured {} lapack_gap {spectrum_gap} negative {} removed {} residual {} eigen_error {} shift_bound {} tau {}",
        scored.log_abs_kept,
        kept,
        scored.n_negative_kept,
        scored.n_removed,
        scored.time_residual,
        scored.eigen_error_bound,
        scored.shift_error_bound,
        scored.tau
    );
    assert!(spectrum_gap < 1e-5, "structured vs lapack {spectrum_gap}");
    assert!((scored.log_abs_kept - kept).abs() < 1e-4);
    assert_eq!(scored.n_negative_kept, neg);
    assert_eq!(neg, 1);
    assert_eq!(scored.n_removed, 4);
    assert!(scored.shift_error_bound <= 1e-4);
    assert!(scored.eigen_error_bound < 1e-3 * scored.tau);
}

fn integrate_velocity(speed: &[f64], beta_n: f64) -> Vec<f64> {
    let p = speed.len();
    let mut g = vec![0.0; p];
    let half = p / 2;
    for k in 1..half {
        let theta = 2.0 * std::f64::consts::PI * k as f64 / p as f64;
        let mut cos_c = 0.0;
        let mut sin_c = 0.0;
        for (b, s) in speed.iter().enumerate() {
            cos_c += s * (theta * b as f64).cos();
            sin_c += s * (theta * b as f64).sin();
        }
        cos_c *= 2.0 / p as f64;
        sin_c *= 2.0 / p as f64;
        let s = theta.sin();
        let a = -sin_c * beta_n / s;
        let bcoef = cos_c * beta_n / s;
        for (bead, gb) in g.iter_mut().enumerate() {
            *gb += a * (theta * bead as f64).cos() + bcoef * (theta * bead as f64).sin();
        }
    }
    g
}

fn vm_hwm_kb() -> u64 {
    let text = std::fs::read_to_string("/proc/self/status").unwrap();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.split_whitespace().next().unwrap().parse().unwrap();
        }
    }
    0
}

struct WideSynthetic {
    curves: Vec<Vec<f64>>,
    v: Vec<f64>,
    spring: f64,
    /// Geometries evaluated, by the highest derivative asked for.
    geometries: [usize; 3],
}

impl Pes for WideSynthetic {
    fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesOut {
        self.geometries[usize::from(deriv)] += n_geom;
        let energy = vec![0.0; n_geom];
        let mut gradient = vec![0.0; n_geom * n_dof];
        let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
        if deriv >= 1 {
            // The ring action adds (m/β_N)(2x − x_prev − x_next). With m = β_N = 1
            // this gradient cancels that piece, so the synthetic path is stationary.
            // The Hessian below is the fluctuation matrix under test.
            for b in 0..n_geom {
                let prv = (b + n_geom - 1) % n_geom;
                let nxt = (b + 1) % n_geom;
                for a in 0..n_dof {
                    let x0 = x[b * n_dof + a];
                    let xp = x[prv * n_dof + a];
                    let xn = x[nxt * n_dof + a];
                    gradient[b * n_dof + a] = -(2.0 * x0 - xp - xn);
                }
            }
        }
        if deriv >= 2 {
            let collapsed = x
                .chunks(n_dof)
                .map(|g| g.iter().map(|t| t * t).sum::<f64>())
                .fold(0.0, f64::max)
                < 1e-18;
            for b in 0..n_geom {
                let d: Vec<f64> = (0..n_dof)
                    .map(|a| {
                        let curv = if collapsed {
                            if a < 3 {
                                0.0
                            } else {
                                1.0
                            }
                        } else {
                            self.curves[a][b]
                        };
                        curv + 2.0 * self.spring
                    })
                    .collect();
                let block = if self.v.iter().map(|t| t * t).sum::<f64>() < 1e-30 {
                    let mut id = vec![0.0; n_dof * n_dof];
                    for a in 0..n_dof {
                        id[a * n_dof + a] = d[a];
                    }
                    id
                } else {
                    congruence(&self.v, &d)
                };
                for i in 0..n_dof {
                    for j in 0..n_dof {
                        let mut h = block[i * n_dof + j];
                        if i == j {
                            h -= 2.0 * self.spring;
                        }
                        hessian[(b * n_dof + i) * n_dof + j] = h;
                    }
                }
            }
        }
        PesOut {
            energy,
            gradient,
            hessian,
        }
    }
}

#[test]
fn synthetic_762_by_64_public_path_is_bounded() {
    let n = 762usize;
    let p = 64usize;
    let spring = 1.0;
    let beta = 64.0;
    let v = mix_vector(n, 3);
    let (dyn_soft, vectors, k, gap) = split_time_chain(p, spring, -1.0e-6);
    println!("762x64 soft gap {gap}");
    let mut curves = vec![vec![1.0; p]; n];
    for curve in curves.iter_mut().take(3) {
        *curve = vec![0.0; p];
    }
    for b in 0..p {
        curves[3][b] = dyn_soft[b] - 2.0 * spring;
    }
    let (_log, neg_expected) = kept_from_chains(&curves, spring, 3, -1.0e-6, 0.0, 3, p);
    println!("762x64 structured kept negatives {neg_expected}");
    let amp: Vec<f64> = (0..p).map(|b| vectors[b * p + k]).collect();
    let amp_norm = amp.iter().map(|x| x * x).sum::<f64>().sqrt();
    let amp: Vec<f64> = amp.iter().map(|x| x / amp_norm).collect();
    let g = integrate_velocity(&amp, beta / p as f64);
    let mut x = vec![0.0; p * n];
    for b in 0..p {
        for a in 0..n {
            let q = (if a == 3 { 1.0 } else { 0.0 }) - 2.0 * v[a] * v[3];
            x[b * n + a] = g[b] * q;
        }
    }
    let mut ring = Ring {
        beads: p,
        dof: n,
        beta,
        masses: vec![1.0; n],
        x,
    };
    let speed = time_shift_vector(&ring);
    let mode = embed_mode(p, n, &v, 3, &amp);
    let overlap = speed
        .iter()
        .zip(&mode)
        .map(|(a, b)| a * b)
        .sum::<f64>()
        .abs();
    println!("762x64 path overlap {overlap}");
    assert!(overlap > 0.99, "path velocity overlap {overlap}");
    let mut projectors = Vec::new();
    for axis in 0..3 {
        let mut q = vec![0.0; p * n];
        for b in 0..p {
            q[b * n + axis] = 1.0;
        }
        projectors.push(q);
    }
    let reactant = collapsed_reactant(&ring, &vec![0.0; n]);
    let mut pes = WideSynthetic {
        curves,
        v,
        spring,
        geometries: [0; 3],
    };
    reset_dense_ring_allocations();
    reset_block_work();
    let started = std::time::Instant::now();
    let refined = refine_index1(&mut ring, &mut pes, &projectors, 1e-6).unwrap();
    let rate = rate_from_well(
        &ring,
        &reactant,
        &mut pes,
        &projectors,
        &projectors,
        Jacobian::SqrtS0OverTwoPi,
        None,
    )
    .unwrap();
    let seconds = started.elapsed().as_secs_f64();
    let hwm = vm_hwm_kb();
    let dense = dense_ring_allocations();
    let work = block_work();
    println!(
        "public 762x64 seconds {seconds} VmHWM_kB {hwm} dense {dense} {work:?} geometries {:?} negative {} removed {} stationarity {} shift_bound {}",
        pes.geometries, rate.n_negative_kept, rate.n_removed, refined.stationarity, rate.shift_error_bound
    );
    assert_eq!(dense, 0);
    // The path is stationary: three gradients confirm it, one is repeated
    // before the rate, and the instanton and the reactant are each given an
    // energy and a Hessian.
    assert!(
        pes.geometries
            .iter()
            .zip([2, 4, 2])
            .all(|(spent, rings)| *spent <= rings * p),
        "{:?}",
        pes.geometries
    );
    // The ring is eliminated six times: for the determinants of the instanton
    // and of the reactant, for the inertia at both ends of the exclusion
    // window, and for the inverse iterations towards the time mode and the
    // next one. An elimination solves one eigenproblem per bead to place its
    // first pivot and one to invert the bead's own.
    assert!(work.eigenproblems <= 12 * p as u64, "{work:?}");
    // In units of `P n³` multiply–adds the inverses take 6. To close the ring,
    // an elimination solves the open chain for the identity at each of its two
    // ends, by `2P − 3` block products: 4 units, 24 for all six. The changes
    // of basis of the two rings take 4, and the matrix–vector products of the
    // inverse iterations less than one. A dense elimination of the ring would
    // take `P²/3 = 1365`.
    assert!(work.multiply_adds <= 35 * (p * n.pow(3)) as u64, "{work:?}");
    assert_eq!(rate.n_negative_kept, neg_expected);
    assert!(neg_expected >= 1, "the synthetic ring is indefinite");
    assert_eq!(rate.n_removed, 4);
    assert!(rate.shift_error_bound <= 1e-4);
    assert!(hwm < 8_000_000, "VmHWM {hwm} kB");
}

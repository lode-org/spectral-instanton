//! Action, gradient and Hessian of the four-panel ring.

use super::branches::{BranchKind, BranchSpec};
use super::element::GllElement;
use super::mat2::mul2x2;
use super::matrix_exponential::mat_exp_2x2_jet;
use super::GeneralizedNaModel;

#[derive(Clone, Copy)]
pub(super) struct EvalCounts {
    pub(super) pot_evals: usize,
    pub(super) hess_evals: usize,
}

pub(super) struct PanelEval {
    pub(super) s_kin: f64,
    pub(super) g_kin: Vec<f64>,
    pub(super) h_elem: f64,
    pub(super) total_scale: f64,
    pub(super) k_mat: [[f64; 2]; 2],
    pub(super) dk: Vec<[[f64; 2]; 2]>,
    pub(super) d2k: Vec<Vec<[[f64; 2]; 2]>>,
}

/// Evaluate one panel of total duration `tau_panel` subdivided into `elems` GLL elements of degree `p`.
/// Unique nodes in the panel: `m_nodes = elems * p + 1`.
pub(super) fn eval_panel(
    model: &dyn GeneralizedNaModel,
    tau_panel: f64,
    q: &[f64],
    delta: f64,
    elems: usize,
    gll: &GllElement,
    counts: &mut EvalCounts,
) -> PanelEval {
    let p = gll.p;
    let m_nodes = elems * p + 1;
    let h_e = tau_panel / (elems as f64);
    let mass = model.mass();

    let mut s_kin = 0.0;
    let mut g_kin = vec![0.0; m_nodes];
    let mut alphas = vec![0.0; m_nodes];

    for e in 0..elems {
        let off = e * p;
        for i in 0..=p {
            alphas[off + i] += 0.5 * h_e * gll.w[i];
            let mut s = 0.0;
            for j in 0..=p {
                s += gll.k_ref[i][j] * q[off + j];
            }
            g_kin[off + i] += (2.0 * mass / h_e) * s;
            s_kin += (mass / h_e) * q[off + i] * s;
        }
    }

    // One matrix exponential per unique panel node (shared inter-element vertices merge weights!).
    // `alphas[k]` has imaginary-time units (beta * hbar); divide by hbar for exp(-alpha_k V / hbar).
    let inv_hbar = 1.0 / model.hbar();
    let mut mats = Vec::with_capacity(m_nodes);
    let mut total_scale = 0.0;
    for k in 0..m_nodes {
        let jet = mat_exp_2x2_jet(model, alphas[k] * inv_hbar, q[k], delta);
        total_scale += jet.scale;
        mats.push(jet);
    }
    counts.pot_evals += m_nodes;
    counts.hess_evals += m_nodes;

    let mut pref = vec![[[1.0, 0.0], [0.0, 1.0]]; m_nodes];
    for k in 1..m_nodes {
        pref[k] = mul2x2(pref[k - 1], mats[k - 1].m);
    }
    let mut suff = vec![[[1.0, 0.0], [0.0, 1.0]]; m_nodes];
    for k in (0..(m_nodes - 1)).rev() {
        suff[k] = mul2x2(mats[k + 1].m, suff[k + 1]);
    }
    let k_mat = mul2x2(pref[m_nodes - 1], mats[m_nodes - 1].m);

    let mut dk = Vec::with_capacity(m_nodes);
    for k in 0..m_nodes {
        dk.push(mul2x2(mul2x2(pref[k], mats[k].dm), suff[k]));
    }
    let mut d2k = vec![vec![[[0.0; 2]; 2]; m_nodes]; m_nodes];
    for i in 0..m_nodes {
        d2k[i][i] = mul2x2(mul2x2(pref[i], mats[i].d2m), suff[i]);
        let mut mid = mul2x2(pref[i], mats[i].dm);
        for j in (i + 1)..m_nodes {
            let v = mul2x2(mul2x2(mid, mats[j].dm), suff[j]);
            d2k[i][j] = v;
            d2k[j][i] = v;
            mid = mul2x2(mid, mats[j].m);
        }
    }

    PanelEval {
        s_kin,
        g_kin,
        h_elem: h_e,
        total_scale,
        k_mat,
        dk,
        d2k,
    }
}

pub(super) struct RingEval {
    pub(super) s_eff: f64,
    pub(super) sign: f64,
    pub(super) grad: Vec<f64>,
    pub(super) hess: Vec<Vec<f64>>,
    pub(super) panels: Vec<PanelEval>,
    pub(super) valid: bool,
}

pub(super) fn eval_ring(
    model: &dyn GeneralizedNaModel,
    taus: [f64; 4],
    q: &[f64],
    delta: f64,
    elems: usize,
    gll: &GllElement,
    branch: BranchSpec,
    counts: &mut EvalCounts,
) -> RingEval {
    let p = gll.p;
    let m_step = elems * p; // nodes per panel (excluding end vertex)
    let m_nodes = m_step + 1;
    let n_tot = 4 * m_step;
    let mass = model.mass();
    let hbar = model.hbar();

    let mut panels = Vec::with_capacity(4);
    for s in 0..4 {
        let mut qp = vec![0.0; m_nodes];
        for k in 0..m_nodes {
            qp[k] = q[(s * m_step + k) % n_tot];
        }
        panels.push(eval_panel(model, taus[s], &qp, delta, elems, gll, counts));
    }

    let mut s_kin = 0.0;
    let mut log_w = 0.0;
    let valid = true;
    let mut grad = vec![0.0; n_tot];
    let mut hess = vec![vec![0.0; n_tot]; n_tot];

    for s in 0..4 {
        s_kin += panels[s].s_kin;
        log_w += panels[s].total_scale;
        let h_e = panels[s].h_elem;
        let fac = 2.0 * mass / h_e;
        for k in 0..m_nodes {
            grad[(s * m_step + k) % n_tot] += panels[s].g_kin[k];
        }
        for e in 0..elems {
            let off = s * m_step + e * p;
            for i in 0..=p {
                let gi = (off + i) % n_tot;
                for j in 0..=p {
                    let gj = (off + j) % n_tot;
                    hess[gi][gj] += fac * gll.k_ref[i][j];
                }
            }
        }
    }

    struct RingAcc {
        valid: bool,
        sign: f64,
        log_w: f64,
        grad: Vec<f64>,
        hess: Vec<Vec<f64>>,
        m_nodes: usize,
        m_step: usize,
        n_tot: usize,
        hbar: f64,
    }

    impl RingAcc {
        fn add_scalar(&mut self, panels: &[PanelEval], s: usize, a: usize, b: usize) {
            let pe = &panels[s];
            let val = pe.k_mat[a][b];
            if !(val.abs() > 1e-300) || !val.is_finite() {
                self.valid = false;
                return;
            }
            self.sign *= val.signum();
            self.log_w += val.abs().ln();
            let inv = 1.0 / val;
            let mut d1 = vec![0.0; self.m_nodes];
            for i in 0..self.m_nodes {
                d1[i] = pe.dk[i][a][b] * inv;
                self.grad[(s * self.m_step + i) % self.n_tot] -= self.hbar * d1[i];
            }
            for i in 0..self.m_nodes {
                let gi = (s * self.m_step + i) % self.n_tot;
                for j in 0..self.m_nodes {
                    let gj = (s * self.m_step + j) % self.n_tot;
                    let d2ij = pe.d2k[i][j][a][b] * inv;
                    self.hess[gi][gj] -= self.hbar * (d2ij - d1[i] * d1[j]);
                }
            }
        }

        fn add_commutator(
            &mut self,
            panels: &[PanelEval],
            s_a: usize,
            s_b: usize,
            diag_a: (usize, usize),
            diag_b: (usize, usize),
            off_a: (usize, usize),
            off_b: (usize, usize),
        ) {
            let pa = &panels[s_a];
            let pb = &panels[s_b];
            let a = pa.k_mat[diag_a.0][diag_a.1];
            let b = pb.k_mat[diag_b.0][diag_b.1];
            let c = pa.k_mat[off_a.0][off_a.1];
            let d = pb.k_mat[off_b.0][off_b.1];
            let f_val = a * b - c * d;
            if !(f_val.abs() > 1e-300) || !f_val.is_finite() {
                self.valid = false;
                return;
            }
            self.sign *= f_val.signum();
            self.log_w += f_val.abs().ln();
            let inv_f = 1.0 / f_val;
            let mut g1 = vec![0.0; self.m_nodes];
            let mut g2 = vec![0.0; self.m_nodes];
            for i in 0..self.m_nodes {
                g1[i] = (pa.dk[i][diag_a.0][diag_a.1] * b - pa.dk[i][off_a.0][off_a.1] * d) * inv_f;
                g2[i] = (a * pb.dk[i][diag_b.0][diag_b.1] - c * pb.dk[i][off_b.0][off_b.1]) * inv_f;
                self.grad[(s_a * self.m_step + i) % self.n_tot] -= self.hbar * g1[i];
                self.grad[(s_b * self.m_step + i) % self.n_tot] -= self.hbar * g2[i];
            }
            for i in 0..self.m_nodes {
                let g1i = (s_a * self.m_step + i) % self.n_tot;
                let g2i = (s_b * self.m_step + i) % self.n_tot;
                for j in 0..self.m_nodes {
                    let g1j = (s_a * self.m_step + j) % self.n_tot;
                    let g2j = (s_b * self.m_step + j) % self.n_tot;
                    let h11 = (pa.d2k[i][j][diag_a.0][diag_a.1] * b
                        - pa.d2k[i][j][off_a.0][off_a.1] * d)
                        * inv_f
                        - g1[i] * g1[j];
                    let h22 = (a * pb.d2k[i][j][diag_b.0][diag_b.1]
                        - c * pb.d2k[i][j][off_b.0][off_b.1])
                        * inv_f
                        - g2[i] * g2[j];
                    let h12 = (pa.dk[i][diag_a.0][diag_a.1] * pb.dk[j][diag_b.0][diag_b.1]
                        - pa.dk[i][off_a.0][off_a.1] * pb.dk[j][off_b.0][off_b.1])
                        * inv_f
                        - g1[i] * g2[j];
                    self.hess[g1i][g1j] -= self.hbar * h11;
                    self.hess[g2i][g2j] -= self.hbar * h22;
                    self.hess[g1i][g2j] -= self.hbar * h12;
                    self.hess[g2j][g1i] -= self.hbar * h12;
                }
            }
        }
    }

    let mut acc = RingAcc {
        valid,
        sign: 1.0,
        log_w,
        grad,
        hess,
        m_nodes,
        m_step,
        n_tot,
        hbar,
    };

    match branch.kind {
        BranchKind::Nn => {
            let idx = [
                (branch.phi1, branch.kap1),
                (branch.kap1, branch.phi2),
                (branch.phi2, branch.kap2),
                (branch.kap2, branch.phi1),
            ];
            for (s, &(a, b)) in idx.iter().enumerate() {
                acc.add_scalar(&panels, s, a, b);
            }
        }
        BranchKind::Ne => {
            acc.add_scalar(&panels, 0, branch.phi1, branch.kap1);
            acc.add_scalar(&panels, 3, branch.kap2, branch.phi1);
            acc.add_commutator(
                &panels,
                1,
                2,
                (branch.kap1, 0),
                (1, branch.kap2),
                (branch.kap1, 1),
                (0, branch.kap2),
            );
        }
        BranchKind::En => {
            acc.add_commutator(
                &panels,
                0,
                3,
                (0, branch.kap1),
                (branch.kap2, 1),
                (1, branch.kap1),
                (branch.kap2, 0),
            );
            acc.add_scalar(&panels, 1, branch.kap1, branch.phi2);
            acc.add_scalar(&panels, 2, branch.phi2, branch.kap2);
        }
        BranchKind::Ee => {
            acc.add_commutator(
                &panels,
                0,
                3,
                (0, branch.kap1),
                (branch.kap2, 1),
                (1, branch.kap1),
                (branch.kap2, 0),
            );
            acc.add_commutator(
                &panels,
                1,
                2,
                (branch.kap1, 0),
                (1, branch.kap2),
                (branch.kap1, 1),
                (0, branch.kap2),
            );
        }
    }

    RingEval {
        s_eff: s_kin - hbar * acc.log_w,
        sign: acc.sign,
        grad: acc.grad,
        hess: acc.hess,
        panels,
        valid: acc.valid,
    }
}

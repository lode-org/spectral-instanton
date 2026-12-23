//! Constrained minimisation of the ring action at a fixed imaginary time.

use super::branches::{vertex_constraints, BranchSpec, VertexConstraint};
use super::dense::{cholesky_decomp, cholesky_solve};
use super::element::GllElement;
use super::ring::{eval_ring, EvalCounts, RingEval};
use super::{GeneralizedLobattoOptions, GeneralizedNaModel};

pub(super) fn minimize_ring(
    model: &dyn GeneralizedNaModel,
    taus: [f64; 4],
    delta: f64,
    elems: usize,
    gll: &GllElement,
    branch: BranchSpec,
    xa: f64,
    q_init: &[f64],
    opts: &GeneralizedLobattoOptions,
    counts: &mut EvalCounts,
) -> (Vec<f64>, RingEval, [VertexConstraint; 4]) {
    let m_step = elems * gll.p;
    let n_tot = 4 * m_step;
    let vc = vertex_constraints(branch, xa);
    let mut lo = vec![-1e9; n_tot];
    let mut hi = vec![1e9; n_tot];
    for v in 0..4 {
        lo[v * m_step] = vc[v].lo;
        hi[v * m_step] = vc[v].hi;
    }

    let mut q = q_init.to_vec();
    for i in 0..n_tot {
        q[i] = q[i].clamp(lo[i], hi[i]);
    }
    let mut cur = eval_ring(model, taus, &q, delta, elems, gll, branch, counts);

    for _it in 0..opts.max_newton_iters {
        if !cur.valid {
            break;
        }
        let mut free = Vec::with_capacity(n_tot);
        let mut pgnorm = 0.0_f64;
        for i in 0..n_tot {
            if lo[i] == hi[i] {
                continue;
            }
            let at_lo = q[i] <= lo[i] + 1e-12 && cur.grad[i] >= 0.0;
            let at_hi = q[i] >= hi[i] - 1e-12 && cur.grad[i] <= 0.0;
            if !at_lo && !at_hi {
                free.push(i);
                pgnorm = pgnorm.max(cur.grad[i].abs());
            }
        }
        if pgnorm < opts.grad_tol || free.is_empty() {
            break;
        }
        let nf = free.len();
        let mut hff = vec![vec![0.0; nf]; nf];
        let mut gf = vec![0.0; nf];
        for a in 0..nf {
            gf[a] = cur.grad[free[a]];
            for b in 0..nf {
                hff[a][b] = cur.hess[free[a]][free[b]];
            }
        }
        let mut chol_l = cholesky_decomp(&hff);
        let mut damp = 1e-6;
        while chol_l.is_none() && damp < 1e6 {
            let mut hd = hff.clone();
            for a in 0..nf {
                hd[a][a] += damp;
            }
            chol_l = cholesky_decomp(&hd);
            damp *= 10.0;
        }
        let Some(lmat) = chol_l else {
            break;
        };
        let step = cholesky_solve(&lmat, &gf);
        let mut alpha = 1.0;
        let mut accepted = false;
        while alpha > 1e-8 {
            let mut qt = q.clone();
            for a in 0..nf {
                let idx = free[a];
                qt[idx] = (q[idx] - alpha * step[a]).clamp(lo[idx], hi[idx]);
            }
            let ev = eval_ring(model, taus, &qt, delta, elems, gll, branch, counts);
            if ev.valid && ev.s_eff <= cur.s_eff + 1e-12 {
                q = qt;
                cur = ev;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    if cur.valid {
        let mut final_pgnorm = 0.0_f64;
        for i in 0..n_tot {
            if lo[i] == hi[i] {
                continue;
            }
            let at_lo = q[i] <= lo[i] + 1e-12 && cur.grad[i] >= 0.0;
            let at_hi = q[i] >= hi[i] - 1e-12 && cur.grad[i] <= 0.0;
            if !at_lo && !at_hi {
                final_pgnorm = final_pgnorm.max(cur.grad[i].abs());
            }
        }
        if !final_pgnorm.is_finite() || final_pgnorm > 1e3 * opts.grad_tol.max(1e-9) {
            cur.valid = false;
        }
    }
    (q, cur, vc)
}

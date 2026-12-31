//! In-crate rustfft helpers. `FftPlanner` caches plans by length internally.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::error::SiError;

thread_local! {
    static FORWARD: RefCell<FftPlanner<f64>> = RefCell::new(FftPlanner::new());
    static INVERSE: RefCell<FftPlanner<f64>> = RefCell::new(FftPlanner::new());
    static FORWARD_ARC: RefCell<HashMap<usize, Arc<dyn Fft<f64>>>> = RefCell::new(HashMap::new());
    static INVERSE_ARC: RefCell<HashMap<usize, Arc<dyn Fft<f64>>>> = RefCell::new(HashMap::new());
    static FORWARD_PLAN_ACTIVE: Cell<bool> = const { Cell::new(false) };
}

struct ForwardPlanActive;
impl Drop for ForwardPlanActive {
    fn drop(&mut self) {
        FORWARD_PLAN_ACTIVE.set(false);
    }
}

fn forward_arc(len: usize) -> Result<Arc<dyn Fft<f64>>, SiError> {
    if let Some(plan) = FORWARD_ARC.with(|cache| cache.borrow().get(&len).cloned()) {
        return Ok(plan);
    }
    let plan = FORWARD.with(|planner_cell| {
        let mut planner = planner_cell
            .try_borrow_mut()
            .map_err(|_| SiError::runtime("FFT forward planner is already borrowed"))?;
        Ok::<_, SiError>(planner.plan_fft_forward(len))
    })?;
    FORWARD_ARC.with(|cache| cache.borrow_mut().insert(len, plan.clone()));
    Ok(plan)
}

fn inverse_arc(len: usize) -> Result<Arc<dyn Fft<f64>>, SiError> {
    if let Some(plan) = INVERSE_ARC.with(|cache| cache.borrow().get(&len).cloned()) {
        return Ok(plan);
    }
    let plan = INVERSE.with(|planner_cell| {
        let mut planner = planner_cell
            .try_borrow_mut()
            .map_err(|_| SiError::runtime("FFT inverse planner is already borrowed"))?;
        Ok::<_, SiError>(planner.plan_fft_inverse(len))
    })?;
    INVERSE_ARC.with(|cache| cache.borrow_mut().insert(len, plan.clone()));
    Ok(plan)
}

pub(crate) fn forward_inplace(buf: &mut [Complex<f64>]) -> Result<(), SiError> {
    if FORWARD_PLAN_ACTIVE.get() {
        return Err(SiError::runtime("FFT forward planner is already borrowed"));
    }
    let n = buf.len();
    forward_arc(n)?.process(buf);
    Ok(())
}

pub(crate) fn inverse_inplace(buf: &mut [Complex<f64>]) -> Result<(), SiError> {
    let n = buf.len();
    inverse_arc(n)?.process(buf);
    Ok(())
}

pub(crate) fn with_forward_plan<R>(
    len: usize,
    f: impl FnOnce(Arc<dyn Fft<f64>>) -> R,
) -> Result<R, SiError> {
    let plan = forward_arc(len)?;
    FORWARD_PLAN_ACTIVE.set(true);
    let _active = ForwardPlanActive;
    Ok(f(plan))
}

pub(crate) fn fft_forward_reim(re: &mut [f64], im: &mut [f64]) -> Result<(), SiError> {
    let mut buf: Vec<Complex<f64>> = re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    forward_inplace(&mut buf)?;
    for (slot, c) in buf.into_iter().enumerate() {
        re[slot] = c.re;
        im[slot] = c.im;
    }
    Ok(())
}

pub(crate) fn fft_inverse_reim(re: &mut [f64], im: &mut [f64]) -> Result<(), SiError> {
    let n = re.len();
    let mut buf: Vec<Complex<f64>> = re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| Complex::new(r, i))
        .collect();
    inverse_inplace(&mut buf)?;
    let scale = 1.0 / n as f64;
    for (slot, c) in buf.into_iter().enumerate() {
        re[slot] = c.re * scale;
        im[slot] = c.im * scale;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustfft::num_complex::Complex;

    fn sup_abs(values: impl IntoIterator<Item = f64>) -> f64 {
        let mut peak = 0.0_f64;
        for value in values {
            let a = value.abs();
            if a.is_nan() {
                return f64::NAN;
            }
            if a > peak {
                peak = a;
            }
        }
        peak
    }

    #[test]
    fn reim_matches_the_direct_dft() {
        for n in [8usize, 32, 64] {
            let re: Vec<f64> = (0..n).map(|j| (j as f64 * 0.17).sin()).collect();
            let im = vec![0.0; n];
            let mut fwd_re = re.clone();
            let mut fwd_im = im.clone();
            fft_forward_reim(&mut fwd_re, &mut fwd_im).expect("forward");
            let mut gap = 0.0_f64;
            for k in 0..n {
                let mut sum_re = 0.0;
                let mut sum_im = 0.0;
                for (j, &value) in re.iter().enumerate() {
                    let ang = -2.0 * std::f64::consts::PI * (j * k) as f64 / n as f64;
                    sum_re += value * ang.cos();
                    sum_im += value * ang.sin();
                }
                gap = gap.max((sum_re - fwd_re[k]).abs());
                gap = gap.max((sum_im - fwd_im[k]).abs());
            }
            let scale = sup_abs(re.iter().copied());
            let bound = (n * n) as f64 * f64::EPSILON * scale.max(1.0);
            assert!(gap <= bound, "forward n {n} gap {gap} bound {bound}");
            let mut inv_re = fwd_re.clone();
            let mut inv_im = fwd_im.clone();
            fft_inverse_reim(&mut inv_re, &mut inv_im).expect("inverse");
            let round = sup_abs(inv_re.iter().zip(&re).map(|(a, b)| (a - b).abs()));
            assert!(round <= bound, "inverse n {n} gap {round} bound {bound}");
        }
    }

    #[test]
    fn complex_round_trip_matches_identity() {
        let n = 32usize;
        let re: Vec<f64> = (0..n).map(|j| (j as f64 * 0.13).sin()).collect();
        let mut wave: Vec<Complex<f64>> = re.iter().map(|&r| Complex::new(r, 0.0)).collect();
        let want = wave.clone();
        forward_inplace(&mut wave).expect("forward");
        inverse_inplace(&mut wave).expect("inverse");
        let scale = 1.0 / n as f64;
        for slot in &mut wave {
            slot.re *= scale;
            slot.im *= scale;
        }
        let gap = sup_abs(
            wave.iter()
                .zip(&want)
                .map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs())),
        );
        assert!(gap < 1e-11, "complex round trip gap {gap}");
    }

    #[test]
    fn nested_forward_while_plan_borrowed_is_refused() {
        let mut extra = vec![Complex::new(1.0, 0.0); 8];
        let nested = with_forward_plan(8, |_| forward_inplace(&mut extra)).expect("plan");
        assert!(nested.is_err(), "nested forward should be refused");
    }
}

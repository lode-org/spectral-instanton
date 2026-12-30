use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Energy, gradient, and Hessian counts, matching `CallCounter` in spectral.py.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CallCounter {
    pub energy: u64,
    pub gradient: u64,
    pub hessian: u64,
}

impl CallCounter {
    pub fn add(&mut self, n: usize, deriv: u8) {
        let n = n as u64;
        self.energy += n;
        if deriv >= 1 {
            self.gradient += n;
        }
        if deriv >= 2 {
            self.hessian += n;
        }
    }

    /// Count `n` Hessian-vector products. A product returns no energy and no
    /// gradient, so only `hessian` grows.
    pub fn add_products(&mut self, n: usize) {
        self.hessian += n as u64;
    }
}

/// Physical evaluation rows by phase and requested derivative, for one rate calculation.
#[derive(Clone, Debug, Default)]
pub struct SurfaceLedger(Arc<[[AtomicU64; 4]; 5]>);

impl SurfaceLedger {
    pub(crate) fn record(&self, phase: crate::Phase, operation: usize, rows: usize) {
        let phase = match phase {
            crate::Phase::Saddle => 0,
            crate::Phase::Orbit => 1,
            crate::Phase::Hill => 2,
            crate::Phase::Surrogate => 3,
        };
        self.add(phase, operation, rows);
    }

    fn add(&self, phase: usize, operation: usize, rows: usize) {
        self.0[phase][operation].fetch_add(rows as u64, Ordering::Relaxed);
    }

    pub fn gradient_row(&self, phase: crate::Phase) {
        self.record(phase, 1, 1);
    }

    pub fn preparation_gradient_row(&self) {
        self.add(4, 1, 1);
    }

    /// Energy, force and dense Hessian requests are disjoint. Directional jets
    /// are reported separately because they do not invoke a gradient backend.
    pub fn json(&self) -> String {
        let phases = [
            "seed",
            "optimization",
            "rate",
            "surrogate",
            "path_preparation",
        ];
        let mut calls = Vec::new();
        let mut operations = Vec::new();
        let mut total = 0;
        for (phase, row) in phases.iter().zip(self.0.iter()) {
            let [energy, gradient, hessian, jet] =
                row.each_ref().map(|rows| rows.load(Ordering::Relaxed));
            let count = energy + gradient + hessian;
            total += count;
            calls.push(format!(r#""{phase}":{count}"#));
            operations.push(format!(r#""{phase}":{{"energy_only":{energy},"energy_gradient":{gradient},"energy_gradient_hessian":{hessian},"directional_jet":{jet}}}"#));
        }
        format!(
            r#"{{"scope":"job","boundary":"potential_geometry","surface_calls":{{{},"quadrature":0,"dynamics":0,"total":{total}}},"operations":{{{}}}}}"#,
            calls.join(","),
            operations.join(",")
        )
    }
}

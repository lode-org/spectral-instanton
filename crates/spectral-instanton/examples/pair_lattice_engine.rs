//! A small rgpot engine for a pair potential summed over the images of a cell.
//!
//! Atoms interact as `strength * exp(-r^2 / (2 width^2))`, summed over every
//! periodic image, so the energy does not change when all atoms move together.
//! An atom also interacts with its own images, which adds a constant. The
//! lattice sum has a closed form, which gives a rate to compare with
//! (`scripts/pair_lattice_rate.py`). A spring to a fixed point can hold the
//! first atom, for a surface that is not free to move.
//!
//! The configuration is one line of numbers: strength in eV, width in
//! angstrom, and optionally the spring in eV/angstrom^2 and the three
//! coordinates of its fixed point in angstrom. The engine follows the rgpot
//! engine interface, which gives no periodicity per axis: every lattice vector
//! repeats the atoms.

use linkcell::{pairs_within, Cell, Pair};
use rgpot_core::engine::{CoordTransformFn, RgpotEnginePot, ENGINE_ABI_VERSION};
use std::ffi::{c_char, c_int, c_long, c_void};
use std::{ptr, slice};

/// Range of the pair sum in widths. The first term left out is `exp(-40)`.
const REACH: f64 = 9.0;

struct PairLattice {
    strength: f64,
    width: f64,
    spring: f64,
    anchor: [f64; 3],
    error: String,
}

impl PairLattice {
    fn parse(text: &str) -> Result<Self, String> {
        let numbers = text
            .split_whitespace()
            .map(|word| {
                word.parse::<f64>()
                    .map_err(|error| format!("{word}: {error}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (strength, width, spring, anchor) = match numbers[..] {
            [strength, width] => (strength, width, 0.0, [0.0; 3]),
            [strength, width, spring, x, y, z] => (strength, width, spring, [x, y, z]),
            _ => return Err("expected `strength width [spring x y z]`".to_string()),
        };
        if !(numbers.iter().all(|value| value.is_finite()) && width > 0.0) {
            return Err("the numbers must be finite and the width positive".to_string());
        }
        Ok(Self {
            strength,
            width,
            spring,
            anchor,
            error: String::new(),
        })
    }

    fn pairs(&self, positions: &[[f64; 3]], lattice: &[f64]) -> Result<Vec<Pair>, String> {
        let reach = REACH * self.width;
        let row = |axis: usize| {
            [
                lattice[3 * axis],
                lattice[3 * axis + 1],
                lattice[3 * axis + 2],
            ]
        };
        let cell = Cell::from_ase([row(0), row(1), row(2)]).map_err(|e| e.to_string())?;
        pairs_within(positions, &cell, reach, None, None, true).map_err(|e| e.to_string())
    }

    fn energy_and_forces(
        &self,
        positions: &[[f64; 3]],
        lattice: &[f64],
        forces: &mut [f64],
    ) -> Result<f64, String> {
        forces.fill(0.0);
        let mut energy = 0.0;
        for pair in self.pairs(positions, lattice)? {
            let value = self.strength * (-0.5 * pair.dist2 / self.width.powi(2)).exp();
            energy += value;
            for axis in 0..3 {
                let shift: f64 = (0..3)
                    .map(|vector| f64::from(pair.shift[vector]) * lattice[3 * vector + axis])
                    .sum();
                let separation = positions[pair.j][axis] + shift - positions[pair.i][axis];
                let force = value * separation / self.width.powi(2);
                forces[3 * pair.j + axis] += force;
                forces[3 * pair.i + axis] -= force;
            }
        }
        for (axis, force) in forces[..3].iter_mut().enumerate() {
            let stretch = positions[0][axis] - self.anchor[axis];
            energy += 0.5 * self.spring * stretch * stretch;
            *force -= self.spring * stretch;
        }
        Ok(energy)
    }
}

fn copy_message(message: &str, out: *mut c_char, capacity: usize) {
    if out.is_null() || capacity == 0 {
        return;
    }
    let length = message.len().min(capacity - 1);
    unsafe {
        ptr::copy_nonoverlapping(message.as_ptr().cast(), out, length);
        *out.add(length) = 0;
    }
}

#[no_mangle]
pub extern "C" fn rgpot_engine_abi_version() -> c_int {
    ENGINE_ABI_VERSION
}

/// # Safety
/// `config` points to `length` bytes and `error` to `capacity` writable ones.
#[no_mangle]
pub unsafe extern "C" fn rgpot_engine_create(
    config: *const c_void,
    length: usize,
    error: *mut c_char,
    capacity: usize,
) -> *mut RgpotEnginePot {
    let bytes = if config.is_null() {
        &[]
    } else {
        unsafe { slice::from_raw_parts(config.cast::<u8>(), length) }
    };
    let engine = std::str::from_utf8(bytes)
        .map_err(|error| error.to_string())
        .and_then(PairLattice::parse);
    match engine {
        Ok(engine) => Box::into_raw(Box::new(engine)).cast(),
        Err(message) => {
            copy_message(&format!("pair lattice: {message}"), error, capacity);
            ptr::null_mut()
        }
    }
}

/// # Safety
/// `engine` comes from [`rgpot_engine_create`] and is not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn rgpot_engine_destroy(engine: *mut RgpotEnginePot) {
    if !engine.is_null() {
        drop(unsafe { Box::from_raw(engine.cast::<PairLattice>()) });
    }
}

/// # Safety
/// `positions` and `forces` hold `3 * atoms` numbers, `lattice` holds nine.
#[no_mangle]
pub unsafe extern "C" fn rgpot_engine_force(
    engine: *mut RgpotEnginePot,
    atoms: c_long,
    positions: *const f64,
    _atomic_numbers: *const c_int,
    forces: *mut f64,
    energy: *mut f64,
    _variance: *mut f64,
    lattice: *const f64,
    _transform: Option<CoordTransformFn>,
    _user: *mut c_void,
) -> c_int {
    let Some(engine) = (unsafe { engine.cast::<PairLattice>().as_mut() }) else {
        return 1;
    };
    if atoms <= 0 || positions.is_null() || forces.is_null() || lattice.is_null() {
        engine.error = "invalid argument".to_string();
        return 1;
    }
    let atoms = atoms as usize;
    let (positions, forces, lattice) = unsafe {
        (
            slice::from_raw_parts(positions.cast::<[f64; 3]>(), atoms),
            slice::from_raw_parts_mut(forces, 3 * atoms),
            slice::from_raw_parts(lattice, 9),
        )
    };
    match engine.energy_and_forces(positions, lattice, forces) {
        Ok(value) => {
            unsafe { *energy = value };
            0
        }
        Err(message) => {
            engine.error = message;
            2
        }
    }
}

/// # Safety
/// `engine` is live and `out` points to `capacity` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn rgpot_engine_last_error(
    engine: *const RgpotEnginePot,
    out: *mut c_char,
    capacity: usize,
) -> usize {
    let Some(engine) = (unsafe { engine.cast::<PairLattice>().as_ref() }) else {
        return 0;
    };
    copy_message(&engine.error, out, capacity);
    engine.error.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forces_are_the_gradient_and_the_sum_repeats_with_the_cell() {
        let engine = PairLattice::parse("0.7 0.8 0.3 0.1 0.2 0.3").expect("engine");
        let lattice = [3.0, 0.0, 0.0, 0.4, 3.2, 0.0, 0.0, 0.5, 2.9];
        let positions = [[0.1, 0.4, 0.2], [1.3, 1.1, 1.9]];
        let mut forces = [0.0; 6];
        let energy = engine
            .energy_and_forces(&positions, &lattice, &mut forces)
            .expect("force");
        let mut scratch = [0.0; 6];
        for (dof, force) in forces.iter().enumerate() {
            let mut at = |step: f64| {
                let mut moved = positions;
                moved[dof / 3][dof % 3] += step;
                engine
                    .energy_and_forces(&moved, &lattice, &mut scratch)
                    .expect("force")
            };
            let difference = (at(1e-5) - at(-1e-5)) / 2e-5;
            assert!(
                (difference + force).abs() < 1e-8,
                "{dof}: {difference} {force}"
            );
        }
        let mut wrapped = positions;
        for (coordinate, vector) in wrapped[1].iter_mut().zip(&lattice[3..6]) {
            *coordinate += vector;
        }
        let repeated = engine
            .energy_and_forces(&wrapped, &lattice, &mut scratch)
            .expect("force");
        assert!((repeated - energy).abs() < 1e-13);
    }

    #[test]
    fn a_wrong_configuration_is_named() {
        for text in ["", "1.0", "1.0 0.0", "1.0 x", "1.0 1.0 1.0"] {
            assert!(PairLattice::parse(text).is_err(), "{text}");
        }
    }
}

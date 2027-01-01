//! Zero-copy `dlpk` (`DLPackTensor` / `DLManagedTensorVersioned`) interchange
//! and `HaoZeke/scimap` ecosystem bridges (`readcon-core`, `eindir-core`,
//! `rgmin`, `rgsaddle`, `minimage`, `linkcell`, and `gpridge`).
//!
//! This module provides:
//! - [`f64_vec_into_dlpack`] and [`dlpack_as_array_view`]: zero-copy conversion
//!   between owned `Vec<f64>` / `ndarray` buffers and `dlpk::DLPackTensor`
//!   (`DLManagedTensorVersioned`) handles with explicit shape and stride
//!   metadata matching `readcon_core::array`.
//! - [`PesDerivDlpack`]: zero-copy conversion between [`PesDeriv`] and
//!   `dlpk::DLPackTensor` handles (`[n_geom]`, `[n_geom, n_dof]`,
//!   `[n_geom, n_dof, n_dof]`).
//! - [`ChirpedOrbitDlpack`]: full chirped Lobatto trajectory bundle
//!   ($u_m$, $\tau(u_m)$, metric $J(u_m) = d\tau/du$, Lobatto weights $w_m$,
//!   coordinates $Q(u_m)$, velocities $dQ/du(u_m)$, energies, gradients, and
//!   optional Hessians) exported as `DLPackTensor`s.
//! - [`con_frames_to_dlpack`] and [`dlpack_to_con_frames`]: conversion between
//!   `readcon_core::types::ConFrame` trajectories and contiguous `[n_frames, 3 * n_atoms]`
//!   `DLPackTensor`s, with optional periodic minimum-image unwrapping along the
//!   chirped trajectory via `minimage::Cell`.
//! - [`chirped_periodic_sparsity`]: builds the `rgsaddle::SparsityPattern` of
//!   coupled atoms across a chirped trajectory using `minimage::Cell` and
//!   `linkcell::pairs_within`.
//! - [`ChirpedActionObjective`] and [`chirped_action_solver_step`]: implements
//!   `eindir_core::{Objective, Gradient, DifferentiableObjective}` for the
//!   chirped cosine Euclidean half-action $S_E(C)$ so `rgmin` (`L-BFGS`, `FIRE`,
//!   `Newton-PCG`) and `rgsaddle` can optimize chirped instanton orbits directly.

use std::collections::BTreeSet;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use dlpk::sys::{
    DLDataTypeCode, DLDevice, DLDeviceType, DLManagedTensorVersioned, DLPackVersion, DLTensor,
    DLPACK_FLAG_BITMASK_READ_ONLY,
};
use dlpk::{DLPackTensor, GetDLPackDataType};
use eindir_core::{Bounds, DifferentiableObjective, Gradient, Objective};
use linkcell::pairs_within;
use minimage::Cell;
use ndarray::{Array1, ArrayView1, ArrayViewD, IxDyn};
use readcon_core::storage_dtype::ElementKind;
use readcon_core::types::{ConFrame, ConFrameBuilder};
use rgmin::{Control, FireKind, Method, Report, Solver};
use rgsaddle::SparsityPattern;

use crate::action::{choose_action_stepper, ActionStepper};
use crate::chirped_hill::ChirpedHillConfig;
use crate::error::SiError;
use crate::pbc::{con_cell, displacement, prepare_cell};
use crate::pes::{Pes, PesDeriv};

struct OwnedF64DlpackCtx {
    _data: Arc<Vec<f64>>,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

unsafe extern "C" fn owned_f64_deleter(managed: *mut DLManagedTensorVersioned) {
    if managed.is_null() {
        return;
    }
    unsafe {
        let ctx = (*managed).manager_ctx;
        if !ctx.is_null() {
            drop(Box::from_raw(ctx.cast::<OwnedF64DlpackCtx>()));
            (*managed).manager_ctx = std::ptr::null_mut();
        }
    }
}

/// Wrap an owned `Vec<f64>` with row-major `shape` into a zero-copy CPU
/// `DLPackTensor` (`DLManagedTensorVersioned`) without copying the buffer.
pub fn f64_vec_into_dlpack(data: Vec<f64>, shape: &[usize]) -> Result<DLPackTensor, SiError> {
    let expected_len: usize = shape.iter().product();
    if data.len() != expected_len {
        return Err(SiError::value(format!(
            "f64_vec_into_dlpack: expected {expected_len} elements for shape {shape:?}, got {}",
            data.len()
        )));
    }
    let mut strides = vec![1_i64; shape.len()];
    if shape.len() >= 2 {
        for i in (0..shape.len() - 1).rev() {
            strides[i] = strides[i + 1] * (shape[i + 1] as i64);
        }
    }
    let arc_data = Arc::new(data);
    let data_ptr = arc_data.as_ptr() as *mut std::ffi::c_void;
    let mut ctx = Box::new(OwnedF64DlpackCtx {
        _data: arc_data,
        shape: shape.iter().map(|&d| d as i64).collect(),
        strides,
    });
    let dl_tensor = DLTensor {
        data: data_ptr,
        device: DLDevice::cpu(),
        ndim: ctx.shape.len() as i32,
        dtype: f64::get_dlpack_data_type(),
        shape: ctx.shape.as_mut_ptr(),
        strides: ctx.strides.as_mut_ptr(),
        byte_offset: 0,
    };
    let managed = DLManagedTensorVersioned {
        version: DLPackVersion::current(),
        manager_ctx: Box::into_raw(ctx).cast(),
        deleter: Some(owned_f64_deleter),
        flags: DLPACK_FLAG_BITMASK_READ_ONLY,
        dl_tensor,
    };
    Ok(unsafe { DLPackTensor::from_raw(managed) })
}

struct OwnedCudaF64DlpackCtx {
    dev_ptr: *mut std::ffi::c_void,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

unsafe extern "C" fn owned_cuda_f64_deleter(managed: *mut DLManagedTensorVersioned) {
    if managed.is_null() {
        return;
    }
    unsafe {
        let ctx = (*managed).manager_ctx;
        if !ctx.is_null() {
            let boxed = Box::from_raw(ctx.cast::<OwnedCudaF64DlpackCtx>());
            crate::gpu::gpu_free_raw(boxed.dev_ptr);
            (*managed).manager_ctx = std::ptr::null_mut();
        }
    }
}

/// Upload a contiguous `f64` slice onto the active CUDA GPU and expose it as a
/// device-resident `DLPackTensor` (`DLDeviceType::kDLCUDA`) with a `cudaFree` deleter.
pub fn f64_slice_into_cuda_dlpack(data: &[f64], shape: &[usize]) -> Result<DLPackTensor, SiError> {
    let expected_len: usize = shape.iter().product();
    if data.len() != expected_len {
        return Err(SiError::value(format!(
            "f64_slice_into_cuda_dlpack: expected {expected_len} elements for shape {shape:?}, got {}",
            data.len()
        )));
    }
    let mut strides = vec![1_i64; shape.len()];
    if shape.len() >= 2 {
        for i in (0..shape.len() - 1).rev() {
            strides[i] = strides[i + 1] * (shape[i + 1] as i64);
        }
    }
    let (dev_ptr, device_id) = crate::gpu::gpu_alloc_copy_h2d(data)?;
    let mut ctx = Box::new(OwnedCudaF64DlpackCtx {
        dev_ptr,
        shape: shape.iter().map(|&d| d as i64).collect(),
        strides,
    });
    let dl_tensor = DLTensor {
        data: dev_ptr,
        device: DLDevice {
            device_type: DLDeviceType::kDLCUDA,
            device_id,
        },
        ndim: ctx.shape.len() as i32,
        dtype: f64::get_dlpack_data_type(),
        shape: ctx.shape.as_mut_ptr(),
        strides: ctx.strides.as_mut_ptr(),
        byte_offset: 0,
    };
    let managed = DLManagedTensorVersioned {
        version: DLPackVersion::current(),
        manager_ctx: Box::into_raw(ctx).cast(),
        deleter: Some(owned_cuda_f64_deleter),
        flags: DLPACK_FLAG_BITMASK_READ_ONLY,
        dl_tensor,
    };
    Ok(unsafe { DLPackTensor::from_raw(managed) })
}

/// Copy a CUDA device-resident `f64` `DLPackTensor` back to a host `Vec<f64>`.
pub fn cuda_dlpack_to_f64_vec(tensor: &DLPackTensor) -> Result<Vec<f64>, SiError> {
    let dtype = tensor.dtype();
    if dtype.code != DLDataTypeCode::kDLFloat || dtype.bits != 64 || dtype.lanes != 1 {
        return Err(SiError::value(
            "cuda_dlpack_to_f64_vec: expected scalar f64 DLPackTensor",
        ));
    }
    let dev = tensor.device();
    if dev.device_type != DLDeviceType::kDLCUDA {
        return Err(SiError::value(
            "cuda_dlpack_to_f64_vec: expected kDLCUDA device tensor",
        ));
    }
    let n_elem: usize = tensor.shape().iter().map(|&d| d as usize).product();
    let ptr = tensor
        .data_ptr::<f64>()
        .map_err(|e| SiError::runtime(format!("dlpack data_ptr: {e}")))?;
    unsafe { crate::gpu::gpu_copy_d2h(ptr as *const std::ffi::c_void, n_elem, dev.device_id) }
}

/// Borrow a zero-copy `ndarray::ArrayViewD<'_, f64>` from a CPU `f64` `DLPackTensor`.
pub fn dlpack_as_array_view(tensor: &DLPackTensor) -> Result<ArrayViewD<'_, f64>, SiError> {
    let dtype = tensor.dtype();
    if dtype.code != DLDataTypeCode::kDLFloat || dtype.bits != 64 || dtype.lanes != 1 {
        return Err(SiError::value(
            "dlpack_as_array_view: expected scalar f64 DLPackTensor",
        ));
    }
    let shape: Vec<usize> = tensor.shape().iter().map(|&d| d as usize).collect();
    let ptr = tensor
        .data_ptr::<f64>()
        .map_err(|e| SiError::runtime(format!("dlpack data_ptr: {e}")))?;
    Ok(unsafe { ArrayViewD::from_shape_ptr(IxDyn(&shape), ptr) })
}

/// `DLPackTensor` representation of a batched [`PesDeriv`] evaluation.
pub struct PesDerivDlpack {
    pub n_geom: usize,
    pub n_dof: usize,
    /// Shape `[n_geom]`, `f64` host tensor.
    pub energy: DLPackTensor,
    /// Optional shape `[n_geom, n_dof]`, `f64` host tensor.
    pub gradient: Option<DLPackTensor>,
    /// Optional shape `[n_geom, n_dof, n_dof]`, `f64` host tensor.
    pub hessian: Option<DLPackTensor>,
}

impl PesDerivDlpack {
    /// Convert a [`PesDeriv`] into owned `DLPackTensor` handles without copying
    /// the underlying `Vec<f64>` allocations.
    pub fn from_pes_deriv(deriv: PesDeriv, n_geom: usize, n_dof: usize) -> Result<Self, SiError> {
        let energy = f64_vec_into_dlpack(deriv.energy, &[n_geom])?;
        let gradient = match deriv.gradient {
            Some(g) => Some(f64_vec_into_dlpack(g, &[n_geom, n_dof])?),
            None => None,
        };
        let hessian = match deriv.hessian {
            Some(h) => Some(f64_vec_into_dlpack(h, &[n_geom, n_dof, n_dof])?),
            None => None,
        };
        Ok(Self {
            n_geom,
            n_dof,
            energy,
            gradient,
            hessian,
        })
    }

    /// Borrow zero-copy `ndarray::ArrayViewD<f64>` views of the energy, gradient,
    /// and Hessian tensors.
    pub fn views(
        &self,
    ) -> Result<
        (
            ArrayViewD<'_, f64>,
            Option<ArrayViewD<'_, f64>>,
            Option<ArrayViewD<'_, f64>>,
        ),
        SiError,
    > {
        let e = dlpack_as_array_view(&self.energy)?;
        let g = match &self.gradient {
            Some(gt) => Some(dlpack_as_array_view(gt)?),
            None => None,
        };
        let h = match &self.hessian {
            Some(ht) => Some(dlpack_as_array_view(ht)?),
            None => None,
        };
        Ok((e, g, h))
    }

    /// Reconstruct a [`PesDeriv`] from the `DLPackTensor` views.
    pub fn to_pes_deriv(&self) -> Result<PesDeriv, SiError> {
        let (e, g, h) = self.views()?;
        let energy = e
            .as_slice()
            .ok_or_else(|| SiError::runtime("energy DLPackTensor is not contiguous"))?
            .to_vec();
        let gradient = match g {
            Some(gv) => Some(
                gv.as_slice()
                    .ok_or_else(|| SiError::runtime("gradient DLPackTensor is not contiguous"))?
                    .to_vec(),
            ),
            None => None,
        };
        let hessian = match h {
            Some(hv) => Some(
                hv.as_slice()
                    .ok_or_else(|| SiError::runtime("hessian DLPackTensor is not contiguous"))?
                    .to_vec(),
            ),
            None => None,
        };
        Ok(PesDeriv {
            energy,
            gradient,
            hessian,
        })
    }

    /// Consume the tensors into raw `NonNull<DLManagedTensorVersioned>` C ABI pointers.
    pub fn into_raw_ptrs(
        self,
    ) -> (
        NonNull<DLManagedTensorVersioned>,
        Option<NonNull<DLManagedTensorVersioned>>,
        Option<NonNull<DLManagedTensorVersioned>>,
    ) {
        (
            self.energy.into_raw(),
            self.gradient.map(DLPackTensor::into_raw),
            self.hessian.map(DLPackTensor::into_raw),
        )
    }
}

/// Complete chirped Lobatto trajectory exported as zero-copy `DLPackTensor`s.
pub struct ChirpedOrbitDlpack {
    pub n_quad: usize,
    pub n_dof: usize,
    /// Shape `[n_quad]`: reference nodes $u_m \in [0, 1]$.
    pub u_nodes: DLPackTensor,
    /// Shape `[n_quad]`: physical imaginary times $\tau(u_m) \in [0, T_{\mathrm{half}}]$.
    pub tau_nodes: DLPackTensor,
    /// Shape `[n_quad]`: metric factor $J(u_m) = d\tau/du(u_m) > 0$.
    pub metric_dtau_du: DLPackTensor,
    /// Shape `[n_quad]`: Lobatto quadrature weights $w_m$ on $[0, 1]$.
    pub lobatto_weights_u: DLPackTensor,
    /// Shape `[n_quad, n_dof]`: path coordinates $Q(u_m)$.
    pub path_q: DLPackTensor,
    /// Shape `[n_quad, n_dof]`: chirp velocity $dQ/du(u_m)$.
    pub dq_du: DLPackTensor,
    /// Batched [`PesDerivDlpack`] at the $M = 2N + 1$ Lobatto nodes.
    pub pes: PesDerivDlpack,
}

impl ChirpedOrbitDlpack {
    /// Sample a chirped cosine orbit `c_modes` (`n_modes * d`, row-major `(n_modes, d)`)
    /// on the $M = 2N + 1$ Lobatto grid of `config`, evaluate `pes` at derivative
    /// order `deriv`, and wrap all arrays in zero-copy `DLPackTensor`s.
    pub fn sample<P: Pes>(
        config: &ChirpedHillConfig,
        c_modes: &[f64],
        masses: &[f64],
        pes: &mut P,
        deriv: u8,
    ) -> Result<Self, SiError> {
        let d = masses.len();
        let n_modes = config.n_modes;
        let m_quad = 2 * n_modes + 1;
        if d == 0 || c_modes.len() != n_modes * d {
            return Err(SiError::value(
                "ChirpedOrbitDlpack::sample: c_modes length must equal n_modes * d",
            ));
        }
        let h = 1.0 / (2 * n_modes) as f64;
        let u_vec: Vec<f64> = (0..m_quad).map(|m| (m as f64) * h).collect();
        let w_vec: Vec<f64> = (0..m_quad)
            .map(|m| {
                if m == 0 || m + 1 == m_quad {
                    0.5 * h
                } else {
                    h
                }
            })
            .collect();
        let tau_vec: Vec<f64> = u_vec.iter().map(|&u| config.schedule.tau(u)).collect();
        let a_vec: Vec<f64> = u_vec.iter().map(|&u| config.schedule.jacobian(u)).collect();

        let pi = std::f64::consts::PI;
        let sqrt2 = std::f64::consts::SQRT_2;
        let mut q_flat = vec![0.0; m_quad * d];
        let mut dq_flat = vec![0.0; m_quad * d];
        for m in 0..m_quad {
            let u = u_vec[m];
            for n in 0..n_modes {
                let (phi, dphi) = if n == 0 {
                    (1.0, 0.0)
                } else {
                    let nf = n as f64;
                    (
                        sqrt2 * rgsafemath_core::cos_certified(nf * pi * u),
                        -sqrt2 * nf * pi * rgsafemath_core::sin_certified(nf * pi * u),
                    )
                };
                for alpha in 0..d {
                    let c = c_modes[n * d + alpha];
                    q_flat[m * d + alpha] += c * phi;
                    dq_flat[m * d + alpha] += c * dphi;
                }
            }
        }

        let pes_deriv = pes.try_evaluate(&q_flat, m_quad, d, deriv)?;
        let pes_dlpack = PesDerivDlpack::from_pes_deriv(pes_deriv, m_quad, d)?;

        Ok(Self {
            n_quad: m_quad,
            n_dof: d,
            u_nodes: f64_vec_into_dlpack(u_vec, &[m_quad])?,
            tau_nodes: f64_vec_into_dlpack(tau_vec, &[m_quad])?,
            metric_dtau_du: f64_vec_into_dlpack(a_vec, &[m_quad])?,
            lobatto_weights_u: f64_vec_into_dlpack(w_vec, &[m_quad])?,
            path_q: f64_vec_into_dlpack(q_flat, &[m_quad, d])?,
            dq_du: f64_vec_into_dlpack(dq_flat, &[m_quad, d])?,
            pes: pes_dlpack,
        })
    }
}

/// Convert a slice of `readcon_core::types::ConFrame` frames into a contiguous
/// `[n_frames, 3 * n_atoms]` `DLPackTensor` (in Ångström), optionally unwrapping
/// periodic minimum-image jumps between consecutive frames via `minimage::Cell`.
pub fn con_frames_to_dlpack(
    frames: &[ConFrame],
    unwrap_periodic: bool,
) -> Result<DLPackTensor, SiError> {
    if frames.is_empty() {
        return Err(SiError::value("con_frames_to_dlpack: empty frame slice"));
    }
    let n_atoms = frames[0].atom_data.len();
    let d = 3 * n_atoms;
    let n_frames = frames.len();
    let cell = if unwrap_periodic {
        let h = con_cell(&frames[0].header)?;
        let raw_cell = Cell::from_vectors(
            [h[0], h[1], h[2]],
            [h[3], h[4], h[5]],
            [h[6], h[7], h[8]],
            [0.0; 3],
        )
        .map_err(|e| SiError::runtime(format!("minimage Cell: {e}")))?;
        Some(prepare_cell(raw_cell)?)
    } else {
        None
    };

    let mut coords = Vec::with_capacity(n_frames * d);
    let mut prev_frame_pos = vec![0.0; d];
    for (f_idx, frame) in frames.iter().enumerate() {
        if frame.atom_data.len() != n_atoms || frame.positions.nrows() != n_atoms {
            return Err(SiError::value(
                "con_frames_to_dlpack: inconsistent atom count across frames",
            ));
        }
        if frame.positions.kind() != ElementKind::Float64 {
            return Err(SiError::value(
                "con_frames_to_dlpack: requires Float64 positions",
            ));
        }
        let mut cur = Vec::with_capacity(d);
        for atom in 0..n_atoms {
            let row = frame.positions.as_f64_row(atom);
            if let (Some(c), true) = (&cell, f_idx > 0) {
                let prev = [
                    prev_frame_pos[3 * atom],
                    prev_frame_pos[3 * atom + 1],
                    prev_frame_pos[3 * atom + 2],
                ];
                let delta = displacement(c, prev, row);
                cur.push(prev[0] + delta[0]);
                cur.push(prev[1] + delta[1]);
                cur.push(prev[2] + delta[2]);
            } else {
                cur.extend_from_slice(&row);
            }
        }
        prev_frame_pos.copy_from_slice(&cur);
        coords.extend_from_slice(&cur);
    }

    f64_vec_into_dlpack(coords, &[n_frames, d])
}

/// Convert a `[n_frames, 3 * n_atoms]` `DLPackTensor` into a vector of
/// `readcon_core::types::ConFrame` structures using `template` for box, symbols,
/// fixed masks, and atomic masses.
pub fn dlpack_to_con_frames(
    tensor: &DLPackTensor,
    template: &ConFrame,
) -> Result<Vec<ConFrame>, SiError> {
    let view = dlpack_as_array_view(tensor)?;
    let shape = view.shape();
    let n_atoms = template.atom_data.len();
    if shape.len() != 2 || shape[1] != 3 * n_atoms {
        return Err(SiError::value(
            "dlpack_to_con_frames: expected shape [n_frames, 3 * n_atoms]",
        ));
    }
    let slice = view
        .as_slice()
        .ok_or_else(|| SiError::runtime("dlpack_to_con_frames: tensor is not contiguous"))?;
    let n_frames = shape[0];
    let d = 3 * n_atoms;
    let mut out = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let row = &slice[f * d..(f + 1) * d];
        let mut builder = ConFrameBuilder::new(template.header.boxl, template.header.angles);
        for atom in 0..n_atoms {
            let meta = &template.atom_data[atom];
            let mass = template.masses.get_f64(atom);
            builder.add_atom(
                &meta.symbol,
                row[3 * atom],
                row[3 * atom + 1],
                row[3 * atom + 2],
                meta.fixed(),
                meta.atom_id,
                mass,
            );
        }
        let mut built = builder
            .build()
            .map_err(|e| SiError::runtime(format!("ConFrameBuilder: {e}")))?;
        if let Some(vectors) = template.header.lattice_vectors() {
            built
                .header
                .set_lattice_vectors(vectors)
                .map_err(|e| SiError::runtime(format!("lattice_vectors: {e}")))?;
        }
        out.push(built);
    }
    Ok(out)
}

/// Build the union `rgsaddle::SparsityPattern` of coupled atoms across a 3D
/// chirped trajectory `path_q` (`n_quad * 3 * n_atoms`) in an orthorhombic or
/// triclinic box `cell` within cutoff `r_cut` using `minimage::Cell` and
/// `linkcell::pairs_within`.
pub fn chirped_periodic_sparsity(
    path_q: &[f64],
    n_quad: usize,
    n_atoms: usize,
    cell: Cell,
    r_cut: f64,
) -> Result<SparsityPattern, SiError> {
    let d = 3 * n_atoms;
    if n_atoms == 0 || path_q.len() != n_quad * d {
        return Err(SiError::value(
            "chirped_periodic_sparsity: path_q length must equal n_quad * 3 * n_atoms",
        ));
    }
    let cell = prepare_cell(cell)?;
    let mut edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for m in 0..n_quad {
        let frame = &path_q[m * d..(m + 1) * d];
        let mut xyz = Vec::with_capacity(n_atoms);
        for a in 0..n_atoms {
            xyz.push([frame[3 * a], frame[3 * a + 1], frame[3 * a + 2]]);
        }
        let pairs = pairs_within(&xyz, &cell, r_cut, None, None, true)
            .map_err(|e| SiError::runtime(format!("linkcell pairs_within: {e}")))?;
        for pair in pairs {
            if pair.i != pair.j {
                let (lo, hi) = if pair.i < pair.j {
                    (pair.i, pair.j)
                } else {
                    (pair.j, pair.i)
                };
                edges.insert((lo, hi));
            }
        }
    }
    let edge_vec: Vec<(usize, usize)> = edges.into_iter().collect();
    SparsityPattern::from_adjacency(n_atoms, &edge_vec)
        .map_err(|e| SiError::runtime(format!("SparsityPattern: {e}")))
}

/// Differentiable `eindir_core` objective for the chirped cosine Euclidean
/// half-action
/// $$
/// S_E(C) = \int_0^1 \left[
///   \frac{1}{2 J(u)} \left\|\sum_{n=0}^{N-1} C_n \phi_n'(u)\right\|_M^2
///   + J(u)\,(V(Q(u)) - E_{\mathrm{TS}})
/// \right] du
/// $$
/// on the $M = 2N + 1$ Lobatto grid, enabling `rgmin` (`L-BFGS`, `FIRE`, `Newton-PCG`)
/// and `rgsaddle` to optimize chirped instanton orbits directly.
pub struct ChirpedActionObjective<P> {
    pes: Mutex<P>,
    error: Mutex<Option<SiError>>,
    config: ChirpedHillConfig,
    masses: Vec<f64>,
    e_ts: f64,
    bounds: Bounds<f64>,
}

impl<P: Pes + Send> ChirpedActionObjective<P> {
    pub fn new(config: ChirpedHillConfig, masses: Vec<f64>, e_ts: f64, pes: P) -> Self {
        let dim = config.n_modes * masses.len();
        Self {
            pes: Mutex::new(pes),
            error: Mutex::new(None),
            config,
            masses,
            e_ts,
            bounds: Bounds::new(
                Array1::from_elem(dim, -1.0e6),
                Array1::from_elem(dim, 1.0e6),
                0.0,
            ),
        }
    }

    pub fn into_pes(self) -> Result<(P, Option<SiError>), SiError> {
        let pes = self
            .pes
            .into_inner()
            .map_err(|_| SiError::runtime("poisoned ChirpedActionObjective mutex"))?;
        let err = self
            .error
            .into_inner()
            .map_err(|_| SiError::runtime("poisoned ChirpedActionObjective error mutex"))?;
        Ok((pes, err))
    }

    pub fn checked_action_and_grad(&self, c_modes: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let d = self.masses.len();
        let n_modes = self.config.n_modes;
        let m_quad = 2 * n_modes + 1;
        if c_modes.len() != n_modes * d {
            return Err(SiError::value(
                "ChirpedActionObjective: coefficient length mismatch",
            ));
        }
        let h = 1.0 / (2 * n_modes) as f64;
        let u_nodes: Vec<f64> = (0..m_quad).map(|m| (m as f64) * h).collect();
        let u_weights: Vec<f64> = (0..m_quad)
            .map(|m| {
                if m == 0 || m + 1 == m_quad {
                    0.5 * h
                } else {
                    h
                }
            })
            .collect();
        let a_vals: Vec<f64> = u_nodes
            .iter()
            .map(|&u| self.config.schedule.jacobian(u))
            .collect();

        let pi = std::f64::consts::PI;
        let sqrt2 = std::f64::consts::SQRT_2;
        let mut phi = vec![0.0; n_modes * m_quad];
        let mut dphi = vec![0.0; n_modes * m_quad];
        for n in 0..n_modes {
            for m in 0..m_quad {
                let u = u_nodes[m];
                if n == 0 {
                    phi[n * m_quad + m] = 1.0;
                    dphi[n * m_quad + m] = 0.0;
                } else {
                    let nf = n as f64;
                    phi[n * m_quad + m] = sqrt2 * rgsafemath_core::cos_certified(nf * pi * u);
                    dphi[n * m_quad + m] =
                        -sqrt2 * nf * pi * rgsafemath_core::sin_certified(nf * pi * u);
                }
            }
        }

        let mut q_nodes = vec![0.0; m_quad * d];
        let mut dq_nodes = vec![0.0; m_quad * d];
        for m in 0..m_quad {
            for n in 0..n_modes {
                let p = phi[n * m_quad + m];
                let dp = dphi[n * m_quad + m];
                for alpha in 0..d {
                    let c = c_modes[n * d + alpha];
                    q_nodes[m * d + alpha] += c * p;
                    dq_nodes[m * d + alpha] += c * dp;
                }
            }
        }

        let got = {
            let mut pes = self
                .pes
                .lock()
                .map_err(|_| SiError::runtime("poisoned ChirpedActionObjective mutex"))?;
            pes.try_evaluate(&q_nodes, m_quad, d, 1)?
        };
        let grad_v = got.gradient.ok_or_else(|| {
            SiError::runtime("ChirpedActionObjective: surface returned no gradient")
        })?;

        let mut action = 0.0;
        let mut grad_c = vec![0.0; n_modes * d];
        for m in 0..m_quad {
            let wu = u_weights[m];
            let au = a_vals[m];
            let mut kin_m = 0.0;
            for alpha in 0..d {
                let v = dq_nodes[m * d + alpha];
                kin_m += 0.5 * self.masses[alpha] * v * v / au;
            }
            action += wu * (kin_m + au * (got.energy[m] - self.e_ts));
            for n in 0..n_modes {
                let p = phi[n * m_quad + m];
                let dp = dphi[n * m_quad + m];
                for alpha in 0..d {
                    let dkin_dc = self.masses[alpha] * (dq_nodes[m * d + alpha] / au) * dp;
                    let dpot_dc = au * grad_v[m * d + alpha] * p;
                    grad_c[n * d + alpha] += wu * (dkin_dc + dpot_dc);
                }
            }
        }
        Ok((action, grad_c))
    }

    fn eval_and_grad_unfallible(&self, x: ArrayView1<f64>) -> (f64, Vec<f64>) {
        let slice = x
            .as_slice()
            .expect("ChirpedActionObjective input must be contiguous");
        match self.checked_action_and_grad(slice) {
            Ok(pair) => pair,
            Err(err) => {
                if let Ok(mut slot) = self.error.lock() {
                    if slot.is_none() {
                        *slot = Some(err);
                    }
                }
                (
                    f64::NAN,
                    vec![f64::NAN; self.config.n_modes * self.masses.len()],
                )
            }
        }
    }
}

impl<P: Pes + Send> Objective<f64> for ChirpedActionObjective<P> {
    fn dim(&self) -> usize {
        self.config.n_modes * self.masses.len()
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.eval_and_grad_unfallible(x).0
    }
}

impl<P: Pes + Send> Gradient<f64> for ChirpedActionObjective<P> {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        Array1::from_vec(self.eval_and_grad_unfallible(x).1)
    }

    fn dim(&self) -> usize {
        self.config.n_modes * self.masses.len()
    }
}

impl<P: Pes + Send> DifferentiableObjective<f64> for ChirpedActionObjective<P> {}

/// Perform an `rgmin::Solver::step` on the chirped cosine mode coefficients
/// `c_modes` using [`ChirpedActionObjective`].
pub fn chirped_action_solver_step<P: Pes + Send>(
    pes: P,
    config: ChirpedHillConfig,
    c_modes: &[f64],
    masses: &[f64],
    e_ts: f64,
    pair_count: usize,
    hvp: bool,
    max_iter: usize,
    grad_tol: f64,
) -> Result<(P, Vec<f64>, Report), SiError> {
    let d = masses.len();
    let dim = config.n_modes * d;
    if c_modes.len() != dim {
        return Err(SiError::value(
            "chirped_action_solver_step: coefficient length mismatch",
        ));
    }
    let obj = ChirpedActionObjective::new(config, masses.to_vec(), e_ts, pes);
    let kind = choose_action_stepper(pair_count, hvp);
    let method = match kind {
        ActionStepper::Lbfgs => Method::lbfgs(),
        ActionStepper::Fire => Method::fire(FireKind::V2),
        ActionStepper::NewtonPcg => Method::NewtonPcg,
    };
    let mut control = Control::default();
    control.maxiter = max_iter;
    control.gtol = grad_tol;
    control.maxmove = Some(-1.0);
    let mut solver = Solver::new(method, control, dim);
    let mut x = Array1::from_vec(c_modes.to_vec());
    let report = solver
        .step(&obj, &mut x)
        .map_err(|e| SiError::runtime(format!("rgmin Solver::step: {e}")))?;
    let (pes, maybe_err) = obj.into_pes()?;
    if let Some(err) = maybe_err {
        return Err(err);
    }
    let out = x.into_raw_vec_and_offset().0;
    if out.iter().any(|v| !v.is_finite()) {
        return Err(SiError::NonFinite {
            quantity: std::borrow::Cow::Borrowed("chirped action solver step"),
        });
    }
    Ok((pes, out, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chirped_hill::{ChirpSchedule, HillSector};

    struct QuarticWell1D;
    impl Pes for QuarticWell1D {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            assert_eq!(n_dof, 1);
            let energy: Vec<f64> = xs.iter().map(|&q| 0.25 * (q * q - 1.0).powi(2)).collect();
            let gradient =
                (deriv >= 1).then(|| xs.iter().map(|&q| q * (q * q - 1.0)).collect::<Vec<f64>>());
            let hessian =
                (deriv >= 2).then(|| xs.iter().map(|&q| 3.0 * q * q - 1.0).collect::<Vec<f64>>());
            assert_eq!(energy.len(), n_geom);
            PesDeriv {
                energy,
                gradient,
                hessian,
            }
        }
    }

    #[test]
    fn pes_deriv_and_chirped_orbit_dlpack_roundtrip_zero_copy() {
        let mut pes = QuarticWell1D;
        let sched = ChirpSchedule::goswami(12.0, 2.0, 0.25, 0.05).unwrap();
        let cfg = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, 16);
        let mut c = vec![0.0; 16];
        c[1] = -0.5;
        let orbit = ChirpedOrbitDlpack::sample(&cfg, &c, &[1.0], &mut pes, 2).unwrap();
        assert_eq!(orbit.n_quad, 33);
        assert_eq!(orbit.n_dof, 1);

        let roundtrip = orbit.pes.to_pes_deriv().unwrap();
        assert_eq!(roundtrip.energy.len(), 33);
        assert_eq!(roundtrip.gradient.as_ref().unwrap().len(), 33);
        assert_eq!(roundtrip.hessian.as_ref().unwrap().len(), 33);
    }

    #[test]
    fn con_frames_unwrap_in_the_cell_of_the_lattice_vectors() {
        let vectors = [[0.0, 5.0, 5.0], [5.0, 0.0, 5.0], [5.0, 5.0, 0.0]];
        let frame = |x: [f64; 3]| {
            let mut builder = ConFrameBuilder::new([10.0; 3], [90.0; 3]);
            builder.add_atom("H", x[0], x[1], x[2], [false; 3], 0, 1.008);
            let mut frame = builder.build().unwrap();
            frame.header.set_lattice_vectors(vectors).unwrap();
            frame
        };
        let frames = [frame([0.1, 0.2, 0.3]), frame([0.2, 5.2, 5.3])];
        let tensor = con_frames_to_dlpack(&frames, true).unwrap();
        let view = dlpack_as_array_view(&tensor).unwrap();
        for (got, want) in view.as_slice().unwrap()[3..].iter().zip([0.2, 0.2, 0.3]) {
            assert!((got - want).abs() < 1e-12, "{view:?}");
        }
        let rebuilt = dlpack_to_con_frames(&tensor, &frames[0]).unwrap();
        assert_eq!(rebuilt[1].header.lattice_vectors(), Some(vectors));
        assert!(crate::con_box(&rebuilt[1].header).is_err());
    }

    #[test]
    fn con_frames_dlpack_roundtrip_and_periodic_sparsity() {
        let mut builder = ConFrameBuilder::new([10.0, 10.0, 10.0], [90.0, 90.0, 90.0]);
        builder.add_atom("H", 1.0, 1.0, 1.0, [false; 3], 0, 1.008);
        builder.add_atom("O", 2.1, 1.0, 1.0, [false; 3], 1, 15.999);
        let f0 = builder.build().unwrap();

        let mut builder2 = ConFrameBuilder::new([10.0, 10.0, 10.0], [90.0, 90.0, 90.0]);
        builder2.add_atom("H", 9.9, 1.0, 1.0, [false; 3], 0, 1.008);
        builder2.add_atom("O", 2.1, 1.0, 1.0, [false; 3], 1, 15.999);
        let f1 = builder2.build().unwrap();

        let tensor = con_frames_to_dlpack(&[f0.clone(), f1], true).unwrap();
        let view = dlpack_as_array_view(&tensor).unwrap();
        assert_eq!(view.shape(), &[2, 6]);
        // Unwrapped x of atom 0 in frame 1 should be -0.1, not +9.9
        assert!(
            (view[[1, 0]] - (-0.1)).abs() < 1.0e-12,
            "got {}",
            view[[1, 0]]
        );

        let rebuilt = dlpack_to_con_frames(&tensor, &f0).unwrap();
        assert_eq!(rebuilt.len(), 2);

        let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let _pat = chirped_periodic_sparsity(view.as_slice().unwrap(), 2, 2, cell, 2.5).unwrap();
    }

    #[test]
    fn chirped_action_objective_gradient_matches_central_difference() {
        let pes = QuarticWell1D;
        let sched = ChirpSchedule::goswami(8.0, 2.0, 0.25, 0.05).unwrap();
        let cfg = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, 8);
        let obj = ChirpedActionObjective::new(cfg, vec![1.0], 0.0, pes);
        let c = vec![0.05, -0.45, 0.08, -0.03, 0.01, -0.005, 0.002, -0.001];
        let (_, grad) = obj.checked_action_and_grad(&c).unwrap();
        let eps = 1.0e-6;
        for k in 0..c.len() {
            let mut cp = c.clone();
            let mut cm = c.clone();
            cp[k] += eps;
            cm[k] -= eps;
            let (sp, _) = obj.checked_action_and_grad(&cp).unwrap();
            let (sm, _) = obj.checked_action_and_grad(&cm).unwrap();
            let fd = (sp - sm) / (2.0 * eps);
            assert!(
                (grad[k] - fd).abs() < 1.0e-7,
                "mode {k}: analytic {} vs fd {}",
                grad[k],
                fd
            );
        }
    }
}

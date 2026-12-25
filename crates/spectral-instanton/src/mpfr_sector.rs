//! Interval Störmer/QR sector determinant for the two-dimensional
//! [`crate::doublewell::CoupledWell`].
//!
//! The propagated frames use outward-rounded MPFR intervals. Rank and frame
//! volume are certified by a floating midpoint QR followed by interval
//! enclosures of its residual and orthogonality defect. That proof replaces
//! a naive interval QR.
//!
//! The caller supplies every finite panel count to retain. The returned
//! interval is the Neville polynomial at `h² = 0` through all those levels.
//! Its radius encloses arithmetic and HVP uncertainty in that finite
//! extrapolant. The continuum remainder stays outside the interval. Its
//! estimate is `SectorDet::continuum_estimate`, which the bar of a rate contains.
//!
//! `ln|det|` of the bordered matrix still carries the raw frame column
//! volumes. Subtracting those volumes and one anchor Gram logarithm leaves
//! `ln|det U^T Omega V| + ln det N - ln det G` for a jet whose supplied
//! norm is independent of those volumes.

use crate::mpfr_cheb::{MpfrChebError, MpfrContext, MpfrInterval};
use crate::mpfr_error::{MpfrSectorError, SectorKind, MIN_PRECISION};
use rug::float::Round;
use rug::Float;

/// Fixed zero-mode data at the common matching anchor.
#[derive(Clone, Debug)]
pub struct MpfrSectorModes {
    /// Coordinate-major `2 × count` values at the anchor.
    pub value: Vec<MpfrInterval>,
    /// Coordinate-major `2 × count` derivatives at the anchor.
    pub derivative: Vec<MpfrInterval>,
    /// Row-major `count × count` physical norm matrix.
    pub norm: Vec<MpfrInterval>,
    pub count: usize,
}

/// CoupledWell data required by the HVP-only sector path.
///
/// `hvp` receives exact-MPFR time and interval directions and must return
/// the mass-weighted CoupledWell Hessian action.  It is deliberately an HVP
/// interface: this module never asks for or constructs a dense Hessian.
pub struct CoupledWellSectorProblem<'a, H> {
    pub context: MpfrContext,
    pub beta: MpfrInterval,
    pub panel_levels: &'a [usize],
    pub anchor_panels: &'a [usize],
    pub dirichlet: MpfrSectorModes,
    pub neumann: MpfrSectorModes,
    pub removed_modes: usize,
    pub hvp: H,
}

/// Final outward binary64 view for `cold.rs`.
#[derive(Clone, Debug)]
pub struct MpfrSectorResult {
    /// Nearest binary64 projection of the interval midpoint.
    pub log_det: f64,
    /// MPFR midpoint of the interval-enclosed determinant.
    pub midpoint: Float,
    /// Outward-rounded MPFR radius about `midpoint`.
    pub radius: Float,
    /// Radius required if `log_det` is used as the centre.
    pub binary64_projection_radius: f64,
    pub products: u64,
}

/// One two-coordinate interval vector accepted by the CoupledWell HVP.
pub type Vector = [MpfrInterval; 2];
type Columns = [Vector; 2];

#[derive(Clone)]
struct Frame {
    y: Columns,
    p: Columns,
    log_scale: MpfrInterval,
}

struct Driver<'a, H> {
    context: MpfrContext,
    beta: MpfrInterval,
    dirichlet: &'a MpfrSectorModes,
    neumann: &'a MpfrSectorModes,
    hvp: H,
    products: u64,
}

#[derive(Clone)]
struct SectorValue {
    log_det: MpfrInterval,
    lattice_shift: Vec<MpfrInterval>,
}

fn exact(context: MpfrContext, value: f64) -> Result<MpfrInterval, MpfrSectorError> {
    Ok(context.exact_f64(value)?)
}

fn exact_usize(context: MpfrContext, value: usize) -> Result<MpfrInterval, MpfrSectorError> {
    Ok(context.exact_usize(value)?)
}

fn zero(context: MpfrContext) -> Result<MpfrInterval, MpfrSectorError> {
    exact(context, 0.0)
}

fn one(context: MpfrContext) -> Result<MpfrInterval, MpfrSectorError> {
    exact(context, 1.0)
}

fn excludes_zero(value: &MpfrInterval) -> bool {
    value.upper() < &0 || value.lower() > &0
}

fn strictly_positive(value: &MpfrInterval) -> bool {
    value.lower() > &0
}

fn validate_interval(value: &MpfrInterval, context: MpfrContext) -> Result<(), MpfrSectorError> {
    if value.precision() != context.precision() {
        return Err(MpfrSectorError::Indeterminate(
            "the sector precision check requires one shared MPFR precision and returns indeterminate",
        ));
    }
    Ok(())
}

fn validate_modes(modes: &MpfrSectorModes, context: MpfrContext) -> Result<(), MpfrSectorError> {
    let twice = modes
        .count
        .checked_mul(2)
        .ok_or(MpfrSectorError::Shape("zero-mode shape overflow"))?;
    let square = modes
        .count
        .checked_mul(modes.count)
        .ok_or(MpfrSectorError::Shape("zero-mode Gram shape overflow"))?;
    if modes.value.len() != twice
        || modes.derivative.len() != twice
        || modes.norm.len() != square
        || modes.count > 2
    {
        return Err(MpfrSectorError::Shape(
            "the zero-mode shape check requires CoupledWell lengths and returns a shape error",
        ));
    }
    for value in modes
        .value
        .iter()
        .chain(&modes.derivative)
        .chain(&modes.norm)
    {
        validate_interval(value, context)?;
    }
    Ok(())
}

fn dot(context: MpfrContext, lhs: &Vector, rhs: &Vector) -> Result<MpfrInterval, MpfrSectorError> {
    let mut result = zero(context)?;
    for axis in 0..2 {
        result = result.add(&lhs[axis].mul(&rhs[axis])?)?;
    }
    Ok(result)
}

fn phase_dot(
    context: MpfrContext,
    y0: &Vector,
    p0: &Vector,
    y1: &Vector,
    p1: &Vector,
) -> Result<MpfrInterval, MpfrSectorError> {
    Ok(dot(context, y0, y1)?.add(&dot(context, p0, p1)?)?)
}

fn norm(context: MpfrContext, y: &Vector, p: &Vector) -> Result<MpfrInterval, MpfrSectorError> {
    let mut norm2 = zero(context)?;
    for value in y.iter().chain(p) {
        norm2 = norm2.add(&value.square()?)?;
    }
    if !strictly_positive(&norm2) {
        return Err(MpfrSectorError::Indeterminate(
            "an interval QR column has no provably positive norm",
        ));
    }
    Ok(norm2.sqrt()?)
}

fn orthonormalise(
    context: MpfrContext,
    y: &mut Columns,
    p: &mut Columns,
) -> Result<MpfrInterval, MpfrSectorError> {
    let verified = verified_midpoint_qr(context, y, p)?;
    let g00 = phase_dot(context, &y[0], &p[0], &y[0], &p[0])?;
    let g01 = phase_dot(context, &y[0], &p[0], &y[1], &p[1])?;
    let g11 = phase_dot(context, &y[1], &p[1], &y[1], &p[1])?;
    let determinant = g00.mul(&g11)?.sub(&g01.square()?)?;
    if !strictly_positive(&determinant) {
        return Err(MpfrSectorError::Indeterminate(
            "the verified midpoint QR has no positive Gram determinant",
        ));
    }
    let residual_margin = verified.singular_lower.sub(&verified.residual_norm)?;
    if !strictly_positive(&residual_margin) {
        return Err(MpfrSectorError::MidpointQrResidual {
            residual_upper: verified.residual_norm.upper().to_f64_round(Round::Up),
            singular_lower: verified.singular_lower.lower().to_f64_round(Round::Down),
        });
    }
    let one_minus_defect = one(context)?.sub(&verified.orthogonality_defect)?;
    if !strictly_positive(&one_minus_defect) {
        return Err(MpfrSectorError::Indeterminate(
            "the midpoint QR orthogonality defect is not contractive",
        ));
    }
    // Let A be the interval frame and Q0 R the midpoint factorisation. With
    // ||A-Q0R|| <= e < sigma_min(Q0R), Wedin's subspace bound gives
    // sin(theta) <= e/(sigma-e). Aligning two orthonormal bases costs at
    // most 2 sin(theta). If Q0 itself has defect d < 1, its polar factor is
    // within d/(1-d). The sum below is therefore an entrywise-safe radius
    // because every entry norm is bounded by the spectral norm.
    let radius = exact(context, 2.0)?
        .mul(&verified.residual_norm)?
        .div(&residual_margin)?
        .add(&verified.orthogonality_defect.div(&one_minus_defect)?)?;
    let error = MpfrInterval::from_bounds(
        Float::with_val(context.precision(), -radius.upper()),
        radius.upper().clone(),
    )?;
    for column in 0..2 {
        for axis in 0..2 {
            y[column][axis] = MpfrInterval::from_bounds(
                verified.q[column][axis].clone(),
                verified.q[column][axis].clone(),
            )?
            .add(&error)?;
            p[column][axis] = MpfrInterval::from_bounds(
                verified.q[column][axis + 2].clone(),
                verified.q[column][axis + 2].clone(),
            )?
            .add(&error)?;
        }
    }
    exact(context, 0.5)?
        .mul(&determinant.ln()?)
        .map_err(Into::into)
}

struct VerifiedQr {
    q: Vec<Vec<Float>>,
    residual_norm: MpfrInterval,
    orthogonality_defect: MpfrInterval,
    singular_lower: MpfrInterval,
}

fn verified_midpoint_qr(
    context: MpfrContext,
    y: &Columns,
    p: &Columns,
) -> Result<VerifiedQr, MpfrSectorError> {
    let precision = context.precision();
    let mut a: Vec<Vec<Float>> = Vec::with_capacity(2);
    for column in 0..2 {
        let mut values = Vec::with_capacity(4);
        for entry in y[column].iter().chain(&p[column]) {
            values.push(entry.to_ball()?.center().clone());
        }
        a.push(values);
    }
    let mut q = a.clone();
    let mut r = vec![Float::with_val(precision, 0); 4];
    for column in 0..2 {
        for previous in 0..column {
            let mut coefficient = Float::with_val(precision, 0);
            for row in 0..4 {
                coefficient += Float::with_val(precision, &q[previous][row] * &q[column][row]);
            }
            r[2 * previous + column] = coefficient.clone();
            for row in 0..4 {
                let previous_entry = q[previous][row].clone();
                q[column][row] -= Float::with_val(precision, &coefficient * previous_entry);
            }
        }
        let mut square = Float::with_val(precision, 0);
        for row in 0..4 {
            square += Float::with_val(precision, &q[column][row] * &q[column][row]);
        }
        if square <= 0 {
            return Err(MpfrSectorError::Indeterminate(
                "the midpoint QR has a nonpositive column norm",
            ));
        }
        square.sqrt_mut();
        r[2 * column + column] = square.clone();
        for row in 0..4 {
            q[column][row] /= &square;
        }
    }
    let point = |value: &Float| {
        MpfrInterval::from_bounds(value.clone(), value.clone()).map_err(MpfrSectorError::from)
    };
    let mut residual_square = zero(context)?;
    for row in 0..4 {
        for column in 0..2 {
            let source = if row < 2 {
                &y[column][row]
            } else {
                &p[column][row - 2]
            };
            let mut reconstructed = zero(context)?;
            for inner in 0..2 {
                reconstructed = reconstructed
                    .add(&point(&q[inner][row])?.mul(&point(&r[2 * inner + column])?)?)?;
            }
            let residual = source.sub(&reconstructed)?;
            residual_square = residual_square.add(&residual.square()?)?;
            if !residual.lower().is_finite() || !residual.upper().is_finite() {
                return Err(MpfrSectorError::Indeterminate(
                    "the midpoint QR residual is not finite",
                ));
            }
        }
    }
    let residual_norm = residual_square.sqrt()?;
    let mut q_gram = [
        [zero(context)?, zero(context)?],
        [zero(context)?, zero(context)?],
    ];
    let mut defect_square = zero(context)?;
    for row in 0..2 {
        for column in 0..2 {
            let mut product = zero(context)?;
            for inner in 0..4 {
                product = product.add(&point(&q[row][inner])?.mul(&point(&q[column][inner])?)?)?;
            }
            q_gram[row][column] = product.clone();
            let target = exact(context, if row == column { 1.0 } else { 0.0 })?;
            let defect = product.sub(&target)?;
            defect_square = defect_square.add(&defect.square()?)?;
            if !defect.lower().is_finite() || !defect.upper().is_finite() {
                return Err(MpfrSectorError::Indeterminate(
                    "the midpoint QR orthogonality defect is not finite",
                ));
            }
        }
    }
    let orthogonality_defect = defect_square.sqrt()?;
    let r00 = point(&r[0])?;
    let r01 = point(&r[1])?;
    let r11 = point(&r[3])?;
    let r_gram = [
        [r00.square()?, r00.mul(&r01)?],
        [r00.mul(&r01)?, r01.square()?.add(&r11.square()?)?],
    ];
    let q_lambda = symmetric_min_eigenvalue(context, &q_gram)?;
    let r_lambda = symmetric_min_eigenvalue(context, &r_gram)?;
    if !strictly_positive(&q_lambda) || !strictly_positive(&r_lambda) {
        return Err(MpfrSectorError::Indeterminate(
            "the midpoint QR Gram check requires strictly positive eigenvalues and returns indeterminate",
        ));
    }
    let verified_singular = q_lambda.sqrt()?.mul(&r_lambda.sqrt()?)?;
    Ok(VerifiedQr {
        q,
        residual_norm,
        orthogonality_defect,
        singular_lower: verified_singular,
    })
}

fn symmetric_min_eigenvalue(
    context: MpfrContext,
    matrix: &[[MpfrInterval; 2]; 2],
) -> Result<MpfrInterval, MpfrSectorError> {
    let two = exact(context, 2.0)?;
    let four = exact(context, 4.0)?;
    let trace = matrix[0][0].add(&matrix[1][1])?;
    let diagonal_difference = matrix[0][0].sub(&matrix[1][1])?;
    let discriminant = diagonal_difference
        .square()?
        .add(&four.mul(&matrix[0][1].square()?)?)?
        .sqrt()?;
    trace.sub(&discriminant)?.div(&two).map_err(Into::into)
}

fn identity(context: MpfrContext, diagonal: f64) -> Result<Columns, MpfrSectorError> {
    Ok([
        [exact(context, diagonal)?, zero(context)?],
        [zero(context)?, exact(context, diagonal)?],
    ])
}

fn zeros(context: MpfrContext) -> Result<Columns, MpfrSectorError> {
    Ok([
        [zero(context)?, zero(context)?],
        [zero(context)?, zero(context)?],
    ])
}

impl<H> Driver<'_, H>
where
    H: FnMut(&MpfrInterval, &Vector) -> Result<Vector, MpfrSectorError>,
{
    fn curvature(
        &mut self,
        tau: &MpfrInterval,
        columns: &Columns,
    ) -> Result<Columns, MpfrSectorError> {
        let first = (self.hvp)(tau, &columns[0])?;
        let second = (self.hvp)(tau, &columns[1])?;
        self.products = self
            .products
            .checked_add(2)
            .ok_or(MpfrSectorError::Indeterminate("HVP count overflow"))?;
        Ok([first, second])
    }

    fn run(
        &mut self,
        start: &MpfrInterval,
        h: &MpfrInterval,
        steps: usize,
        y0: Columns,
        p0: Columns,
        dirichlet: bool,
    ) -> Result<Frame, MpfrSectorError> {
        if steps == 0 {
            return Err(MpfrSectorError::Shape(
                "each matching leg needs at least one panel",
            ));
        }
        let f0 = if dirichlet {
            zeros(self.context)?
        } else {
            self.curvature(start, &y0)?
        };
        let half = exact(self.context, 0.5)?;
        let h2 = h.square()?;
        let mut previous = y0.clone();
        let mut current = y0;
        for column in 0..2 {
            for axis in 0..2 {
                current[column][axis] = current[column][axis]
                    .add(&h.mul(&p0[column][axis])?)?
                    .add(&half.mul(&h2)?.mul(&f0[column][axis])?)?;
            }
        }
        let mut log_scale = orthonormalise(self.context, &mut previous, &mut current)?;
        let two = exact(self.context, 2.0)?;
        let mut following = zeros(self.context)?;
        for index in 1..=steps {
            let tau = start.add(&h.mul(&exact_usize(self.context, index)?)?)?;
            let force = self.curvature(&tau, &current)?;
            for column in 0..2 {
                for axis in 0..2 {
                    following[column][axis] = two
                        .mul(&current[column][axis])?
                        .sub(&previous[column][axis])?
                        .add(&h2.mul(&force[column][axis])?)?;
                }
            }
            if index != steps {
                previous = current;
                current = following;
                following = zeros(self.context)?;
                log_scale =
                    log_scale.add(&orthonormalise(self.context, &mut previous, &mut current)?)?;
            }
        }
        let two_h = two.mul(h)?;
        let mut derivative = zeros(self.context)?;
        for column in 0..2 {
            for axis in 0..2 {
                derivative[column][axis] = following[column][axis]
                    .sub(&previous[column][axis])?
                    .div(&two_h)?;
            }
        }
        log_scale = log_scale.add(&orthonormalise(
            self.context,
            &mut current,
            &mut derivative,
        )?)?;
        Ok(Frame {
            y: current,
            p: derivative,
            log_scale,
        })
    }

    fn sector(
        &mut self,
        panels: usize,
        anchor_panel: usize,
        kind: SectorKind,
        frozen_shift: Option<&[MpfrInterval]>,
    ) -> Result<SectorValue, MpfrSectorError> {
        let half = exact(self.context, 0.5)?.mul(&self.beta)?;
        let h = half.div(&exact_usize(self.context, panels)?)?;
        let dirichlet = kind == SectorKind::Dirichlet;
        let (left_y, left_p, right_y, right_p) = if dirichlet {
            (
                zeros(self.context)?,
                identity(self.context, 1.0)?,
                zeros(self.context)?,
                identity(self.context, -1.0)?,
            )
        } else {
            (
                identity(self.context, 1.0)?,
                zeros(self.context)?,
                identity(self.context, 1.0)?,
                zeros(self.context)?,
            )
        };
        let forward = self.run(
            &zero(self.context)?,
            &h,
            anchor_panel,
            left_y,
            left_p,
            dirichlet,
        )?;
        let backward = self.run(
            &half,
            &h.neg()?,
            panels - anchor_panel,
            right_y,
            right_p,
            dirichlet,
        )?;
        let mut omega = vec![zero(self.context)?; 4];
        for row in 0..2 {
            for column in 0..2 {
                omega[2 * row + column] = dot(self.context, &forward.y[row], &backward.p[column])?
                    .sub(&dot(self.context, &forward.p[row], &backward.y[column])?)?;
            }
        }
        let modes = if dirichlet {
            self.dirichlet
        } else {
            self.neumann
        };
        let left_anchor = frame_coordinates(self.context, &forward, modes)?;
        let right_anchor = frame_coordinates(self.context, &backward, modes)?;
        let kink_left = normalized_frame_coordinates(self.context, &forward, self.dirichlet)?;
        let kink_right = normalized_frame_coordinates(self.context, &backward, self.dirichlet)?;
        let lattice_shift = if let Some(shift) = frozen_shift {
            let rank = self.dirichlet.count;
            if shift.len() != rank * rank {
                return Err(MpfrSectorError::Shape(
                    "the frozen Neumann lattice correction has the wrong shape",
                ));
            }
            // The entire Dirichlet lattice matrix is reused.  Only its two
            // coordinate maps change with the Neumann frame; no entry is
            // recomputed from the Neumann Wronskian.
            for row in 0..2 {
                for column in 0..2 {
                    let mut correction = zero(self.context)?;
                    for i in 0..rank {
                        for j in 0..rank {
                            correction = correction.add(
                                &kink_left[i][row]
                                    .mul(&shift[i * rank + j])?
                                    .mul(&kink_right[j][column])?,
                            )?;
                        }
                    }
                    omega[2 * row + column] = omega[2 * row + column].sub(&correction)?;
                }
            }
            Vec::new()
        } else {
            let rank = self.dirichlet.count;
            let mut shift = vec![zero(self.context)?; rank * rank];
            for i in 0..rank {
                for j in 0..rank {
                    for row in 0..2 {
                        for column in 0..2 {
                            shift[i * rank + j] = shift[i * rank + j].add(
                                &kink_left[i][row]
                                    .mul(&omega[2 * row + column])?
                                    .mul(&kink_right[j][column])?,
                            )?;
                        }
                    }
                }
            }
            shift
        };
        let border = bordered(
            self.context,
            &omega,
            &left_anchor,
            &right_anchor,
            modes.count,
        )?;
        let order = 2 + modes.count;
        let border_log = log_abs_det(self.context, &border, order, kind, panels)?;
        let norm_log = log_abs_det(self.context, &modes.norm, modes.count, kind, panels)?;
        let gram = anchor_gram(self.context, modes)?;
        let gram_log = log_abs_det(self.context, &gram, modes.count, kind, panels)?;
        let left_volume = frame_volume_log(self.context, &left_anchor, kind, panels)?;
        let right_volume = frame_volume_log(self.context, &right_anchor, kind, panels)?;
        Ok(SectorValue {
            log_det: forward
                .log_scale
                .add(&backward.log_scale)?
                .add(&border_log)?
                .add(&norm_log)?
                .sub(&gram_log)?
                .sub(&left_volume)?
                .sub(&right_volume)?,
            lattice_shift,
        })
    }
}

fn frame_coordinates(
    context: MpfrContext,
    frame: &Frame,
    modes: &MpfrSectorModes,
) -> Result<Vec<Vector>, MpfrSectorError> {
    let mut coordinates = Vec::with_capacity(modes.count);
    for mode in 0..modes.count {
        let mut column = [zero(context)?, zero(context)?];
        for (frame_column, entry) in column.iter_mut().enumerate() {
            for axis in 0..2 {
                *entry = entry
                    .add(
                        &frame.y[frame_column][axis]
                            .mul(&modes.value[axis * modes.count + mode])?,
                    )?
                    .add(
                        &frame.p[frame_column][axis]
                            .mul(&modes.derivative[axis * modes.count + mode])?,
                    )?;
            }
        }
        coordinates.push(column);
    }
    Ok(coordinates)
}

fn normalized_frame_coordinates(
    context: MpfrContext,
    frame: &Frame,
    modes: &MpfrSectorModes,
) -> Result<Vec<Vector>, MpfrSectorError> {
    let mut columns = frame_coordinates(context, frame, modes)?;
    for column in 0..columns.len() {
        for _ in 0..2 {
            for previous in 0..column {
                let coefficient = dot(context, &columns[previous], &columns[column])?;
                for axis in 0..2 {
                    columns[column][axis] =
                        columns[column][axis].sub(&coefficient.mul(&columns[previous][axis])?)?;
                }
            }
        }
        let empty = [zero(context)?, zero(context)?];
        let length = norm(context, &columns[column], &empty)?;
        for axis in 0..2 {
            columns[column][axis] = columns[column][axis].div(&length)?;
        }
    }
    Ok(columns)
}

fn anchor_gram(
    context: MpfrContext,
    modes: &MpfrSectorModes,
) -> Result<Vec<MpfrInterval>, MpfrSectorError> {
    let mut gram = vec![zero(context)?; modes.count * modes.count];
    for row in 0..modes.count {
        for column in 0..modes.count {
            for axis in 0..2 {
                gram[row * modes.count + column] = gram[row * modes.count + column]
                    .add(
                        &modes.value[axis * modes.count + row]
                            .mul(&modes.value[axis * modes.count + column])?,
                    )?
                    .add(
                        &modes.derivative[axis * modes.count + row]
                            .mul(&modes.derivative[axis * modes.count + column])?,
                    )?;
            }
        }
    }
    Ok(gram)
}

fn frame_volume_log(
    context: MpfrContext,
    columns: &[Vector],
    kind: SectorKind,
    panels: usize,
) -> Result<MpfrInterval, MpfrSectorError> {
    let rank = columns.len();
    if rank == 0 {
        return zero(context);
    }
    let mut gram = vec![zero(context)?; rank * rank];
    for row in 0..rank {
        for column in 0..rank {
            gram[row * rank + column] = dot(context, &columns[row], &columns[column])?;
        }
    }
    let log_det = log_abs_det(context, &gram, rank, kind, panels)?;
    Ok(exact(context, 0.5)?.mul(&log_det)?)
}

fn bordered(
    context: MpfrContext,
    omega: &[MpfrInterval],
    left: &[Vector],
    right: &[Vector],
    rank: usize,
) -> Result<Vec<MpfrInterval>, MpfrSectorError> {
    let order = 2 + rank;
    let mut matrix = vec![zero(context)?; order * order];
    for row in 0..2 {
        for column in 0..2 {
            matrix[row * order + column] = omega[2 * row + column].clone();
        }
    }
    for mode in 0..rank {
        for axis in 0..2 {
            matrix[axis * order + 2 + mode] = left[mode][axis].clone();
            matrix[(2 + mode) * order + axis] = right[mode][axis].clone();
        }
    }
    Ok(matrix)
}

fn log_abs_det(
    context: MpfrContext,
    matrix: &[MpfrInterval],
    order: usize,
    sector: SectorKind,
    panels: usize,
) -> Result<MpfrInterval, MpfrSectorError> {
    if order == 0 {
        return zero(context);
    }
    if matrix.len() != order * order {
        return Err(MpfrSectorError::Shape(
            "determinant matrix has the wrong shape",
        ));
    }
    let determinant = match order {
        1 => matrix[0].clone(),
        2 => matrix[0]
            .mul(&matrix[3])?
            .sub(&matrix[1].mul(&matrix[2])?)?,
        3 => {
            let positive = matrix[0]
                .mul(&matrix[4])?
                .mul(&matrix[8])?
                .add(&matrix[1].mul(&matrix[5])?.mul(&matrix[6])?)?
                .add(&matrix[2].mul(&matrix[3])?.mul(&matrix[7])?)?;
            let negative = matrix[2]
                .mul(&matrix[4])?
                .mul(&matrix[6])?
                .add(&matrix[1].mul(&matrix[3])?.mul(&matrix[8])?)?
                .add(&matrix[0].mul(&matrix[5])?.mul(&matrix[7])?)?;
            positive.sub(&negative)?
        }
        _ => {
            let mut upper = matrix.to_vec();
            let mut determinant = one(context)?;
            for column in 0..order {
                let pivot = (column..order)
                    .find(|row| excludes_zero(&upper[row * order + column]))
                    .ok_or(MpfrSectorError::ConjugatePoint { sector, panels })?;
                if pivot != column {
                    for entry in 0..order {
                        upper.swap(column * order + entry, pivot * order + entry);
                    }
                    determinant = determinant.neg()?;
                }
                let diagonal = upper[column * order + column].clone();
                determinant = determinant.mul(&diagonal)?;
                for row in (column + 1)..order {
                    let factor = upper[row * order + column].div(&diagonal)?;
                    for entry in (column + 1)..order {
                        upper[row * order + entry] = upper[row * order + entry]
                            .sub(&factor.mul(&upper[column * order + entry])?)?;
                    }
                }
            }
            determinant
        }
    };
    if !excludes_zero(&determinant) {
        return Err(MpfrSectorError::DeterminantContainsZero {
            sector,
            panels,
            lower: determinant.lower().to_f64_round(Round::Down),
            upper: determinant.upper().to_f64_round(Round::Up),
        });
    }
    Ok(determinant.abs()?.ln()?)
}

fn neville_weights(
    context: MpfrContext,
    panels: &[usize],
) -> Result<Vec<MpfrInterval>, MpfrSectorError> {
    let mut nodes = Vec::with_capacity(panels.len());
    for &count in panels {
        let denominator = exact_usize(context, count)?.square()?;
        nodes.push(one(context)?.div(&denominator)?);
    }
    let mut weights = Vec::with_capacity(nodes.len());
    for row in 0..nodes.len() {
        let mut weight = one(context)?;
        for column in 0..nodes.len() {
            if row != column {
                weight =
                    weight.mul(&nodes[column].neg()?.div(&nodes[row].sub(&nodes[column])?)?)?;
            }
        }
        weights.push(weight);
    }
    Ok(weights)
}

fn final_ball(interval: &MpfrInterval) -> Result<(f64, Float, Float, f64), MpfrSectorError> {
    let ball = interval.to_ball()?;
    let midpoint = ball.center().clone();
    let intrinsic_radius = ball.radius().clone();
    let center = ball.center().to_f64_round(Round::Nearest);
    let mut projection_radius = ball.radius().to_f64_round(Round::Up);
    let left = Float::with_val(interval.precision(), center);
    let (left_distance, _) =
        Float::with_val_round(interval.precision(), &left - interval.lower(), Round::Up);
    let (right_distance, _) =
        Float::with_val_round(interval.precision(), interval.upper() - &left, Round::Up);
    projection_radius = projection_radius
        .max(left_distance.to_f64_round(Round::Up))
        .max(right_distance.to_f64_round(Round::Up));
    Ok((center, midpoint, intrinsic_radius, projection_radius))
}

/// Evaluate all requested CoupledWell sector grids and their complete
/// interval Neville extrapolant.
pub fn coupled_well_sector_ratio<H>(
    problem: CoupledWellSectorProblem<'_, H>,
) -> Result<MpfrSectorResult, MpfrSectorError>
where
    H: FnMut(&MpfrInterval, &Vector) -> Result<Vector, MpfrSectorError>,
{
    let CoupledWellSectorProblem {
        context,
        beta,
        panel_levels,
        anchor_panels,
        dirichlet,
        neumann,
        removed_modes,
        hvp,
    } = problem;
    if context.precision() < MIN_PRECISION {
        return Err(MpfrSectorError::Interval(MpfrChebError::Precision {
            bits: context.precision(),
            required: MIN_PRECISION,
        }));
    }
    validate_interval(&beta, context)?;
    if !strictly_positive(&beta) {
        return Err(MpfrSectorError::Indeterminate(
            "the complete beta interval must be positive",
        ));
    }
    validate_modes(&dirichlet, context)?;
    validate_modes(&neumann, context)?;
    if panel_levels.is_empty() {
        return Err(MpfrSectorError::Shape(
            "Neville extrapolation needs at least one finite-grid level",
        ));
    }
    if panel_levels.iter().any(|panels| *panels < 2)
        || panel_levels.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(MpfrSectorError::Shape(
            "panel levels must be strictly increasing and at least two",
        ));
    }
    if anchor_panels.len() != panel_levels.len()
        || anchor_panels
            .iter()
            .zip(panel_levels)
            .any(|(anchor, panels)| *anchor == 0 || *anchor >= *panels)
    {
        return Err(MpfrSectorError::Shape(
            "every retained level needs one interior matching panel",
        ));
    }
    let weights = neville_weights(context, panel_levels)?;
    let mut driver = Driver {
        context,
        beta: beta.clone(),
        dirichlet: &dirichlet,
        neumann: &neumann,
        hvp,
        products: 0,
    };
    let mut extrapolated = zero(context)?;
    for ((&panels, &anchor_panel), weight) in panel_levels.iter().zip(anchor_panels).zip(&weights) {
        let d = driver.sector(panels, anchor_panel, SectorKind::Dirichlet, None)?;
        let frozen_shift = d
            .lattice_shift
            .iter()
            .map(|entry| {
                let center = entry.to_ball()?.center().clone();
                MpfrInterval::from_bounds(center.clone(), center).map_err(MpfrSectorError::from)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let n = driver.sector(
            panels,
            anchor_panel,
            SectorKind::Neumann,
            Some(&frozen_shift),
        )?;
        let level = d.log_det.add(&n.log_det)?;
        extrapolated = extrapolated.add(&weight.mul(&level)?)?;
    }
    let log_four = exact(context, 4.0)?.ln()?;
    let dimension_term = exact(context, 2.0)?.mul(&log_four)?;
    let central = exact(context, -0.5)?
        .mul(&dimension_term.add(&extrapolated)?)?
        .add(&exact_usize(context, removed_modes)?.mul(&beta.ln()?)?)?;
    let (log_det, midpoint, radius, binary64_projection_radius) = final_ball(&central)?;
    Ok(MpfrSectorResult {
        log_det,
        midpoint,
        radius,
        binary64_projection_radius,
        products: driver.products,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> MpfrContext {
        MpfrContext::new(MIN_PRECISION).expect("MPFR context")
    }

    #[test]
    fn neville_retains_every_level_and_uses_absolute_weights() {
        let context = context();
        let weights = neville_weights(context, &[4, 8, 12]).expect("weights");
        assert_eq!(weights.len(), 3);
        let sum = weights
            .iter()
            .try_fold(zero(context).expect("zero"), |sum, weight| sum.add(weight))
            .expect("weight sum");
        assert!(sum.contains_f64(1.0));
        assert!(weights.iter().all(|weight| {
            let absolute = weight.abs().expect("absolute weight");
            absolute.lower() >= &0
        }));
        let two_level = neville_weights(context, &[4, 8]).expect("two-level weights");
        let one_third = one(context)
            .expect("one")
            .div(&exact(context, 3.0).expect("three"))
            .expect("one third");
        let four_thirds = exact(context, 4.0)
            .expect("four")
            .div(&exact(context, 3.0).expect("three"))
            .expect("four thirds");
        let first = two_level[0].abs().expect("first weight");
        let second = two_level[1].abs().expect("second weight");
        assert!(first.lower() <= one_third.lower() && first.upper() >= one_third.upper());
        assert!(second.lower() <= four_thirds.lower() && second.upper() >= four_thirds.upper());
    }

    #[test]
    fn determinant_refuses_an_indeterminate_conjugate_point() {
        let context = context();
        let zero = zero(context).expect("zero");
        let one = one(context).expect("one");
        let matrix = [one.clone(), zero.clone(), zero.clone(), zero];
        let error = log_abs_det(context, &matrix, 2, SectorKind::Dirichlet, 8)
            .expect_err("singular determinant");
        assert_eq!(
            error,
            MpfrSectorError::DeterminantContainsZero {
                sector: SectorKind::Dirichlet,
                panels: 8,
                lower: 0.0,
                upper: 0.0,
            }
        );
    }

    #[test]
    fn verified_midpoint_qr_refuses_a_collapsed_column() {
        let context = context();
        let mut y = zeros(context).expect("zeros");
        let mut p = zeros(context).expect("zeros");
        let error = orthonormalise(context, &mut y, &mut p).expect_err("collapsed QR column");
        assert_eq!(
            error,
            MpfrSectorError::Indeterminate("the midpoint QR has a nonpositive column norm")
        );
    }

    /// Dirichlet jet of `sin(pi tau / T)` at `tau* = 0.4` with supplied norm
    /// `0.8`. The anchor Gram and the propagated frame column lengths differ,
    /// and the interval has to enclose the findings ratio.
    #[test]
    fn unnormalized_dirichlet_jet_encloses_the_findings_ratio() {
        let result = sine_jet_ratio(160, 0);
        let findings = -1.8547143678637523e-2_f64;
        let previous_midpoint = -1.8300842399785498e-2_f64;
        assert!(
            (result.log_det - findings).abs() < 1.0e-12,
            "log_det {} sits {} away from the findings ratio",
            result.log_det,
            (result.log_det - findings).abs()
        );
        assert!(
            (result.log_det - previous_midpoint).abs() > 1.0e-4,
            "log_det {} still matches the unnormalized midpoint",
            result.log_det
        );
        let mpfr_radius = result.radius.to_f64();
        assert!(
            mpfr_radius < 1.0e-30 && result.binary64_projection_radius < 1.0e-15,
            "mpfr radius {mpfr_radius} projection radius {}",
            result.binary64_projection_radius
        );
    }

    /// At 53 bits, `removed_modes = 2^53 + 1` needs a two-sided enclosure.
    /// The 53-bit ball contains the 160-bit value, where that integer is exact.
    #[test]
    fn removed_mode_past_the_significand_stays_inside_the_ball() {
        let removed = (1_usize << 53) + 1;
        let narrow = sine_jet_ratio(53, removed);
        let wide = sine_jet_ratio(160, removed);
        let wide_mid = Float::with_val(160, &wide.midpoint);
        let low = Float::with_val(160, &narrow.midpoint - &narrow.radius);
        let high = Float::with_val(160, &narrow.midpoint + &narrow.radius);
        assert!(
            low <= wide_mid && wide_mid <= high,
            "53-bit ball [{low}, {high}] excludes the 160-bit value {wide_mid}"
        );
        let floor = Float::with_val(160, 7_885_521_358_643_085_u64);
        let ceil = Float::with_val(160, 7_885_521_358_643_086_u64);
        assert!(wide_mid > floor && wide_mid < ceil);
    }

    fn sine_jet_ratio(bits: u32, removed_modes: usize) -> MpfrSectorResult {
        let context = MpfrContext::new(bits).expect("context");
        let period = 1.2_f64;
        let tau_star = 0.4_f64;
        let angle = std::f64::consts::PI * tau_star / period;
        let mode_value = angle.sin();
        let mode_derivative = (std::f64::consts::PI / period) * angle.cos();
        let point = |value: f64| exact(context, value).expect("exact jet entry");
        let dirichlet = MpfrSectorModes {
            value: vec![point(mode_value), point(0.0)],
            derivative: vec![point(mode_derivative), point(0.0)],
            norm: vec![point(0.8)],
            count: 1,
        };
        let neumann = MpfrSectorModes {
            value: Vec::new(),
            derivative: Vec::new(),
            norm: Vec::new(),
            count: 0,
        };
        let curvature = -(std::f64::consts::PI / period).powi(2);
        let mut hvp = move |_tau: &MpfrInterval, direction: &Vector| {
            Ok([
                direction[0].mul(&exact(context, curvature)?)?,
                direction[1].mul(&exact(context, 1.7)?)?,
            ])
        };
        coupled_well_sector_ratio(CoupledWellSectorProblem {
            context,
            beta: exact(context, 2.4).expect("beta"),
            panel_levels: &[6],
            anchor_panels: &[2],
            dirichlet,
            neumann,
            removed_modes,
            hvp: &mut hvp,
        })
        .expect("sector ratio")
    }

    /// 24-bit frame with a positive orthogonality defect. The entry radius
    /// clears the Wedin term by half the polar-factor upper bound, and the
    /// polar factor of the midpoint factor lies inside the widened columns.
    #[test]
    fn polar_factor_stays_inside_the_widened_frame() {
        let (inside, above_wedin, half, wedin, distance) = polar_gap(24, 10).expect("24 bit frame");
        assert!(
            above_wedin,
            "entry radius {half} fails to clear the Wedin-plus-polar threshold {wedin}"
        );
        assert!(
            inside,
            "polar factor sits {distance} from the midpoint factor, past the radius {half}"
        );
    }

    fn polar_gap(
        bits: u32,
        shift: u32,
    ) -> Result<(bool, bool, Float, Float, Float), MpfrSectorError> {
        let context = MpfrContext::new(bits)?;
        let eta = Float::with_val(64, Float::i_exp(1, -(shift as i32))).to_f64();
        let mut y = zeros(context)?;
        let mut p = zeros(context)?;
        y[0][0] = exact(context, 1.0)?;
        y[0][1] = exact(context, eta)?;
        y[1][0] = exact(context, 1.0)?;
        p[1][0] = exact(context, eta)?;
        let verified = verified_midpoint_qr(context, &y, &p)?;
        let margin = verified.singular_lower.sub(&verified.residual_norm)?;
        let wedin = exact(context, 2.0)?
            .mul(&verified.residual_norm)?
            .div(&margin)?;
        let polar = verified
            .orthogonality_defect
            .div(&one(context)?.sub(&verified.orthogonality_defect)?)?;
        orthonormalise(context, &mut y, &mut p)?;
        let wide = 128_u32;
        let mut columns = [wide_row(wide), wide_row(wide)];
        for column in 0..2 {
            for axis in 0..2 {
                columns[column][axis] = Float::with_val(wide, y[column][axis].to_ball()?.center());
                columns[column][axis + 2] =
                    Float::with_val(wide, p[column][axis].to_ball()?.center());
            }
        }
        let mut gram = [wide_pair(wide), wide_pair(wide)];
        for left in 0..2 {
            for right in 0..2 {
                let mut product = Float::with_val(wide, 0);
                for row in 0..4 {
                    product += &columns[left][row] * &columns[right][row];
                }
                gram[left][right] = product;
            }
        }
        let mut defect_square = Float::with_val(wide, 0);
        for row in 0..2 {
            for column in 0..2 {
                let target = if row == column { 1.0 } else { 0.0 };
                let defect = Float::with_val(wide, &gram[row][column] - target);
                defect_square += defect.square();
            }
        }
        let defect = defect_square.sqrt();
        let one = Float::with_val(wide, 1);
        if defect >= one {
            return Err(MpfrSectorError::Indeterminate(
                "the probe defect is outside the contractive range",
            ));
        }
        let inverse_root = gram_inverse_square_root(&gram, wide);
        let mut distance = Float::with_val(wide, 0);
        let mut inside = true;
        for column in 0..2 {
            for row in 0..4 {
                let mut factor = Float::with_val(wide, 0);
                for inner in 0..2 {
                    factor += &columns[inner][row] * &inverse_root[inner][column];
                }
                let gap = Float::with_val(wide, &factor - &columns[column][row]).abs();
                if gap > distance {
                    distance = gap;
                }
                let source = if row < 2 {
                    &y[column][row]
                } else {
                    &p[column][row - 2]
                };
                let low = Float::with_val(wide, source.lower());
                let high = Float::with_val(wide, source.upper());
                if factor < low || factor > high {
                    inside = false;
                }
            }
        }
        let half = {
            let low = Float::with_val(wide, y[0][0].lower());
            let high = Float::with_val(wide, y[0][0].upper());
            let span = Float::with_val(wide, &high - &low);
            Float::with_val(wide, &span / 2)
        };
        let wedin_end = Float::with_val(wide, wedin.upper());
        let polar_high = Float::with_val(wide, polar.upper());
        let lift = Float::with_val(wide, &polar_high / 2);
        let threshold = Float::with_val(wide, &wedin_end + &lift);
        let above_wedin = half > threshold;
        Ok((inside, above_wedin, half, threshold, distance))
    }

    fn wide_row(wide: u32) -> [Float; 4] {
        [
            Float::with_val(wide, 0),
            Float::with_val(wide, 0),
            Float::with_val(wide, 0),
            Float::with_val(wide, 0),
        ]
    }

    fn wide_pair(wide: u32) -> [Float; 2] {
        [Float::with_val(wide, 0), Float::with_val(wide, 0)]
    }

    fn gram_inverse_square_root(gram: &[[Float; 2]; 2], wide: u32) -> [[Float; 2]; 2] {
        let a = gram[0][0].clone();
        let b = gram[0][1].clone();
        let c = gram[1][1].clone();
        let trace = Float::with_val(wide, &a + &c);
        let difference = Float::with_val(wide, &a - &c);
        let cross = Float::with_val(wide, Float::with_val(wide, 4) * b.clone().square());
        let discriminant = Float::with_val(wide, difference.square() + &cross).sqrt();
        let larger_sum = Float::with_val(wide, &trace + &discriminant);
        let smaller_sum = Float::with_val(wide, &trace - &discriminant);
        let two = Float::with_val(wide, 2);
        let larger = Float::with_val(wide, &larger_sum / &two);
        let smaller = Float::with_val(wide, &smaller_sum / &two);
        let root_large = larger.clone().sqrt().recip();
        let root_small = smaller.clone().sqrt().recip();
        let gap = Float::with_val(wide, &larger - &smaller);
        if gap == 0 {
            return [
                [root_large.clone(), Float::with_val(wide, 0)],
                [Float::with_val(wide, 0), root_large],
            ];
        }
        let root_gap = Float::with_val(wide, &root_large - &root_small);
        let slope = Float::with_val(wide, &root_gap / &gap);
        let shift = Float::with_val(wide, &root_small - Float::with_val(wide, &slope * &smaller));
        let diagonal =
            |entry: &Float| Float::with_val(wide, Float::with_val(wide, &slope * entry) + &shift);
        [
            [diagonal(&a), Float::with_val(wide, &slope * &b)],
            [Float::with_val(wide, &slope * &b), diagonal(&c)],
        ]
    }
}

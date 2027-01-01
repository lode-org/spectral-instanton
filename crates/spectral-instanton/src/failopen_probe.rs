//! Counterexamples that used to come back as `Ok` with a non-finite value.

use crate::error::SiError;
use crate::factorized::{Factorization, FactorizationRefusal, FactorizedRing};
use crate::pes::{Pes, PesDeriv};

struct Flat {
    energy: f64,
}

impl Pes for Flat {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, _n_dof: usize, deriv: u8) -> PesDeriv {
        PesDeriv {
            energy: vec![self.energy; n_geom],
            gradient: if deriv >= 1 {
                Some(vec![f64::NAN; xs.len()])
            } else {
                None
            },
            hessian: None,
        }
    }
}

fn ring(beta: f64, positions: Vec<f64>) -> FactorizedRing {
    FactorizedRing {
        beads: 1,
        dof: 1,
        beta,
        masses: vec![1.0],
        positions,
        factorization: Factorization::Primitive,
    }
}

fn runtime_refusal(result: Result<impl std::fmt::Debug, SiError>) -> String {
    match result {
        Err(SiError::Runtime(message)) => message,
        other => panic!("expected SiError::Runtime, got {other:?}"),
    }
}

fn value_refusal(result: Result<impl std::fmt::Debug, SiError>) -> String {
    match result {
        Err(SiError::Value(message)) => message,
        other => panic!("expected SiError::Value, got {other:?}"),
    }
}

#[test]
fn counterexamples_refuse_a_non_finite_rate() {
    let (mild_raw, mild_slope) =
        crate::detprime::matsubara_raw(&[1.0], 2.0, 0).expect("mild Matsubara");
    assert_eq!(mild_raw.to_bits(), 0xbfeb_58c5_e041_c25e);
    assert_eq!(mild_slope.to_bits(), 0x3fe5_0231_499b_6b1d);
    let (stiff_raw, stiff_slope) =
        crate::detprime::matsubara_raw(&[1.0], 2000.0, 0).expect("stiff Matsubara");
    // The real value rounds to -1000 (`0xc08f400000000000`). This f64
    // evaluation of phi sits one ulp below that, and the pin records it.
    assert_eq!(stiff_raw.to_bits(), 0xc08f_4000_0000_0001);
    assert_eq!(stiff_slope.to_bits(), 0x407f_4000_0000_0000);
    let (wide_raw, wide_slope) =
        crate::detprime::matsubara_raw(&[f64::MAX], 2.0, 0).expect("widest eigenvalue");
    assert_eq!(wide_raw.to_bits(), 0xdfefffff_ffffffff);
    assert_eq!(wide_slope.to_bits(), 0x1fe0_0000_0000_0001);
    let (empty_raw, empty_slope) =
        crate::detprime::matsubara_raw(&[], 2.0, 0).expect("empty spectrum");
    assert_eq!(empty_raw.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(empty_slope.to_bits(), 0.0_f64.to_bits());

    assert_eq!(
        value_refusal(crate::detprime::matsubara_raw(&[1.0], f64::INFINITY, 0)),
        "the Matsubara period is not positive"
    );
    assert_eq!(
        value_refusal(crate::detprime::matsubara_raw(&[], 0.0, 0)),
        "the Matsubara period is not positive"
    );
    assert_eq!(
        runtime_refusal(crate::detprime::matsubara_raw(&[f64::INFINITY], 2.0, 0)),
        "the Matsubara ratio was not finite"
    );

    let penetration = crate::eckart_penetration(1.0, 1.0, 1.0, 2.0).expect("penetration");
    assert_eq!(penetration.to_bits(), 0x3fe1_c583_1add_62e4);
    let max_b = crate::eckart_penetration(1.0, 1.0, 1.0, f64::MAX).expect("large b");
    assert_eq!(max_b.to_bits(), 0xc076_2560_3d6c_cb3e);
    assert_eq!(
        runtime_refusal(crate::eckart_penetration(1.0, 1.0, 1.0, f64::INFINITY)),
        "the Eckart penetration correction was not finite"
    );

    for (label, b, action_bits, kinetic_bits, rate_bits) in [
        (
            "b = 1.5",
            1.5,
            0xbfe7_b204_23d1_d930_u64,
            0x4007_b204_23d1_d930,
            0x4001_9e63_7e6b_3882,
        ),
        (
            "b = 3",
            3.0,
            0xc017_b204_23d1_d930,
            0x4017_b204_23d1_d930,
            0x401e_edd9_8e7c_ddea,
        ),
        (
            "b = 1e10",
            1.0e10,
            0xc224_b054_4579_6553,
            0x4021_c583_1ad5_c0e4,
            0x4224_b054_457d_6b0a,
        ),
        (
            "b = 1e200",
            1.0e200,
            0xe997_3793_0e6a_8d35,
            0x4021_c583_1add_62e4,
            0x6997_3793_0e6a_8d35,
        ),
    ] {
        let (action, kinetic) = crate::gamma2::eckart_orbit(1.0, 1.0, 1.0, b).expect(label);
        assert_eq!(action.to_bits(), action_bits, "{label} action {action:?}");
        assert_eq!(
            kinetic.to_bits(),
            kinetic_bits,
            "{label} kinetic {kinetic:?}"
        );
        let rate = crate::gamma2::eckart_semiclassical(1.0, 1.0, 1.0, b).expect(label);
        assert_eq!(rate.to_bits(), rate_bits, "{label} rate {rate:?}");
    }
    for (label, b) in [("infinite b", f64::INFINITY), ("maximum b", f64::MAX)] {
        assert_eq!(
            runtime_refusal(crate::gamma2::eckart_orbit(1.0, 1.0, 1.0, b).map(|_| ())),
            "the Eckart orbit action was not finite",
            "{label}"
        );
        assert_eq!(
            runtime_refusal(crate::gamma2::eckart_semiclassical(1.0, 1.0, 1.0, b)),
            "the Eckart orbit action was not finite",
            "{label}"
        );
    }

    let mut flat = Flat { energy: 0.0 };
    let finite_action = ring(1.0, vec![0.0]).action(&mut flat, 0.0).expect("action");
    assert_eq!(finite_action.to_bits(), 0.0_f64.to_bits());
    flat.energy = 2.0;
    let scaled = ring(f64::MAX, vec![0.0])
        .action(&mut Flat { energy: 0.0 }, 0.0)
        .expect("cancelled potential");
    assert_eq!(scaled.to_bits(), 0.0_f64.to_bits());
    let trace =
        crate::harmonic_factorized_log_q(1.0, 1.0, 4, Factorization::Primitive).expect("trace");
    assert_eq!(trace.to_bits(), 0xbfa3_b962_9d5b_9a00);
    let extrapolated = crate::richardson_in_beads(1.0, 1.25, 2).expect("richardson");
    assert_eq!(extrapolated.to_bits(), 0x3ff5_5555_5555_5555);

    let mut nan_energy = Flat { energy: f64::NAN };
    let cases: [(&str, Result<f64, FactorizationRefusal>); 7] = [
        (
            "NaN energy",
            ring(1.0, vec![0.0]).action(&mut nan_energy, 0.0),
        ),
        (
            "overflowing period",
            ring(f64::MAX, vec![0.0]).action(&mut flat, 0.0),
        ),
        (
            "NaN coordinate",
            ring(1.0, vec![f64::NAN]).action(&mut flat, 0.0),
        ),
        (
            "NaN Richardson",
            crate::richardson_in_beads(f64::NAN, 1.0, 2),
        ),
        (
            "infinite Richardson",
            crate::richardson_in_beads(f64::INFINITY, 1.0, 2),
        ),
        (
            "zero period trace",
            crate::harmonic_factorized_log_q(1.0, 0.0, 4, Factorization::Primitive),
        ),
        (
            "zero frequency",
            crate::harmonic_factorized_log_q(0.0, 1.0, 4, Factorization::Primitive),
        ),
    ];
    for (label, result) in cases {
        match result {
            Err(err @ FactorizationRefusal::NonFinite) => {
                assert_eq!(
                    err.to_string(),
                    "a factorized value is not finite",
                    "{label}"
                );
            }
            other => panic!("{label}: {other:?}"),
        }
    }
    match ring(1.0, vec![0.0]).gradient(&mut flat) {
        Err(err @ FactorizationRefusal::NonFinite) => {
            assert_eq!(err.to_string(), "a factorized value is not finite");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_representable_eckart_group_survives_an_overflowing_product() {
    let pi = std::f64::consts::PI;
    let b = 2.0;
    let mass = 2.0_f64.powi(1023);
    let width = 2.0_f64.powi(-512);
    let height = 1.0;
    let correction = crate::eckart_penetration(mass, width, height, b).expect("penetration");
    assert_eq!(correction.to_bits(), (pi / 4.0).to_bits());
    let (action, kinetic) = crate::gamma2::eckart_orbit(mass, width, height, b).expect("orbit");
    assert_eq!(action.to_bits(), (-pi / 2.0).to_bits());
    assert_eq!(kinetic.to_bits(), pi.to_bits());
    let rate = crate::gamma2::eckart_semiclassical(mass, width, height, b).expect("semiclassical");
    let expected_rate = 0.5 * rgsafemath_core::ln_certified(2.0 * pi * kinetic) - action;
    assert_eq!(rate.to_bits(), expected_rate.to_bits());

    let mass = 2.0_f64.powi(400);
    let width = 2.0_f64.powi(600);
    let height = 2.0_f64.powi(-1000);
    let gamma = pi * 2.0_f64.powi(601).sqrt();
    let correction = crate::eckart_penetration(mass, width, height, b).expect("wide penetration");
    assert_eq!(correction.to_bits(), (pi * pi / (4.0 * gamma)).to_bits());
    let (action, kinetic) =
        crate::gamma2::eckart_orbit(mass, width, height, b).expect("wide orbit");
    assert_eq!(action.to_bits(), (-gamma / 2.0).to_bits());
    assert_eq!(kinetic.to_bits(), gamma.to_bits());
    let rate =
        crate::gamma2::eckart_semiclassical(mass, width, height, b).expect("wide semiclassical");
    let expected_rate = 0.5 * rgsafemath_core::ln_certified(2.0 * pi * kinetic) - action;
    assert_eq!(rate.to_bits(), expected_rate.to_bits());

    let zero = "the Eckart parameter is not positive";
    for (mass, width, height) in [
        (0.0, 1.0, 1.0),
        (f64::MIN_POSITIVE, f64::MIN_POSITIVE, f64::MIN_POSITIVE),
    ] {
        assert_eq!(
            runtime_refusal(crate::eckart_penetration(mass, width, height, b)),
            zero
        );
        assert_eq!(
            runtime_refusal(crate::gamma2::eckart_orbit(mass, width, height, b).map(|_| ())),
            zero
        );
        assert_eq!(
            runtime_refusal(crate::gamma2::eckart_semiclassical(mass, width, height, b)),
            zero
        );
    }
    let infinite = "the Eckart parameter is not finite";
    for (mass, width, height) in [(f64::INFINITY, 1.0, 1.0), (f64::MAX, f64::MAX, f64::MAX)] {
        assert_eq!(
            runtime_refusal(crate::eckart_penetration(mass, width, height, b)),
            infinite
        );
        assert_eq!(
            runtime_refusal(crate::gamma2::eckart_orbit(mass, width, height, b).map(|_| ())),
            infinite
        );
        assert_eq!(
            runtime_refusal(crate::gamma2::eckart_semiclassical(mass, width, height, b)),
            infinite
        );
    }
}

#[test]
fn an_exact_eckart_group_rounds_once() {
    let normal = "the Eckart parameter is not normal";
    let non_finite = "the Eckart parameter is not finite";
    let cases = [
        (
            f64::from_bits(0x67c7_e3bc_6aa9_cf26),
            f64::from_bits(0x0a65_2345_7d7a_f35a),
            f64::from_bits(0x6dee_2508_d9c6_691c),
            0x2ac3_a391_7d3c_ef6a,
        ),
        (
            f64::from_bits(0x5d60_fb24_fc70_8049),
            f64::from_bits(0x0f97_d9a6_bdfa_41f2),
            f64::from_bits(0x6348_e41d_e751_2a60),
            0x201d_597e_8d15_50d0,
        ),
    ];
    for (mass, width, height, group_bits) in cases {
        let direct = 2.0 * mass * width * width * height;
        assert_ne!(direct.to_bits(), group_bits);
        assert_eq!(
            reference_group_bits(mass, width, height),
            group_bits,
            "mass {:x} width {:x} height {:x}",
            mass.to_bits(),
            width.to_bits(),
            height.to_bits()
        );
        let group = f64::from_bits(group_bits);
        let gamma = std::f64::consts::PI * group.sqrt();
        let b = 2.0_f64;
        let correction = -0.5 * rgsafemath_core::ln_certified(b - 1.0)
            + std::f64::consts::PI * std::f64::consts::PI / (4.0 * gamma);
        let action = -0.5 * gamma;
        let kinetic = gamma;
        let rate =
            0.5 * rgsafemath_core::ln_certified(2.0 * std::f64::consts::PI * kinetic) - action;
        assert_eq!(
            crate::eckart_penetration(mass, width, height, b)
                .expect("penetration")
                .to_bits(),
            correction.to_bits()
        );
        let (got_action, got_kinetic) =
            crate::gamma2::eckart_orbit(mass, width, height, b).expect("orbit");
        assert_eq!(got_action.to_bits(), action.to_bits());
        assert_eq!(got_kinetic.to_bits(), kinetic.to_bits());
        assert_eq!(
            crate::gamma2::eckart_semiclassical(mass, width, height, b)
                .expect("rate")
                .to_bits(),
            rate.to_bits()
        );
    }

    let subnormal = [
        (f64::from_bits(1), 0.25, 14.0),
        (f64::from_bits(1), 0.25, 6.0),
        (1.0, 2.0_f64.powi(-600), 1.75 * 2.0_f64.powi(125)),
        (f64::from_bits(2), (1.0 + 2.0_f64.powi(-52)) / 2.0, 0.5),
        (
            1.75 * 2.0_f64.powi(-475),
            2.0_f64.powi(-400),
            2.0_f64.powi(200),
        ),
    ];
    for (mass, width, height) in subnormal {
        assert_eq!(
            runtime_refusal(crate::eckart_penetration(mass, width, height, 2.0)),
            normal
        );
        assert_eq!(
            runtime_refusal(crate::gamma2::eckart_orbit(mass, width, height, 2.0).map(|_| ())),
            normal
        );
        assert_eq!(
            runtime_refusal(crate::gamma2::eckart_semiclassical(
                mass, width, height, 2.0
            )),
            normal
        );
    }

    let mass = (1.0 + 2.0_f64.powi(-52)) * 2.0_f64.powi(-1022);
    let width = (2.0 - 2.0_f64.powi(-52)) * 2.0_f64.powi(1022);
    for (label, got) in [
        (
            "penetration",
            runtime_refusal(crate::eckart_penetration(mass, width, 0.5, 2.0)),
        ),
        (
            "orbit",
            runtime_refusal(crate::gamma2::eckart_orbit(mass, width, 0.5, 2.0).map(|_| ())),
        ),
        (
            "semiclassical",
            runtime_refusal(crate::gamma2::eckart_semiclassical(mass, width, 0.5, 2.0)),
        ),
    ] {
        assert_eq!(got, non_finite, "{label}");
    }
}

fn reference_group_bits(mass: f64, width: f64, height: f64) -> u64 {
    let mut bytes = vec![1u8];
    let mut exp = 0i32;
    for value in [2.0, mass, width.abs(), width.abs(), height] {
        let (sig, power) = reference_power(value);
        bytes = reference_mul(&bytes, sig);
        exp += power;
    }
    reference_round(&bytes, exp)
}

fn reference_power(value: f64) -> (u64, i32) {
    let bits = value.to_bits();
    let raw = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;
    if raw == 0 {
        (frac, -1074)
    } else {
        ((1u64 << 52) | frac, raw - 1023 - 52)
    }
}

fn reference_mul(bytes: &[u8], factor: u64) -> Vec<u8> {
    // Schoolbook product in bytes.
    let factor_bytes = factor.to_le_bytes();
    let mut acc = vec![0u32; bytes.len() + 8];
    for (index, &byte) in bytes.iter().enumerate() {
        for (place, &part) in factor_bytes.iter().enumerate() {
            acc[index + place] += u32::from(byte) * u32::from(part);
        }
    }
    let mut carry = 0u32;
    let mut out = Vec::with_capacity(acc.len());
    for cell in acc {
        let sum = cell + carry;
        out.push((sum & 0xff) as u8);
        carry = sum >> 8;
    }
    while carry != 0 {
        out.push((carry & 0xff) as u8);
        carry >>= 8;
    }
    while out.last() == Some(&0) && out.len() > 1 {
        out.pop();
    }
    out
}

fn reference_round(bytes: &[u8], exp: i32) -> u64 {
    let top = reference_top(bytes);
    let mut sig = 0u64;
    for offset in 0..53 {
        if reference_bit(bytes, top - 52 + offset) {
            sig |= 1u64 << offset;
        }
    }
    let round_bit = top >= 53 && reference_bit(bytes, top - 53);
    let sticky = top >= 53 && (0..top - 53).any(|bit| reference_bit(bytes, bit));
    if round_bit && (sticky || sig & 1 == 1) {
        sig += 1;
    }
    let mut unbiased = exp + top;
    if sig == 1 << 53 {
        sig >>= 1;
        unbiased += 1;
    }
    let frac = sig & ((1u64 << 52) - 1);
    let biased = (unbiased + 1023) as u64;
    (biased << 52) | frac
}

fn reference_top(bytes: &[u8]) -> i32 {
    for (index, byte) in bytes.iter().enumerate().rev() {
        if *byte != 0 {
            return index as i32 * 8 + 7 - byte.leading_zeros() as i32;
        }
    }
    0
}

fn reference_bit(bytes: &[u8], index: i32) -> bool {
    if index < 0 {
        return false;
    }
    let place = (index / 8) as usize;
    if place >= bytes.len() {
        return false;
    }
    ((bytes[place] >> (index % 8)) & 1) == 1
}

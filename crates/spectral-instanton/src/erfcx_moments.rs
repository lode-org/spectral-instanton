//! Jointly certified positive moments, scaled derivatives, adjacent ratios,
//! and asymptotic crossover gap of `erfcx(x)` for finite `x >= 0`.
//!
//! For `x >= 0` and `j = 0..=n` (`n <= 64`), defines:
//! - `M_j(x) = integral_0^inf t^j exp(-t^2 - 2 x t) dt`
//! - `F_j(x) = (-1)^j erfcx^(j)(x) = 2^(j + 1) M_j(x) / sqrt(pi)`
//! - `A_j(x) = sqrt(pi) x^(j + 1) F_j(x) / j!` (with `A_j(0) = 0`)
//! - `R_j(x) = F_(j + 1)(x) / F_j(x)` for `j < n`
//!
//! And for `x > 0`, the negative asymptotic crossover gap without cancellation:
//! - `erfcx(x) - 1 / (sqrt(pi) x) = erfcx'(x) / (2 x) = -F_1(x) / (2 x)`.
//!
//! Four certified routes are combined with automatic outward 113-bit escalation
//! whenever binary64 interval widths exceed `1e-12` relative (or 4 subnormal
//! ULPs near underflow):
//! 1. 256-panel ODE-residual certified Mobius rational fast path.
//! 2. Alternating Taylor derivative series around `x = 0` (`x <= 1`).
//! 3. Alternating Gamma-density asymptotic series for `A_j(x)` (`x > 1`).
//! 4. Log-convex backward continued fraction on scaled ratios `s_j = x M_(j+1) / M_j`.
//!
//! Existing fast value paths (`crate::soft_mode::erfcx` and
//! `crate::uniform_crossover`) are left unchanged.

use std::cmp::Ordering;

use rgsafemath_core::Interval;

use crate::outward::{add_up, div_down, div_up, mul_down, mul_up, sqrt_down, sqrt_up, sub_down};

/// Maximum supported derivative order for [`erfcx_moments_certified`].
pub const ERFCX_MOMENTS_MAX_ORDER: usize = 64;

const MAX_SERIES_TERMS: usize = 256;
const MAX_CF_DEPTH: usize = 262_144;
const DP_TOL: f64 = f64::from_bits((1023 - 44) << 52);
const ACCEPT_REL_TOL: f64 = 1.0e-12;
const INV_SQRT_PI_DP: Interval = Interval {
    lo: f64::from_bits(0x3fe2_0dd7_5042_9b6d),
    hi: f64::from_bits(0x3fe2_0dd7_5042_9b6e),
};

#[inline(always)]
fn add_down(a: f64, b: f64) -> f64 {
    sub_down(a, -b)
}

#[inline(always)]
fn sub_up(a: f64, b: f64) -> f64 {
    add_up(a, -b)
}

// High words and exact-rational norm/tail/derivative bounds of ERFCX_P, ERFCX_Q,
// SLOPE_P, SLOPE_Q matching rgsafemath's minimax tables.
const P0_BITS: [u64; 12] = [
    0x3ff1_2f21_ddd9_f5e2,
    0xbfd4_d78e_7808_ec33,
    0x3ff0_1ad7_8cac_ad4e,
    0xbfd0_e2cf_836b_20f0,
    0x3fd7_92c8_102b_62ea,
    0xbfb6_284f_dd90_0327,
    0x3faf_d2ba_61b3_b644,
    0xbf89_2753_5dff_befd,
    0x3f71_ba2a_9b38_742a,
    0xbf43_b729_3867_811b,
    0x3f15_520e_3cec_3c8a,
    0xbed2_7584_c0dd_9f43,
];
const P0_SUM: f64 = f64::from_bits(0x4009_a29b_ad36_c2f2);
const P0_LOW: f64 = f64::from_bits(0x3cab_00a8_d0e3_2719);
const P0_DER: f64 = f64::from_bits(0x4016_250f_f65a_7410);

const Q0_BITS: [u64; 12] = [
    0x3ff0_0000_0000_0000,
    0x3fe0_9e27_0617_78f4,
    0x3fea_12a8_3ed5_8f60,
    0x3fdb_678d_9a2e_efdc,
    0x3fd2_514d_fd5b_c5e3,
    0x3fbf_4a20_c346_e6a0,
    0x3fa8_bcff_9d51_fdc8,
    0x3f8d_59fc_b252_5157,
    0x3f6b_e0a4_b166_c76f,
    0x3f43_095f_2196_a818,
    0x3f11_1800_94a5_9aa7,
    0x3ecd_fbc5_cb96_c8e3,
];
const Q0_SUM: f64 = f64::from_bits(0x4009_e63b_144a_636c);
const Q0_LOW: f64 = f64::from_bits(0x3ca1_b6d8_4412_597b);
const Q0_DER: f64 = f64::from_bits(0x4016_737f_01ce_390a);

const P1_BITS: [u64; 13] = [
    0x3fff_5184_16b7_479d,
    0xc005_4f4a_3143_52f4,
    0x400f_4278_9198_08f8,
    0xc00a_7efb_03e5_4268,
    0x4004_c7b8_8799_16e3,
    0xbff7_e9f7_2fb7_d6b2,
    0x3fe7_da8d_7101_b43e,
    0xbfd2_7413_7e51_b58b,
    0x3fb7_3d1d_f4c0_41c7,
    0xbf96_1c65_0234_2099,
    0x3f6e_a9b9_d591_5c14,
    0xbf3b_5e52_7f3b_04e1,
    0x3ef7_c067_cf95_a1ca,
];
const P1_SUM: f64 = f64::from_bits(0x4031_1541_9710_730e);
const P1_LOW: f64 = f64::from_bits(0x3cbb_6932_db9a_8e59);
const P1_DER: f64 = f64::from_bits(0x4046_dda4_3849_56d9);

const Q1_BITS: [u64; 13] = [
    0x3ff0_0000_0000_0000,
    0x3fc2_8a73_2bda_e0c0,
    0x3fea_af50_d5c8_6125,
    0x3fcf_03e5_1cdd_64b2,
    0x3fd2_d32c_9b0d_8f23,
    0x3fba_1883_7f8d_a9f1,
    0x3fac_aa99_f022_d0c3,
    0x3f91_99e6_dbf1_2031,
    0x3f76_1597_144f_1543,
    0x3f52_f63a_e324_44f8,
    0x3f2a_12e7_5694_a783,
    0x3ef6_6e68_3d28_ec49,
    0x3eb3_e1ce_f07c_08eb,
];
const Q1_SUM: f64 = f64::from_bits(0x4005_939f_539a_a5d6);
const Q1_LOW: f64 = f64::from_bits(0x3c8d_452c_807c_649a);
const Q1_DER: f64 = f64::from_bits(0x4012_f38f_d0d5_faf1);

// 256-panel ODE-residual certified relative model bounds for R0 and R1 on
// t = (x - 3) / (x + 3) in [-1, 1].
const E0_BITS: [u64; 256] = [
    0x3c64_e952_82cf_30d8,
    0x3c67_e66e_3791_4719,
    0x3c6b_c612_5488_9dd2,
    0x3c6f_ae63_140a_8b9f,
    0x3c71_2fe5_f6b7_5c94,
    0x3c71_e7c6_fc47_5965,
    0x3c73_1542_a788_391f,
    0x3c74_6bac_213f_1923,
    0x3c75_cfba_4b0d_60c2,
    0x3c77_1a7f_0c60_43b1,
    0x3c78_1e76_d416_45ea,
    0x3c78_a04f_ea59_c531,
    0x3c78_a04f_ea59_c531,
    0x3c78_a04f_ea59_c531,
    0x3c78_a04f_ea59_c531,
    0x3c78_a04f_ea59_c531,
    0x3c78_213a_9c23_2936,
    0x3c74_f444_7dbd_e33a,
    0x3c70_51b2_28cf_110f,
    0x3c70_51b2_28cf_110f,
    0x3c70_51b2_28cf_110f,
    0x3c70_51b2_28cf_110f,
    0x3c70_51b2_28cf_110f,
    0x3c70_51b2_28cf_110f,
    0x3c70_51b2_28cf_110f,
    0x3c70_51b2_28cf_110f,
    0x3c6f_4993_c67e_bb94,
    0x3c6b_7140_30b2_1f8e,
    0x3c65_fc3b_eabf_22a0,
    0x3c65_fc3b_eabf_22a0,
    0x3c65_fc3b_eabf_22a0,
    0x3c65_fc3b_eabf_22a0,
    0x3c65_fc3b_eabf_22a0,
    0x3c65_fc3b_eabf_22a0,
    0x3c65_fc3b_eabf_22a0,
    0x3c65_fc3b_eabf_22a0,
    0x3c65_fc3b_eabf_22a0,
    0x3c65_ba20_100b_c84f,
    0x3c64_2739_03c1_6801,
    0x3c61_6825_578f_b0e4,
    0x3c5d_ed1b_e597_025b,
    0x3c5d_ed1b_e597_025b,
    0x3c5d_ed1b_e597_025b,
    0x3c5d_ed1b_e597_025b,
    0x3c5d_ed1b_e597_025b,
    0x3c5d_ed1b_e597_025b,
    0x3c5d_ed1b_e597_025b,
    0x3c5d_ed1b_e597_025b,
    0x3c5d_ed1b_e597_025b,
    0x3c5d_ed1b_e597_025b,
    0x3c5d_51cf_2647_d7fc,
    0x3c5b_2e57_c7dc_f8b0,
    0x3c57_b9d3_a08e_2187,
    0x3c54_7b3e_de6b_f89a,
    0x3c54_7b3e_de6b_f89a,
    0x3c54_7b3e_de6b_f89a,
    0x3c54_7b3e_de6b_f89a,
    0x3c54_7b3e_de6b_f89a,
    0x3c54_7b3e_de6b_f89a,
    0x3c54_7b3e_de6b_f89a,
    0x3c54_7b3e_de6b_f89a,
    0x3c54_7b3e_de6b_f89a,
    0x3c54_7b3e_de6b_f89a,
    0x3c54_7b3e_de6b_f89a,
    0x3c53_efd8_7039_c12d,
    0x3c52_78e7_3325_bc16,
    0x3c50_3650_2915_cde7,
    0x3c4c_6d0f_2b4f_503d,
    0x3c4c_6d0f_2b4f_503d,
    0x3c4c_6d0f_2b4f_503d,
    0x3c4c_6d0f_2b4f_503d,
    0x3c4c_6d0f_2b4f_503d,
    0x3c4c_6d0f_2b4f_503d,
    0x3c4c_6d0f_2b4f_503d,
    0x3c4c_6d0f_2b4f_503d,
    0x3c4c_6d0f_2b4f_503d,
    0x3c4c_6d0f_2b4f_503d,
    0x3c4c_6d0f_2b4f_503d,
    0x3c4c_3e40_2c61_15e2,
    0x3c4a_f843_a876_71d4,
    0x3c48_8fea_8230_ce5e,
    0x3c45_2f06_61a5_9958,
    0x3c44_5cbb_c650_3830,
    0x3c44_5cbb_c650_3830,
    0x3c44_5cbb_c650_3830,
    0x3c44_5cbb_c650_3830,
    0x3c44_5cbb_c650_3830,
    0x3c44_5cbb_c650_3830,
    0x3c44_5cbb_c650_3830,
    0x3c44_5cbb_c650_3830,
    0x3c44_5cbb_c650_3830,
    0x3c44_5cbb_c650_3830,
    0x3c44_5cbb_c650_3830,
    0x3c44_3222_a3fb_86ed,
    0x3c43_4800_35d1_7ce5,
    0x3c41_93f3_3e1c_a585,
    0x3c3e_d3ec_09ce_8252,
    0x3c3e_d3ec_09ce_8252,
    0x3c3e_d3ec_09ce_8252,
    0x3c3e_d3ec_09ce_8252,
    0x3c3e_d3ec_09ce_8252,
    0x3c3e_d3ec_09ce_8252,
    0x3c3e_d3ec_09ce_8252,
    0x3c3e_d3ec_09ce_8252,
    0x3c3e_d3ec_09ce_8252,
    0x3c3e_d3ec_09ce_8252,
    0x3c3e_d3ec_09ce_8252,
    0x3c3e_d3ec_09ce_8252,
    0x3c3e_a01e_1eae_ac96,
    0x3c3d_7a78_3c66_d82b,
    0x3c3b_1f40_333d_f296,
    0x3c39_3dcf_0e76_fa71,
    0x3c39_3dcf_0e76_fa71,
    0x3c39_3dcf_0e76_fa71,
    0x3c39_3dcf_0e76_fa71,
    0x3c39_3dcf_0e76_fa71,
    0x3c39_3dcf_0e76_fa71,
    0x3c39_3dcf_0e76_fa71,
    0x3c39_3dcf_0e76_fa71,
    0x3c39_3dcf_0e76_fa71,
    0x3c39_3dcf_0e76_fa71,
    0x3c39_3dcf_0e76_fa71,
    0x3c39_3dcf_0e76_fa71,
    0x3c39_106a_b148_3009,
    0x3c38_6c4a_9dfc_69a7,
    0x3c36_c6ca_c387_8966,
    0x3c36_5895_8559_94a9,
    0x3c36_5895_8559_94a9,
    0x3c36_5895_8559_94a9,
    0x3c36_5895_8559_94a9,
    0x3c36_5895_8559_94a9,
    0x3c36_5895_8559_94a9,
    0x3c36_5895_8559_94a9,
    0x3c36_5895_8559_94a9,
    0x3c36_5895_8559_94a9,
    0x3c36_5895_8559_94a9,
    0x3c36_5895_8559_94a9,
    0x3c36_5895_8559_94a9,
    0x3c36_3f3b_01ec_ef24,
    0x3c35_e783_5eb9_10cf,
    0x3c35_09b5_0d87_ad91,
    0x3c35_09b5_0d87_ad91,
    0x3c35_09b5_0d87_ad91,
    0x3c35_09b5_0d87_ad91,
    0x3c35_09b5_0d87_ad91,
    0x3c35_09b5_0d87_ad91,
    0x3c35_09b5_0d87_ad91,
    0x3c35_09b5_0d87_ad91,
    0x3c35_09b5_0d87_ad91,
    0x3c35_09b5_0d87_ad91,
    0x3c35_09b5_0d87_ad91,
    0x3c35_09b5_0d87_ad91,
    0x3c35_09b5_0d87_ad91,
    0x3c35_09b5_0d87_ad91,
    0x3c34_c6ce_444f_bdbe,
    0x3c34_9645_a7ed_9c25,
    0x3c34_9645_a7ed_9c25,
    0x3c34_9645_a7ed_9c25,
    0x3c34_9645_a7ed_9c25,
    0x3c34_9645_a7ed_9c25,
    0x3c34_9645_a7ed_9c25,
    0x3c34_9645_a7ed_9c25,
    0x3c34_9645_a7ed_9c25,
    0x3c34_9645_a7ed_9c25,
    0x3c34_9645_a7ed_9c25,
    0x3c34_9645_a7ed_9c25,
    0x3c34_9645_a7ed_9c25,
    0x3c34_9645_a7ed_9c25,
    0x3c34_9645_a7ed_9c25,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7e7f_d67f_5642,
    0x3c34_7499_4ff2_5f85,
    0x3c34_7499_4ff2_5f85,
    0x3c34_7499_4ff2_5f85,
    0x3c34_7499_4ff2_5f85,
    0x3c34_7499_4ff2_5f85,
    0x3c34_7499_4ff2_5f85,
    0x3c34_7499_4ff2_5f85,
    0x3c34_7499_4ff2_5f85,
    0x3c34_7499_4ff2_5f85,
    0x3c34_7499_4ff2_5f85,
    0x3c34_7499_4ff2_5f85,
    0x3c34_43ed_b4f3_952e,
];

const E1_BITS: [u64; 256] = [
    0x3c47_0cf5_c7cc_4688,
    0x3c4d_3995_0778_f5e4,
    0x3c52_3d86_b9c7_0e1b,
    0x3c56_07a1_3340_5af4,
    0x3c59_2895_00a4_2a87,
    0x3c5c_92e5_9a90_c055,
    0x3c60_4437_0665_c70c,
    0x3c62_6c01_3d94_dad6,
    0x3c64_b1e0_e719_374b,
    0x3c66_f471_d536_a501,
    0x3c69_1fc5_7d1c_9d4c,
    0x3c6b_9594_c93e_9323,
    0x3c6e_563c_1950_5f7a,
    0x3c70_aa75_5f37_bb80,
    0x3c72_4785_2c30_4fca,
    0x3c73_febb_cc47_60e4,
    0x3c75_c96b_f3d9_da63,
    0x3c77_a285_1fb3_baef,
    0x3c76_45ba_056d_09b3,
    0x3c76_45ba_056d_09b3,
    0x3c76_45ba_056d_09b3,
    0x3c76_45ba_056d_09b3,
    0x3c76_45ba_056d_09b3,
    0x3c76_45ba_056d_09b3,
    0x3c75_da30_ab27_2dd7,
    0x3c75_1e52_9067_e768,
    0x3c74_716a_4ad8_3424,
    0x3c72_8540_7ff1_e621,
    0x3c6f_957c_b9f0_cf54,
    0x3c6f_957c_b9f0_cf54,
    0x3c6f_957c_b9f0_cf54,
    0x3c6f_957c_b9f0_cf54,
    0x3c6f_957c_b9f0_cf54,
    0x3c6f_957c_b9f0_cf54,
    0x3c6f_6b39_55d6_7d2f,
    0x3c6e_8e47_aa7e_653a,
    0x3c6e_0393_dbe4_4c7e,
    0x3c6d_c178_0130_f22c,
    0x3c6c_2e90_f4e6_91de,
    0x3c69_6f7d_48b4_dac2,
    0x3c66_fde5_e3f0_ab0b,
    0x3c66_fde5_e3f0_ab0b,
    0x3c66_fde5_e3f0_ab0b,
    0x3c66_fde5_e3f0_ab0b,
    0x3c66_fde5_e3f0_ab0b,
    0x3c66_fde5_e3f0_ab0b,
    0x3c66_d8f7_8fa2_fa66,
    0x3c66_3ac6_4c74_9b8f,
    0x3c65_d060_fd3a_3b68,
    0x3c65_d060_fd3a_3b68,
    0x3c65_82ba_9d92_a638,
    0x3c64_70fe_ee5d_3692,
    0x3c62_b6bc_dab5_cafe,
    0x3c61_1772_79a4_b688,
    0x3c61_1772_79a4_b688,
    0x3c61_1772_79a4_b688,
    0x3c61_1772_79a4_b688,
    0x3c61_1772_79a4_b688,
    0x3c61_1772_79a4_b688,
    0x3c61_07f9_4ba9_f269,
    0x3c60_a00c_eb9b_642b,
    0x3c60_2a2b_6838_a373,
    0x3c60_2a2b_6838_a373,
    0x3c60_2a2b_6838_a373,
    0x3c5f_c8f0_623f_0f79,
    0x3c5e_51ff_252b_0a62,
    0x3c5c_0f68_1b1b_1c32,
    0x3c5a_0f9f_87ac_f66a,
    0x3c5a_0f9f_87ac_f66a,
    0x3c5a_0f9f_87ac_f66a,
    0x3c5a_0f9f_87ac_f66a,
    0x3c5a_0f9f_87ac_f66a,
    0x3c5a_0f9f_87ac_f66a,
    0x3c5a_032a_798e_2625,
    0x3c59_72b1_1b8e_f5f8,
    0x3c58_87dc_e161_cef2,
    0x3c58_87dc_e161_cef2,
    0x3c58_87dc_e161_cef2,
    0x3c58_7075_61ea_b1c4,
    0x3c57_cd77_1ff5_5fbd,
    0x3c56_994a_8cd2_8e02,
    0x3c54_e8d8_7c8c_f37f,
    0x3c54_7fb3_2ee2_42eb,
    0x3c54_7fb3_2ee2_42eb,
    0x3c54_7fb3_2ee2_42eb,
    0x3c54_7fb3_2ee2_42eb,
    0x3c54_7fb3_2ee2_42eb,
    0x3c54_7fb3_2ee2_42eb,
    0x3c54_69fd_dd65_dcbf,
    0x3c53_e9de_380c_1724,
    0x3c53_2573_68ad_d5bb,
    0x3c53_2573_68ad_d5bb,
    0x3c53_2573_68ad_d5bb,
    0x3c53_1026_d783_7d1a,
    0x3c52_9b15_a06e_7816,
    0x3c51_c10f_2494_0c66,
    0x3c50_ac10_87f9_5a38,
    0x3c50_ac10_87f9_5a38,
    0x3c50_ac10_87f9_5a38,
    0x3c50_ac10_87f9_5a38,
    0x3c50_ac10_87f9_5a38,
    0x3c50_ac10_87f9_5a38,
    0x3c50_ac10_87f9_5a38,
    0x3c50_aa7c_6d80_ae8b,
    0x3c50_693b_2aa9_6d68,
    0x3c4f_a229_5ca5_089e,
    0x3c4e_f325_260a_b9cd,
    0x3c4e_f325_260a_b9cd,
    0x3c4e_d93e_307a_ceef,
    0x3c4e_466b_3f56_e4b9,
    0x3c4d_18cf_3ac2_71ef,
    0x3c4c_2816_a85e_f5dc,
    0x3c4c_2816_a85e_f5dc,
    0x3c4c_2816_a85e_f5dc,
    0x3c4c_2816_a85e_f5dc,
    0x3c4c_2816_a85e_f5dc,
    0x3c4c_2816_a85e_f5dc,
    0x3c4c_2816_a85e_f5dc,
    0x3c4c_2816_a85e_f5dc,
    0x3c4c_136f_6081_e54f,
    0x3c4b_900e_73f0_3935,
    0x3c4a_7d81_b638_3c88,
    0x3c4a_0f24_3383_5e83,
    0x3c49_f872_04eb_f94f,
    0x3c49_a661_fb46_161f,
    0x3c48_d3a2_0e0b_a5fe,
    0x3c48_9c87_6ef4_aba0,
    0x3c48_9c87_6ef4_aba0,
    0x3c48_9c87_6ef4_aba0,
    0x3c48_9c87_6ef4_aba0,
    0x3c48_9c87_6ef4_aba0,
    0x3c48_9c87_6ef4_aba0,
    0x3c48_9c87_6ef4_aba0,
    0x3c48_9c87_6ef4_aba0,
    0x3c48_9c87_6ef4_aba0,
    0x3c48_8021_ae2a_70c4,
    0x3c48_1c62_8ca7_5cf7,
    0x3c47_8f1d_4725_91b3,
    0x3c47_8270_056f_3ef0,
    0x3c47_5694_33d5_4fc6,
    0x3c46_e7ad_0b3c_9e27,
    0x3c46_e7ad_0b3c_9e27,
    0x3c46_e7ad_0b3c_9e27,
    0x3c46_e7ad_0b3c_9e27,
    0x3c46_e7ad_0b3c_9e27,
    0x3c46_e7ad_0b3c_9e27,
    0x3c46_e7ad_0b3c_9e27,
    0x3c46_e7ad_0b3c_9e27,
    0x3c46_e7ad_0b3c_9e27,
    0x3c46_e7ad_0b3c_9e27,
    0x3c46_e7ad_0b3c_9e27,
    0x3c46_e7ad_0b3c_9e27,
    0x3c46_e7ad_0b3c_9e27,
    0x3c46_e7ad_0b3c_9e27,
    0x3c46_c639_a6a0_a63e,
    0x3c46_adf5_586f_9571,
    0x3c46_adf5_586f_9571,
    0x3c46_adf5_586f_9571,
    0x3c46_adf5_586f_9571,
    0x3c46_adf5_586f_9571,
    0x3c46_adf5_586f_9571,
    0x3c46_adf5_586f_9571,
    0x3c46_adf5_586f_9571,
    0x3c46_adf5_586f_9571,
    0x3c46_adf5_586f_9571,
    0x3c46_adf5_586f_9571,
    0x3c46_adf5_586f_9571,
    0x3c46_adf5_586f_9571,
    0x3c46_adf5_586f_9571,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_a212_6fb8_7280,
    0x3c46_9d1f_2c71_f721,
    0x3c46_9d1f_2c71_f721,
    0x3c46_9d1f_2c71_f721,
    0x3c46_9d1f_2c71_f721,
    0x3c46_9d1f_2c71_f721,
    0x3c46_9d1f_2c71_f721,
    0x3c46_9d1f_2c71_f721,
    0x3c46_9d1f_2c71_f721,
    0x3c46_9d1f_2c71_f721,
    0x3c46_9d1f_2c71_f721,
    0x3c46_9d1f_2c71_f721,
    0x3c46_84c9_5ef2_91f5,
];

/// Route that certified an [`erfcx_moments_certified`] or [`erfcx_gap_certified`] result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum ErfcxMomentMethod {
    /// Binary64 alternating Taylor derivative series around `x = 0` (`x <= 1`).
    SmallX = 1,
    /// Binary64 alternating Gamma-density asymptotic series (`x > 1`).
    Asymptotic = 2,
    /// Binary64 log-convex backward continued fraction on scaled ratios (`x > 1`).
    ContinuedFraction = 3,
    /// Binary64 ODE-residual certified rational fast path + forward recurrence.
    Rational = 4,
    /// 113-bit outward alternating Taylor derivative series (`x <= 1`).
    SmallXQuad = 11,
    /// 113-bit outward alternating Gamma-density asymptotic series (`x > 1`).
    AsymptoticQuad = 12,
    /// 113-bit outward log-convex backward continued fraction (`x > 1`).
    ContinuedFractionQuad = 13,
}

/// Jointly certified moment profile returned by [`erfcx_moments_certified`].
#[derive(Clone, Debug, PartialEq)]
pub struct ErfcxMoments {
    /// Outward intervals for `F_j(x) = (-1)^j erfcx^(j)(x)`, `j = 0..=max_order`.
    pub moments: Vec<Interval>,
    /// Outward intervals for `A_j(x) = sqrt(pi) x^(j+1) F_j(x) / j!`, `j = 0..=max_order`.
    pub normalized: Vec<Interval>,
    /// Outward intervals for `F_(j+1)(x) / F_j(x)`, `j = 0..max_order`.
    pub ratios: Vec<Interval>,
    /// Certified analytical route that produced the enclosure.
    pub method: ErfcxMomentMethod,
    /// Series terms or continued-fraction depth used (`0` for rational or asymptotic).
    pub steps: u32,
}

/// Certified asymptotic gap `erfcx(x) - 1 / (sqrt(pi) x) < 0` returned by [`erfcx_gap_certified`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErfcxGap {
    /// Outward binary64 enclosure of `erfcx(x) - 1 / (sqrt(pi) x)`.
    pub interval: Interval,
    /// Certified analytical route that produced the enclosure.
    pub method: ErfcxMomentMethod,
    /// Series terms or continued-fraction depth used.
    pub steps: u32,
}

// ============================================================================
// Self-contained exact directed 113-bit signed float & interval arithmetic
// ============================================================================

/// Signed finite float `(-1)^neg * sig * 2^exp` with 113-bit normalized
/// significand (`neg == false && sig == 0 && exp == 0`, or `2^112 <= sig < 2^113`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct WidePos {
    neg: bool,
    sig: u128,
    exp: i32,
}

impl WidePos {
    #[inline]
    fn cmp_mag(&self, other: &Self) -> Ordering {
        match (self.sig == 0, other.sig == 0) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self
                .exp
                .cmp(&other.exp)
                .then_with(|| self.sig.cmp(&other.sig)),
        }
    }

    #[inline]
    const fn negate(self) -> Self {
        if self.sig == 0 {
            Self::ZERO
        } else {
            Self {
                neg: !self.neg,
                sig: self.sig,
                exp: self.exp,
            }
        }
    }
}

impl Ord for WidePos {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.neg, other.neg) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self.cmp_mag(other),
            (true, true) => other.cmp_mag(self),
        }
    }
}

impl PartialOrd for WidePos {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
    let a_lo = a as u64 as u128;
    let a_hi = a >> 64;
    let b_lo = b as u64 as u128;
    let b_hi = b >> 64;

    let ll = a_lo * b_lo;
    let lh = a_lo * b_hi;
    let hl = a_hi * b_lo;
    let hh = a_hi * b_hi;

    let mid1 = (ll >> 64) + (lh as u64 as u128) + (hl as u64 as u128);
    let lo = (ll & 0xffff_ffff_ffff_ffff) | (mid1 << 64);
    let hi = hh + (lh >> 64) + (hl >> 64) + (mid1 >> 64);
    (hi, lo)
}

impl WidePos {
    const ZERO: Self = Self {
        neg: false,
        sig: 0,
        exp: 0,
    };
    const ONE: Self = Self {
        neg: false,
        sig: 1u128 << 112,
        exp: -112,
    };
    const TWO: Self = Self {
        neg: false,
        sig: 1u128 << 112,
        exp: -111,
    };
    // Exact adjacent binary128 bracket for 1 / sqrt(pi).
    const INV_SQRT_PI_LO: Self = Self {
        neg: false,
        sig: (1u128 << 112) | (0x20dd_7504_29b6_u128 << 64) | 0xd11a_e3a9_14fe_d7fd_u128,
        exp: -113,
    };
    const INV_SQRT_PI_HI: Self = Self {
        neg: false,
        sig: (1u128 << 112) | (0x20dd_7504_29b6_u128 << 64) | 0xd11a_e3a9_14fe_d7fe_u128,
        exp: -113,
    };

    #[inline]
    fn from_u64(n: u64) -> Self {
        if n == 0 {
            return Self::ZERO;
        }
        let bit_pos = 63 - n.leading_zeros() as i32;
        let shift = (112 - bit_pos) as u32;
        Self {
            neg: false,
            sig: (n as u128) << shift,
            exp: -(shift as i32),
        }
    }

    #[inline]
    fn from_f64(x: f64) -> Self {
        debug_assert!(x.is_finite());
        if x == 0.0 {
            return Self::ZERO;
        }
        let bits = x.to_bits();
        let neg = (bits >> 63) != 0;
        let raw_exp = ((bits >> 52) & 0x7ff) as i32;
        let frac = (bits & ((1u64 << 52) - 1)) as u128;
        if raw_exp == 0 {
            let bit_pos = 127 - frac.leading_zeros() as i32;
            let shift = (112 - bit_pos) as u32;
            Self {
                neg,
                sig: frac << shift,
                exp: -1074 - shift as i32,
            }
        } else {
            Self {
                neg,
                sig: ((1u128 << 52) | frac) << 60,
                exp: raw_exp - 1135,
            }
        }
    }

    #[inline]
    fn normalize(neg: bool, sig: u128, exp: i32, sticky: bool, round_up_mag: bool) -> Self {
        if sig == 0 {
            if sticky && round_up_mag {
                return Self {
                    neg,
                    sig: 1u128 << 112,
                    exp: exp.saturating_sub(112),
                };
            }
            return Self::ZERO;
        }
        let msb = 127 - sig.leading_zeros() as i32;
        if msb == 112 {
            let s = if round_up_mag && sticky { sig + 1 } else { sig };
            if s == (1u128 << 113) {
                Self {
                    neg,
                    sig: 1u128 << 112,
                    exp: exp + 1,
                }
            } else {
                Self { neg, sig: s, exp }
            }
        } else if msb < 112 {
            if round_up_mag && sticky {
                // (sig + 1) >= sig + delta; re-normalize cleanly.
                let s = sig + 1;
                let nmsb = 127 - s.leading_zeros() as i32;
                let shift = (112 - nmsb) as u32;
                Self {
                    neg,
                    sig: s << shift,
                    exp: exp - shift as i32,
                }
            } else {
                let shift = (112 - msb) as u32;
                Self {
                    neg,
                    sig: sig << shift,
                    exp: exp - shift as i32,
                }
            }
        } else {
            let shift = (msb - 112) as u32;
            let lost = sticky || (sig & ((1u128 << shift) - 1)) != 0;
            let mut s = sig >> shift;
            let mut e = exp + shift as i32;
            if round_up_mag && lost {
                s += 1;
                if s == (1u128 << 113) {
                    s >>= 1;
                    e += 1;
                }
            }
            Self {
                neg,
                sig: s,
                exp: e,
            }
        }
    }

    fn add_mag(a: Self, b: Self, neg: bool, round_up_mag: bool) -> Self {
        let (hi, lo) = if a.exp >= b.exp { (a, b) } else { (b, a) };
        let diff = (hi.exp - lo.exp) as u32;
        if diff == 0 {
            Self::normalize(neg, hi.sig + lo.sig, hi.exp, false, round_up_mag)
        } else if diff >= 115 {
            Self::normalize(neg, hi.sig, hi.exp, true, round_up_mag)
        } else {
            let lo_q = lo.sig >> diff;
            let sticky = (lo.sig & ((1u128 << diff) - 1)) != 0;
            Self::normalize(neg, hi.sig + lo_q, hi.exp, sticky, round_up_mag)
        }
    }

    // Assumes |a| > |b| > 0.
    fn sub_mag(a: Self, b: Self, neg: bool, round_up_mag: bool) -> Self {
        let diff = (a.exp - b.exp) as u32;
        if diff <= 14 {
            let res = (a.sig << diff) - b.sig;
            Self::normalize(neg, res, b.exp, false, round_up_mag)
        } else if diff >= 115 {
            if round_up_mag {
                Self {
                    neg,
                    sig: a.sig,
                    exp: a.exp,
                }
            } else if a.sig == (1u128 << 112) {
                Self {
                    neg,
                    sig: (1u128 << 113) - 1,
                    exp: a.exp - 1,
                }
            } else {
                Self {
                    neg,
                    sig: a.sig - 1,
                    exp: a.exp,
                }
            }
        } else {
            let a_hi = a.sig << 14;
            let sh = diff - 14;
            let b_q = b.sig >> sh;
            let rem = (b.sig & ((1u128 << sh) - 1)) != 0;
            if rem {
                Self::normalize(neg, a_hi - b_q - 1, a.exp - 14, true, round_up_mag)
            } else {
                Self::normalize(neg, a_hi - b_q, a.exp - 14, false, round_up_mag)
            }
        }
    }

    fn add_dir(self, rhs: Self, round_up: bool) -> Self {
        if self.sig == 0 {
            return rhs;
        }
        if rhs.sig == 0 {
            return self;
        }
        if self.neg == rhs.neg {
            let round_up_mag = if self.neg { !round_up } else { round_up };
            Self::add_mag(self, rhs, self.neg, round_up_mag)
        } else {
            match self.cmp_mag(&rhs) {
                Ordering::Equal => Self::ZERO,
                Ordering::Greater => {
                    let round_up_mag = if self.neg { !round_up } else { round_up };
                    Self::sub_mag(self, rhs, self.neg, round_up_mag)
                }
                Ordering::Less => {
                    let round_up_mag = if rhs.neg { !round_up } else { round_up };
                    Self::sub_mag(rhs, self, rhs.neg, round_up_mag)
                }
            }
        }
    }

    fn sub_dir(self, rhs: Self, round_up: bool) -> Self {
        self.add_dir(rhs.negate(), round_up)
    }

    fn mul_dir(self, rhs: Self, round_up: bool) -> Self {
        if self.sig == 0 || rhs.sig == 0 {
            return Self::ZERO;
        }
        let neg = self.neg ^ rhs.neg;
        let round_up_mag = if neg { !round_up } else { round_up };
        let (hi, lo) = mul_u128_wide(self.sig, rhs.sig);
        let q = (hi << 16) | (lo >> 112);
        let sticky = (lo & ((1u128 << 112) - 1)) != 0;
        Self::normalize(neg, q, self.exp + rhs.exp + 112, sticky, round_up_mag)
    }

    fn div_dir(self, rhs: Self, round_up: bool) -> Self {
        debug_assert!(rhs.sig > 0);
        if self.sig == 0 {
            return Self::ZERO;
        }
        let neg = self.neg ^ rhs.neg;
        let round_up_mag = if neg { !round_up } else { round_up };
        let mut rem = self.sig;
        let mut q = 0u128;
        for i in 0..114 {
            q <<= 1;
            if rem >= rhs.sig {
                rem -= rhs.sig;
                q |= 1;
            }
            if i < 113 {
                rem <<= 1;
            }
        }
        Self::normalize(neg, q, self.exp - rhs.exp - 113, rem != 0, round_up_mag)
    }

    fn sqrt_dir(self, round_up: bool) -> Self {
        debug_assert!(!self.neg);
        if self.sig == 0 {
            return Self::ZERO;
        }
        let (m, e) = if (self.exp & 1) != 0 {
            (self.sig << 1, self.exp - 1)
        } else {
            (self.sig, self.exp)
        };
        let target = (m >> 14, m << 114);
        let mut lo_r = 1u128 << 113;
        let mut hi_r = 1u128 << 114;
        while lo_r + 1 < hi_r {
            let mid = lo_r + ((hi_r - lo_r) >> 1);
            if mul_u128_wide(mid, mid) <= target {
                lo_r = mid;
            } else {
                hi_r = mid;
            }
        }
        let sticky = mul_u128_wide(lo_r, lo_r) != target;
        Self::normalize(false, lo_r, (e >> 1) - 57, sticky, round_up)
    }

    fn to_f64_mag(self, round_up_mag: bool) -> f64 {
        let unbiased = self.exp + 112;
        if unbiased > 1023 {
            return if round_up_mag {
                f64::INFINITY
            } else {
                f64::MAX
            };
        }
        if unbiased < -1074 {
            return if round_up_mag { f64::from_bits(1) } else { 0.0 };
        }
        if unbiased >= -1022 {
            let q = (self.sig >> 60) as u64;
            let lost = (self.sig & ((1u128 << 60) - 1)) != 0;
            let biased = (unbiased + 1023) as u64;
            let v = f64::from_bits((biased << 52) | (q & ((1u64 << 52) - 1)));
            if round_up_mag && lost {
                v.next_up()
            } else {
                v
            }
        } else {
            let sh = (-1074 - self.exp) as u32;
            let q = (self.sig >> sh) as u64;
            let lost = (self.sig & ((1u128 << sh) - 1)) != 0;
            let v = f64::from_bits(q);
            if round_up_mag && lost {
                v.next_up()
            } else {
                v
            }
        }
    }

    fn to_f64_dir(self, round_up: bool) -> f64 {
        if self.sig == 0 {
            return 0.0;
        }
        if !self.neg {
            self.to_f64_mag(round_up)
        } else {
            -self.to_f64_mag(!round_up)
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct WideIv {
    lo: WidePos,
    hi: WidePos,
}

impl WideIv {
    const ZERO: Self = Self {
        lo: WidePos::ZERO,
        hi: WidePos::ZERO,
    };
    const ONE: Self = Self {
        lo: WidePos::ONE,
        hi: WidePos::ONE,
    };
    const TWO: Self = Self {
        lo: WidePos::TWO,
        hi: WidePos::TWO,
    };
    const INV_SQRT_PI: Self = Self {
        lo: WidePos::INV_SQRT_PI_LO,
        hi: WidePos::INV_SQRT_PI_HI,
    };

    #[inline]
    const fn new(lo: WidePos, hi: WidePos) -> Self {
        Self { lo, hi }
    }

    #[inline]
    const fn point(x: WidePos) -> Self {
        Self { lo: x, hi: x }
    }

    #[inline]
    fn from_u64(n: u64) -> Self {
        Self::point(WidePos::from_u64(n))
    }

    #[inline]
    fn from_f64(x: f64) -> Self {
        Self::point(WidePos::from_f64(x))
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            lo: self.lo.add_dir(rhs.lo, false),
            hi: self.hi.add_dir(rhs.hi, true),
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            lo: self.lo.sub_dir(rhs.hi, false),
            hi: self.hi.sub_dir(rhs.lo, true),
        }
    }

    #[inline]
    fn pmul(self, rhs: Self) -> Self {
        Self {
            lo: self.lo.mul_dir(rhs.lo, false),
            hi: self.hi.mul_dir(rhs.hi, true),
        }
    }

    #[inline]
    fn pdiv(self, rhs: Self) -> Self {
        Self {
            lo: self.lo.div_dir(rhs.hi, false),
            hi: self.hi.div_dir(rhs.lo, true),
        }
    }

    #[inline]
    fn sqrt(self) -> Self {
        Self {
            lo: self.lo.sqrt_dir(false),
            hi: self.hi.sqrt_dir(true),
        }
    }

    #[inline]
    fn relative_ok(self, tol: WidePos) -> bool {
        if self.lo.neg || self.lo.sig == 0 {
            return false;
        }
        let width_up = self.hi.sub_dir(self.lo, true);
        let cap_dn = tol.mul_dir(self.lo, false);
        width_up <= cap_dn
    }

    #[inline]
    fn to_dp(self) -> Interval {
        Interval {
            lo: self.lo.to_f64_dir(false).max(0.0),
            hi: self.hi.to_f64_dir(true),
        }
    }
}

// ============================================================================
// Binary64 nonnegative interval helpers
// ============================================================================

#[inline(always)]
const fn pt_dp(x: f64) -> Interval {
    Interval { lo: x, hi: x }
}

#[inline(always)]
fn add_dp(a: Interval, b: Interval) -> Interval {
    if a.lo == 0.0 && a.hi == 0.0 {
        return b;
    }
    if b.lo == 0.0 && b.hi == 0.0 {
        return a;
    }
    Interval {
        lo: add_down(a.lo, b.lo),
        hi: add_up(a.hi, b.hi),
    }
}

#[inline(always)]
fn sub_dp(a: Interval, b: Interval) -> Interval {
    Interval {
        lo: sub_down(a.lo, b.hi),
        hi: sub_up(a.hi, b.lo),
    }
}

#[inline(always)]
fn pmul_dp(a: Interval, b: Interval) -> Interval {
    if a.hi == 0.0 || b.hi == 0.0 {
        return pt_dp(0.0);
    }
    Interval {
        lo: mul_down(a.lo, b.lo).max(0.0),
        hi: mul_up(a.hi, b.hi),
    }
}

#[inline(always)]
fn pdiv_dp(a: Interval, b: Interval) -> Interval {
    if a.hi == 0.0 {
        return pt_dp(0.0);
    }
    Interval {
        lo: div_down(a.lo, b.hi).max(0.0),
        hi: div_up(a.hi, b.lo),
    }
}

#[inline(always)]
fn sqrt_dp(a: Interval) -> Interval {
    Interval {
        lo: sqrt_down(a.lo).max(0.0),
        hi: sqrt_up(a.hi),
    }
}

#[inline(always)]
fn relative_ok_dp(a: Interval, tol: f64) -> bool {
    if !a.lo.is_finite() || a.lo <= 0.0 || !a.hi.is_finite() {
        return false;
    }
    sub_up(a.hi, a.lo) <= mul_down(tol, a.lo)
}

#[inline(always)]
fn acceptable_dp(x: Interval) -> bool {
    if x.lo.is_nan() || x.hi.is_nan() || x.lo < 0.0 || x.hi < x.lo {
        return false;
    }
    if !x.hi.is_finite() {
        return x.lo == f64::MAX || !x.lo.is_finite();
    }
    if x.lo < f64::MIN_POSITIVE {
        sub_up(x.hi, x.lo) <= 4.0 * f64::from_bits(1)
    } else {
        sub_up(x.hi, x.lo) <= mul_down(ACCEPT_REL_TOL, x.lo)
    }
}

// ============================================================================
// Route 4: ODE-residual certified Mobius rational fast path
// ============================================================================

#[inline]
fn eval_poly_iv(p: &[u64], asum: f64, lsum: f64, dsum: f64, t: f64, terr: f64) -> Interval {
    let n = p.len();
    let mut a = f64::from_bits(p[n - 1]);
    for &bits in p[..n - 1].iter().rev() {
        a = a * t + f64::from_bits(bits);
    }
    let u = 0.5 * f64::EPSILON;
    let small = f64::from_bits(1);
    let k = (2 * n + 2) as f64;
    let g = div_up(mul_up(k, u), sub_down(1.0, mul_up(k, u)));
    let e = add_up(
        add_up(add_up(mul_up(g, asum), lsum), mul_up(dsum, terr)),
        64.0 * small,
    );
    Interval {
        lo: sub_down(a, e),
        hi: add_up(a, e),
    }
}

fn rational_pair(x: f64) -> Option<(Interval, Interval)> {
    if x < 0.0 || !x.is_finite() {
        return None;
    }
    let den = add_dp(pt_dp(x), pt_dp(3.0));
    let num = sub_dp(pt_dp(x), pt_dp(3.0));
    if !den.hi.is_finite() {
        return None;
    }
    let t_lo = div_down(num.lo, den.lo)
        .min(div_down(num.lo, den.hi))
        .min(div_down(num.hi, den.lo))
        .min(div_down(num.hi, den.hi))
        .max(-1.0);
    let t_hi = div_up(num.lo, den.lo)
        .max(div_up(num.lo, den.hi))
        .max(div_up(num.hi, den.lo))
        .max(div_up(num.hi, den.hi))
        .min(1.0);
    let t = ((x - 3.0) / (x + 3.0)).clamp(-1.0, 1.0);
    let d_lo = if t >= t_lo {
        sub_up(t, t_lo)
    } else {
        sub_up(t_lo, t)
    };
    let d_hi = if t_hi >= t {
        sub_up(t_hi, t)
    } else {
        sub_up(t, t_hi)
    };
    let terr = d_lo.max(d_hi);

    let ix_lo = mul_down(add_down(t_lo, 1.0), 128.0).max(0.0);
    let k_lo = (ix_lo as usize).min(255);
    let ix_hi = mul_up(add_up(t_hi, 1.0), 128.0).clamp(0.0, 256.0);
    let k_hi = (ix_hi as usize).min(255);
    let (k_lo, k_hi) = if k_lo <= k_hi {
        (k_lo, k_hi)
    } else {
        (k_hi, k_lo)
    };

    let mut err0 = 0.0_f64;
    let mut err1 = 0.0_f64;
    for k in k_lo..=k_hi {
        err0 = err0.max(f64::from_bits(E0_BITS[k]));
        err1 = err1.max(f64::from_bits(E1_BITS[k]));
    }

    let p0 = eval_poly_iv(&P0_BITS, P0_SUM, P0_LOW, P0_DER, t, terr);
    let q0 = eval_poly_iv(&Q0_BITS, Q0_SUM, Q0_LOW, Q0_DER, t, terr);
    if p0.lo.is_nan() || p0.lo <= 0.0 || q0.lo.is_nan() || q0.lo <= 0.0 {
        return None;
    }
    let g0 = pdiv_dp(pdiv_dp(p0, q0), den);

    let p1 = eval_poly_iv(&P1_BITS, P1_SUM, P1_LOW, P1_DER, t, terr);
    let q1 = eval_poly_iv(&Q1_BITS, Q1_SUM, Q1_LOW, Q1_DER, t, terr);
    if p1.lo.is_nan() || p1.lo <= 0.0 || q1.lo.is_nan() || q1.lo <= 0.0 {
        return None;
    }
    let g1 = pdiv_dp(pdiv_dp(pdiv_dp(p1, q1), den), den);

    let f0 = pdiv_dp(
        g0,
        Interval {
            lo: sub_down(1.0, err0),
            hi: add_up(1.0, err0),
        },
    );
    let f1 = pdiv_dp(
        g1,
        Interval {
            lo: sub_down(1.0, err1),
            hi: add_up(1.0, err1),
        },
    );
    Some((f0, f1))
}

fn rational_profile(n: usize, x: f64) -> Option<ErfcxMoments> {
    let (f0, f1) = rational_pair(x)?;
    let mut f = vec![pt_dp(0.0); n + 1];
    f[0] = f0;
    if n > 0 {
        f[1] = f1;
    }
    for j in 1..n {
        let lhs = pmul_dp(pt_dp((2 * j) as f64), f[j - 1]);
        let rhs = pmul_dp(pmul_dp(pt_dp(2.0), pt_dp(x)), f[j]);
        f[j + 1] = sub_dp(lhs, rhs);
        if !relative_ok_dp(f[j + 1], ACCEPT_REL_TOL) {
            return None;
        }
    }
    let mut a = vec![pt_dp(0.0); n + 1];
    let mut r = vec![pt_dp(0.0); n];
    let mut s = pdiv_dp(pt_dp(x), INV_SQRT_PI_DP);
    for j in 0..=n {
        a[j] = pmul_dp(s, f[j]);
        if j < n {
            s = pmul_dp(s, pdiv_dp(pt_dp(x), pt_dp((j + 1) as f64)));
            r[j] = pdiv_dp(f[j + 1], f[j]);
        }
    }
    Some(ErfcxMoments {
        moments: f,
        normalized: a,
        ratios: r,
        method: ErfcxMomentMethod::Rational,
        steps: 0,
    })
}

fn rational_gap(x: f64) -> Option<Interval> {
    let (_, f1) = rational_pair(x)?;
    Some(pdiv_dp(pmul_dp(pt_dp(0.5), f1), pt_dp(x)))
}

// ============================================================================
// Binary64 routes 1 (SmallX), 2 (Asymptotic), 3 (ContinuedFraction)
// ============================================================================

fn asymp_dp(n: usize, inv2: Interval, limit: usize) -> Option<Interval> {
    let cap = limit.min(MAX_SERIES_TERMS);
    let mut out = Interval { lo: 0.0, hi: 1.0 };
    let mut term = pt_dp(1.0);
    let mut s = term;
    for j in 1..=cap {
        let prev = term;
        let num = ((n + 2 * j - 1) * (n + 2 * j)) as f64;
        let den = (4 * j) as f64;
        let factor = pdiv_dp(pt_dp(num), pt_dp(den));
        term = pmul_dp(term, pmul_dp(factor, inv2));
        if !term.hi.is_finite() {
            return None;
        }
        if j % 2 == 1 {
            s = sub_dp(s, term);
            out.lo = out.lo.max(s.lo);
        } else {
            s = add_dp(s, term);
            out.hi = out.hi.min(s.hi);
        }
        if relative_ok_dp(out, DP_TOL) {
            return Some(out);
        }
        if term.lo > prev.hi {
            return None;
        }
    }
    None
}

#[inline]
fn terminal_dp(j: usize, inv2: Interval) -> Interval {
    let mut a = add_dp(pt_dp(1.0), pmul_dp(pt_dp((2 * (j + 1)) as f64), inv2));
    a.lo = a.lo.max(1.0);
    let b = add_dp(pt_dp(1.0), sqrt_dp(a));
    pdiv_dp(pt_dp((j + 1) as f64), b)
}

fn cf_profile_dp(n: usize, inv2: Interval) -> Option<(Vec<Interval>, u32)> {
    let mut sval = vec![pt_dp(0.0); n + 1];
    let mut depth = n + 4;
    while depth <= MAX_CF_DEPTH {
        let u = terminal_dp(depth, inv2);
        let t = terminal_dp(depth + 1, inv2);
        let mut s = pdiv_dp(
            pt_dp((depth + 1) as f64),
            pmul_dp(
                pt_dp(2.0),
                add_dp(pt_dp(1.0), pmul_dp(inv2, Interval { lo: 0.0, hi: t.hi })),
            ),
        );
        s.hi = s.hi.min(u.hi);
        if !s.hi.is_finite() || s.lo > s.hi {
            return None;
        }
        for j in (0..depth).rev() {
            s = pdiv_dp(
                pt_dp((j + 1) as f64),
                pmul_dp(pt_dp(2.0), add_dp(pt_dp(1.0), pmul_dp(inv2, s))),
            );
            if j <= n {
                sval[j] = s;
            }
        }
        if sval.iter().all(|&v| relative_ok_dp(v, DP_TOL)) {
            return Some((sval, depth as u32));
        }
        depth *= 2;
    }
    None
}

fn small_x_dp(n: usize, x: f64) -> Option<(Vec<Interval>, u32)> {
    let mut z = vec![pt_dp(0.0); n + MAX_SERIES_TERMS + 1];
    z[0] = pt_dp(1.0);
    z[1] = pmul_dp(pt_dp(2.0), INV_SQRT_PI_DP);
    let mut upto = n.max(1);
    for j in 2..=upto {
        z[j] = pmul_dp(pt_dp((2 * (j - 1)) as f64), z[j - 2]);
        if !z[j].hi.is_finite() {
            return None;
        }
    }
    let mut s: Vec<Interval> = z[..=n].to_vec();
    if x == 0.0 {
        return Some((s, 0));
    }
    let mut f: Vec<Interval> = s.iter().map(|v| Interval { lo: 0.0, hi: v.hi }).collect();
    let mut factor = pt_dp(1.0);
    for k in 1..=MAX_SERIES_TERMS {
        for j in (upto + 1)..=(n + k) {
            z[j] = pmul_dp(pt_dp((2 * (j - 1)) as f64), z[j - 2]);
            if !z[j].hi.is_finite() {
                return None;
            }
        }
        upto = upto.max(n + k);
        factor = pmul_dp(factor, pdiv_dp(pt_dp(x), pt_dp(k as f64)));
        for j in 0..=n {
            let term = pmul_dp(factor, z[j + k]);
            if !term.hi.is_finite() {
                return None;
            }
            if k % 2 == 1 {
                s[j] = sub_dp(s[j], term);
                f[j].lo = f[j].lo.max(s[j].lo);
            } else {
                s[j] = add_dp(s[j], term);
                f[j].hi = f[j].hi.min(s[j].hi);
            }
        }
        if f.iter().all(|&v| relative_ok_dp(v, DP_TOL)) {
            return Some((f, k as u32));
        }
    }
    None
}

fn profile_dp(n: usize, x: f64) -> Option<ErfcxMoments> {
    if x <= 1.0 {
        let (f, steps) = small_x_dp(n, x)?;
        let mut a = vec![pt_dp(0.0); n + 1];
        let mut r = vec![pt_dp(0.0); n];
        let mut scale = pdiv_dp(pt_dp(x), INV_SQRT_PI_DP);
        for j in 0..=n {
            a[j] = pmul_dp(f[j], scale);
            if j < n {
                scale = pmul_dp(scale, pdiv_dp(pt_dp(x), pt_dp((j + 1) as f64)));
                r[j] = pdiv_dp(f[j + 1], f[j]);
            }
        }
        return Some(ErfcxMoments {
            moments: f,
            normalized: a,
            ratios: r,
            method: ErfcxMomentMethod::SmallX,
            steps,
        });
    }

    let inv = pdiv_dp(pt_dp(1.0), pt_dp(x));
    let inv2 = pmul_dp(inv, inv);
    let mut a = vec![pt_dp(0.0); n + 1];
    let mut r = vec![pt_dp(0.0); n];

    let mut asymp_ok = true;
    for (j, slot) in a.iter_mut().enumerate().take(n + 1) {
        if let Some(aj) = asymp_dp(j, inv2, MAX_SERIES_TERMS) {
            *slot = aj;
        } else {
            asymp_ok = false;
            break;
        }
    }

    let (method, steps) = if asymp_ok {
        for j in 0..n {
            r[j] = pmul_dp(pmul_dp(pt_dp((j + 1) as f64), inv), pdiv_dp(a[j + 1], a[j]));
        }
        (ErfcxMomentMethod::Asymptotic, 0)
    } else {
        let (sval, steps) = cf_profile_dp(n, inv2)?;
        a[0] = pdiv_dp(pt_dp(1.0), add_dp(pt_dp(1.0), pmul_dp(inv2, sval[0])));
        for j in 0..n {
            let c = pdiv_dp(pmul_dp(pt_dp(2.0), sval[j]), pt_dp((j + 1) as f64));
            a[j + 1] = pmul_dp(a[j], c);
            r[j] = pmul_dp(pmul_dp(pt_dp(2.0), sval[j]), inv);
        }
        (ErfcxMomentMethod::ContinuedFraction, steps)
    };

    let mut f = vec![pt_dp(0.0); n + 1];
    let mut scale = pmul_dp(INV_SQRT_PI_DP, inv);
    for j in 0..=n {
        f[j] = pmul_dp(scale, a[j]);
        if j < n {
            scale = pmul_dp(scale, pmul_dp(pt_dp((j + 1) as f64), inv));
        }
    }
    Some(ErfcxMoments {
        moments: f,
        normalized: a,
        ratios: r,
        method,
        steps,
    })
}

fn gap_dp(x: f64) -> Option<(Interval, ErfcxMomentMethod, u32)> {
    if x > 1.0 {
        let inv = pdiv_dp(pt_dp(1.0), pt_dp(x));
        let inv2 = pmul_dp(inv, inv);
        if let Some(a1) = asymp_dp(1, inv2, MAX_SERIES_TERMS) {
            let g = pmul_dp(
                pmul_dp(pt_dp(0.5), INV_SQRT_PI_DP),
                pmul_dp(pmul_dp(inv2, inv), a1),
            );
            return Some((g, ErfcxMomentMethod::Asymptotic, 0));
        }
    }
    let prof = profile_dp(1, x)?;
    let g = pdiv_dp(pmul_dp(pt_dp(0.5), prof.moments[1]), pt_dp(x));
    Some((g, prof.method, prof.steps))
}

// ============================================================================
// 113-bit outward escalation routes 11, 12, 13
// ============================================================================

#[inline]
fn qp_tol() -> WidePos {
    WidePos::from_f64(f64::from_bits((1023 - 70) << 52))
}

fn asymp_qp(n: usize, inv2: WideIv) -> Option<WideIv> {
    let tol = qp_tol();
    let mut out = WideIv::new(WidePos::ZERO, WidePos::ONE);
    let mut term = WideIv::ONE;
    let mut s = term;
    for j in 1..=MAX_SERIES_TERMS {
        let prev = term;
        let num = ((n + 2 * j - 1) * (n + 2 * j)) as u64;
        let den = (4 * j) as u64;
        let factor = WideIv::from_u64(num).pdiv(WideIv::from_u64(den));
        term = term.pmul(factor.pmul(inv2));
        if j % 2 == 1 {
            s = s.sub(term);
            if s.lo > out.lo {
                out.lo = s.lo;
            }
        } else {
            s = s.add(term);
            if s.hi < out.hi {
                out.hi = s.hi;
            }
        }
        if out.relative_ok(tol) {
            return Some(out);
        }
        if term.lo > prev.hi {
            return None;
        }
    }
    None
}

#[inline]
fn terminal_qp(j: usize, inv2: WideIv) -> WideIv {
    let mut a = WideIv::ONE.add(WideIv::from_u64((2 * (j + 1)) as u64).pmul(inv2));
    if a.lo < WidePos::ONE {
        a.lo = WidePos::ONE;
    }
    let b = WideIv::ONE.add(a.sqrt());
    WideIv::from_u64((j + 1) as u64).pdiv(b)
}

fn cf_profile_qp(n: usize, inv2: WideIv) -> Option<(Vec<WideIv>, u32)> {
    let tol = qp_tol();
    let mut sval = vec![WideIv::ZERO; n + 1];
    let mut depth = n + 4;
    while depth <= MAX_CF_DEPTH {
        let u = terminal_qp(depth, inv2);
        let t = terminal_qp(depth + 1, inv2);
        let mut s = WideIv::from_u64((depth + 1) as u64)
            .pdiv(WideIv::TWO.pmul(WideIv::ONE.add(inv2.pmul(WideIv::new(WidePos::ZERO, t.hi)))));
        if u.hi < s.hi {
            s.hi = u.hi;
        }
        if s.lo > s.hi {
            return None;
        }
        for j in (0..depth).rev() {
            s = WideIv::from_u64((j + 1) as u64)
                .pdiv(WideIv::TWO.pmul(WideIv::ONE.add(inv2.pmul(s))));
            if j <= n {
                sval[j] = s;
            }
        }
        if sval.iter().all(|&v| v.relative_ok(tol)) {
            return Some((sval, depth as u32));
        }
        depth *= 2;
    }
    None
}

fn small_x_qp(n: usize, x: WidePos) -> Option<(Vec<WideIv>, u32)> {
    let tol = qp_tol();
    let x_iv = WideIv::point(x);
    let mut z = vec![WideIv::ZERO; n + MAX_SERIES_TERMS + 1];
    z[0] = WideIv::ONE;
    z[1] = WideIv::TWO.pmul(WideIv::INV_SQRT_PI);
    let mut upto = n.max(1);
    for j in 2..=upto {
        z[j] = WideIv::from_u64((2 * (j - 1)) as u64).pmul(z[j - 2]);
    }
    let mut s: Vec<WideIv> = z[..=n].to_vec();
    if x.sig == 0 {
        return Some((s, 0));
    }
    let mut f: Vec<WideIv> = s.iter().map(|v| WideIv::new(WidePos::ZERO, v.hi)).collect();
    let mut factor = WideIv::ONE;
    for k in 1..=MAX_SERIES_TERMS {
        for j in (upto + 1)..=(n + k) {
            z[j] = WideIv::from_u64((2 * (j - 1)) as u64).pmul(z[j - 2]);
        }
        upto = upto.max(n + k);
        factor = factor.pmul(x_iv.pdiv(WideIv::from_u64(k as u64)));
        for j in 0..=n {
            let term = factor.pmul(z[j + k]);
            if k % 2 == 1 {
                s[j] = s[j].sub(term);
                if s[j].lo > f[j].lo {
                    f[j].lo = s[j].lo;
                }
            } else {
                s[j] = s[j].add(term);
                if s[j].hi < f[j].hi {
                    f[j].hi = s[j].hi;
                }
            }
        }
        if f.iter().all(|&v| v.relative_ok(tol)) {
            return Some((f, k as u32));
        }
    }
    None
}

type QpProfileRaw = (
    Vec<WideIv>,
    Vec<WideIv>,
    Vec<WideIv>,
    ErfcxMomentMethod,
    u32,
);

fn profile_qp_raw(n: usize, x: WidePos) -> Option<QpProfileRaw> {
    let x_iv = WideIv::point(x);
    if x <= WidePos::ONE {
        let (f, steps) = small_x_qp(n, x)?;
        let mut a = vec![WideIv::ZERO; n + 1];
        let mut r = vec![WideIv::ZERO; n];
        let mut scale = x_iv.pdiv(WideIv::INV_SQRT_PI);
        for j in 0..=n {
            a[j] = f[j].pmul(scale);
            if j < n {
                scale = scale.pmul(x_iv.pdiv(WideIv::from_u64((j + 1) as u64)));
                r[j] = f[j + 1].pdiv(f[j]);
            }
        }
        return Some((f, a, r, ErfcxMomentMethod::SmallXQuad, steps));
    }

    let inv = WideIv::ONE.pdiv(x_iv);
    let inv2 = inv.pmul(inv);
    let mut a = vec![WideIv::ZERO; n + 1];
    let mut r = vec![WideIv::ZERO; n];

    let mut asymp_ok = true;
    for (j, slot) in a.iter_mut().enumerate().take(n + 1) {
        if let Some(aj) = asymp_qp(j, inv2) {
            *slot = aj;
        } else {
            asymp_ok = false;
            break;
        }
    }

    let (method, steps) = if asymp_ok {
        for j in 0..n {
            r[j] = WideIv::from_u64((j + 1) as u64)
                .pmul(inv)
                .pmul(a[j + 1].pdiv(a[j]));
        }
        (ErfcxMomentMethod::AsymptoticQuad, 0)
    } else {
        let (sval, steps) = cf_profile_qp(n, inv2)?;
        a[0] = WideIv::ONE.pdiv(WideIv::ONE.add(inv2.pmul(sval[0])));
        for j in 0..n {
            let c = WideIv::TWO
                .pmul(sval[j])
                .pdiv(WideIv::from_u64((j + 1) as u64));
            a[j + 1] = a[j].pmul(c);
            r[j] = WideIv::TWO.pmul(sval[j]).pmul(inv);
        }
        (ErfcxMomentMethod::ContinuedFractionQuad, steps)
    };

    let mut f = vec![WideIv::ZERO; n + 1];
    let mut scale = WideIv::INV_SQRT_PI.pmul(inv);
    for j in 0..=n {
        f[j] = scale.pmul(a[j]);
        if j < n {
            scale = scale.pmul(WideIv::from_u64((j + 1) as u64).pmul(inv));
        }
    }
    Some((f, a, r, method, steps))
}

fn profile_qp(n: usize, x: f64) -> Option<ErfcxMoments> {
    let (fq, aq, rq, method, steps) = profile_qp_raw(n, WidePos::from_f64(x))?;
    Some(ErfcxMoments {
        moments: fq.into_iter().map(WideIv::to_dp).collect(),
        normalized: aq.into_iter().map(WideIv::to_dp).collect(),
        ratios: rq.into_iter().map(WideIv::to_dp).collect(),
        method,
        steps,
    })
}

fn gap_qp(x: f64) -> Option<(Interval, ErfcxMomentMethod, u32)> {
    let xq = WidePos::from_f64(x);
    let half = WideIv::from_f64(0.5);
    if xq > WidePos::ONE {
        let inv = WideIv::ONE.pdiv(WideIv::point(xq));
        let inv2 = inv.pmul(inv);
        if let Some(a1) = asymp_qp(1, inv2) {
            let g = half.pmul(WideIv::INV_SQRT_PI).pmul(inv2.pmul(inv).pmul(a1));
            return Some((g.to_dp(), ErfcxMomentMethod::AsymptoticQuad, 0));
        }
    }
    let (fq, _, _, method, steps) = profile_qp_raw(1, xq)?;
    let g = half.pmul(fq[1]).pdiv(WideIv::point(xq));
    Some((g.to_dp(), method, steps))
}

// ============================================================================
// Public entry points
// ============================================================================

/// Compute jointly certified enclosures of `F_j(x) = (-1)^j erfcx^(j)(x)`,
/// `A_j(x) = sqrt(pi) x^(j+1) F_j(x) / j!`, and adjacent ratios
/// `F_(j+1)(x) / F_j(x)` for `0 <= j <= max_order <= 64` and finite `x >= 0`.
///
/// Returns `None` if `x < 0`, `x` is non-finite, or `max_order > 64`.
#[must_use]
pub fn erfcx_moments_certified(x: f64, max_order: usize) -> Option<ErfcxMoments> {
    if x.is_nan() || !x.is_finite() || x < 0.0 || max_order > ERFCX_MOMENTS_MAX_ORDER {
        return None;
    }

    let dp_candidate = rational_profile(max_order, x).or_else(|| profile_dp(max_order, x));
    if let Some(prof) = dp_candidate {
        let all_ok = prof.moments.iter().all(|&v| acceptable_dp(v))
            && prof.normalized.iter().all(|&v| acceptable_dp(v))
            && prof.ratios.iter().all(|&v| acceptable_dp(v));
        if all_ok {
            return Some(prof);
        }
    }

    profile_qp(max_order, x)
}

/// Compute a certified negative enclosure of the asymptotic crossover gap
/// `erfcx(x) - 1 / (sqrt(pi) x) = erfcx'(x) / (2 x) = -F_1(x) / (2 x)`
/// for strictly positive finite `x`.
///
/// Returns `None` if `x <= 0` or `x` is non-finite.
#[must_use]
pub fn erfcx_gap_certified(x: f64) -> Option<ErfcxGap> {
    if !x.is_finite() || x <= 0.0 {
        return None;
    }

    let mut dp_res: Option<(Interval, ErfcxMomentMethod, u32)> = None;
    if x >= 14.0 {
        let inv = pdiv_dp(pt_dp(1.0), pt_dp(x));
        let inv2 = pmul_dp(inv, inv);
        if let Some(a1) = asymp_dp(1, inv2, 8) {
            let g = pmul_dp(
                pmul_dp(pt_dp(0.5), INV_SQRT_PI_DP),
                pmul_dp(pmul_dp(inv2, inv), a1),
            );
            dp_res = Some((g, ErfcxMomentMethod::Asymptotic, 0));
        }
    }
    if dp_res.is_none() {
        if let Some(g) = rational_gap(x) {
            dp_res = Some((g, ErfcxMomentMethod::Rational, 0));
        }
    }
    if dp_res.is_none() {
        dp_res = gap_dp(x);
    }

    let (g, method, steps) = match dp_res {
        Some((g, m, s)) if acceptable_dp(g) => (g, m, s),
        _ => gap_qp(x)?,
    };

    Some(ErfcxGap {
        interval: Interval {
            lo: -g.hi,
            hi: -g.lo,
        },
        method,
        steps,
    })
}

/// Evaluate `(-1)^k d^k/db^k [sqrt(pi) / (2 sqrt(a)) * erfcx(b / (2 sqrt(a)))]`
/// for `k = 0..=max_order` using 113-bit outward arithmetic for the reduced
/// coordinate `x = b / (2 sqrt(a))` and scale factors `sqrt(pi) / (2 sqrt(a))^{k+1}`.
pub(crate) fn quartic_radial_sensitivities_wide(
    a: f64,
    b: f64,
    max_order: usize,
) -> Option<Vec<Interval>> {
    if !(a.is_finite()
        && a > 0.0
        && b.is_finite()
        && b >= 0.0
        && max_order <= ERFCX_MOMENTS_MAX_ORDER)
    {
        return None;
    }
    let s_iv = WideIv::TWO.pmul(WideIv::from_f64(a).sqrt());
    let x_iv = WideIv::from_f64(b).pdiv(s_iv);
    let x_lo = x_iv.lo.to_f64_dir(false).max(0.0);
    let x_hi = x_iv.hi.to_f64_dir(true);
    if !x_hi.is_finite() {
        return None;
    }

    let prof_hi = erfcx_moments_certified(x_hi, max_order)?;
    let prof_lo = if x_lo == x_hi {
        None
    } else {
        Some(erfcx_moments_certified(x_lo, max_order)?)
    };
    let upper_moments = match prof_lo {
        Some(ref p) => &p.moments,
        None => &prof_hi.moments,
    };

    let inv_s = WideIv::ONE.pdiv(s_iv);
    let mut scale = inv_s.pdiv(WideIv::INV_SQRT_PI);
    let mut out = Vec::with_capacity(max_order + 1);
    for (k, (lo_m, hi_m)) in prof_hi
        .moments
        .iter()
        .zip(upper_moments.iter())
        .enumerate()
        .take(max_order + 1)
    {
        if !lo_m.lo.is_finite() || !hi_m.hi.is_finite() {
            return None;
        }
        let m_iv = WideIv::new(WidePos::from_f64(lo_m.lo), WidePos::from_f64(hi_m.hi));
        let iv = scale.pmul(m_iv).to_dp();
        if !iv.hi.is_finite() {
            return None;
        }
        out.push(iv);
        if k < max_order {
            scale = scale.pmul(inv_s);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_pos_directed_arithmetic_encloses_identities() {
        let one = WidePos::ONE;
        let three = WidePos::from_u64(3);
        let third_lo = one.div_dir(three, false);
        let third_hi = one.div_dir(three, true);
        assert!(third_lo < third_hi);
        let back_lo = third_lo.mul_dir(three, false);
        let back_hi = third_hi.mul_dir(three, true);
        assert!(back_lo <= one && back_hi >= one);

        let two = WidePos::TWO;
        let s_lo = two.sqrt_dir(false);
        let s_hi = two.sqrt_dir(true);
        assert!(s_lo.mul_dir(s_lo, false) <= two);
        assert!(s_hi.mul_dir(s_hi, true) >= two);
        let dp = WideIv::new(s_lo, s_hi).to_dp();
        assert!(dp.lo <= std::f64::consts::SQRT_2 && dp.hi >= std::f64::consts::SQRT_2);
        assert!(dp.lo.next_up() == dp.hi || dp.lo == dp.hi);

        let sub = f64::from_bits(7);
        let wsub = WidePos::from_f64(sub);
        assert_eq!(wsub.to_f64_dir(false), sub);
        assert_eq!(wsub.to_f64_dir(true), sub);

        // Signed alternating partial-sum arithmetic (1 - 3 = -2, -2 + 5 = 3).
        let neg2_lo = one.sub_dir(three, false);
        let neg2_hi = one.sub_dir(three, true);
        assert_eq!(neg2_lo.to_f64_dir(false), -2.0);
        assert_eq!(neg2_hi.to_f64_dir(true), -2.0);
        let five = WidePos::from_u64(5);
        assert_eq!(neg2_lo.add_dir(five, false).to_f64_dir(false), 3.0);
        assert_eq!(neg2_hi.add_dir(five, true).to_f64_dir(true), 3.0);
    }

    #[test]
    fn zero_and_wide_range_moments_up_to_order_64() {
        let z = erfcx_moments_certified(0.0, 16).unwrap();
        assert!(z.moments[0].lo <= 1.0 && z.moments[0].hi >= 1.0);
        assert!(z.moments[2].lo <= 2.0 && z.moments[2].hi >= 2.0);
        assert!(z.moments[4].lo <= 12.0 && z.moments[4].hi >= 12.0);

        for &x in &[
            1.0e-12,
            0.1,
            0.5,
            1.0,
            1.0_f64.next_up(),
            2.5,
            8.0,
            14.0,
            26.62,
            100.0,
            1.0e8,
            1.0e50,
            1.0e150,
            1.0e300,
        ] {
            let prof = erfcx_moments_certified(x, 64).unwrap();
            assert_eq!(prof.moments.len(), 65);
            assert_eq!(prof.normalized.len(), 65);
            assert_eq!(prof.ratios.len(), 64);
            for j in 0..=64 {
                assert!(prof.moments[j].lo >= 0.0 && prof.moments[j].lo <= prof.moments[j].hi);
                assert!(
                    prof.normalized[j].lo >= 0.0 && prof.normalized[j].lo <= prof.normalized[j].hi
                );
            }
            if x <= 1.0e150 {
                let y0 = rgsafemath_core::erfcx_certified(x);
                assert!(
                    y0 >= prof.moments[0].lo.next_down().next_down()
                        && y0 <= prof.moments[0].hi.next_up().next_up(),
                    "x={x}: y0={y0:e} vs [{:e}, {:e}]",
                    prof.moments[0].lo,
                    prof.moments[0].hi
                );
            }
            let gap = erfcx_gap_certified(x).unwrap();
            assert!(gap.interval.lo <= gap.interval.hi && gap.interval.hi <= 0.0);
        }
    }

    #[test]
    fn rejects_invalid_arguments() {
        assert!(erfcx_moments_certified(-1.0, 4).is_none());
        assert!(erfcx_moments_certified(f64::NAN, 4).is_none());
        assert!(erfcx_moments_certified(f64::INFINITY, 4).is_none());
        assert!(erfcx_moments_certified(1.0, 65).is_none());
        assert!(erfcx_gap_certified(0.0).is_none());
        assert!(erfcx_gap_certified(-0.5).is_none());
        assert!(erfcx_gap_certified(f64::INFINITY).is_none());
    }
}

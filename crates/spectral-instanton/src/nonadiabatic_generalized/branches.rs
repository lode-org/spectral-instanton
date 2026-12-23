//! The branches of the generalized flux and their vertex constraints.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BranchKind {
    Nn,
    Ne,
    En,
    Ee,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct BranchSpec {
    pub(super) kind: BranchKind,
    pub(super) phi1: usize,
    pub(super) kap1: usize,
    pub(super) phi2: usize,
    pub(super) kap2: usize,
    pub(super) mult: f64,
}

pub(super) fn build_branches(symmetric: bool) -> Vec<BranchSpec> {
    let mut out = Vec::new();
    if symmetric {
        // Under x -> -x, 0 <-> 1, (v0, v1, v2, v3) -> (-v2, -v3, -v0, -v1),
        // nn(p1, k1, p2, k2) maps to nn(1-p2, 1-k2, 1-p1, 1-k1).
        // Group all 16 nn branches into exact equivalence classes (zero dropped terms!).
        let mut seen = [[[[false; 2]; 2]; 2]; 2];
        for p1 in 0..2 {
            for k1 in 0..2 {
                for p2 in 0..2 {
                    for k2 in 0..2 {
                        if seen[p1][k1][p2][k2] {
                            continue;
                        }
                        let (qp1, qk1, qp2, qk2) = (1 - p2, 1 - k2, 1 - p1, 1 - k1);
                        seen[p1][k1][p2][k2] = true;
                        let mult = if (qp1, qk1, qp2, qk2) == (p1, k1, p2, k2) {
                            1.0
                        } else {
                            seen[qp1][qk1][qp2][qk2] = true;
                            2.0
                        };
                        out.push(BranchSpec {
                            kind: BranchKind::Nn,
                            phi1: p1,
                            kap1: k1,
                            phi2: p2,
                            kap2: k2,
                            mult,
                        });
                    }
                }
            }
        }
        // Under reflection (x -> -x, 0 <-> 1) and time-reversal,
        // Ne(p1, k1, k2) == Ne(1-p1, 1-k2, 1-k1) == En(1-k2, 1-p1, 1-k1) == En(k1, p1, k2),
        // partitioning all 16 Ne + En branches into 4 exact multiplicity-4 equivalence classes.
        for &(k1, k2) in &[(0, 1), (0, 0), (1, 1), (1, 0)] {
            out.push(BranchSpec {
                kind: BranchKind::Ne,
                phi1: 0,
                kap1: k1,
                phi2: 0,
                kap2: k2,
                mult: 4.0,
            });
        }
        // Under reflection + time-reversal, Ee(k1, k2) == Ee(1-k2, 1-k1):
        // (0,1) [mult 1], (0,0) <-> (1,1) [mult 2], (1,0) [mult 1] (4 total).
        for &(k1, k2, mult) in &[(0, 1, 1.0), (0, 0, 2.0), (1, 0, 1.0)] {
            out.push(BranchSpec {
                kind: BranchKind::Ee,
                phi1: 0,
                kap1: k1,
                phi2: 1,
                kap2: k2,
                mult,
            });
        }
    } else {
        for p1 in 0..2 {
            for k1 in 0..2 {
                for p2 in 0..2 {
                    for k2 in 0..2 {
                        out.push(BranchSpec {
                            kind: BranchKind::Nn,
                            phi1: p1,
                            kap1: k1,
                            phi2: p2,
                            kap2: k2,
                            mult: 1.0,
                        });
                    }
                }
            }
        }
        for p1 in 0..2 {
            for k1 in 0..2 {
                for k2 in 0..2 {
                    out.push(BranchSpec {
                        kind: BranchKind::Ne,
                        phi1: p1,
                        kap1: k1,
                        phi2: 0,
                        kap2: k2,
                        mult: 1.0,
                    });
                }
            }
        }
        for k1 in 0..2 {
            for p2 in 0..2 {
                for k2 in 0..2 {
                    out.push(BranchSpec {
                        kind: BranchKind::En,
                        phi1: 0,
                        kap1: k1,
                        phi2: p2,
                        kap2: k2,
                        mult: 1.0,
                    });
                }
            }
        }
        for k1 in 0..2 {
            for k2 in 0..2 {
                out.push(BranchSpec {
                    kind: BranchKind::Ee,
                    phi1: 0,
                    kap1: k1,
                    phi2: 1,
                    kap2: k2,
                    mult: 1.0,
                });
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
pub(super) struct VertexConstraint {
    pub(super) lo: f64,
    pub(super) hi: f64,
    pub(super) is_delta: bool,
}

pub(super) fn vertex_constraints(branch: BranchSpec, xa: f64) -> [VertexConstraint; 4] {
    let inf = 1e9;
    let c1 = if branch.kap1 == 0 {
        VertexConstraint {
            lo: -inf,
            hi: xa,
            is_delta: false,
        }
    } else {
        VertexConstraint {
            lo: -inf,
            hi: -xa,
            is_delta: false,
        }
    };
    let c3 = if branch.kap2 == 0 {
        VertexConstraint {
            lo: xa,
            hi: inf,
            is_delta: false,
        }
    } else {
        VertexConstraint {
            lo: -xa,
            hi: inf,
            is_delta: false,
        }
    };
    match branch.kind {
        BranchKind::Nn => {
            let x0f = if branch.phi1 == 0 { xa } else { -xa };
            let x2f = if branch.phi2 == 0 { xa } else { -xa };
            [
                VertexConstraint {
                    lo: x0f,
                    hi: x0f,
                    is_delta: true,
                },
                c1,
                VertexConstraint {
                    lo: x2f,
                    hi: x2f,
                    is_delta: true,
                },
                c3,
            ]
        }
        BranchKind::Ne => {
            let x0f = if branch.phi1 == 0 { xa } else { -xa };
            [
                VertexConstraint {
                    lo: x0f,
                    hi: x0f,
                    is_delta: true,
                },
                c1,
                VertexConstraint {
                    lo: -xa,
                    hi: xa,
                    is_delta: false,
                },
                c3,
            ]
        }
        BranchKind::En => {
            let x2f = if branch.phi2 == 0 { xa } else { -xa };
            [
                VertexConstraint {
                    lo: -xa,
                    hi: xa,
                    is_delta: false,
                },
                c1,
                VertexConstraint {
                    lo: x2f,
                    hi: x2f,
                    is_delta: true,
                },
                c3,
            ]
        }
        BranchKind::Ee => [
            VertexConstraint {
                lo: -xa,
                hi: xa,
                is_delta: false,
            },
            c1,
            VertexConstraint {
                lo: -xa,
                hi: xa,
                is_delta: false,
            },
            c3,
        ],
    }
}

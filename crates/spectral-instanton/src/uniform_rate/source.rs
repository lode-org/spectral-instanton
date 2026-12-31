//! The uniform rate as one smooth function of the temperature, for the energies
//! behind the rate at one of them.
//!
//! A rate is `∫ N(E) e^{-βE} dE`, so the rate at a colder temperature is the same
//! distribution of energies with more weight on the low ones. What the rate at one
//! temperature has below a level follows from how the rate goes on to where its mean
//! energy is that level.

use super::straight::StraightFamily;
use super::{derivative, fit_polynomial, horner, CrossoverFamily, Shape};
use crate::bend::RestIntegral;
use crate::bend_average::BendPath;
use crate::cold::ColdSystem;
use crate::error::SiError;
use crate::pes::Pes;

/// `β/β_c` at which the integral over a bend is taken. They are the same for every
/// row, so that no row depends on another one.
const BENDS_AT: [f64; 4] = [0.85, 1.03, 1.21, 1.4];
/// Fewest of them that carry the change with the temperature.
const LEAST_BENDS: usize = 3;
/// `β/β_c` at which an average over the bend is taken, for the same reason. Such a rate
/// is recommended between the first and the last one.
const AVERAGES_AT: [f64; 4] = [1.0, 1.07, 1.15, CrossoverFamily::OWN_ORBIT_FROM];

/// The bend at the saddle at each temperature of [`BENDS_AT`], up to the coldest one
/// at which it has an integral.
#[derive(Clone, Debug)]
pub(crate) struct RestBends(Vec<(f64, RestIntegral)>);

/// `ln κ` over `β/β_c` as the orbits of one family give it.
#[derive(Clone, Debug)]
pub(crate) struct Source {
    /// The value, then the same with a flat barrier above the crossover, then one for
    /// each orbit left out. For an average over the bend see [`Self::of_average`].
    ways: Vec<Way>,
    /// The one of them with a flat barrier above the crossover. What it changes is no
    /// error of the orbits and adds to theirs.
    flat: Option<usize>,
    /// See [`Shape::near`]. It is that of the row at every temperature, because a
    /// change of the form is no change of the energies. That holds for the way over to
    /// the form of an orbit alone too, which is therefore left out.
    share: f64,
    coldest: f64,
}

#[derive(Clone, Debug)]
struct Way {
    shape: Shape,
    /// The integral over the bend as a polynomial in `β/β_c - 1`, and the range that it
    /// was fitted in. For an average over the bend it has the modes across too.
    bend: Option<(Vec<f64>, [f64; 2])>,
}

impl Way {
    fn bend(&self, ratio: f64) -> f64 {
        let Some((bend, [from, to])) = &self.bend else {
            return 0.0;
        };
        // The polynomial turns fast outside.
        let (at, end) = (ratio - 1.0, (ratio - 1.0).clamp(*from, *to));
        horner(bend, end) + (at - end) * horner(&derivative(bend), end)
    }
}

impl RestBends {
    fn new<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        beta_c: f64,
        ln_factor: impl Fn(f64, f64, f64) -> Result<f64, SiError>,
    ) -> Result<Self, SiError> {
        let mut found = Vec::new();
        let mut refusal = None;
        for at in BENDS_AT {
            let factor = |bend: f64, faster: f64| ln_factor(at, bend, faster);
            match RestIntegral::new(pes, system, at * beta_c, factor) {
                Ok(rest) => found.push((at, rest)),
                Err(error) => {
                    refusal = Some(error);
                    break;
                }
            }
        }
        match refusal {
            Some(error) if found.len() < LEAST_BENDS => Err(error),
            _ => Ok(Self(found)),
        }
    }

    /// For the harmonic bend of `family`.
    pub fn of_harmonic<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        family: &CrossoverFamily,
    ) -> Result<Self, SiError> {
        Self::new(pes, system, family.beta_c, |at, _, faster| {
            family.fit.near(at * faster, 1.0)
        })
    }

    /// For the bend that `family` holds straight.
    pub fn of_straight<P: Pes>(
        pes: &mut P,
        system: &ColdSystem<'_>,
        family: &StraightFamily,
    ) -> Result<Self, SiError> {
        Self::new(pes, system, family.family().beta_c, |at, bend, faster| {
            family.ln_factor(&family.family().fit, at, 1.0, (bend, faster))
        })
    }
}

impl Source {
    /// The rate of `family` around `ratio`, with the modes across the path harmonic.
    pub fn of(family: &CrossoverFamily, ratio: f64) -> Result<Self, SiError> {
        let near = family.near(ratio)?;
        let share = family.fit.share_multiplied(ratio, near.ln_kappa);
        let shapes = [family.fit.clone(), family.fit.flat()];
        let farthest = family.orbits[family.orbits.len() - 1].ratio;
        Ok(Self {
            ways: (shapes.into_iter())
                .chain(family.dropped.iter().cloned())
                .map(|shape| Way { shape, bend: None })
                .collect(),
            flat: Some(1),
            share,
            coldest: if share == 1.0 {
                farthest
            } else {
                farthest.min(CrossoverFamily::REPEATED_FROM)
            },
        })
    }

    /// The rate averaged over the bend of `path`: that of the straight molecule along one
    /// coordinate, times a polynomial for the bend and the modes across. The other ways
    /// are those of [`BendPath::readings`].
    pub fn of_average(path: &BendPath, beta_c: f64) -> Result<Self, SiError> {
        let shape = Shape {
            ln_a: vec![path.ln_a()],
            h: vec![0.0],
            flat: false,
        };
        let coldest = AVERAGES_AT[AVERAGES_AT.len() - 1];
        let mut found = [const { Vec::new() }; BendPath::MANNERS];
        for at in AVERAGES_AT {
            let alone = shape.near(at, 1.0)?;
            let readings = path.readings(at * beta_c, coldest * beta_c)?;
            for (values, ln_kappa) in found.iter_mut().zip(readings) {
                values.push((at - 1.0, ln_kappa - alone));
            }
        }
        let range = [AVERAGES_AT[0] - 1.0, coldest - 1.0];
        let ways = (found.iter())
            .map(|values| {
                let bend = fit_polynomial(values.len() - 1, values, &[])?;
                Ok(Way {
                    shape: shape.clone(),
                    bend: Some((bend, range)),
                })
            })
            .collect::<Result<_, SiError>>()?;
        Ok(Self {
            ways,
            flat: None,
            share: 1.0,
            coldest,
        })
    }

    /// With the integral over a bend that is harmonic in the family.
    pub fn over_harmonic_bend(self, bends: &RestBends) -> Result<Self, SiError> {
        let share = self.share;
        self.over(bends, |shape, at, (_, faster)| {
            shape.near(at * faster, share)
        })
    }

    /// With the integral over the bend that `family` holds straight.
    pub fn over_straight_bend(
        self,
        bends: &RestBends,
        family: &StraightFamily,
    ) -> Result<Self, SiError> {
        let share = self.share;
        self.over(bends, |shape, at, held| {
            family.ln_factor(shape, at, share, held)
        })
    }

    fn over(
        mut self,
        bends: &RestBends,
        ln_factor: impl Fn(&Shape, f64, (f64, f64)) -> Result<f64, SiError>,
    ) -> Result<Self, SiError> {
        let coldest = bends.0[bends.0.len() - 1].0;
        self.coldest = self.coldest.min(coldest);
        for way in &mut self.ways {
            let mut found = Vec::with_capacity(bends.0.len());
            for (at, rest) in &bends.0 {
                let factor = |bend: f64, faster: f64| ln_factor(&way.shape, *at, (bend, faster));
                found.push((at - 1.0, rest.ln_mean(factor)?.0 - factor(0.0, 1.0)?));
            }
            let range = [found[0].0, found[found.len() - 1].0];
            way.bend = Some((fit_polynomial(found.len() - 1, &found, &[])?, range));
        }
        Ok(self)
    }

    /// The way with a flat barrier above the crossover.
    pub fn flat(&self) -> Option<usize> {
        self.flat
    }

    /// Largest `β/β_c` it can answer for.
    pub fn coldest(&self) -> f64 {
        self.coldest
    }

    /// How many ways there are to read the rate from the orbits. The first one is the
    /// value.
    pub fn ways(&self) -> usize {
        self.ways.len()
    }

    pub fn ln_kappa(&self, way: usize, ratio: f64) -> Result<f64, SiError> {
        let way = &self.ways[way];
        Ok(way.shape.near(ratio, self.share)? + way.bend(ratio))
    }

    /// One coordinate whose `ln A` is `ln_a` in powers of `β/β_c - 1`.
    #[cfg(test)]
    pub fn of_one_coordinate(ln_a: Vec<f64>) -> Self {
        let shape = Shape {
            ln_a,
            h: vec![0.0],
            flat: false,
        };
        Self {
            ways: vec![Way { shape, bend: None }],
            flat: None,
            share: 1.0,
            coldest: 2.0,
        }
    }

    /// The same with a second way that says the same and counts as `flat` says.
    #[cfg(test)]
    pub fn read_twice(mut self, flat: Option<usize>) -> Self {
        self.ways.push(self.ways[0].clone());
        Self { flat, ..self }
    }
}

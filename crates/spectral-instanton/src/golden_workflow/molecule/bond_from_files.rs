//! Two atoms from files.
//!
//! The files have the energy, the slope and the curvature of both states at one length of the bond,
//! and the rate is that of the two parabolas. A parabola has no end: one that curves up holds the
//! bond for ever, and one that bends down falls for ever. Real curves end in a flat limit. The rate
//! can be far from that of the parabolas in either case, and nothing in the files says how far, so
//! no such rate has an error. The numbers for the parabolas themselves stay in the row.

use super::*;

impl Molecule {
    /// Why the rate has no error, as a warning, for two atoms from files. Engines know the real
    /// curves, and more atoms have other vibrations that take the energy.
    pub(super) fn only_parabolas(&self) -> Option<String> {
        (self.engines.is_none() && self.modes() == 1).then(|| {
            "the rate of two atoms from files is that of two parabolas. A parabola has no bond that \
             breaks and no well that ends, and the files do not tell whether the product holds the \
             bond. The rate can be wrong by any factor, so it has no error. Engines for both \
             states have the real curves"
                .to_string()
        })
    }
}

fn without_errors(channels: Option<Vec<ChannelRecord>>) -> Option<Vec<ChannelRecord>> {
    let without = |channel| ChannelRecord {
        ln_error: None,
        ..channel
    };
    channels.map(|channels| channels.into_iter().map(without).collect())
}

impl GoldenRecord {
    /// The row with the warning of [`Molecule::only_parabolas`].
    pub(super) fn of_parabolas(self, warning: Option<String>) -> Self {
        let Some(warning) = warning.filter(|_| self.rate_per_s.is_some()) else {
            return self;
        };
        Self {
            status: "approximate",
            ln_rate_error: None,
            ln_rate_range: None,
            target_met: self.target_met.map(|_| false),
            channels: without_errors(self.channels),
            warning: joined([warning].into_iter().chain(self.warning)),
            ..self
        }
    }
}

impl EnergyRecord {
    /// The row with the warning of [`Molecule::only_parabolas`].
    pub(super) fn of_parabolas(self, warning: Option<String>) -> Self {
        let Some(warning) = warning.filter(|_| self.rate_per_s.is_some()) else {
            return self;
        };
        Self {
            status: "approximate",
            ln_error: None,
            channels: without_errors(self.channels),
            warning: joined([warning].into_iter().chain(self.warning)),
            ..self
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::two_atoms;
    use super::*;

    /// A product that bends down, one that is a line and one that bends up, and a reactant with
    /// levels. The rates are those of the parabolas.
    #[test]
    fn two_atoms_from_files_are_never_ok() {
        let omega = 2000.0 * INVERSE_CM;
        let coupling = 1e-3 * omega;
        for (curvature, was_ok) in [(-0.3, true), (0.0, true), (0.3, false)] {
            let molecule = two_atoms(omega, 3.5, 2.0, curvature);
            let (parabolas, _) = molecule.from_the_minimum(600.0, coupling, false);
            let row = molecule.thermal_row(600.0, coupling);
            assert_eq!(parabolas.status == "ok", was_ok, "{parabolas:?}");
            assert_eq!(row.status, "approximate");
            assert_eq!(row.ln_rate, parabolas.ln_rate);
            assert_eq!((row.ln_rate_error, row.ln_rate_range), (None, None));
            assert_ne!(row.target_met, Some(true));
            let channels = row.channels.unwrap();
            assert!(channels.iter().all(|channel| channel.ln_error.is_none()));
            assert_points_to_engines(row.warning);

            let energy = (4.0 * omega / KCAL_MOL, None);
            let parabolas = molecule.rows_on_the_surfaces([energy], coupling).remove(0);
            let row = molecule.energy_rows([energy], coupling).remove(0);
            assert_eq!(row.status, "approximate");
            assert!(row.rate_per_s.is_some());
            assert_eq!(row.rate_per_s, parabolas.rate_per_s);
            assert_eq!(row.ln_error, None);
            assert_points_to_engines(row.warning);
        }
    }

    fn assert_points_to_engines(warning: Option<String>) {
        let warning = warning.unwrap();
        for part in ["do not tell whether the product holds the bond", "Engines"] {
            assert!(warning.contains(part), "{warning}");
        }
    }
}

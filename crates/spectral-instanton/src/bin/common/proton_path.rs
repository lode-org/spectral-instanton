//! Sample a planar proton orbit on a uniform imaginary-time grid.
use std::io::Write;

pub fn write(
    coeff: &[f64],
    modes: usize,
    map: Option<spectral_instanton::ChirpMap>,
) -> Result<(), Box<dyn std::error::Error>> {
    let Some(path) = std::env::var_os("SI_PROTON_PATH") else {
        return Ok(());
    };
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(out, "tau_over_beta,x_bohr,y_bohr")?;
    for i in 0..2 * modes {
        let fraction = i as f64 / (2 * modes) as f64;
        let theta = std::f64::consts::TAU * fraction.min(1.0 - fraction);
        let phase = match &map {
            Some(map) => map.forward(theta)?,
            None => theta,
        };
        let xy = spectral_instanton::cosine_at(coeff, coeff.len() / 2, 2, &[phase]);
        writeln!(out, "{fraction:.17e},{:.17e},{:.17e}", xy[0], xy[1])?;
    }
    out.flush()?;
    Ok(())
}

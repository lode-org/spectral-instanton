The corrected rate of `[anharmonic]` has a new term for stiff vibrations across the path whose
frequency changes much along it. Their zero-point energy moves the path, and the first order
has only the beginning of that. `anharmonic.stiff_vibrations` is the rest, `ln_kappa` contains it, and a
quarter of its size is in the bar. The corrected rate at 150 K was 0.35 too low in `ln κ` and is now 0.05 too low,
on a model of four stiff vibrations and a soft bend. Where no path with that force is found, there is no corrected rate,
and `warning` says why. Rates without such vibrations keep their values, and no recommended
rate changes.

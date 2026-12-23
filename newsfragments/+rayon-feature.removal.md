Remove the Cargo feature `rayon`, which had no effect. The calculations that use several threads do so in every build; the crate documentation names them.

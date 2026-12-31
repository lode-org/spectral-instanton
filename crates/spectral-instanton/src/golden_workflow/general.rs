//! The general method for a golden-rule rate.
//!
//! The rate is a sum over closed paths that spend a part of the time on the first surface and
//! the rest on the second one. No well, no crossing point and no shape of a surface goes into
//! it, so it also has a rate where the other methods of `golden-rule` don't. The paths ask for
//! millions of energies, many more than an engine can give. They run on surfaces that are
//! learned from a few hundred calls of the engine.

// The option that uses these parts comes with the last of them.
#![allow(dead_code)]

mod kernel;
mod quadratic;
mod rate;
mod reference;
mod returns;
mod ring;
mod sampler;
mod surface;

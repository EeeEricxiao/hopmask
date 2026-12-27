//! HopMask CLAP audio effect.

#![deny(unsafe_op_in_unsafe_fn)]

mod abi;
#[cfg(test)]
mod allocation;
mod engine;
mod params;
mod resample;
#[cfg(test)]
mod tests;

const WEIGHTS: &[u8] = include_bytes!("../../src/hopmask/hopmask.hm");

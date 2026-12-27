//! Radix-2 FFT for the single transform size used by the filter bank.

use std::f64::consts::TAU;
use std::ops::{Add, Mul, Sub};

use crate::FFT;

#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct C {
    pub re: f32,
    pub im: f32,
}

impl C {
    pub const ZERO: Self = Self { re: 0., im: 0. };

    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    pub fn power(self) -> f32 {
        self.re * self.re + self.im * self.im
    }

    pub fn rotate(self, k: usize) -> Self {
        match k & 3 {
            0 => self,
            1 => Self {
                re: -self.im,
                im: self.re,
            },
            2 => Self {
                re: -self.re,
                im: -self.im,
            },
            _ => Self {
                re: self.im,
                im: -self.re,
            },
        }
    }
}

impl Add for C {
    type Output = Self;
    #[inline]
    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }
}
impl Sub for C {
    type Output = Self;
    #[inline]
    fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }
}
impl Mul for C {
    type Output = Self;
    #[inline]
    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }
}

pub(crate) struct Plan {
    roots: [C; FFT / 2],
    reverse: [usize; FFT],
}

impl Plan {
    pub fn new() -> Self {
        let roots = std::array::from_fn(|i| {
            let a = -TAU * i as f64 / FFT as f64;
            C {
                re: a.cos() as f32,
                im: a.sin() as f32,
            }
        });
        let reverse = std::array::from_fn(|i| i.reverse_bits() >> (usize::BITS - FFT.ilog2()));
        Self { roots, reverse }
    }

    pub fn transform(&self, x: &mut [C; FFT], inverse: bool) {
        for (i, &j) in self.reverse.iter().enumerate() {
            if i < j {
                x.swap(i, j);
            }
        }
        let mut size = 2;
        while size <= FFT {
            let stride = FFT / size;
            for block in x.chunks_exact_mut(size) {
                let (a, b) = block.split_at_mut(size / 2);
                for (i, (lo, hi)) in a.iter_mut().zip(b).enumerate() {
                    let root = self.roots[i * stride];
                    let v = *hi * if inverse { root.conj() } else { root };
                    let u = *lo;
                    *lo = u + v;
                    *hi = u - v;
                }
            }
            size *= 2;
        }
        if inverse {
            for sample in x {
                sample.re /= FFT as f32;
                sample.im /= FFT as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_tone_and_inverse() {
        let plan = Plan::new();
        let original = std::array::from_fn(|i| {
            let a = TAU * 37. * i as f64 / FFT as f64;
            C {
                re: a.cos() as f32,
                im: a.sin() as f32,
            }
        });
        let mut x = original;
        plan.transform(&mut x, false);
        for (k, v) in x.iter().enumerate() {
            let target = if k == 37 { FFT as f32 } else { 0. };
            assert!((v.re - target).abs() < 0.00008 && v.im.abs() < 0.00008);
        }
        plan.transform(&mut x, true);
        for (a, b) in x.iter().zip(original) {
            assert!((*a - b).power() < 3e-13);
        }
    }
}

//! Radix-2 FFT for the single transform size used by the filter bank.

use std::f64::consts::TAU;
use std::ops::{Add, Mul, Neg, Sub};

use crate::FFT;

#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct C<T = f32> {
    pub re: T,
    pub im: T,
}

impl<T: Neg<Output = T>> C<T> {
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
}

impl<T: Copy + Add<Output = T> + Mul<Output = T>> C<T> {
    pub fn power(self) -> T {
        self.re * self.re + self.im * self.im
    }
}

impl C {
    pub const ZERO: Self = Self { re: 0., im: 0. };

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

impl<T: Add<Output = T>> Add for C<T> {
    type Output = Self;
    #[inline]
    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }
}
impl<T: Sub<Output = T>> Sub for C<T> {
    type Output = Self;
    #[inline]
    fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }
}
impl<T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>> Mul for C<T> {
    type Output = Self;
    #[inline]
    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }
}

// Strong pure tones leave many bins close to the logarithmic floor. Use wide
// FFT accumulators so rounding in a loud bin does not move those features.
pub(crate) type Wide = C<f64>;

pub(crate) struct Plan {
    roots: [Wide; FFT / 2],
    reverse: [usize; FFT],
}

impl Plan {
    pub fn new() -> Self {
        let roots = std::array::from_fn(|i| {
            let a = -TAU * i as f64 / FFT as f64;
            C {
                re: a.cos(),
                im: a.sin(),
            }
        });
        let reverse = std::array::from_fn(|i| i.reverse_bits() >> (usize::BITS - FFT.ilog2()));
        Self { roots, reverse }
    }

    pub fn transform(&self, x: &mut [Wide; FFT], inverse: bool) {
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
                sample.re /= FFT as f64;
                sample.im /= FFT as f64;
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
                re: a.cos(),
                im: a.sin(),
            }
        });
        let mut x = original;
        plan.transform(&mut x, false);
        for (k, v) in x.iter().enumerate() {
            let target = if k == 37 { FFT as f64 } else { 0. };
            assert!((v.re - target).abs() < 1e-10 && v.im.abs() < 1e-10);
        }
        plan.transform(&mut x, true);
        for (a, b) in x.iter().zip(original) {
            assert!((*a - b).power() < 1e-28);
        }
    }
}

//! Rational clocks and linear-phase FIRs, centered on the requested sample.

use std::f64::consts::PI;

const RADIUS: u64 = 64;
const MAX_PHASES: u64 = 640;
const BETA: f64 = 10.0;

/// Duplicate the ring so any recent window can be borrowed as one slice.
/// Its zero initialization also represents samples before time zero.
pub(crate) struct History {
    values: Vec<f32>,
    mask: usize,
    pub(crate) count: u64,
}

impl History {
    pub(crate) fn new(needed: usize) -> Self {
        let n = needed.next_power_of_two();
        Self {
            values: vec![0.; 2 * n],
            mask: n - 1,
            count: 0,
        }
    }
    pub(crate) fn reset(&mut self) {
        self.values.fill(0.);
        self.count = 0;
    }
    #[inline]
    pub(crate) fn push(&mut self, value: f32) {
        let i = self.count as usize & self.mask;
        self.values[i] = value;
        self.values[i + self.mask + 1] = value;
        self.count += 1;
    }
    #[inline]
    pub(crate) fn get(&self, index: u64) -> f32 {
        debug_assert!(index < self.count && self.count - index <= self.mask as u64 + 1);
        self.values[index as usize & self.mask]
    }
    #[inline]
    fn window(&self, center: u64, radius: usize) -> &[f32] {
        debug_assert!(center + (radius as u64) < self.count);
        debug_assert!(self.count + radius as u64 - center <= self.mask as u64 + 1);
        let index = (center as usize).wrapping_sub(radius) & self.mask;
        &self.values[index..index + 2 * radius + 1]
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn i0(x: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = term;
    for k in 1..=32 {
        term *= 0.25 * x * x / f64::from(k * k);
        sum += term;
    }
    sum
}

fn taps(width: f64, radius: usize, phase: f64) -> Vec<f32> {
    let scale = 1. / i0(BETA);
    let coefficients = (0..=2 * radius)
        .map(|j| {
            let x = j as f64 - radius as f64 - phase;
            let window = 1. - (x / radius as f64).powi(2);
            if window < 0. {
                return 0.;
            }
            let lowpass = if x == 0. {
                width
            } else {
                (PI * x * width).sin() / (PI * x)
            };
            scale * i0(BETA * window.sqrt()) * lowpass
        })
        .collect::<Vec<_>>();
    let dc: f64 = coefficients.iter().sum();
    coefficients.iter().map(|&v| (v / dc) as f32).collect()
}

#[inline]
fn dot(samples: &[f32], kernel: &[f32]) -> f32 {
    // All non-trivial radii except those from fractional ratios need
    // one scalar tail sample. Independent lanes allow SIMD reductions.
    let mut lanes = [0.0; 8];
    let mut x = samples.chunks_exact(8);
    let mut h = kernel.chunks_exact(8);
    for (a, b) in x.by_ref().zip(h.by_ref()) {
        for i in 0..8 {
            lanes[i] += a[i] * b[i];
        }
    }
    let mut sum = lanes.iter().sum::<f32>();
    for (a, b) in x.remainder().iter().zip(h.remainder()) {
        sum += a * b;
    }
    sum
}

pub(crate) struct Converter {
    coefficients: Vec<f32>,
    pub(crate) radius: usize,
    next: u64,
    fraction: u64,
    numerator: u64,
    denominator: u64,
}

impl Converter {
    pub(crate) fn new(input: u64, output: u64) -> Self {
        let div = gcd(input, output);
        let denominator = output / div;
        let phases = denominator.min(MAX_PHASES);
        let width = 0.94 * input.min(output) as f64 / input as f64;
        let radius = if input == output {
            0
        } else {
            (RADIUS * input).div_ceil(input.min(output)) as usize
        };
        let coefficients = if radius == 0 {
            Vec::new()
        } else {
            // Fractional or unusual rates interpolate adjacent kernels, but
            // the clock remains exact at its original precision.
            let n = phases + u64::from(denominator > MAX_PHASES);
            let mut bank = Vec::with_capacity(n as usize * (2 * radius + 1));
            for phase in 0..n {
                bank.extend(taps(width, radius, phase as f64 / phases as f64));
            }
            bank
        };
        Self {
            coefficients,
            radius,
            next: 0,
            fraction: 0,
            numerator: input / div,
            denominator,
        }
    }
    pub(crate) fn reset(&mut self) {
        self.next = 0;
        self.fraction = 0;
    }
    #[inline]
    pub(crate) fn ready(&self, input: &History) -> bool {
        self.next + (self.radius as u64) < input.count
    }
    #[inline]
    pub(crate) fn read(&mut self, input: &History) -> f32 {
        if self.radius == 0 {
            self.next += 1;
            return input.get(self.next - 1);
        }
        let len = 2 * self.radius + 1;
        let window = input.window(self.next, self.radius);
        let at = |phase: u64| {
            let start = len * phase as usize;
            dot(window, &self.coefficients[start..start + len])
        };
        let result = if self.denominator <= MAX_PHASES {
            at(self.fraction)
        } else {
            let p = self.fraction * MAX_PHASES;
            let left = p / self.denominator;
            let t = (p % self.denominator) as f32 / self.denominator as f32;
            let a = at(left);
            a + (at(left + 1) - a) * t
        };
        self.fraction += self.numerator;
        self.next += self.fraction / self.denominator;
        self.fraction %= self.denominator;
        result
    }
}

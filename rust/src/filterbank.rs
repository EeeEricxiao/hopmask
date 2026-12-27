//! Causal analysis, band features and the two-hop overlap-add synthesis.

use crate::fft::{Plan, Wide, C};
use crate::network::{sigmoid, Features, Predictions};
use crate::{BANDS, FFT, HOP};
use std::f64::consts::FRAC_PI_2;

const BINS: usize = FFT / 2 + 1;
const FLOOR: f32 = 1e-10;
const SCALE: f32 = 1. / 256.;

type Spectrum = [C; BINS];

pub(crate) struct Memory {
    history: [f32; 3 * HOP],
    carry: [f32; HOP],
    past: [Spectrum; 2],
    power: [f32; BANDS],
}

impl Default for Memory {
    fn default() -> Self {
        Self {
            history: [0.; 3 * HOP],
            carry: [0.; HOP],
            past: [[C::ZERO; BINS]; 2],
            power: [FLOOR; BANDS],
        }
    }
}

pub(crate) struct Bank {
    plan: Plan,
    analysis: [f32; FFT],
    first: [f32; HOP],
    last: [f32; HOP],
}

fn span(band: usize) -> std::ops::Range<usize> {
    let (start, length) = match band {
        0..64 => (band, 1),
        64..96 => (64 + (band - 64) * 2, 2),
        _ => (128 + (band - 96) * 4, 4),
    };
    start..start + length
}

fn feature_frame(x: &Spectrum, state: &mut Memory) -> Features {
    let mean = x[..BINS - 1].iter().map(|v| v.power()).sum::<f32>() * (SCALE / 256.);
    let log_level = 0.5 * (mean + FLOOR).ln();
    std::array::from_fn(|b| {
        let bins = span(b);
        let scale = SCALE / bins.len() as f32;
        let mut p = 0.;
        let mut corr = C::ZERO;
        for k in bins {
            p += x[k].power();
            corr = corr + x[k] * state.past[0][k].rotate(k).conj();
        }
        let power = p * scale + FLOOR;
        let old = state.power[b];
        state.power[b] = power;
        let norm = scale / (power * old).sqrt();
        let u = 0.5 * power.ln();
        [
            (u + 6.) * 0.25,
            (u - log_level) / 3.,
            (u - 0.5 * old.ln()).clamp(-4., 4.) / 3.,
            corr.re * norm,
            corr.im * norm,
        ]
    })
}

fn combine(x: &Spectrum, state: &mut Memory, raw: &Predictions, outputs: usize) -> Spectrum {
    let mut result = [C::ZERO; BINS];
    for (band, coeff) in raw.iter().enumerate() {
        let primary = C {
            re: 1.2 * sigmoid(coeff[0]),
            im: 0.5 * coeff[1].tanh(),
        };
        let one = C {
            re: 0.4 * coeff[2].tanh(),
            im: 0.4 * coeff[3].tanh(),
        };
        let two = C {
            re: 0.4 * coeff[4].tanh(),
            im: 0.4 * coeff[5].tanh(),
        };
        let mut bins = span(band);
        if band == BANDS - 1 {
            bins.end = BINS;
        }
        for k in bins {
            let mut y = primary * x[k];
            if outputs == 6 {
                y = y + one * state.past[0][k].rotate(k) + two * state.past[1][k].rotate(2 * k);
            }
            result[k] = y;
        }
    }
    // Imaginary DC and Nyquist cannot contribute to real synthesis.
    result[0].im = 0.;
    result[BINS - 1].im = 0.;
    state.past[1] = state.past[0];
    state.past[0] = *x;
    result
}

impl Bank {
    pub fn new() -> Self {
        let leading = |i: usize| (FRAC_PI_2 * (i as f64 + 0.5) / (3 * HOP) as f64).sin();
        let angle = |i: usize| FRAC_PI_2 * (i as f64 + 0.5) / HOP as f64;
        let last = std::array::from_fn(|i| angle(i).cos() as f32);
        let analysis = std::array::from_fn(|i| {
            if i < 3 * HOP {
                leading(i) as f32
            } else {
                last[i - 3 * HOP]
            }
        });
        let first = std::array::from_fn(|i| {
            let s = angle(i).sin();
            (s * s / leading(2 * HOP + i)) as f32
        });
        Self {
            plan: Plan::new(),
            analysis,
            first,
            last,
        }
    }

    pub fn analyze(&self, input: &[f32; HOP], state: &mut Memory) -> (Spectrum, Features) {
        let mut x = [Wide::default(); FFT];
        for ((value, &s), w) in x
            .iter_mut()
            .zip(state.history.iter().chain(input))
            .zip(self.analysis.iter())
        {
            value.re = f64::from(s * w);
        }
        state.history.copy_within(HOP.., 0);
        state.history[2 * HOP..].copy_from_slice(input);
        self.plan.transform(&mut x, false);
        let bins = std::array::from_fn(|i| C {
            re: x[i].re as f32,
            im: x[i].im as f32,
        });
        let features = feature_frame(&bins, state);
        (bins, features)
    }

    pub fn synthesize(
        &self,
        x: &Spectrum,
        state: &mut Memory,
        raw: &Predictions,
        outputs: usize,
    ) -> [f32; HOP] {
        let filtered = combine(x, state, raw, outputs);
        let mut y = [Wide::default(); FFT];
        for (out, v) in y.iter_mut().zip(filtered) {
            *out = Wide {
                re: f64::from(v.re),
                im: f64::from(v.im),
            };
        }
        for i in 1..BINS - 1 {
            y[FFT - i] = y[i].conj();
        }
        self.plan.transform(&mut y, true);
        std::array::from_fn(|i| {
            let result = y[2 * HOP + i].re as f32 * self.first[i] + state.carry[i];
            state.carry[i] = y[3 * HOP + i].re as f32 * self.last[i];
            result
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coherence_and_change_are_causal() {
        let mut state = Memory::default();
        let x = [C { re: 0.1, im: -0.2 }; BINS];
        let a = feature_frame(&x, &mut state);
        assert!(a.iter().all(|v| v[3] == 0. && v[4] == 0.));
        state.past[0] = x;
        let y = std::array::from_fn(|k| x[k].rotate(k));
        let b = feature_frame(&y, &mut state);
        for v in b {
            assert!(v[2].abs() < 1e-6 && (v[3] - 1.).abs() < 1e-5 && v[4].abs() < 1e-6);
        }
    }
}

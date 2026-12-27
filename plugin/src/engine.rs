//! Lock-free, single-owner host audio state. All storage is sized at activation.

use super::resample::{Converter, History};
use hopmask::{Processor, HOP, RATE};

const UNITS: u64 = 1_000_000;
const MODEL_HZ: u64 = (RATE as u64) * UNITS;

pub(crate) trait Filter {
    /// The first result belongs to negative time and will be discarded.
    fn hop(&mut self, x: &[f32; HOP]) -> [f32; HOP];
    fn reset(&mut self);
}

impl Filter for Processor {
    fn hop(&mut self, x: &[f32; HOP]) -> [f32; HOP] {
        // Input was sanitized twice, including after resampling overshoots.
        self.process_hop(x).unwrap_or([0.; HOP])
    }
    fn reset(&mut self) {
        Processor::reset(self);
    }
}

pub(crate) struct Engine<F = Processor> {
    filter: F,
    to_model: Converter,
    to_host: Converter,
    input: History,
    wet: History,
    block: [f32; HOP],
    position: usize,
    primed: bool,
    latency: u32,
    tail: u32,
    mix: f32,
    slew: f32,
}

fn sanitize(value: f32) -> f32 {
    // Avoid subnormal arithmetic without changing the host's FP flags.
    if value.is_finite() && value.abs() >= 1e-18 {
        value.clamp(-16., 16.)
    } else {
        0.
    }
}

impl<F: Filter> Engine<F> {
    pub(crate) fn new(hz: f64, filter: F) -> Option<Self> {
        if !(1_000.0..=768_000.0).contains(&hz) {
            return None;
        }
        let rate = (hz * UNITS as f64).round() as u64;
        let to_model = Converter::new(rate, MODEL_HZ);
        let to_host = Converter::new(MODEL_HZ, rate);
        let host_samples = |n: usize| (n as u64 * rate).div_ceil(MODEL_HZ) as u32;
        let latency = to_model.radius as u32 + host_samples(2 * HOP + to_host.radius);
        // Four analysis hops, two retained spectra, overlap-add and FIR support.
        let tail = latency + to_model.radius as u32 + host_samples(7 * HOP + to_host.radius) + 2;
        let input = History::new((latency as usize + 1).max(2 * to_model.radius + 1));
        let wet = History::new(2 * to_host.radius + HOP + 2 * MODEL_HZ.div_ceil(rate) as usize + 2);
        Some(Self {
            filter,
            to_model,
            to_host,
            input,
            wet,
            block: [0.; HOP],
            position: 0,
            primed: false,
            latency,
            tail,
            mix: 0.,
            slew: 200. / hz as f32,
        })
    }

    pub(crate) fn latency(&self) -> u32 {
        self.latency
    }
    pub(crate) fn tail(&self) -> u32 {
        self.tail
    }

    pub(crate) fn reset(&mut self) {
        self.to_model.reset();
        self.to_host.reset();
        self.input.reset();
        self.wet.reset();
        self.filter.reset();
        self.position = 0;
        self.primed = false;
        self.block.fill(0.);
        self.mix = 0.;
    }

    #[inline]
    pub(crate) fn sample(&mut self, input: f32, target: f32) -> f32 {
        let n = self.input.count;
        self.input.push(sanitize(input));
        while self.to_model.ready(&self.input) {
            self.block[self.position] = sanitize(self.to_model.read(&self.input));
            self.position += 1;
            if self.position == HOP {
                let block = self.filter.hop(&self.block);
                if self.primed {
                    for sample in block {
                        self.wet.push(sample);
                    }
                }
                self.primed = true;
                self.position = 0;
            }
        }

        if n == 0 {
            self.mix = target;
        } else {
            self.mix += (target - self.mix).clamp(-self.slew, self.slew);
        }
        let Some(k) = n.checked_sub(u64::from(self.latency)) else {
            return 0.;
        };
        debug_assert!(self.to_host.ready(&self.wet));
        // Even at 0% mix both the recurrent model and the resampler advance.
        let wet = self.to_host.read(&self.wet);
        let dry = self.input.get(k);
        dry * (1. - self.mix) + wet * self.mix
    }
}

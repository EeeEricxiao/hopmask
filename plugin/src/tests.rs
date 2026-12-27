use super::{
    engine::{Engine, Filter},
    WEIGHTS,
};
use hopmask::{Model, HOP};
use std::f64::consts::TAU;
const RATES: [u32; 10] = [
    16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 88_200, 96_000, 176_400, 192_000,
];

/// An identity filter with the same block alignment contract as Processor.
struct Identity([f32; HOP]);

impl Filter for Identity {
    fn hop(&mut self, x: &[f32; HOP]) -> [f32; HOP] {
        std::mem::replace(&mut self.0, *x)
    }
    fn reset(&mut self) {
        self.0.fill(0.);
    }
}

fn identity(rate: u32) -> Engine<Identity> {
    Engine::new(rate as f64, Identity([0.; HOP])).unwrap()
}

#[test]
fn integer_latency_and_bypass_hold_across_ring_wraps() {
    for (rate, expected) in RATES
        .into_iter()
        .zip([256, 530, 576, 768, 1059, 1152, 2117, 2304, 4234, 4608])
    {
        let mut engine = identity(rate);
        let delay = engine.latency() as usize;
        assert_eq!(delay, expected, "at {rate}");
        let input = |n: usize| ((n * 223 % 1009) as f32 - 503.) / 500.;
        for i in 0..rate as usize + 1003 {
            let y = engine.sample(input(i), 0.);
            assert_eq!(y, i.checked_sub(delay).map_or(0., input));
        }
        engine.reset();
        let center = 1007;
        let y: Vec<_> = (0..2 * center + delay)
            .map(|i| engine.sample(f32::from(i == center), 1.))
            .collect();
        let peak = y
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap()
            .0;
        assert_eq!(peak, center + delay, "at {rate}");
    }
}

#[test]
fn bandlimited_round_trip() {
    for rate in RATES.into_iter().skip(1) {
        let mut engine = identity(rate);
        let latency = engine.latency() as usize;
        for freq in [0., 320., 2200., 5000., 7000., 8000., 8500., 10_000.] {
            engine.reset();
            let x = |i: usize| (TAU * freq * i as f64 / f64::from(rate)).cos();
            let mut err = 0.;
            let mut count = 0;
            for i in 0..latency + (rate as usize / 10) {
                let y = engine.sample(x(i) as f32, 1.);
                if i >= 2 * latency {
                    let target = if freq <= 7000. { x(i - latency) } else { 0. };
                    err += (f64::from(y) - target).powi(2);
                    count += 1;
                }
            }
            let db = 10. * (err / f64::from(count)).log10();
            assert!(db < -85., "{rate} Hz host at {freq} Hz: {db} dBFS");
        }
    }
}

#[test]
fn exact_model_rate_matches_offline_and_reset() {
    let model = Model::from_bytes(WEIGHTS).unwrap();
    let mut engine = Engine::new(16000., model.processor()).unwrap();
    for len in [1, 127, 128, 129, 1007, 16_037] {
        let x = (0..len)
            .map(|n| (n as f32 * 0.034).sin() * 0.2)
            .collect::<Vec<_>>();
        let expected = model.enhance(&x).unwrap();
        engine.reset();
        let actual = x
            .into_iter()
            .chain(std::iter::repeat_n(0., 256))
            .map(|v| engine.sample(v, 1.))
            .collect::<Vec<_>>();
        assert!(actual[..256].iter().all(|&y| y == 0.));
        assert_eq!(&actual[256..], expected);
    }
}

#[test]
fn nonfinite_inputs_do_not_poison_future_audio() {
    let mut engine = identity(44100);
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        engine.sample(x, 1.);
    }
    for i in 0..6000 {
        let y = engine.sample(0.1, 1.);
        assert!(y.is_finite());
        if i > 4000 {
            assert!((y - 0.1).abs() < 1e-6);
        }
    }
    for rate in [0., -1., f64::INFINITY, f64::NAN, 768_001.] {
        assert!(Engine::new(rate, Identity([0.; HOP])).is_none());
    }
}

#[test]
fn crossfade_reaches_both_endpoints_with_state_kept_warm() {
    let model = Model::from_bytes(WEIGHTS).unwrap();
    let mut blended = Engine::new(48_000., model.processor()).unwrap();
    let mut reference = Engine::new(48_000., model.processor()).unwrap();
    for i in 0..12_000 {
        let x = (i as f32 * 0.04).sin();
        let target = f32::from((3000..8000).contains(&i));
        let y = blended.sample(x, target);
        let wet = reference.sample(x, 1.);
        if (3240..8000).contains(&i) {
            assert_eq!(y, wet);
        }
        if i >= 8240 {
            assert_eq!(y, ((i - 1152) as f32 * 0.04).sin());
        }
    }
}
#[test]
fn fractional_and_telephone_clocks_preserve_the_timeline() {
    for rate in [
        1_000., 1234.5678, 8_000., 11_025., 12345.678, 15999.9, 16000.1, 45678.901, 123456.78,
        384000., 768000.,
    ] {
        let mut engine = Engine::new(rate, Identity([0.; HOP])).unwrap();
        let lag = engine.latency() as usize;
        let tone = |i: usize| (TAU * (0.21 * rate.min(16000.)) * i as f64 / rate).sin();
        let mut peak: f64 = 0.;
        for n in 0..(3 * lag + 5971) {
            let y = engine.sample(tone(n) as f32, 1.);
            if n >= 2 * lag {
                peak = peak.max((f64::from(y) - tone(n - lag)).abs());
            }
        }
        assert!(peak < 1e-4, "{rate} Hz peak error = {peak}");
    }
}

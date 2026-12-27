//! Real-time, single-channel speech enhancement at 16 kHz.
//!
//! Load a [`Model`] once, then create a [`Stream`] for each independent audio
//! source. [`Processor`] exposes the lower-level, one-hop interface with its
//! startup delay. Neither processing API allocates on the audio path.

#![deny(unsafe_code)]

mod fft;
mod filterbank;
mod network;
mod stream;
mod weights;

// Only the unique, module-local WebAssembly export names require unsafe attributes.
#[cfg(target_arch = "wasm32")]
#[allow(unsafe_code)]
mod wasm;

pub use stream::Stream;

use std::fmt;
use std::sync::Arc;

use filterbank::{Bank, Memory};
use network::{Network, Recurrent};
use weights::Weights;

/// Mono PCM samples per second.
pub const RATE: u32 = 16_000;
/// Samples per frame shift and alignment delay.
pub const HOP: usize = 128;
/// Non-negative frequency bins of the 512-point analysis transform.
pub const BINS: usize = FFT / 2 + 1;
/// Upper bound for a v1 weight file.
pub const MAX_MODEL_BYTES: usize = weights::MAX_BYTES;
const FFT: usize = 4 * HOP;
const BANDS: usize = 128;

/// Recoverable model, input and stream errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// Unknown model, incompatible header, wrong dimensions or incorrect length.
    Format,
    /// The payload does not match its stored CRC.
    Checksum,
    /// The decoded network contains a non-finite or out-of-range weight.
    Parameter,
    /// A sample was outside [-16, 16] or was not finite.
    InvalidAudio,
    /// Insufficient output space. No input was consumed.
    BufferTooSmall,
    /// Input has ended. Reset this stream before feeding another utterance.
    Finished,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::Format => "unsupported or malformed HopMask model",
            Error::Checksum => "model payload checksum mismatch",
            Error::Parameter => "non-finite or out-of-range model parameter",
            Error::InvalidAudio => "expected finite audio samples in [-16, 16]",
            Error::BufferTooSmall => "output buffer too small",
            Error::Finished => "stream already finished, call reset before reuse",
        })
    }
}
impl std::error::Error for Error {}

struct Inner {
    network: Network,
    bank: Bank,
}

/// Validated weights and precomputed transforms, shared across independent streams.
#[derive(Clone)]
pub struct Model(Arc<Inner>);

impl Model {
    /// Decode and validate a complete portable .hm file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let params = Weights::decode(bytes)?;
        Ok(Self(Arc::new(Inner {
            network: Network::read(params),
            bank: Bank::new(),
        })))
    }

    /// Model family, one of "magnitude", "phase" or "complex".
    pub fn architecture(&self) -> &'static str {
        match self.0.network.outputs {
            1 => "magnitude",
            2 => "phase",
            _ => "complex",
        }
    }

    /// Create independent fixed-hop state without copying the weights.
    pub fn processor(&self) -> Processor {
        Processor {
            model: self.clone(),
            memory: Memory::default(),
            recurrent: Recurrent::default(),
        }
    }

    /// Accept arbitrary block lengths and flush a length-preserving tail.
    pub fn stream(&self) -> Stream {
        Stream::new(self.processor())
    }

    /// Process one utterance, compensating delay and preserving exact length.
    pub fn enhance(&self, input: &[f32]) -> Result<Vec<f32>, Error> {
        let mut output = vec![0.; input.len()];
        let mut stream = self.stream();
        let n = stream.push(input, &mut output)?;
        let tail = stream.finish(&mut output[n..])?;
        debug_assert_eq!(n + tail, input.len());
        Ok(output)
    }
}

fn check_audio(input: &[f32]) -> Result<(), Error> {
    if input.iter().all(|x| x.is_finite() && x.abs() <= 16.) {
        Ok(())
    } else {
        Err(Error::InvalidAudio)
    }
}

/// The filter equation for one bin, before the inverse FFT and overlap-add.
///
/// Each pair contains the real and imaginary components, in that order.
/// For DC and Nyquist, only the real part of the sum reaches synthesis.
#[derive(Clone, Copy, Default, Debug)]
#[repr(C)]
pub struct BinTrace {
    /// Current, preceding and two-hops-old spectra rotated into the current frame.
    pub aligned: [[f32; 2]; 3],
    /// Bounded complex multipliers for the three spectra. Missing taps are zero.
    pub coefficients: [[f32; 2]; 3],
    /// Sum of complex products after enforcing real DC and Nyquist.
    pub filtered: [f32; 2],
}

/// Low-level interface for hosts with fixed 128-sample blocks.
///
/// The first output covers negative time. Discard it and supply one extra
/// zero input at EOF for the last real block. For arbitrary slices use [`Stream`].
pub struct Processor {
    model: Model,
    memory: Memory,
    recurrent: Recurrent,
}

impl Processor {
    /// Clear analysis history, past spectra, recurrent state and synthesis tail.
    pub fn reset(&mut self) {
        self.memory = Memory::default();
        self.recurrent = Recurrent::default();
    }

    /// Invalid input is rejected before the state changes.
    pub fn process_hop(&mut self, input: &[f32; HOP]) -> Result<[f32; HOP], Error> {
        check_audio(input)?;
        Ok(self.process_valid(input))
    }

    fn process_valid(&mut self, input: &[f32; HOP]) -> [f32; HOP] {
        self.run(input, None)
    }

    /// Process one hop and capture the actual pre-synthesis filter equation.
    ///
    /// This advances the same stream as [`Self::process_hop`]. The trace at
    /// index k describes a frequency of k times 31.25 Hz. On error both the
    /// destination and all processor state are left unchanged.
    pub fn process_traced(
        &mut self,
        input: &[f32; HOP],
        trace: &mut [BinTrace; BINS],
    ) -> Result<[f32; HOP], Error> {
        check_audio(input)?;
        Ok(self.run(input, Some(trace)))
    }

    fn run(&mut self, input: &[f32; HOP], trace: Option<&mut [BinTrace; BINS]>) -> [f32; HOP] {
        let inner = &self.model.0;
        let (spectrum, features) = inner.bank.analyze(input, &mut self.memory);
        let coeff = inner.network.forward(&features, &mut self.recurrent);
        inner.bank.synthesize(
            &spectrum,
            &mut self.memory,
            &coeff,
            inner.network.outputs,
            trace,
        )
    }
}

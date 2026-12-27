//! Arbitrary-chunk adapter for the delayed fixed-hop processor.

use crate::{check_audio, Error, Processor, HOP};

/// A length-preserving stream with an explicit end-of-input operation.
///
/// Check [`Stream::output_len`] before [`Stream::push`], then call
/// [`Stream::finish`] once. All error paths leave stream state unchanged.
pub struct Stream {
    processor: Processor,
    buffer: [f32; HOP],
    filled: usize,
    primed: bool,
    finished: bool,
}

impl Stream {
    pub(crate) fn new(processor: Processor) -> Self {
        Self {
            processor,
            buffer: [0.; HOP],
            filled: 0,
            primed: false,
            finished: false,
        }
    }

    /// Number of samples the next chunk will emit, excluding the final tail.
    pub fn output_len(&self, incoming: usize) -> usize {
        let hops = incoming.saturating_add(self.filled) / HOP;
        hops.saturating_sub(usize::from(!self.primed)) * HOP
    }

    /// Samples held for future output. At most 255.
    pub fn pending(&self) -> usize {
        self.filled + usize::from(self.primed) * HOP
    }

    /// Consume all input or return an error. Writes only the returned prefix.
    pub fn push(&mut self, mut input: &[f32], output: &mut [f32]) -> Result<usize, Error> {
        if self.finished {
            return Err(Error::Finished);
        }
        let expected = self.output_len(input.len());
        if output.len() < expected {
            return Err(Error::BufferTooSmall);
        }
        check_audio(input)?;
        let mut n = 0;
        while !input.is_empty() {
            let take = (HOP - self.filled).min(input.len());
            self.buffer[self.filled..self.filled + take].copy_from_slice(&input[..take]);
            self.filled += take;
            input = &input[take..];
            if self.filled == HOP {
                let y = self.processor.process_valid(&self.buffer);
                if self.primed {
                    output[n..n + HOP].copy_from_slice(&y);
                    n += HOP;
                }
                self.primed = true;
                self.filled = 0;
            }
        }
        debug_assert_eq!(n, expected);
        Ok(n)
    }

    /// Flush the final block and any partial tail. Needs [`Stream::pending`] samples.
    pub fn finish(&mut self, output: &mut [f32]) -> Result<usize, Error> {
        if self.finished {
            return Err(Error::Finished);
        }
        let total = self.pending();
        if output.len() < total {
            return Err(Error::BufferTooSmall);
        }
        let mut n = 0;
        if self.filled != 0 {
            self.buffer[self.filled..].fill(0.);
            let y = self.processor.process_valid(&self.buffer);
            if self.primed {
                output[..HOP].copy_from_slice(&y);
                n = HOP;
            }
        }
        if n < total {
            let last = self.processor.process_valid(&[0.; HOP]);
            output[n..total].copy_from_slice(&last[..total - n]);
        }
        self.primed = false;
        self.filled = 0;
        self.finished = true;
        Ok(total)
    }

    /// Forget the current utterance and start a new one with the same weights.
    pub fn reset(&mut self) {
        self.processor.reset();
        self.buffer.fill(0.);
        self.primed = false;
        self.filled = 0;
        self.finished = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::fixture;
    use crate::Model;

    fn source(n: usize) -> Vec<f32> {
        (0..n).map(|i| (i as f32 * 0.023).cos()).collect()
    }

    #[test]
    fn zero_weights_are_exactly_the_gain_control_within_fft_precision() {
        let audio = source(1003);
        for outputs in [1, 2, 6] {
            let model = Model::from_bytes(&fixture(outputs, 0.)).unwrap();
            let y = model.enhance(&audio).unwrap();
            assert_eq!(audio.len(), y.len());
            for (&x, v) in audio.iter().zip(y) {
                assert!((x * 0.6 - v).abs() < 4e-7);
            }
        }
    }

    #[test]
    fn chunk_boundaries_reset_and_drain() {
        let model = Model::from_bytes(&fixture(6, 0.)).unwrap();
        let mut stream = model.stream();
        for length in [0, 1, 127, 128, 129, 255, 256, 257, 913] {
            let input = source(length);
            let expected = model.enhance(&input).unwrap();
            for size in [1, 13, 128, 137, 512] {
                stream.reset();
                let mut output = vec![f32::NAN; length + 1];
                let mut n = 0;
                let mut consumed = 0;
                for chunk in input.chunks(size) {
                    let predicted = stream.output_len(chunk.len());
                    let wrote = stream.push(chunk, &mut output[n..]).unwrap();
                    assert_eq!(predicted, wrote);
                    n += wrote;
                    consumed += chunk.len();
                    assert_eq!(stream.pending(), consumed - n);
                    assert!(stream.pending() < 2 * HOP);
                }
                n += stream.finish(&mut output[n..]).unwrap();
                assert_eq!(stream.pending(), 0);
                assert_eq!(n, length);
                assert_eq!(output[..n], expected);
                assert!(output[n].is_nan());
                assert_eq!(stream.finish(&mut []), Err(Error::Finished));
                assert_eq!(stream.push(&[], &mut []), Err(Error::Finished));
            }
        }
    }

    #[test]
    fn failures_are_atomic() {
        let model = Model::from_bytes(&fixture(1, 0.)).unwrap();
        let mut s = model.stream();
        let input = source(3 * HOP);
        let mut y = [0.; 3 * HOP];
        assert_eq!(s.push(&input[..HOP], &mut []), Ok(0));
        assert_eq!(
            s.push(&input[HOP..], &mut y[..HOP]),
            Err(Error::BufferTooSmall)
        );
        assert_eq!(s.finish(&mut []), Err(Error::BufferTooSmall));
        let mut bad = input.clone();
        bad[2 * HOP] = f32::NAN;
        assert_eq!(s.push(&bad, &mut y), Err(Error::InvalidAudio));
        assert_eq!(s.pending(), HOP);
        assert_eq!(s.push(&input[HOP..], &mut y), Ok(2 * HOP));
        s.finish(&mut y[2 * HOP..]).unwrap();
        assert_eq!(y.as_slice(), model.enhance(&input).unwrap());
    }
}

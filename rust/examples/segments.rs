//! Demonstrate stream reuse across utterances with 10 ms input callbacks.
//!
//! Input is a little-endian u32 segment count followed by that many
//! [u32 sample count, mono f32 samples...] records. Output is the concatenation
//! of the enhanced segments as raw mono f32. See tools/continuity.py.

use hopmask::{Model, HOP, MAX_MODEL_BYTES};
use std::error::Error;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};

const CALLBACK: usize = 160;

fn count(input: &mut impl Read) -> io::Result<usize> {
    let mut buf = [0; 4];
    input.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf) as usize)
}

fn emit(output: &mut impl Write, samples: &[f32]) -> io::Result<()> {
    for sample in samples {
        output.write_all(&sample.to_le_bytes())?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args_os().nth(1).ok_or("expected a model path")?;
    let mut weights = Vec::new();
    File::open(path)?
        .take(MAX_MODEL_BYTES as u64 + 1)
        .read_to_end(&mut weights)?;
    let mut stream = Model::from_bytes(&weights)?.stream();
    let mut input = BufReader::new(io::stdin().lock());
    let mut output = BufWriter::new(io::stdout().lock());
    let mut bytes = [0; 4 * CALLBACK];
    let mut audio = [0f32; CALLBACK];
    let mut enhanced = [0f32; CALLBACK + HOP];
    for _ in 0..count(&mut input)? {
        stream.reset();
        let length = count(&mut input)?;
        let mut produced = 0;
        let mut remaining = length;
        while remaining > 0 {
            let n = remaining.min(CALLBACK);
            input.read_exact(&mut bytes[..4 * n])?;
            for (sample, raw) in audio.iter_mut().zip(bytes[..4 * n].chunks_exact(4)) {
                *sample = f32::from_le_bytes(raw.try_into()?);
            }
            let m = stream.push(&audio[..n], &mut enhanced)?;
            emit(&mut output, &enhanced[..m])?;
            remaining -= n;
            produced += m;
        }
        let m = stream.finish(&mut enhanced)?;
        emit(&mut output, &enhanced[..m])?;
        if produced + m != length {
            return Err("duration changed".into());
        }
    }
    output.flush()?;
    if input.read(&mut bytes[..1])? != 0 {
        return Err("unexpected trailing bytes".into());
    }
    Ok(())
}

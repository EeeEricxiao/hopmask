//! Report per-hop wall time in microseconds. Feed complete raw f32le frames on stdin.

use hopmask::{Model, HOP, MAX_MODEL_BYTES};
use std::error::Error;
use std::fs::File;
use std::hint::black_box;
use std::io::{self, Read};
use std::time::Instant;

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args_os().nth(1).ok_or("supply model file")?;
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_MODEL_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    let model = Model::from_bytes(&bytes)?;
    let mut processor = model.processor();

    let mut raw = vec![];
    io::stdin()
        .take(64 * 1024 * 1024 + 1)
        .read_to_end(&mut raw)?;
    if raw.is_empty() || raw.len() % (4 * HOP) != 0 {
        return Err("supply whole 128-sample f32le frames (max 64 MiB)".into());
    }
    let samples: Vec<f32> = raw
        .chunks_exact(4)
        .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
        .collect();
    let warm: &[f32; HOP] = samples[..HOP].try_into()?;
    for _ in 0..1024 {
        black_box(processor.process_hop(black_box(warm))?);
    }
    processor.reset();
    let mut times = Vec::with_capacity(samples.len() / HOP);
    for block in samples.chunks_exact(HOP) {
        let frame: &[f32; HOP] = block.try_into()?;
        let start = Instant::now();
        black_box(processor.process_hop(black_box(frame))?);
        times.push(start.elapsed().as_secs_f64() * 1e6);
    }
    println!("{times:?}");
    Ok(())
}

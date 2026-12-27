//! File and pipe front end. Use `--raw` for little-endian float32 stdin/stdout.

use hopmask::{Model, HOP, MAX_MODEL_BYTES, RATE};
use std::env;
use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const CHUNK: usize = 8 * HOP;

fn u16_at(buf: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(buf[i..i + 2].try_into().unwrap())
}
fn u32_at(buf: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(buf[i..i + 4].try_into().unwrap())
}

/// Find the data payload and leave the reader at its first byte.
fn wave_data(file: &mut (impl Read + Seek)) -> Result<u32> {
    let available = file.seek(SeekFrom::End(0))?;
    file.rewind()?;
    let mut riff = [0; 12];
    file.read_exact(&mut riff)?;
    let end = u64::from(u32_at(&riff, 4)) + 8;
    if &riff[..4] != b"RIFF" || &riff[8..] != b"WAVE" || end > available {
        return Err("expected an intact RIFF/WAVE container".into());
    }
    let mut format = false;
    let mut pos = 12;
    while pos + 8 <= end {
        let mut chunk = [0; 8];
        file.read_exact(&mut chunk)?;
        let len = u32_at(&chunk, 4);
        pos += 8 + u64::from(len) + u64::from(len & 1);
        if pos > end {
            return Err("truncated WAV chunk".into());
        }
        match &chunk[..4] {
            b"fmt " => {
                if format || len < 16 {
                    return Err("invalid WAV format chunk".into());
                }
                let mut fmt = [0; 16];
                file.read_exact(&mut fmt)?;
                if u16_at(&fmt, 0) != 1
                    || u16_at(&fmt, 2) != 1
                    || u32_at(&fmt, 4) != RATE
                    || u32_at(&fmt, 8) != 2 * RATE
                    || u16_at(&fmt, 12) != 2
                    || u16_at(&fmt, 14) != 16
                {
                    return Err("expected mono 16 kHz signed PCM16 input".into());
                }
                format = true;
            }
            b"data" => {
                if !format || len % 2 != 0 || len == 0 {
                    return Err("invalid WAV audio payload".into());
                }
                return Ok(len);
            }
            _ => {}
        }
        file.seek(SeekFrom::Start(pos))?;
    }
    Err("no WAV data".into())
}

fn wave_header(out: &mut impl Write, bytes: u32) -> io::Result<()> {
    out.write_all(b"RIFF")?;
    out.write_all(&(bytes + 36).to_le_bytes())?;
    out.write_all(b"WAVEfmt \x10\0\0\0\x01\0\x01\0")?;
    out.write_all(&RATE.to_le_bytes())?;
    out.write_all(&(RATE * 2).to_le_bytes())?;
    out.write_all(b"\x02\0\x10\0data")?;
    out.write_all(&bytes.to_le_bytes())
}

fn convert(
    model: &Model,
    input: &mut impl Read,
    output: &mut impl Write,
    raw: bool,
) -> Result<u64> {
    let mut stream = model.stream();
    let mut buf = [0u8; 4 * CHUNK];
    let mut audio = [0f32; CHUNK];
    let mut result = [0f32; CHUNK + HOP];
    let mut clipped = 0;
    let width = if raw { 4 } else { 2 };
    let mut leftover = 0;
    loop {
        let nbytes = input.read(&mut buf[leftover..width * CHUNK])?;
        let total = leftover + nbytes;
        let complete = total / width;
        let n = if nbytes == 0 {
            if leftover != 0 {
                return Err("partial PCM sample at end of input".into());
            }
            stream.finish(&mut result)?
        } else {
            for (v, bytes) in audio.iter_mut().zip(buf[..total].chunks_exact(width)) {
                *v = if raw {
                    f32::from_le_bytes(bytes.try_into().unwrap())
                } else {
                    f32::from(i16::from_le_bytes(bytes.try_into().unwrap())) / 32768.
                };
            }
            leftover = total % width;
            buf.copy_within(complete * width..total, 0);
            stream.push(&audio[..complete], &mut result)?
        };
        for &v in &result[..n] {
            if raw {
                output.write_all(&v.to_le_bytes())?;
            } else {
                let pcm = (v * 32768.).round();
                clipped += u64::from(!(-32768.0..=32767.0).contains(&pcm));
                output.write_all(&(pcm as i16).to_le_bytes())?;
            }
        }
        if raw && n > 0 {
            // A streaming pipe consumer may wait for this block before writing more.
            output.flush()?;
        }
        if nbytes == 0 {
            break;
        }
    }
    output.flush()?;
    Ok(clipped)
}

fn wave_file(model: &Model, src: &Path, dst: &Path) -> Result<()> {
    let mut input = BufReader::new(File::open(src)?);
    let bytes = wave_data(&mut input)?;
    let mut output = BufWriter::new(OpenOptions::new().create_new(true).write(true).open(dst)?);
    wave_header(&mut output, bytes)?;
    let mut payload = input.take(u64::from(bytes));
    let clipped = convert(model, &mut payload, &mut output, false)?;
    if payload.limit() != 0 {
        return Err("input changed during read".into());
    }
    eprintln!("{} samples, {clipped} clipped", bytes / 2);
    Ok(())
}

const USAGE: &str = concat!(
    "Usage\n  hopmask-native MODEL.hm INPUT.wav OUTPUT.wav\n",
    "  hopmask-native MODEL.hm --raw < mono.f32 > enhanced.f32\n\n",
    "Audio is mono 16 kHz. WAV uses PCM16. Raw pipes use little-endian float32."
);

fn run() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let raw = args.len() == 2 && args[1] == "--raw";
    if !raw && args.len() != 3 {
        return Err(USAGE.into());
    }
    let mut bytes = Vec::new();
    File::open(&args[0])?
        .take(MAX_MODEL_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    let model = Model::from_bytes(&bytes)?;
    if raw {
        let mut output = BufWriter::with_capacity(4 * CHUNK, io::stdout().lock());
        convert(&model, &mut io::stdin().lock(), &mut output, true)?;
        Ok(())
    } else {
        wave_file(&model, Path::new(&args[1]), Path::new(&args[2]))
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("hopmask-native: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn wav_round_trip_and_malformed_headers() {
        let mut bytes = vec![];
        wave_header(&mut bytes, 6).unwrap();
        bytes.extend([1, 2, 3, 4, 5, 6]);
        let mut reader = Cursor::new(&bytes);
        assert_eq!(wave_data(&mut reader).unwrap(), 6);
        assert_eq!(reader.position(), 44);
        for index in [0, 4, 8, 16, 20, 22, 24, 28, 32, 34, 36, 40] {
            let mut bad = bytes.clone();
            bad[index] ^= 1;
            assert!(wave_data(&mut Cursor::new(bad)).is_err());
        }
        assert!(wave_data(&mut Cursor::new(&bytes[..49])).is_err());
    }
}

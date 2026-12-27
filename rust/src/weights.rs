//! Fixed-format weights. A file can select an existing head, never an operator graph.

use crate::{Error, HOP, RATE};

const HEADER: usize = 32;
const TRUNK: usize = 347_728;
pub(crate) const MAX_BYTES: usize = HEADER + (TRUNK + 196 * 6) * 4;

fn crc32(data: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let bit = crc & 1;
            crc = (crc >> 1) ^ (0xedb88320 * bit);
        }
    }
    !crc
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("fixed field"))
}

pub(crate) struct Weights<'a> {
    remaining: &'a [u8],
    pub outputs: usize,
}

impl<'a> Weights<'a> {
    pub fn decode(bytes: &'a [u8]) -> Result<Self, Error> {
        if !(HEADER..=MAX_BYTES).contains(&bytes.len())
            || &bytes[..8] != b"HOPMASK\x01"
            || word(bytes, 8) != RATE
            || word(bytes, 12) != HOP as u32
            || word(bytes, 28) != 0
        {
            return Err(Error::Format);
        }
        let outputs = word(bytes, 16) as usize;
        if !matches!(outputs, 1 | 2 | 6) {
            return Err(Error::Format);
        }
        let count = TRUNK + 196 * outputs;
        let data = &bytes[HEADER..];
        if word(bytes, 20) != count as u32 || data.len() != count * 4 {
            return Err(Error::Format);
        }
        if word(bytes, 24) != crc32(data) {
            return Err(Error::Checksum);
        }
        if data.chunks_exact(4).any(|x| {
            let v = f32::from_bits(word(x, 0));
            !v.is_finite() || v.abs() > 256.0
        }) {
            return Err(Error::Parameter);
        }
        Ok(Self {
            remaining: data,
            outputs,
        })
    }

    // Shape and total count were checked above. Only the internal versioned
    // layout supplies sizes to this cursor.
    pub fn take(&mut self, n: usize) -> Vec<f32> {
        let (head, tail) = self.remaining.split_at(4 * n);
        self.remaining = tail;
        head.chunks_exact(4)
            .map(|x| f32::from_bits(word(x, 0)))
            .collect()
    }

    pub fn finish(self) {
        assert!(
            self.remaining.is_empty(),
            "internal parameter layout mismatch"
        );
    }
}

#[cfg(test)]
pub(crate) fn fixture(outputs: usize, first: f32) -> Vec<u8> {
    let count = TRUNK + 196 * outputs;
    let mut data = vec![0; count * 4];
    data[..4].copy_from_slice(&first.to_le_bytes());
    let mut header = b"HOPMASK\x01".to_vec();
    for n in [
        RATE,
        HOP as u32,
        outputs as u32,
        count as u32,
        crc32(&data),
        0,
    ] {
        header.extend(n.to_le_bytes());
    }
    header.extend(data);
    header
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_checksum() {
        assert_eq!(crc32(b"123456789"), 0xcbf43926);
    }

    #[test]
    fn corrupt_weights() {
        let mut bytes = fixture(6, 1.);
        for i in [0, 1, 7, 8, 31, 32, bytes.len() - 1] {
            assert!(matches!(Weights::decode(&bytes[..i]), Err(Error::Format)));
        }
        bytes[200] ^= 1;
        assert!(matches!(Weights::decode(&bytes), Err(Error::Checksum)));
        for x in [-257., f32::NAN, f32::INFINITY] {
            assert!(matches!(
                Weights::decode(&fixture(6, x)),
                Err(Error::Parameter)
            ));
        }
    }
}

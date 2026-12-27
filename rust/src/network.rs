//! Inference-only GRUs with the same gate order and candidate bias as PyTorch.

use crate::weights::Weights;
use crate::BANDS;

const GLOBAL: usize = 128;
const LOCAL: usize = 48;
const TILE: usize = 4;
const TILES: usize = BANDS / TILE;
const CONTEXT: usize = 16;
const LANES: usize = 16;

pub(crate) type Features = [[f32; 5]; BANDS];
pub(crate) type Predictions = [[f32; 6]; BANDS];

pub(crate) struct Recurrent {
    wide: [[f32; GLOBAL]; 2],
    local: [[f32; LOCAL]; TILES],
}

impl Default for Recurrent {
    fn default() -> Self {
        Self {
            wide: [[0.; GLOBAL]; 2],
            local: [[0.; LOCAL]; TILES],
        }
    }
}

/// Transpose row-major weights into output tiles. Each lane accumulates
/// one dot product in input order. This makes vectorization possible without
/// reassociating floating-point reductions or enabling fast-math.
struct Matrix {
    tiles: Box<[[f32; LANES]]>,
    width: usize,
    height: usize,
}

impl Matrix {
    fn read(w: &mut Weights<'_>, width: usize, height: usize) -> Self {
        let raw = w.take(width * height);
        let mut tiles = vec![[0.; LANES]; width * height.div_ceil(LANES)];
        for (r, row) in raw.chunks_exact(width).enumerate() {
            let start = (r / LANES) * width;
            for (c, &value) in row.iter().enumerate() {
                tiles[start + c][r % LANES] = value;
            }
        }
        Self {
            tiles: tiles.into_boxed_slice(),
            width,
            height,
        }
    }

    #[inline]
    fn multiply(&self, input: &[f32], bias: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.width);
        debug_assert_eq!(output.len(), self.height);
        for ((rows, b), y) in self
            .tiles
            .chunks_exact(self.width)
            .zip(bias.chunks(LANES))
            .zip(output.chunks_mut(LANES))
        {
            let mut acc = [0.; LANES];
            for (&x, col) in input.iter().zip(rows) {
                for (a, &v) in acc.iter_mut().zip(col) {
                    *a += x * v;
                }
            }
            for ((dst, value), add) in y.iter_mut().zip(acc).zip(b) {
                *dst = value + add;
            }
        }
    }
}

struct Affine {
    weight: Matrix,
    bias: Vec<f32>,
}

impl Affine {
    fn read(w: &mut Weights<'_>, width: usize, height: usize) -> Self {
        Self {
            weight: Matrix::read(w, width, height),
            bias: w.take(height),
        }
    }

    fn forward(&self, x: &[f32], out: &mut [f32]) {
        self.weight.multiply(x, &self.bias, out);
    }
}

struct Gru<const GATES: usize> {
    input: Affine,
    recurrent: Affine,
}

#[inline]
pub(crate) fn sigmoid(v: f32) -> f32 {
    1. / (1. + (-v).exp())
}

impl<const GATES: usize> Gru<GATES> {
    fn read(w: &mut Weights<'_>, width: usize) -> Self {
        let x = Matrix::read(w, width, GATES);
        let h = Matrix::read(w, GATES / 3, GATES);
        Self {
            input: Affine {
                weight: x,
                bias: w.take(GATES),
            },
            recurrent: Affine {
                weight: h,
                bias: w.take(GATES),
            },
        }
    }

    fn forward(&self, x: &[f32], state: &mut [f32]) {
        let mut a = [0.; GATES];
        let mut b = [0.; GATES];
        self.input.forward(x, &mut a);
        self.recurrent.forward(state, &mut b);
        let n = GATES / 3;
        for (i, h) in state.iter_mut().enumerate() {
            let reset = sigmoid(a[i] + b[i]);
            let update = sigmoid(a[i + n] + b[i + n]);
            let candidate = (a[i + 2 * n] + reset * b[i + 2 * n]).tanh();
            *h = candidate + update * (*h - candidate);
        }
    }
}

pub(crate) struct Network {
    encoder: Affine,
    norm_scale: Vec<f32>,
    norm_bias: Vec<f32>,
    wide: [Gru<{ GLOBAL * 3 }>; 2],
    scatter: Affine,
    shared: Gru<{ LOCAL * 3 }>,
    hidden: Affine,
    head: Affine,
    pub outputs: usize,
}

impl Network {
    pub fn read(mut weights: Weights<'_>) -> Self {
        let outputs = weights.outputs;
        let w = &mut weights;
        let net = Self {
            encoder: Affine::read(w, BANDS * 4, GLOBAL),
            norm_scale: w.take(GLOBAL),
            norm_bias: w.take(GLOBAL),
            wide: [Gru::read(w, GLOBAL), Gru::read(w, GLOBAL)],
            scatter: Affine::read(w, GLOBAL, TILES * CONTEXT),
            shared: Gru::read(w, (TILE + 4) * 5 + CONTEXT),
            hidden: Affine::read(w, LOCAL, LOCAL),
            head: Affine::read(w, LOCAL, TILE * outputs),
            outputs,
        };
        weights.finish();
        net
    }

    fn full_band(&self, features: &Features, state: &mut Recurrent) -> [f32; TILES * CONTEXT] {
        let mut global = [0.; BANDS * 4];
        for (dst, src) in global.chunks_exact_mut(4).zip(features) {
            dst.copy_from_slice(&src[..4]);
        }
        let mut code = [0.; GLOBAL];
        self.encoder.forward(&global, &mut code);
        let mean = code.iter().sum::<f32>() / GLOBAL as f32;
        let var = code.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / GLOBAL as f32;
        let inv = (var + 1e-5).sqrt().recip();
        for (i, v) in code.iter_mut().enumerate() {
            let y = (*v - mean) * inv * self.norm_scale[i] + self.norm_bias[i];
            *v = y * sigmoid(y);
        }
        let [first, second] = &mut state.wide;
        self.wide[0].forward(&code, first);
        self.wide[1].forward(first, second);
        let mut context = [0.; TILES * CONTEXT];
        self.scatter.forward(second, &mut context);
        context
    }

    pub fn forward(&self, features: &Features, state: &mut Recurrent) -> Predictions {
        let context = self.full_band(features, state);
        let mut raw = [[0.; 6]; BANDS];
        for (t, h) in state.local.iter_mut().enumerate() {
            let mut local = [0.; (TILE + 4) * 5 + CONTEXT];
            for j in 0..TILE + 4 {
                if let Some(i) = (t * TILE + j).checked_sub(2).filter(|&b| b < BANDS) {
                    local[5 * j..5 * j + 5].copy_from_slice(&features[i]);
                }
            }
            local[(TILE + 4) * 5..].copy_from_slice(&context[t * CONTEXT..(t + 1) * CONTEXT]);
            self.shared.forward(&local, h);
            let mut hidden = [0.; LOCAL];
            self.hidden.forward(h, &mut hidden);
            for x in &mut hidden {
                *x *= sigmoid(*x);
            }
            let mut out = [0.; TILE * 6];
            self.head.forward(&hidden, &mut out[..TILE * self.outputs]);
            for i in 0..TILE {
                raw[t * TILE + i][..self.outputs]
                    .copy_from_slice(&out[i * self.outputs..(i + 1) * self.outputs]);
            }
        }
        raw
    }
}

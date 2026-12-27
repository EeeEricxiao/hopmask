//! Standalone allocation check. The library itself does not replace the allocator.
//!
//! Run in a fresh process. Only allocations through Rust's global allocator
//! are counted. Requested bytes exclude allocator metadata and stack scratch.

#![deny(unsafe_op_in_unsafe_fn)]

use hopmask::{BinTrace, Model, Processor, Stream, BINS, HOP, MAX_MODEL_BYTES};
use std::alloc::{GlobalAlloc, Layout, System};
use std::error::Error;
use std::fs::File;
use std::hint::black_box;
use std::io::Read;
use std::mem::size_of;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Meter;
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static REQUESTED: AtomicUsize = AtomicUsize::new(0);
static RELEASED: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: Meter = Meter;

// SAFETY: This counter forwards exactly the pointer and layout supplied by
// the caller to System. The accounting uses only non-allocating atomic ops.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: The unchanged layout satisfies the caller's allocation contract.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            ALLOCATIONS.fetch_add(1, Relaxed);
            REQUESTED.fetch_add(layout.size(), Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: All successful allocations above came from System with this layout.
        unsafe { System.dealloc(ptr, layout) };
        RELEASED.fetch_add(layout.size(), Relaxed);
    }
}

fn live() -> usize {
    REQUESTED.load(Relaxed) - RELEASED.load(Relaxed)
}

const ITERATIONS: usize = 1024;

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args_os().nth(1).ok_or("expected model path")?;
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_MODEL_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    let before = live();
    let model = black_box(Model::from_bytes(&bytes)?);
    let loaded = live();
    let start = ALLOCATIONS.load(Relaxed);

    // Include stream creation, processing, optional inspection, restarts and EOF.
    // Visit all packet lengths from 1 to 160 samples in non-monotone order.
    let mut processor = model.processor();
    let mut stream = model.stream();
    let mut result = [0.; 160 + HOP];
    let mut trace = [BinTrace::default(); BINS];
    let mut packet: [f32; 160] = std::array::from_fn(|k| (k as f32 * 0.11).sin() * 0.1);
    let mut emitted = 0;
    let mut received = 0;
    for i in 0..ITERATIONS {
        packet.rotate_left(19);
        let input: &[f32; HOP] = packet[..HOP].try_into()?;
        let hop = if i % 2 == 0 {
            processor.process_hop(black_box(input))?
        } else {
            let y = processor.process_traced(black_box(input), &mut trace)?;
            black_box(&trace);
            y
        };
        black_box(hop);
        let n = 1 + (79 * i) % packet.len();
        received += n;
        emitted += stream.push(black_box(&packet[..n]), &mut result)?;
        black_box(&result);
        if (i + 1) % 64 == 0 {
            emitted += stream.finish(&mut result)?;
            black_box(&result);
            stream.reset();
            processor.reset();
        }
    }
    let calls = ALLOCATIONS.load(Relaxed) - start;
    let after = live();
    assert_eq!(emitted, received);
    assert_eq!(calls, 0, "unexpected processing allocation");
    assert_eq!(loaded, after, "live bytes changed while streaming");
    drop(processor);
    drop(stream);
    drop(model);
    assert_eq!(live(), before, "model retained heap storage after drop");
    println!(
        concat!(
            "{{\"shared_heap_bytes\":{},\"processor_bytes\":{},\"stream_bytes\":{},",
            "\"optional_trace_bytes\":{},\"fixed_hops\":{},\"variable_packets\":{},",
            "\"stream_samples\":{},\"processing_allocations\":{}}}"
        ),
        loaded - before,
        size_of::<Processor>(),
        size_of::<Stream>(),
        size_of::<[BinTrace; BINS]>(),
        ITERATIONS,
        ITERATIONS,
        received,
        calls
    );
    Ok(())
}

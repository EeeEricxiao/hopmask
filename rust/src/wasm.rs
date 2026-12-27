//! One processor per WebAssembly instance. The host writes only within the
//! weights and audio buffers. Re-acquire views after initialization or load.
//! The optional diagnostic buffer is read-only from JavaScript.

use crate::{BinTrace, Model, Processor, BINS, HOP, MAX_MODEL_BYTES};
use std::cell::RefCell;

struct Host {
    weights: Vec<u8>,
    block: [f32; HOP],
    trace: [BinTrace; BINS],
    processor: Option<Processor>,
}

thread_local! {
    static HOST:RefCell<Host>=RefCell::new(Host{
        weights:vec![0;MAX_MODEL_BYTES],
        block:[0.;HOP],
        trace:[BinTrace::default();BINS],
        processor:None,
    });
}

// SAFETY: All exported symbols are unique within this standalone wasm module.
// Pointers designate host exchange buffers, never dereferenced by Rust as raw pointers.
#[unsafe(no_mangle)]
pub extern "C" fn hm_capacity() -> usize {
    MAX_MODEL_BYTES
}

#[unsafe(no_mangle)]
pub extern "C" fn hm_weights() -> *mut u8 {
    HOST.with_borrow_mut(|host| host.weights.as_mut_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn hm_audio() -> *mut f32 {
    HOST.with_borrow_mut(|host| host.block.as_mut_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn hm_load(length: usize) -> i32 {
    HOST.with_borrow_mut(|host| {
        let Some(data) = host.weights.get(..length) else {
            return -1;
        };
        let Ok(model) = Model::from_bytes(data) else {
            return -2;
        };
        host.processor = Some(model.processor());
        host.block.fill(0.);
        host.trace.fill(BinTrace::default());
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn hm_reset() -> i32 {
    HOST.with_borrow_mut(|host| {
        let Some(processor) = &mut host.processor else {
            return -1;
        };
        processor.reset();
        host.block.fill(0.);
        host.trace.fill(BinTrace::default());
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn hm_process() -> i32 {
    process(false)
}

#[unsafe(no_mangle)]
pub extern "C" fn hm_trace() -> *const BinTrace {
    HOST.with_borrow(|host| host.trace.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn hm_process_traced() -> i32 {
    process(true)
}

fn process(capture: bool) -> i32 {
    HOST.with_borrow_mut(|host| {
        let Some(processor) = &mut host.processor else {
            return -1;
        };
        let audio = if capture {
            processor.process_traced(&host.block, &mut host.trace)
        } else {
            processor.process_hop(&host.block)
        };
        let Ok(y) = audio else {
            return -2;
        };
        host.block = y;
        0
    })
}

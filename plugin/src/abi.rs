//! CLAP ABI. The C host owns callback pointers and buffers for the duration
//! of each call. We own the instance from factory creation through destroy.

use super::{
    engine::Engine,
    params::{self, Controls},
    WEIGHTS,
};
use clap_sys::{
    entry::*,
    ext::{audio_ports::*, latency::*, params::CLAP_EXT_PARAMS, state::CLAP_EXT_STATE, tail::*},
    factory::plugin_factory::*,
    host::clap_host,
    plugin::*,
    plugin_features::*,
    process::*,
    version::*,
};
use hopmask::Model;
use std::{
    cell::UnsafeCell,
    ffi::{c_char, c_void, CStr},
    ptr,
    sync::atomic::{AtomicU32, Ordering::Relaxed},
};

const ID: &CStr = c"io.github.eeeericxiao.hopmask";
const FEATURES: &[*const c_char] = &[
    CLAP_PLUGIN_FEATURE_AUDIO_EFFECT.as_ptr(),
    CLAP_PLUGIN_FEATURE_RESTORATION.as_ptr(),
    CLAP_PLUGIN_FEATURE_MONO.as_ptr(),
    ptr::null(),
];
static DESCRIPTOR: clap_plugin_descriptor = clap_plugin_descriptor {
    clap_version: CLAP_VERSION,
    id: ID.as_ptr(),
    name: c"HopMask".as_ptr(),
    vendor: c"EeeEricxiao".as_ptr(),
    url: c"https://eeeericxiao.github.io/hopmask/".as_ptr(),
    manual_url: c"https://github.com/EeeEricxiao/hopmask/tree/main/plugin".as_ptr(),
    support_url: c"https://github.com/EeeEricxiao/hopmask/issues".as_ptr(),
    version: concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast(),
    description: c"Mono speech denoising with a causal recurrent complex filter".as_ptr(),
    features: FEATURES.as_ptr(),
};

#[no_mangle]
pub static clap_entry: clap_plugin_entry = clap_plugin_entry {
    clap_version: CLAP_VERSION,
    init: Some(init_entry),
    deinit: Some(deinit_entry),
    get_factory: Some(factory),
};

static FACTORY: clap_plugin_factory = clap_plugin_factory {
    get_plugin_count: Some(count),
    get_plugin_descriptor: Some(descriptor),
    create_plugin: Some(create),
};

// No process-global state to initialize. Paired calls may be nested.
unsafe extern "C" fn init_entry(_: *const c_char) -> bool {
    true
}
unsafe extern "C" fn deinit_entry() {}
unsafe extern "C" fn factory(id: *const c_char) -> *const c_void {
    // SAFETY: host supplies a NUL-terminated factory identifier.
    if !id.is_null() && unsafe { CStr::from_ptr(id) } == CLAP_PLUGIN_FACTORY_ID {
        (&raw const FACTORY).cast()
    } else {
        ptr::null()
    }
}
unsafe extern "C" fn count(_: *const clap_plugin_factory) -> u32 {
    1
}
unsafe extern "C" fn descriptor(
    _: *const clap_plugin_factory,
    index: u32,
) -> *const clap_plugin_descriptor {
    if index == 0 {
        &raw const DESCRIPTOR
    } else {
        ptr::null()
    }
}

#[repr(C)]
pub(crate) struct Instance {
    // Must be first, see instance() and destroy().
    api: clap_plugin,
    pub(crate) host: *const clap_host,
    pub(crate) controls: Controls,
    latency: AtomicU32,
    tail: AtomicU32,
    // CLAP grants exclusive access to the audio thread while active. Activation
    // and deactivation run on the main thread outside all audio callbacks.
    audio: UnsafeCell<Option<Box<Engine>>>,
}

/// # Safety
/// plugin must be the live pointer returned by create, for the entire borrow.
pub(crate) unsafe fn instance<'a>(plugin: *const clap_plugin) -> &'a Instance {
    // SAFETY: repr(C) puts api at offset zero of the original allocation.
    unsafe { &*plugin.cast::<Instance>() }
}

unsafe extern "C" fn create(
    _: *const clap_plugin_factory,
    host: *const clap_host,
    id: *const c_char,
) -> *const clap_plugin {
    // SAFETY: the host record is live through destroy and id is NUL-terminated.
    if host.is_null()
        || id.is_null()
        || unsafe { CStr::from_ptr(id) } != ID
        || !clap_version_is_compatible(unsafe { (*host).clap_version })
    {
        return ptr::null();
    }
    let state = Box::new(Instance {
        api: clap_plugin {
            desc: &DESCRIPTOR,
            plugin_data: ptr::null_mut(),
            init: Some(init),
            destroy: Some(destroy),
            activate: Some(activate),
            deactivate: Some(deactivate),
            start_processing: Some(start),
            stop_processing: Some(stop),
            reset: Some(reset),
            process: Some(process),
            get_extension: Some(extension),
            on_main_thread: Some(on_main),
        },
        host,
        controls: Controls::new(),
        latency: AtomicU32::new(0),
        tail: AtomicU32::new(0),
        audio: UnsafeCell::new(None),
    });
    Box::into_raw(state).cast()
}

unsafe extern "C" fn init(_: *const clap_plugin) -> bool {
    true
}
unsafe extern "C" fn destroy(plugin: *const clap_plugin) {
    // SAFETY: CLAP calls destroy once, outside all other callbacks.
    unsafe {
        drop(Box::from_raw(plugin.cast_mut().cast::<Instance>()));
    }
}
unsafe extern "C" fn on_main(_: *const clap_plugin) {}
unsafe extern "C" fn activate(
    plugin: *const clap_plugin,
    sample_rate: f64,
    min: u32,
    max: u32,
) -> bool {
    if min == 0 || min > max || max > i32::MAX as u32 {
        return false;
    }
    let Ok(model) = Model::from_bytes(WEIGHTS) else {
        return false;
    };
    let Some(engine) = Engine::new(sample_rate, model.processor()) else {
        return false;
    };
    let latency = engine.latency();
    let tail = engine.tail();
    // SAFETY: activation is exclusive wrt audio. The host provides its own
    // extension lookup and guarantees the returned latency extension lifetime.
    let state = unsafe { instance(plugin) };
    unsafe {
        *state.audio.get() = Some(Box::new(engine));
    }
    // Upper bound covers FIR support, model history, overlap and reported delay.
    state.tail.store(tail, Relaxed);
    if state.latency.swap(latency, Relaxed) != latency {
        unsafe {
            if let Some(get) = (*state.host).get_extension {
                let ext = get(state.host, CLAP_EXT_LATENCY.as_ptr()).cast::<clap_host_latency>();
                if let Some(changed) = ext.as_ref().and_then(|ext| ext.changed) {
                    changed(state.host);
                }
            }
        }
    }
    true
}

unsafe extern "C" fn deactivate(plugin: *const clap_plugin) {
    // SAFETY: CLAP serializes this call with all audio-thread work.
    unsafe {
        *instance(plugin).audio.get() = None;
    }
}
unsafe extern "C" fn start(plugin: *const clap_plugin) -> bool {
    // SAFETY: start, stop, reset and process have exclusive audio-thread access.
    unsafe { (*instance(plugin).audio.get()).is_some() }
}
unsafe extern "C" fn stop(_: *const clap_plugin) {}
unsafe extern "C" fn reset(plugin: *const clap_plugin) {
    // SAFETY: reset has exclusive audio-thread access. Do not reset controls.
    if let Some(engine) = unsafe { &mut *instance(plugin).audio.get() } {
        engine.reset();
    }
}

unsafe extern "C" fn process(
    plugin: *const clap_plugin,
    data: *const clap_process,
) -> clap_process_status {
    // SAFETY: the host supplies one live instance and a process record for this call.
    let Some(data) = (unsafe { data.as_ref() }) else {
        return CLAP_PROCESS_ERROR;
    };
    if data.audio_inputs_count != 1
        || data.audio_outputs_count != 1
        || data.audio_inputs.is_null()
        || data.audio_outputs.is_null()
    {
        return CLAP_PROCESS_ERROR;
    }
    // Copy the descriptors before touching any host memory. The host may use
    // the same channel storage for input and output.
    let (input, output) = unsafe { (*data.audio_inputs, *data.audio_outputs) };
    if input.channel_count != 1
        || output.channel_count != 1
        || input.data32.is_null()
        || output.data32.is_null()
    {
        return CLAP_PROCESS_ERROR;
    }
    // SAFETY: the validated channel counts allow a single channel pointer.
    let (src, dst) = unsafe { (*input.data32, *output.data32) };
    if src.is_null() || dst.is_null() {
        return CLAP_PROCESS_ERROR;
    }
    let state = unsafe { instance(plugin) };
    // SAFETY: process is exclusive wrt the stateful engine.
    let Some(engine) = (unsafe { &mut *state.audio.get() }) else {
        return CLAP_PROCESS_ERROR;
    };
    let mut cursor = 0;
    let mut render = |end: u32| {
        let mix = state.controls.target();
        while cursor < end {
            // SAFETY: end is bounded by frames_count. Read before writing the
            // same sample. Never form two aliasing Rust slices.
            unsafe {
                let x = src.add(cursor as usize).read();
                dst.add(cursor as usize).write(engine.sample(x, mix));
            }
            cursor += 1;
        }
    };
    // SAFETY: CLAP supplies the list for the duration of this process call.
    unsafe {
        params::visit(data.in_events, |t, id, v| {
            if t < data.frames_count {
                render(t);
                state.controls.apply(id, v);
            }
        });
        render(data.frames_count);
        (*data.audio_outputs).constant_mask = 0;
    }
    CLAP_PROCESS_TAIL
}

static PORTS: clap_plugin_audio_ports = clap_plugin_audio_ports {
    count: Some(port_count),
    get: Some(port),
};
static LATENCY: clap_plugin_latency = clap_plugin_latency { get: Some(latency) };
static TAIL: clap_plugin_tail = clap_plugin_tail { get: Some(tail) };

unsafe extern "C" fn port_count(_: *const clap_plugin, _: bool) -> u32 {
    1
}
pub(crate) fn name<const N: usize>(s: &str) -> [c_char; N] {
    let mut dest = [0; N];
    for (d, b) in dest.iter_mut().take(N.saturating_sub(1)).zip(s.bytes()) {
        *d = b as c_char;
    }
    dest
}
unsafe extern "C" fn port(
    _: *const clap_plugin,
    index: u32,
    input: bool,
    out: *mut clap_audio_port_info,
) -> bool {
    if out.is_null() || index != 0 {
        return false;
    }
    // SAFETY: CLAP supplies a writable record for this port.
    unsafe {
        out.write(clap_audio_port_info {
            id: 0,
            name: name(if input { "Speech" } else { "Output" }),
            flags: CLAP_AUDIO_PORT_IS_MAIN,
            channel_count: 1,
            port_type: CLAP_PORT_MONO.as_ptr(),
            in_place_pair: 0,
        });
    }
    true
}
unsafe extern "C" fn latency(plugin: *const clap_plugin) -> u32 {
    // SAFETY: the plugin is live until destroy.
    unsafe { instance(plugin) }.latency.load(Relaxed)
}
unsafe extern "C" fn tail(plugin: *const clap_plugin) -> u32 {
    // SAFETY: the plugin is live until destroy.
    unsafe { instance(plugin) }.tail.load(Relaxed)
}
unsafe extern "C" fn extension(_: *const clap_plugin, id: *const c_char) -> *const c_void {
    if id.is_null() {
        return ptr::null();
    }
    // SAFETY: host supplies a NUL-terminated identifier. The returned tables are static.
    let key = unsafe { CStr::from_ptr(id) };
    if key == CLAP_EXT_AUDIO_PORTS {
        (&raw const PORTS).cast()
    } else if key == CLAP_EXT_LATENCY {
        (&raw const LATENCY).cast()
    } else if key == CLAP_EXT_TAIL {
        (&raw const TAIL).cast()
    } else if key == CLAP_EXT_PARAMS {
        ptr::from_ref(&params::PARAMS).cast()
    } else if key == CLAP_EXT_STATE {
        ptr::from_ref(&params::STATE).cast()
    } else {
        ptr::null()
    }
}

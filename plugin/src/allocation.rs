//! Test-only allocator. Count calls on this test thread without counting
//! other Rust tests running concurrently in the same process.

use super::abi::clap_entry;
use clap_sys::{
    audio_buffer::clap_audio_buffer, events::*, factory::plugin_factory::*, host::clap_host,
    process::*, version::CLAP_VERSION,
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    hint::black_box,
    ptr,
};

thread_local! {
    static CALLS: Cell<usize> = const {Cell::new(0)};
}
struct Probe;
#[global_allocator]
static HEAP: Probe = Probe;
fn count() {
    let _ = CALLS.try_with(|n| n.set(n.get().wrapping_add(1)));
}

// SAFETY: Both methods pass exactly the supplied pointer or layout through
// to the system allocator. The const-initialized counter needs no allocations.
unsafe impl GlobalAlloc for Probe {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        count();
        unsafe {
            System.dealloc(p, layout);
        }
    }
}

unsafe extern "C" fn size(_: *const clap_input_events) -> u32 {
    1
}
unsafe extern "C" fn event(list: *const clap_input_events, _: u32) -> *const clap_event_header {
    // SAFETY: the list below points at a live clap_event_param_value.
    unsafe { (*list).ctx.cast() }
}

#[test]
fn no_heap_activity_on_audio_thread() {
    let host = clap_host {
        clap_version: CLAP_VERSION,
        host_data: ptr::null_mut(),
        name: c"probe".as_ptr(),
        vendor: c"HopMask".as_ptr(),
        url: c"".as_ptr(),
        version: c"1".as_ptr(),
        get_extension: None,
        request_process: None,
        request_restart: None,
        request_callback: None,
    };
    let mut automation = clap_event_param_value {
        header: clap_event_header {
            size: size_of::<clap_event_param_value>() as u32,
            time: 0,
            space_id: CLAP_CORE_EVENT_SPACE_ID,
            type_: CLAP_EVENT_PARAM_VALUE,
            flags: 0,
        },
        param_id: 1,
        cookie: ptr::null_mut(),
        note_id: -1,
        port_index: -1,
        channel: -1,
        key: -1,
        value: 100.,
    };
    let events = clap_input_events {
        ctx: (&raw mut automation).cast(),
        size: Some(size),
        get: Some(event),
    };
    let mut samples = [0.1; 257];
    let mut channel = samples.as_mut_ptr();
    let input = clap_audio_buffer {
        data32: &mut channel,
        data64: ptr::null_mut(),
        channel_count: 1,
        latency: 0,
        constant_mask: 0,
    };
    let mut output = input;
    let mut data = clap_process {
        steady_time: -1,
        frames_count: 1,
        transport: ptr::null(),
        audio_inputs: &input,
        audio_outputs: &mut output,
        audio_inputs_count: 1,
        audio_outputs_count: 1,
        in_events: &events,
        out_events: ptr::null(),
    };
    // SAFETY: host, event list and both mono descriptors outlive all calls.
    // input and output intentionally share one channel. Calls are serialized.
    unsafe {
        assert!(clap_entry.init.unwrap()(c"test".as_ptr()));
        let f = clap_entry.get_factory.unwrap()(CLAP_PLUGIN_FACTORY_ID.as_ptr())
            .cast::<clap_plugin_factory>();
        let id = (*(*f).get_plugin_descriptor.unwrap()(f, 0)).id;
        let p = (*f).create_plugin.unwrap()(f, &host, id);
        assert!(!p.is_null() && (*p).init.unwrap()(p));
        for hz in [8000., 16000., 44100., 48000., 45678.901] {
            assert!((*p).activate.unwrap()(p, hz, 1, 257));
            let start = CALLS.with(Cell::get);
            assert!((*p).start_processing.unwrap()(p));
            for i in 0..257 {
                data.frames_count = 1 + (53 * i) % 257;
                let audio = *input.data32;
                for k in 0..257 {
                    audio.add(k).write(0.1);
                }
                (*events.ctx.cast::<clap_event_param_value>()).value = f64::from(i % 101);
                assert_eq!((*p).process.unwrap()(p, &data), CLAP_PROCESS_TAIL);
                black_box(audio.read());
                if i == 157 {
                    (*p).reset.unwrap()(p);
                }
            }
            (*p).stop_processing.unwrap()(p);
            let end = CALLS.with(Cell::get);
            (*p).deactivate.unwrap()(p);
            assert_eq!(end, start, "heap operations at {hz} Hz");
        }
        (*p).destroy.unwrap()(p);
        clap_entry.deinit.unwrap()();
    }
}

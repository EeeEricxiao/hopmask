//! CLAP parameter access and persistence. Only the main thread formats text.
//! One 64-bit atomic word makes restoring both controls a single operation.

use super::abi::{instance, name};
use clap_sys::{
    events::*,
    ext::{params::*, state::*},
    plugin::clap_plugin,
    stream::*,
};
use std::ffi::{c_char, CStr};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const MIX: u32 = 1;
const BYPASS: u32 = 2;
const FLAG: u64 = 1 << 63;
const STATE_MAGIC: &[u8; 4] = b"HMP1";

// The mix is nonnegative, so the unused sign bit stores the bypass flag.
pub(crate) struct Controls(AtomicU64);

impl Controls {
    pub(crate) fn new() -> Self {
        Self(AtomicU64::new(100.0_f64.to_bits()))
    }
    pub(crate) fn target(&self) -> f32 {
        let word = self.0.load(Relaxed);
        if word & FLAG != 0 {
            0.
        } else {
            (f64::from_bits(word) * 0.01) as f32
        }
    }
    fn value(&self, id: u32) -> Option<f64> {
        let word = self.0.load(Relaxed);
        match id {
            MIX => Some(f64::from_bits(word & !FLAG)),
            BYPASS => Some(f64::from(word & FLAG != 0)),
            _ => None,
        }
    }
    pub(crate) fn apply(&self, id: u32, value: f64) {
        if !value.is_finite() {
            return;
        }
        match id {
            MIX => {
                let bits = value.clamp(0., 100.).abs().to_bits();
                let _ = self
                    .0
                    .fetch_update(Relaxed, Relaxed, |word| Some((word & FLAG) | bits));
            }
            BYPASS if value >= 1. => {
                self.0.fetch_or(FLAG, Relaxed);
            }
            BYPASS => {
                self.0.fetch_and(!FLAG, Relaxed);
            }
            _ => {}
        }
    }
    fn encode(&self) -> [u8; 12] {
        let mut bytes = [0; 12];
        bytes[..4].copy_from_slice(STATE_MAGIC);
        bytes[4..].copy_from_slice(&self.0.load(Relaxed).to_le_bytes());
        bytes
    }
    fn restore(&self, bytes: [u8; 12]) -> bool {
        let mut payload = [0u8; 8];
        payload.copy_from_slice(&bytes[4..]);
        let word = u64::from_le_bytes(payload);
        if &bytes[..4] != STATE_MAGIC || !(0.0..=100.).contains(&f64::from_bits(word & !FLAG)) {
            return false;
        }
        self.0.store(word, Relaxed);
        true
    }
}

pub(crate) static PARAMS: clap_plugin_params = clap_plugin_params {
    count: Some(count),
    get_info: Some(info),
    get_value: Some(value),
    value_to_text: Some(display),
    text_to_value: Some(parse),
    flush: Some(flush),
};
pub(crate) static STATE: clap_plugin_state = clap_plugin_state {
    save: Some(save),
    load: Some(load),
};

unsafe extern "C" fn count(_: *const clap_plugin) -> u32 {
    2
}

unsafe extern "C" fn info(_: *const clap_plugin, index: u32, out: *mut clap_param_info) -> bool {
    if out.is_null() {
        return false;
    }
    let (id, label, extra, max_value, default_value) = match index {
        0 => (MIX, "Denoise mix", 0, 100., 100.),
        1 => (
            BYPASS,
            "Bypass",
            CLAP_PARAM_IS_BYPASS | CLAP_PARAM_IS_STEPPED,
            1.,
            0.,
        ),
        _ => return false,
    };
    // SAFETY: CLAP provides one writable record for a non-null destination.
    unsafe {
        out.write(clap_param_info {
            id,
            flags: CLAP_PARAM_IS_AUTOMATABLE | extra,
            cookie: ptr::null_mut(),
            name: name(label),
            module: name(""),
            min_value: 0.,
            max_value,
            default_value,
        });
    }
    true
}

unsafe extern "C" fn value(plugin: *const clap_plugin, id: u32, out: *mut f64) -> bool {
    if out.is_null() {
        return false;
    }
    // SAFETY: CLAP supplies a live instance and a writable f64.
    let Some(value) = unsafe { instance(plugin) }.controls.value(id) else {
        return false;
    };
    unsafe { out.write(value) };
    true
}

unsafe extern "C" fn display(
    _: *const clap_plugin,
    id: u32,
    v: f64,
    out: *mut c_char,
    cap: u32,
) -> bool {
    if out.is_null() || cap == 0 || !v.is_finite() {
        return false;
    }
    let text = match id {
        MIX if (0.0..=100.).contains(&v) => format!("{v:.2}%"),
        BYPASS if (0.0..=1.).contains(&v) => String::from(if v >= 1. { "On" } else { "Off" }),
        _ => return false,
    };
    if text.len() >= cap as usize {
        return false;
    }
    // SAFETY: the host buffer is at least cap bytes and disjoint from text.
    unsafe {
        ptr::copy_nonoverlapping(text.as_ptr().cast(), out, text.len());
        out.add(text.len()).write(0);
    }
    true
}

unsafe extern "C" fn parse(
    _: *const clap_plugin,
    id: u32,
    s: *const c_char,
    out: *mut f64,
) -> bool {
    if s.is_null() || out.is_null() {
        return false;
    }
    // SAFETY: the host supplies a NUL-terminated string and a writable f64.
    let Ok(s) = unsafe { CStr::from_ptr(s) }.to_str() else {
        return false;
    };
    let s = s.trim();
    let val = match id {
        MIX => {
            let Ok(v) = s.strip_suffix('%').unwrap_or(s).trim().parse::<f64>() else {
                return false;
            };
            if !(0.0..=100.).contains(&v) {
                return false;
            }
            v
        }
        BYPASS if s.eq_ignore_ascii_case("on") || s == "1" => 1.,
        BYPASS if s.eq_ignore_ascii_case("off") || s == "0" => 0.,
        _ => return false,
    };
    unsafe { out.write(val) };
    true
}

/// # Safety
/// The CLAP event list and each returned event are host-owned for this call.
pub(crate) unsafe fn visit(list: *const clap_input_events, mut event: impl FnMut(u32, u32, f64)) {
    let Some(list) = (unsafe { list.as_ref() }) else {
        return;
    };
    let (Some(size), Some(get)) = (list.size, list.get) else {
        return;
    };
    // SAFETY: CLAP guarantees a valid header, then header.size readable bytes.
    for idx in 0..unsafe { size(list) } {
        let p = unsafe { get(list, idx) };
        if p.is_null() {
            continue;
        }
        let h = unsafe { p.read_unaligned() };
        if h.space_id != CLAP_CORE_EVENT_SPACE_ID
            || h.type_ != CLAP_EVENT_PARAM_VALUE
            || (h.size as usize) < size_of::<clap_event_param_value>()
        {
            continue;
        }
        let e = unsafe { p.cast::<clap_event_param_value>().read_unaligned() };
        if e.note_id == -1 && e.key == -1 && e.channel == -1 && e.port_index == -1 {
            event(h.time, e.param_id, e.value);
        }
    }
}

unsafe extern "C" fn flush(
    plugin: *const clap_plugin,
    list: *const clap_input_events,
    _: *const clap_output_events,
) {
    // SAFETY: host supplies the live instance and input list for flush.
    unsafe {
        visit(list, |_, id, v| instance(plugin).controls.apply(id, v));
    }
}

unsafe extern "C" fn save(plugin: *const clap_plugin, stream: *const clap_ostream) -> bool {
    // SAFETY: CLAP owns the stream until return. Bound every write by the remaining bytes.
    let Some(write) = (unsafe { stream.as_ref() }).and_then(|s| s.write) else {
        return false;
    };
    let bytes = unsafe { instance(plugin) }.controls.encode();
    let mut data = bytes.as_slice();
    while !data.is_empty() {
        let n = unsafe { write(stream, data.as_ptr().cast(), data.len() as u64) };
        if n <= 0 || n as u64 > data.len() as u64 {
            return false;
        }
        data = &data[n as usize..];
    }
    true
}

unsafe extern "C" fn load(plugin: *const clap_plugin, stream: *const clap_istream) -> bool {
    // SAFETY: CLAP provides a live plugin and stream. Each read targets a valid sub-slice.
    let Some(read) = (unsafe { stream.as_ref() }).and_then(|s| s.read) else {
        return false;
    };
    let mut bytes = [0u8; 12];
    let mut data = bytes.as_mut_slice();
    while !data.is_empty() {
        let n = unsafe { read(stream, data.as_mut_ptr().cast(), data.len() as u64) };
        if n <= 0 || n as u64 > data.len() as u64 {
            return false;
        }
        data = &mut data[n as usize..];
    }
    let state = unsafe { instance(plugin) };
    if !state.controls.restore(bytes) {
        return false;
    }
    // SAFETY: host and its optional params extension live at least as long as the plugin.
    unsafe {
        if let Some(ext) = (*state.host).get_extension {
            let params = ext(state.host, CLAP_EXT_PARAMS.as_ptr()).cast::<clap_host_params>();
            if let Some(rescan) = params.as_ref().and_then(|p| p.rescan) {
                rescan(state.host, CLAP_PARAM_RESCAN_VALUES);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_is_transactional_and_can_represent_bypassed_zero() {
        let c = Controls::new();
        c.apply(MIX, -0.0);
        c.apply(BYPASS, 1.);
        let original = c.encode();
        c.apply(MIX, 100.);
        c.apply(BYPASS, 0.);
        for bits in [f64::NAN, 101., f64::NEG_INFINITY] {
            let mut invalid = original;
            invalid[4..].copy_from_slice(&bits.to_le_bytes());
            assert!(!c.restore(invalid));
            assert_eq!(c.target(), 1.);
        }
        assert!(c.restore(original));
        assert_eq!(c.value(MIX), Some(0.));
        assert_eq!(c.value(BYPASS), Some(1.));
        c.apply(MIX, 37.5);
        c.apply(MIX, f64::NAN);
        assert_eq!(c.target(), 0.);
        c.apply(BYPASS, 0.);
        assert_eq!(c.target(), 0.375);
    }
}

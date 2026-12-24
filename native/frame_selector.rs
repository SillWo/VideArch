use std::slice;

const N: usize = 160 * 90;
const FIRST: u32 = 1;
const CHECKPOINT: u32 = 2;
const CHANGE: u32 = 4;
#[repr(C)]
pub struct Selector {
    sample: f64,
    checkpoint: f64,
    next_sample: f64,
    next_checkpoint: f64,
    prev: [u8; N],
    selected: bool,
    last: f64,
    finalised: bool,
}
#[no_mangle]
pub extern "C" fn fs_abi_version() -> u32 {
    1
}
#[no_mangle]
pub extern "C" fn fs_create(sample: f64, checkpoint: f64) -> *mut Selector {
    if !sample.is_finite() || !checkpoint.is_finite() || sample <= 0.0 || checkpoint <= 0.0 {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(Selector {
        sample,
        checkpoint,
        next_sample: 0.0,
        next_checkpoint: 0.0,
        prev: [0; N],
        selected: false,
        last: 0.0,
        finalised: false,
    }))
}
#[no_mangle]
/// # Safety
/// `p` must be null or a live pointer returned by `fs_create`, not freed before.
pub unsafe extern "C" fn fs_free(p: *mut Selector) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}
#[no_mangle]
/// # Safety
/// `p` must be null or a live, exclusively accessed pointer returned by `fs_create`.
pub unsafe extern "C" fn fs_sample(p: *mut Selector, t: f64) -> i32 {
    if p.is_null() || !t.is_finite() {
        return -1;
    }
    let s = &mut *p;
    if t + 1e-6 < s.next_sample {
        return 0;
    }
    s.next_sample = t + s.sample;
    1
}
#[no_mangle]
/// # Safety
/// `p` must be null or a live, exclusively accessed pointer returned by `fs_create`.
/// If non-null, `data` must point to `len` readable bytes for this call.
pub unsafe extern "C" fn fs_select(p: *mut Selector, t: f64, data: *const u8, len: usize) -> u32 {
    if p.is_null() || !t.is_finite() || data.is_null() || len != N {
        return 0;
    }
    let s = &mut *p;
    if s.finalised {
        return 0;
    }
    let im = slice::from_raw_parts(data, len);
    let mut reason = 0u32;
    if !s.selected {
        reason |= FIRST
    }
    if s.next_checkpoint <= t + 1e-6 {
        reason |= CHECKPOINT;
        s.next_checkpoint = ((t / s.checkpoint).floor() + 1.0) * s.checkpoint;
    }
    if s.selected {
        let mut sum = 0u64;
        let mut changed = 0usize;
        for i in 0..N {
            let d = im[i].abs_diff(s.prev[i]) as u64;
            sum += d;
            if d >= 24 {
                changed += 1
            }
        }
        if sum as f64 / N as f64 / 255.0 >= 0.035 || changed as f64 / N as f64 >= 0.06 {
            reason |= CHANGE
        }
    }
    s.prev.copy_from_slice(im);
    if reason != 0 {
        s.selected = true;
        s.last = t;
    }
    reason
}
#[no_mangle]
/// # Safety
/// `p` must be null or a live, exclusively accessed pointer returned by `fs_create`.
pub unsafe extern "C" fn fs_finish(p: *mut Selector, t: f64) -> u32 {
    if p.is_null() || !t.is_finite() {
        return 0;
    }
    let s = &mut *p;
    if s.finalised {
        return 0;
    }
    s.finalised = true;
    if !s.selected || (s.last - t).abs() > 0.001 {
        s.selected = true;
        s.last = t;
        1
    } else {
        2
    }
}

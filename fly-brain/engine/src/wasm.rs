//! WebAssembly interface for the page's worker: one global brain. JavaScript copies the
//! gunzipped connectome into a buffer from `alloc`, calls `init`, then runs steps and reads
//! the spikes straight out of linear memory.
#![allow(static_mut_refs, clippy::missing_safety_doc)]
use crate::brain::{parse, Brain};
use crate::optics::{FoodDrop, KitchenOptics};
use crate::retina::Retina;

static mut BRAIN: Option<Brain> = None;
static mut OPTICS: Option<KitchenOptics> = None;
static mut RETINA: Option<Retina> = None;
static mut POSE_BUF: [f32; 26 + 64] = [0.0; 90]; // [0..3] head_pos, [3..12] head_xmat, [12] hand_on, [13..16] hand_at, [16..25] hand_axes, [25] n_foods, [26..90] up to 16*(x,y,r_xy,r_z)
/// (step, neuron) pairs from the last `run`
static mut SPIKES: Vec<u32> = Vec::new();

fn brain() -> &'static mut Brain {
    unsafe { BRAIN.as_mut().expect("init first") }
}

fn optics() -> &'static mut KitchenOptics {
    unsafe { OPTICS.get_or_insert_with(KitchenOptics::new) }
}

fn retina() -> &'static mut Retina {
    unsafe { RETINA.as_mut().expect("retina_init first") }
}

#[no_mangle]
pub extern "C" fn alloc(bytes: usize) -> *mut u8 {
    let mut v = vec![0u8; bytes];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// Parse the connectome (freeing its buffer) and return the number of neurons.
#[no_mangle]
pub unsafe extern "C" fn init(ptr: *mut u8, len: usize, seed: u32) -> usize {
    let bytes = Vec::from_raw_parts(ptr, len, len);
    let (offsets, targets, counts) = parse(&bytes);
    drop(bytes);
    let b = Brain::new(offsets, targets, counts, seed as u64);
    let n = b.n;
    BRAIN = Some(b);
    n
}

#[no_mangle]
pub extern "C" fn set_rate(i: usize, hz: f64) {
    brain().set_rate(i, hz);
}

#[no_mangle]
pub extern "C" fn set_adaptation(step_mv: f64, tau_ms: f64) {
    brain().set_adaptation(step_mv, tau_ms);
}

#[no_mangle]
pub extern "C" fn link(from: usize, to: usize, steps: usize) {
    brain().link(from, to, steps);
}

#[no_mangle]
pub extern "C" fn set_silenced(i: usize, s: bool) {
    brain().set_silenced(i, s);
}

#[no_mangle]
pub extern "C" fn reset() {
    brain().reset();
}

/// Run `steps` steps of 0.1 ms; returns the number of spikes (see `spikes`).
#[no_mangle]
pub unsafe extern "C" fn run(steps: u32) -> usize {
    let b = brain();
    SPIKES.clear();
    for _ in 0..steps {
        let n = b.step_n as u32;
        b.step();
        for &s in &b.spikes {
            SPIKES.push(n);
            SPIKES.push(s);
        }
    }
    SPIKES.len() / 2
}

#[no_mangle]
pub unsafe extern "C" fn spikes() -> *const u32 {
    SPIKES.as_ptr()
}

#[no_mangle]
pub extern "C" fn step_count() -> u32 {
    brain().step_n as u32
}

#[no_mangle]
pub extern "C" fn active() -> usize {
    brain().active_len()
}

/// Outgoing connections of neuron i: writes (target, signed synapse count) pairs into `out`
/// (room for `max` pairs) and returns how many there are.
#[no_mangle]
pub unsafe extern "C" fn outputs(i: usize, out: *mut i32, max: usize) -> usize {
    let b = brain();
    let (s, e) = (b.offsets[i] as usize, b.offsets[i + 1] as usize);
    let o = std::slice::from_raw_parts_mut(out, 2 * max);
    for (k, edge) in (s..e).take(max).enumerate() {
        o[2 * k] = b.targets[edge] as i32;
        o[2 * k + 1] = b.counts[edge] as i32;
    }
    e - s
}

/// Initialize the graded optic-lobe model (`RET1` binary, freeing its buffer) and bind it to `Brain`.
#[no_mangle]
pub unsafe extern "C" fn retina_init(ptr: *mut u8, len: usize) -> usize {
    let bytes = Vec::from_raw_parts(ptr, len, len);
    let r = Retina::parse(&bytes);
    drop(bytes);
    let n = r.n_comp;
    if let Some(b) = BRAIN.as_mut() {
        r.bind_brain(b);
    }
    OPTICS = Some(KitchenOptics::new());
    RETINA = Some(r);
    n
}

/// Pointer to the 90-float input buffer for `retina_step` / `retina_reset`:
/// [0..3] head_pos, [3..12] head_xmat (row-major), [12] hand_active (0/1),
/// [13..16] hand_at, [16..25] hand_axes, [25] n_foods (<=16), [26..90] (x, y, r_xy, r_z) * n_foods.
#[no_mangle]
pub unsafe extern "C" fn retina_pose_buf() -> *mut f32 {
    POSE_BUF.as_mut_ptr()
}

unsafe fn sync_optics_from_pose() {
    let p = &POSE_BUF;
    let opt = optics();
    opt.hand.active = p[12] > 0.5;
    if opt.hand.active {
        opt.hand.at = [p[13], p[14], p[15]];
        opt.hand.axes.copy_from_slice(&p[16..25]);
    }
    let nf = (p[25] as usize).min(16);
    opt.foods.clear();
    for k in 0..nf {
        let base = 26 + 4 * k;
        opt.foods.push(FoodDrop {
            x: p[base],
            y: p[base + 1],
            r_xy: p[base + 2],
            r_z: p[base + 3],
        });
    }
    let head_pos = [p[0], p[1], p[2]];
    let mut head_xmat = [0.0f32; 9];
    head_xmat.copy_from_slice(&p[3..12]);
    opt.sample(head_pos, &head_xmat);
}

/// Reset and settle the graded retina against the current stationary scene in `POSE_BUF`.
#[no_mangle]
pub unsafe extern "C" fn retina_reset() {
    if RETINA.is_none() {
        return;
    }
    optics().reset_pose();
    sync_optics_from_pose();
    let lum = &OPTICS.as_ref().unwrap().lum;
    let b = BRAIN.as_mut();
    RETINA.as_mut().unwrap().settle(lum, b);
}

/// Advance optics + graded optic-lobe compartments by one 2 ms step and update `Brain`'s stochastic release rates.
#[no_mangle]
pub unsafe extern "C" fn retina_step() {
    if RETINA.is_none() {
        return;
    }
    sync_optics_from_pose();
    let opt = OPTICS.as_ref().unwrap();
    let b = brain();
    RETINA.as_mut().unwrap().step_with_optics(opt, b);
}

/// Clear active graded->spiking release rates without resetting the whole brain.
#[no_mangle]
pub unsafe extern "C" fn retina_clear() {
    if let Some(b) = BRAIN.as_mut() {
        b.graded_releases.clear();
    }
}

/// Settle the graded retina directly from the 1,382 luminance values already written into `retina_lum()`.
#[no_mangle]
pub unsafe extern "C" fn retina_reset_lum() {
    if RETINA.is_none() {
        return;
    }
    let lum = &optics().lum;
    let b = BRAIN.as_mut();
    RETINA.as_mut().unwrap().settle(lum, b);
}

/// Advance the graded retina by one 2 ms step directly from the 1,382 luminance values in `retina_lum()`.
#[no_mangle]
pub unsafe extern "C" fn retina_step_lum() {
    if RETINA.is_none() {
        return;
    }
    let opt = OPTICS.as_ref().unwrap();
    let b = brain();
    RETINA.as_mut().unwrap().step_with_optics(opt, b);
}

/// Number of active graded compartments (0 before `retina_init` is called).
#[no_mangle]
pub unsafe extern "C" fn retina_n_comp() -> usize {
    RETINA.as_ref().map_or(0, |r| r.n_comp)
}

/// Mutable pointer to post-optical luminance across all 1,382 ommatidia (`f32`, 0..691 left, 691..1382 right).
#[no_mangle]
pub unsafe extern "C" fn retina_lum() -> *mut f32 {
    optics().lum.as_mut_ptr()
}

/// Pointer to per-facet directional `T4+T5` activity (`f32`, `[1382 * 4]`, 4 cardinal directions `a, b, c, d` per facet).
#[no_mangle]
pub unsafe extern "C" fn retina_motion() -> *const f32 {
    retina().facet_motion.as_ptr()
}

/// Pointer to all `n_comp` graded compartment release levels `q[0..n_comp]` (`f32` in `[0, 1]`).
#[no_mangle]
pub unsafe extern "C" fn retina_rates() -> *const f32 {
    retina().q.as_ptr()
}

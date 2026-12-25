//! Graded-potential optic-lobe solver (`L1-L3` -> medulla/lobula + compartmentalized `CT1` + `TmY15`
//! -> `T4a-d`/`T5a-d` dendrites & terminals <-> `LPi` opponency -> stochastic synaptic release into `Brain`).
//!
//! Stepping at 2 ms (`500 Hz`, matching `cord.rs`), every compartment integrates excitatory and
//! shunting inhibitory conductances (Groschner et al. 2022; Braun et al. 2023; Ammer et al. 2023)
//! over BANC's connectome edges in presynaptic-major push CSC order.

use crate::brain::{Brain, DT};
use crate::optics::KitchenOptics;

const MAGIC_RET1: u32 = 0x3154_4552; // "RET1"
const RETINA_DT_MS: f32 = 2.0;

pub struct Retina {
    pub n_comp: usize,
    // Push CSC excitatory graph: pre j -> e_dst[e_off[j]..e_off[j+1]]
    e_off: Vec<u32>,
    e_dst: Vec<u32>,
    e_w: Vec<f32>,
    // Push CSC inhibitory graph: pre j -> i_dst[i_off[j]..i_off[j+1]]
    i_off: Vec<u32>,
    i_dst: Vec<u32>,
    i_w: Vec<f32>,
    // Lamina photoreceptor-driven compartments
    lam_comp: Vec<u32>,
    lam_facet: Vec<u16>, // 0..1382 (0..691 left, 691..1382 right)
    lam_kind: Vec<u8>,   // 0 = L1/L2 (identical histamine contrast), 1 = L3 (contrast + sustained dark)
    // Graded -> spiking Brain stochastic release interface
    out_comp: Vec<u32>,
    out_brain_id: Vec<u32>,
    out_max_hz: Vec<f32>,
    out_facet: Vec<u16>, // 0..1382 for live eye-activity display
    out_layer: Vec<u8>,  // 0..4 = T4a..d, 4..8 = T5a..d, 8 = other columnar
    // Optional graded compartments mapped to BANC neuron IDs for 3D brain glow
    pub glow_comp: Vec<u32>,
    pub glow_brain_id: Vec<u32>,
    // Per-compartment biophysical parameters
    e_leak: Vec<f32>,
    cm_m: Vec<f32>,
    alpha_s: Vec<f32>,
    rel_base: Vec<f32>,
    rel_slope: Vec<f32>,
    rel_pow2: Vec<u8>,
    // Photoreceptor & reversal constants
    alpha_fast: f32,
    alpha_adapt: f32,
    adapt_floor: f32,
    gain_12: f32,
    gain_3: f32,
    sust_frac_3: f32,
    g_photo_0: f32,
    e_exc: f32,
    e_inh: f32,
    // Dynamic state
    pub fast_l: Vec<f32>, // [1382]
    pub slow_l: Vec<f32>, // [1382]
    g_p12: Vec<f32>,      // [1382]
    g_p3: Vec<f32>,       // [1382]
    pub v: Vec<f32>,      // [n_comp] membrane voltage
    pub q: Vec<f32>,      // [n_comp] filtered synaptic release in [0, 1]
    ge: Vec<f32>,         // [n_comp] scratch excitatory conductance
    gi: Vec<f32>,         // [n_comp] scratch inhibitory conductance
    // Aggregated per-facet T4/T5 activity for optional page readout: [1382 * 4] (a, b, c, d summed ON+OFF)
    pub facet_motion: Vec<f32>,
    pub initialized: bool,
}

impl Retina {
    pub fn parse(b: &[u8]) -> Retina {
        let mut at = 0usize;
        fn u32s(b: &[u8], at: &mut usize, k: usize) -> Vec<u32> {
            let s = b[*at..*at + 4 * k]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            *at += 4 * k;
            s
        }
        fn f32s(b: &[u8], at: &mut usize, k: usize) -> Vec<f32> {
            let s = b[*at..*at + 4 * k]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            *at += 4 * k;
            s
        }
        fn u16s(b: &[u8], at: &mut usize, k: usize) -> Vec<u16> {
            let s = b[*at..*at + 2 * k]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                .collect();
            *at += 2 * k;
            if *at % 4 != 0 {
                *at += 4 - (*at % 4);
            }
            s
        }
        fn u8s(b: &[u8], at: &mut usize, k: usize) -> Vec<u8> {
            let s = b[*at..*at + k].to_vec();
            *at += k;
            if *at % 4 != 0 {
                *at += 4 - (*at % 4);
            }
            s
        }

        let h = u32s(b, &mut at, 7);
        assert_eq!(h[0], MAGIC_RET1, "invalid RET1 header");
        let (n_comp, n_exc, n_inh, n_lam, n_out, n_glow) = (
            h[1] as usize,
            h[2] as usize,
            h[3] as usize,
            h[4] as usize,
            h[5] as usize,
            h[6] as usize,
        );
        let p = f32s(b, &mut at, 9);
        let (tau_fast, tau_adapt, adapt_floor, gain_12, gain_3, sust_frac_3, g_photo_0, e_exc, e_inh) =
            (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]);

        let e_off = u32s(b, &mut at, n_comp + 1);
        let e_dst = u32s(b, &mut at, n_exc);
        let e_w = f32s(b, &mut at, n_exc);
        let i_off = u32s(b, &mut at, n_comp + 1);
        let i_dst = u32s(b, &mut at, n_inh);
        let i_w = f32s(b, &mut at, n_inh);

        let lam_comp = u32s(b, &mut at, n_lam);
        let lam_facet = u16s(b, &mut at, n_lam);
        let lam_kind = u8s(b, &mut at, n_lam);

        let out_comp = u32s(b, &mut at, n_out);
        let out_brain_id = u32s(b, &mut at, n_out);
        let out_max_hz = f32s(b, &mut at, n_out);
        let out_facet = u16s(b, &mut at, n_out);
        let out_layer = u8s(b, &mut at, n_out);

        let glow_comp = u32s(b, &mut at, n_glow);
        let glow_brain_id = u32s(b, &mut at, n_glow);

        let e_leak = f32s(b, &mut at, n_comp);
        let tau_m = f32s(b, &mut at, n_comp);
        let tau_s = f32s(b, &mut at, n_comp);
        let rel_base = f32s(b, &mut at, n_comp);
        let rel_slope = f32s(b, &mut at, n_comp);
        let rel_pow2 = u8s(b, &mut at, n_comp);

        assert_eq!(e_off.len(), n_comp + 1);
        assert_eq!(i_off.len(), n_comp + 1);
        assert!(e_off[0] == 0 && e_off[n_comp] as usize == n_exc && e_off.windows(2).all(|w| w[0] <= w[1]));
        assert!(i_off[0] == 0 && i_off[n_comp] as usize == n_inh && i_off.windows(2).all(|w| w[0] <= w[1]));
        assert!(e_dst.iter().chain(&i_dst).all(|&d| (d as usize) < n_comp));
        assert!(lam_comp.iter().all(|&c| (c as usize) < n_comp) && lam_facet.iter().all(|&f| (f as usize) < 1382));
        assert!(out_comp.iter().all(|&c| (c as usize) < n_comp) && out_facet.iter().all(|&f| (f as usize) < 1382));
        assert!(glow_comp.iter().all(|&c| (c as usize) < n_comp));

        let cm_m = tau_m.iter().map(|&t| t.max(0.5) / RETINA_DT_MS).collect();
        let alpha_s = tau_s.iter().map(|&t| if t <= 0.1 { 1.0 } else { 1.0 - (-RETINA_DT_MS / t).exp() }).collect();

        Retina {
            n_comp,
            e_off,
            e_dst,
            e_w,
            i_off,
            i_dst,
            i_w,
            lam_comp,
            lam_facet,
            lam_kind,
            out_comp,
            out_brain_id,
            out_max_hz,
            out_facet,
            out_layer,
            glow_comp,
            glow_brain_id,
            e_leak,
            cm_m,
            alpha_s,
            rel_base,
            rel_slope,
            rel_pow2,
            alpha_fast: 1.0 - (-RETINA_DT_MS / tau_fast.max(0.5)).exp(),
            alpha_adapt: 1.0 - (-RETINA_DT_MS / tau_adapt.max(1.0)).exp(),
            adapt_floor,
            gain_12,
            gain_3,
            sust_frac_3,
            g_photo_0,
            e_exc,
            e_inh,
            fast_l: vec![0.7; 1382],
            slow_l: vec![0.7; 1382],
            g_p12: vec![g_photo_0; 1382],
            g_p3: vec![g_photo_0; 1382],
            v: vec![0.0; n_comp],
            q: vec![0.0; n_comp],
            ge: vec![0.0; n_comp],
            gi: vec![0.0; n_comp],
            facet_motion: vec![0.0; 1382 * 4],
            initialized: false,
        }
    }

    /// Register all graded-owned BANC neuron IDs on `Brain` so `Brain` never integrates LIF spikes
    /// on graded optic-lobe cells (preventing duplicate pathways).
    pub fn bind_brain(&self, brain: &mut Brain) {
        brain.clear_graded_bridge();
        for &bid in &self.glow_brain_id {
            if (bid as usize) < brain.n {
                brain.set_graded_owned(bid as usize, true);
            }
        }
        for &bid in &self.out_brain_id {
            if (bid as usize) < brain.n {
                brain.set_graded_owned(bid as usize, true);
            }
        }
    }

    /// Settle photoreceptor adaptation and graded membrane equilibrium against the stationary initial scene
    /// so frame 0 produces zero startup flash transient.
    pub fn settle(&mut self, lum: &[f32], brain: Option<&mut Brain>) {
        assert_eq!(lum.len(), 1382);
        self.fast_l.copy_from_slice(lum);
        self.slow_l.copy_from_slice(lum);
        self.v.fill(0.0);
        for i in 0..self.n_comp {
            self.q[i] = self.rel_base[i].clamp(0.0, 1.0);
        }
        self.initialized = true;
        for _ in 0..60 {
            self.step_graded_only(lum);
        }
        if let Some(b) = brain {
            self.sync_brain_rates(b);
        }
    }

    pub fn step_graded_only(&mut self, lum: &[f32]) {
        if !self.initialized {
            self.settle(lum, None);
            return;
        }
        // 1. Photoreceptor integration & lamina spatial-temporal contrast adaptation per eye
        // (discounts 97% of same-sign uniform whole-eye illumination transients at L1-L3, Laughlin 1989; Ketkar et al. 2022)
        let (af, aa, flr) = (self.alpha_fast, self.alpha_adapt, self.adapt_floor);
        let (mut mean_fl, mut mean_sl_l) = (0.0f32, 0.0f32);
        let (mut mean_fr, mut mean_sl_r) = (0.0f32, 0.0f32);
        for k in 0..691 {
            let l = lum[k];
            self.fast_l[k] += af * (l - self.fast_l[k]);
            self.slow_l[k] += aa * (l - self.slow_l[k]);
            mean_fl += self.fast_l[k];
            mean_sl_l += self.slow_l[k];
        }
        for k in 691..1382 {
            let l = lum[k];
            self.fast_l[k] += af * (l - self.fast_l[k]);
            self.slow_l[k] += aa * (l - self.slow_l[k]);
            mean_fr += self.fast_l[k];
            mean_sl_r += self.slow_l[k];
        }
        mean_fl /= 691.0;
        mean_sl_l /= 691.0;
        mean_fr /= 691.0;
        mean_sl_r /= 691.0;
        let c_glob_l = (mean_fl - mean_sl_l) / (mean_sl_l + flr);
        let c_glob_r = (mean_fr - mean_sl_r) / (mean_sl_r + flr);

        let (g0, g12, g3, sf3) = (self.g_photo_0, self.gain_12, self.gain_3, self.sust_frac_3);
        for k in 0..1382 {
            let fl = self.fast_l[k];
            let sl = self.slow_l[k];
            let c_raw = (fl - sl) / (sl + flr);
            let (eye_mean, c_glob) = if k < 691 { (mean_fl, c_glob_l) } else { (mean_fr, c_glob_r) };
            // Same-sign global transient discounting (0.97): attenuates uniform whole-eye illumination steps
            // (Laughlin 1989; Ketkar et al. 2022) without manufacturing opposite-sign contrast in quiet facets.
            let c = if c_raw * c_glob > 0.0 {
                if c_raw > 0.0 { (c_raw - 0.97 * c_glob).max(0.0) } else { (c_raw - 0.97 * c_glob).min(0.0) }
            } else {
                c_raw
            };
            let sust = (fl - eye_mean) / (eye_mean + flr);
            self.g_p12[k] = (g0 + g12 * c).clamp(0.0, 5.0);
            self.g_p3[k] = (g0 + g3 * ((1.0 - sf3) * c + sf3 * sust)).clamp(0.0, 5.0);
        }

        // 2. Push active synaptic releases through excitatory & inhibitory connectome edges
        self.ge.fill(0.0);
        self.gi.fill(0.0);
        for j in 0..self.n_comp {
            let q = self.q[j];
            if q <= 1e-4 {
                continue;
            }
            let (ea, eb) = (self.e_off[j] as usize, self.e_off[j + 1] as usize);
            for k in ea..eb {
                unsafe {
                    *self.ge.get_unchecked_mut(*self.e_dst.get_unchecked(k) as usize) += *self.e_w.get_unchecked(k) * q;
                }
            }
            let (ia, ib) = (self.i_off[j] as usize, self.i_off[j + 1] as usize);
            for k in ia..ib {
                unsafe {
                    *self.gi.get_unchecked_mut(*self.i_dst.get_unchecked(k) as usize) += *self.i_w.get_unchecked(k) * q;
                }
            }
        }

        // Add photoreceptor histamine inhibitory conductance onto lamina L1, L2, L3
        for idx in 0..self.lam_comp.len() {
            let c = self.lam_comp[idx] as usize;
            let f = self.lam_facet[idx] as usize;
            let gp = if self.lam_kind[idx] == 0 { self.g_p12[f] } else { self.g_p3[f] };
            self.gi[c] += gp;
        }

        // 3. Unconditionally stable backward-Euler conductance-shunting membrane update (SIMD-vectorizable, zero libm exp!)
        let (ee, ei) = (self.e_exc, self.e_inh);
        for i in 0..self.n_comp {
            let (ge, gi, cm) = (self.ge[i], self.gi[i], self.cm_m[i]);
            let v = (cm * self.v[i] + self.e_leak[i] + ge * ee + gi * ei) / (cm + 1.0 + ge + gi);
            self.v[i] = v;
            let raw_r = (self.rel_base[i] + self.rel_slope[i] * v).clamp(0.0, 1.0);
            let r = if self.rel_pow2[i] != 0 { raw_r * raw_r } else { raw_r };
            self.q[i] += self.alpha_s[i] * (r - self.q[i]);
        }

        // 4. Update compact per-facet T4/T5 directional summary [1382 * 4]
        self.facet_motion.fill(0.0);
        for k in 0..self.out_comp.len() {
            let lay = self.out_layer[k];
            if lay < 8 {
                let d = (lay & 3) as usize;
                let f = self.out_facet[k] as usize;
                self.facet_motion[4 * f + d] += self.q[self.out_comp[k] as usize];
            }
        }
    }

    /// Push above-threshold stochastic release probabilities into `Brain`'s fast graded-release list.
    pub fn sync_brain_rates(&self, brain: &mut Brain) {
        brain.graded_releases.clear();
        let dt = DT as f32;
        for k in 0..self.out_comp.len() {
            let q = self.q[self.out_comp[k] as usize];
            if q > 0.08 {
                let eff = (q - 0.08) * (1.0 / 0.92);
                let hz = (eff * self.out_max_hz[k]).min(self.out_max_hz[k]);
                let prob = hz * dt;
                if prob > 1e-7 {
                    brain.graded_releases.push((self.out_brain_id[k], prob));
                }
            }
        }
    }

    pub fn step_with_optics(&mut self, optics: &KitchenOptics, brain: &mut Brain) {
        self.step_graded_only(&optics.lum);
        self.sync_brain_rates(brain);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::path::Path;
    use std::time::Instant;

    #[test]
    fn test_retina_parse_settle_and_speed() {
        let p = Path::new("../model/retina.gz");
        if !p.exists() {
            return;
        }
        let f = std::fs::File::open(p).unwrap();
        let mut dec = flate2::read::GzDecoder::new(f);
        let mut raw = Vec::new();
        dec.read_to_end(&mut raw).unwrap();

        let mut ret = Retina::parse(&raw);
        assert!(ret.n_comp > 50_000);

        let mut opt = KitchenOptics::new();
        let r_rest = [0.0, 0.9697, 0.2441, -1.0, 0.0, 0.0, 0.0, -0.2441, 0.9697];
        opt.sample([-20.0, -8.0, 0.16], &r_rest);
        ret.settle(&opt.lum, None);

        // On stationary kitchen table (including bowl, mug, towel, wood planks), all T4/T5 outputs must sit at exact 0!
        let max_motion = ret.facet_motion.iter().cloned().fold(0.0f32, f32::max);
        assert!(max_motion < 1e-6, "stationary kitchen produced false motion: {}", max_motion);

        // Benchmark 500 steps (= 1.0 simulated second at 500 Hz) during active moving stimulus
        let mut lum = opt.lum.clone();
        let t0 = Instant::now();
        for s in 0..500 {
            let phase = (s as f32) * 0.05;
            for k in 0..1382 {
                lum[k] = (0.5 + 0.4 * ((k as f32 * 0.1 - phase).sin())).clamp(0.02, 1.0);
            }
            ret.step_graded_only(&lum);
        }
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let peak_motion = ret.facet_motion.iter().cloned().fold(0.0f32, f32::max);
        println!("Retina 500 steps (1.0 sim s, {} comps): {:.2} ms ({:.1} us/step), peak_motion={:.3}", ret.n_comp, dt_ms, dt_ms * 2.0, peak_motion);
        assert!(peak_motion > 0.05, "moving grating failed to drive T4/T5: {}", peak_motion);
    }
}

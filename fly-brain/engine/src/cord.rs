//! The nerve cord that moves the legs (training/cord/model.py is the readable version): BANC's leg circuits as rate neurons, 2 ms steps.
//! In: what the legs feel [6][11], the command (speed, turn) and the firing of the grooming neurons (/ 60 Hz). Out: 8 commands per leg. File: training/cord/export.py.
#![allow(static_mut_refs, clippy::missing_safety_doc)]

pub struct Cord {
    pub n: usize,
    offsets: Vec<u32>,
    cols: Vec<u32>,
    w: Vec<f32>,       // gain * signed share of the input * strength of the presynaptic cell
    bias: Vec<f32>,
    k: Vec<f32>,       // dt / time constant
    walk: Vec<f32>,
    turn: Vec<f32>,
    s_cell: Vec<u32>,
    s_from: Vec<u32>,
    s_tune: Vec<f32>,
    m_cell: Vec<u32>,
    m_key: Vec<u32>,
    m_force: Vec<f32>,
    muscles: usize,
    arms: Vec<f32>,    // [6 * muscles][8]
    pub rest: Vec<f32>,
    pub feel: Vec<f32>,
    pub cmd: [f32; 2],
    g_cell: Vec<u32>, // the grooming neurons: each gets its own firing
    pub groom: Vec<f32>,
    pub r: Vec<f32>,
    pub u: Vec<f32>,
    pub pull: Vec<f32>, // each muscle's activation, [6 * muscles]
    x: Vec<f32>,
}

const KEEP: f32 = 0.818_730_75; // exp(-2 ms / 10 ms)

impl Cord {
    pub fn parse(b: &[u8]) -> Cord {
        let mut at = 0;
        let mut words = |k: usize| {
            let s: Vec<u32> = b[at..at + 4 * k].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            at += 4 * k;
            s
        };
        let h = words(6);
        assert!(h[0] == 0x4452_4f43 || h[0] == 0x3244_5243); // "CORD", and "CRD2", which ends with the grooming neurons
        let (n, e, s, m, muscles) = (h[1] as usize, h[2] as usize, h[3] as usize, h[4] as usize, h[5] as usize);
        let f = |v: Vec<u32>| v.into_iter().map(f32::from_bits).collect::<Vec<f32>>();
        let c = Cord {
            n,
            muscles,
            offsets: words(n + 1),
            cols: words(e),
            w: f(words(e)),
            bias: f(words(n)),
            k: f(words(n)),
            walk: f(words(n)),
            turn: f(words(n)),
            s_cell: words(s),
            s_from: words(s),
            s_tune: f(words(s)),
            m_cell: words(m),
            m_key: words(m),
            m_force: f(words(m)),
            arms: f(words(6 * muscles * 8)),
            rest: f(words(48)),
            feel: vec![0.0; 66],
            cmd: [0.0; 2],
            g_cell: vec![],
            groom: vec![0.0; 16],
            r: vec![0.0; n],
            u: vec![0.0; 48],
            pull: vec![0.0; 6 * muscles],
            x: vec![0.0; n],
        };
        assert!(c.cols.iter().all(|&j| (j as usize) < n) && c.offsets[n] as usize == e);
        assert!(c.s_cell.iter().chain(&c.m_cell).all(|&j| (j as usize) < n) && c.s_from.iter().all(|&j| j < 66));
        let mut c = c;
        if h[0] == 0x3244_5243 {
            let g = words(1)[0] as usize;
            c.g_cell = words(g);
            assert!(g <= 16 && c.g_cell.iter().all(|&j| (j as usize) < n));
        }
        c.reset();
        c
    }

    pub fn reset(&mut self) {
        self.r.fill(0.0);
        self.u.copy_from_slice(&self.rest);
    }

    pub fn step(&mut self) {
        let (speed, turn) = (self.cmd[0] / 2.0, self.cmd[1] / 4.0);
        for i in 0..self.n {
            let (a, b) = (self.offsets[i] as usize, self.offsets[i + 1] as usize);
            let mut s = 0.0f32;
            for (&j, &w) in self.cols[a..b].iter().zip(&self.w[a..b]) {
                s += w * unsafe { *self.r.get_unchecked(j as usize) }; // checked in parse
            }
            self.x[i] = s + self.bias[i] + self.walk[i] * speed + (self.turn[i] * turn).max(0.0);
        }
        for k in 0..self.s_cell.len() {
            self.x[self.s_cell[k] as usize] += self.s_tune[k] * self.feel[self.s_from[k] as usize];
        }
        for (&c, &g) in self.g_cell.iter().zip(&self.groom) {
            self.x[c as usize] += 2.0 * g;
        }
        for i in 0..self.n {
            let y = 5.0 * self.x[i];
            let soft = if y > 15.0 { y } else { y.exp().ln_1p() } / 5.0;
            self.r[i] += self.k[i] * (soft.tanh() - self.r[i]);
        }
        self.pull.fill(0.0);
        for k in 0..self.m_cell.len() {
            self.pull[self.m_key[k] as usize] += self.m_force[k] * self.r[self.m_cell[k] as usize];
        }
        for l in 0..6 {
            for j in 0..8 {
                let mut raw = self.rest[8 * l + j];
                for a in 0..self.muscles {
                    let q = l * self.muscles + a;
                    raw += self.pull[q] * self.arms[8 * q + j];
                }
                let u = &mut self.u[8 * l + j];
                *u = KEEP * *u + (1.0 - KEEP) * raw;
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::Cord;
    static mut CORD: Option<Cord> = None;
    fn cord() -> &'static mut Cord {
        unsafe { CORD.as_mut().expect("cord_init first") }
    }
    /// Parse the file in the buffer from `alloc` (and free it); returns the number of neurons
    #[no_mangle]
    pub unsafe extern "C" fn cord_init(ptr: *mut u8, len: usize) -> usize {
        let b = Vec::from_raw_parts(ptr, len, len);
        CORD = Some(Cord::parse(&b));
        cord().n
    }
    #[no_mangle]
    pub extern "C" fn cord_feel() -> *mut f32 {
        cord().feel.as_mut_ptr()
    }
    #[no_mangle]
    pub extern "C" fn cord_groom() -> *mut f32 {
        cord().groom.as_mut_ptr()
    }
    #[no_mangle]
    pub extern "C" fn cord_rates() -> *const f32 {
        cord().r.as_ptr()
    }
    #[no_mangle]
    pub extern "C" fn cord_out() -> *const f32 {
        cord().u.as_ptr()
    }
    #[no_mangle]
    pub extern "C" fn cord_reset() {
        cord().reset();
    }
    #[no_mangle]
    pub extern "C" fn cord_step(speed: f32, turn: f32) {
        cord().cmd = [speed, turn];
        cord().step();
    }
}

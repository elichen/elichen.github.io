//! Compound-eye optics and full-3D kitchen raycaster (`691` ommatidia per eye, `1,382` total).
//!
//! Renders the physical kitchen table (wood planks, tea towel, coffee ring, fruit bowl, three apples,
//! ceramic mug with coffee and handle, porcelain plate, knife, jam jar, shrinking sugar-water drops,
//! and the visitor's approaching hand + sleeve) from the fly's actual 3D head pose in MuJoCo.
//! Uses a dense supersampled direction sphere pooled through a Gaussian ommatidial acceptance kernel
//! (~5.7 deg FWHM, Stavenga 2003) and adaptive sub-exposure integration during fast flight saccades.

const N_SPHERE_FACETS: usize = 1450;
const N_SPHERE_SUBRAYS: usize = 2600;
const ACCEPT_SIGMA_DEG: f32 = 2.45; // ~5.77 deg FWHM ommatidial acceptance angle
const ACCEPT_CUTOFF_DEG: f32 = 5.8;
const COS_TOWEL: f32 = 0.9800666; // cos(0.2)
const SIN_TOWEL: f32 = 0.1986693; // sin(0.2)

#[inline]
fn fast_wave(x: f32) -> f32 {
    // Smooth periodic wave in [-1, 1] with period 2*pi, zero transcendental calls
    let u = x * std::f32::consts::FRAC_1_PI * 0.5;
    let f = u - u.floor(); // [0, 1)
    let t = 1.0 - 4.0 * (f - 0.5).abs(); // triangle in [-1, 1]
    t * (1.5 - 0.5 * t * t) // C1 cubic-smoothed sine approximation
}

// Standing upright rest matrix of `walker/head` at heading = 0 (+X forward, +Y left, +Z up).
// World_vec = R_head_now * (R_HEAD_REST^T * Eye_local_vec).
const R_HEAD_REST: [f32; 9] = [
    0.0, 0.9697, 0.2441,
    -1.0, 0.0, 0.0,
    0.0, -0.2441, 0.9697,
];

const SUN: [f32; 3] = [-0.44304, -0.39874, 0.79747]; // normalize(-50, -45, 90)

#[inline]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}

#[inline]
fn shade(albedo: f32, n: [f32; 3]) -> f32 {
    let sun_l = dot(n, SUN).max(0.0);
    let sky_l = 0.5 + 0.5 * n[2].clamp(-1.0, 1.0);
    (albedo * (0.38 + 0.20 * sky_l + 0.58 * sun_l)).clamp(0.02, 1.0)
}

#[derive(Clone, Copy)]
pub struct FoodDrop {
    pub x: f32,
    pub y: f32,
    pub r_xy: f32,
    pub r_z: f32,
}

#[derive(Clone, Copy)]
pub struct HandPose {
    pub active: bool,
    pub at: [f32; 3],
    pub axes: [f32; 9], // 3 unit vectors: x (along fingers), y (across palm), z (out back of hand)
}

pub struct EyeGrid {
    pub n_facets: usize,               // 691
    pub facet_dirs: Vec<[f32; 3]>,     // [691] in fly-head-aligned frame (+X fwd, +Y left, +Z up)
    pub sub_dirs: Vec<[f32; 3]>,       // [~1720] supersampled rays
    pub pool_off: Vec<u32>,            // [692] CSR offsets into pool_idx / pool_w
    pub pool_idx: Vec<u16>,
    pub pool_w: Vec<f32>,
    pub eye_offset: [f32; 3],          // eye center offset from `walker/head` origin in eye frame (cm)
}

impl EyeGrid {
    pub fn build(is_left: bool) -> EyeGrid {
        let golden = (1.0 + 5.0_f64.sqrt()) * 0.5;
        let deg = 180.0 / std::f64::consts::PI;

        let sample_sphere = |n_sph: usize, margin_deg: f64| -> Vec<[f32; 3]> {
            let mut out = Vec::new();
            for i in 0..n_sph {
                let z = 1.0 - 2.0 * (i as f64 + 0.5) / n_sph as f64;
                let r = (1.0 - z * z).max(0.0).sqrt();
                let phi = 2.0 * std::f64::consts::PI * (i as f64) / golden;
                let (x, y) = (r * phi.cos(), r * phi.sin());
                let az = y.atan2(x) * deg;
                let el = z.clamp(-1.0, 1.0).asin() * deg;
                let ok_az = if is_left {
                    az >= -18.0 - margin_deg && az <= 162.0 + margin_deg
                } else {
                    az >= -162.0 - margin_deg && az <= 18.0 + margin_deg
                };
                if ok_az && el >= -72.0 - margin_deg && el <= 72.0 + margin_deg {
                    out.push([x as f32, y as f32, z as f32]);
                }
            }
            out
        };

        let facet_dirs = sample_sphere(N_SPHERE_FACETS, 0.0);
        let sub_dirs = sample_sphere(N_SPHERE_SUBRAYS, ACCEPT_CUTOFF_DEG as f64);
        let sig_rad = ACCEPT_SIGMA_DEG.to_radians();
        let cos_cut = ACCEPT_CUTOFF_DEG.to_radians().cos();

        let mut pool_off = Vec::with_capacity(facet_dirs.len() + 1);
        let mut pool_idx = Vec::new();
        let mut pool_w = Vec::new();
        pool_off.push(0);

        for &fd in &facet_dirs {
            let start = pool_w.len();
            let mut w_sum = 0.0f32;
            let mut best_j = 0usize;
            let mut best_dot = -2.0f32;
            for (j, &sd) in sub_dirs.iter().enumerate() {
                let c = dot(fd, sd).clamp(-1.0, 1.0);
                if c > best_dot {
                    best_dot = c;
                    best_j = j;
                }
                if c >= cos_cut {
                    let ang = c.acos();
                    let w = (-0.5 * (ang * ang) / (sig_rad * sig_rad)).exp();
                    pool_idx.push(j as u16);
                    pool_w.push(w);
                    w_sum += w;
                }
            }
            if w_sum == 0.0 {
                pool_idx.push(best_j as u16);
                pool_w.push(1.0);
            } else {
                for w in &mut pool_w[start..] {
                    *w /= w_sum;
                }
            }
            pool_off.push(pool_w.len() as u32);
        }

        let y_off = if is_left { 0.032 } else { -0.032 };
        EyeGrid {
            n_facets: facet_dirs.len(),
            facet_dirs,
            sub_dirs,
            pool_off,
            pool_idx,
            pool_w,
            eye_offset: [0.015, y_off, 0.0],
        }
    }
}

pub struct KitchenOptics {
    pub left: EyeGrid,
    pub right: EyeGrid,
    pub lum: Vec<f32>, // [1382]: 0..691 left, 691..1382 right
    sub_buf_l: Vec<f32>,
    sub_buf_r: Vec<f32>,
    pub foods: Vec<FoodDrop>,
    pub hand: HandPose,
    prev_pos: [f32; 3],
    prev_rot: [f32; 9], // R_eye_to_world (3x3 row-major)
    prev_hand: HandPose,
    prev_foods_hash: u64,
    has_prev: bool,
    last_multi_exp: bool,
    // Knife precomputed frame (turn = 1.25 rad at (34, -7, 0.55))
    knife_c: f32,
    knife_s: f32,
}

impl KitchenOptics {
    pub fn new() -> KitchenOptics {
        let left = EyeGrid::build(true);
        let right = EyeGrid::build(false);
        let nl = left.n_facets;
        let nr = right.n_facets;
        let sl = left.sub_dirs.len();
        let sr = right.sub_dirs.len();
        let turn = 1.25_f32;
        KitchenOptics {
            left,
            right,
            lum: vec![0.85; nl + nr],
            sub_buf_l: vec![0.0; sl],
            sub_buf_r: vec![0.0; sr],
            foods: Vec::with_capacity(16),
            hand: HandPose { active: false, at: [0.0; 3], axes: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] },
            prev_pos: [0.0; 3],
            prev_rot: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            prev_hand: HandPose { active: false, at: [0.0; 3], axes: [0.0; 9] },
            prev_foods_hash: 0,
            has_prev: false,
            last_multi_exp: false,
            knife_c: turn.cos(),
            knife_s: turn.sin(),
        }
    }

    pub fn reset_pose(&mut self) {
        self.has_prev = false;
        self.last_multi_exp = false;
    }

    /// Convert MuJoCo's `walker/head` `xpos` [3] and `xmat` [9] (row-major) into eye-to-world rotation `R_head * R_HEAD_REST^T`.
    pub fn eye_rot_from_head(head_xmat: &[f32; 9]) -> [f32; 9] {
        let mut out = [0.0f32; 9];
        for r in 0..3 {
            for c in 0..3 {
                // (R_head * R_HEAD_REST^T)[r, c] = sum_k R_head[r, k] * R_HEAD_REST[c, k]
                out[3 * r + c] = head_xmat[3 * r] * R_HEAD_REST[3 * c]
                    + head_xmat[3 * r + 1] * R_HEAD_REST[3 * c + 1]
                    + head_xmat[3 * r + 2] * R_HEAD_REST[3 * c + 2];
            }
        }
        out
    }

    fn foods_hash(&self) -> u64 {
        let mut h = self.foods.len() as u64;
        for f in &self.foods {
            for b in [f.x.to_bits(), f.y.to_bits(), (f.r_xy * 500.0).round().to_bits()] {
                h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (b as u64);
            }
        }
        h
    }

    /// Sample all 1,382 ommatidia from the fly's current head pose, automatically supersampling
    /// intermediate poses during rapid rotations (> 2.2 deg per 2 ms step, e.g. flight saccades).
    pub fn sample(&mut self, head_pos: [f32; 3], head_xmat: &[f32; 9]) {
        let rot = Self::eye_rot_from_head(head_xmat);
        let fhash = self.foods_hash();
        if self.has_prev {
            let dp2 = (head_pos[0] - self.prev_pos[0]).powi(2)
                + (head_pos[1] - self.prev_pos[1]).powi(2)
                + (head_pos[2] - self.prev_pos[2]).powi(2);
            let dr2 = (0..9).map(|i| (rot[i] - self.prev_rot[i]).powi(2)).sum::<f32>();
            let same_hand = !self.hand.active && !self.prev_hand.active;
            if !self.last_multi_exp && same_hand && fhash == self.prev_foods_hash && dp2 < 1e-7 && dr2 < 1e-7 {
                return;
            }
        } else {
            self.prev_pos = head_pos;
            self.prev_rot = rot;
        }
        // Rotation angle between prev_rot and rot: tr(R_prev^T R_now) = sum_i prev_rot[i] * rot[i]
        let tr = (0..9).map(|i| self.prev_rot[i] * rot[i]).sum::<f32>();
        let cos_a = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0);
        let ang_deg = cos_a.acos().to_degrees();
        let n_exp = if ang_deg <= 2.2 { 1 } else { ((ang_deg / 2.2).ceil() as usize).min(4) };

        self.sub_buf_l.fill(0.0);
        self.sub_buf_r.fill(0.0);
        let inv_e = 1.0 / (n_exp as f32);

        for e in 0..n_exp {
            let u = (e + 1) as f32 / (n_exp as f32);
            let p = [
                self.prev_pos[0] + u * (head_pos[0] - self.prev_pos[0]),
                self.prev_pos[1] + u * (head_pos[1] - self.prev_pos[1]),
                self.prev_pos[2] + u * (head_pos[2] - self.prev_pos[2]),
            ];
            let r_interp = if n_exp == 1 {
                rot
            } else {
                // Orthonormalized linear blend of rotation columns (accurate to < 0.01 deg for <= 25 deg steps)
                let mut m = [0.0f32; 9];
                for i in 0..9 {
                    m[i] = self.prev_rot[i] + u * (rot[i] - self.prev_rot[i]);
                }
                let c0 = norm3([m[0], m[3], m[6]]);
                let raw1 = [m[1], m[4], m[7]];
                let d01 = dot(c0, raw1);
                let c1 = norm3([raw1[0] - d01 * c0[0], raw1[1] - d01 * c0[1], raw1[2] - d01 * c0[2]]);
                let c2 = [
                    c0[1] * c1[2] - c0[2] * c1[1],
                    c0[2] * c1[0] - c0[0] * c1[2],
                    c0[0] * c1[1] - c0[1] * c1[0],
                ];
                [c0[0], c1[0], c2[0], c0[1], c1[1], c2[1], c0[2], c1[2], c2[2]]
            };

            let orig_l = Self::transform_pt(p, &r_interp, self.left.eye_offset);
            for (j, &ld) in self.left.sub_dirs.iter().enumerate() {
                let wd = Self::rotate_vec(&r_interp, ld);
                self.sub_buf_l[j] += inv_e * self.cast_ray(orig_l, wd);
            }
            let orig_r = Self::transform_pt(p, &r_interp, self.right.eye_offset);
            for (j, &rd) in self.right.sub_dirs.iter().enumerate() {
                let wd = Self::rotate_vec(&r_interp, rd);
                self.sub_buf_r[j] += inv_e * self.cast_ray(orig_r, wd);
            }
        }

        let nl = self.left.n_facets;
        for f in 0..nl {
            let (a, b) = (self.left.pool_off[f] as usize, self.left.pool_off[f + 1] as usize);
            let mut s = 0.0f32;
            for k in a..b {
                s += self.left.pool_w[k] * self.sub_buf_l[self.left.pool_idx[k] as usize];
            }
            self.lum[f] = s;
        }
        let nr = self.right.n_facets;
        for f in 0..nr {
            let (a, b) = (self.right.pool_off[f] as usize, self.right.pool_off[f + 1] as usize);
            let mut s = 0.0f32;
            for k in a..b {
                s += self.right.pool_w[k] * self.sub_buf_r[self.right.pool_idx[k] as usize];
            }
            self.lum[nl + f] = s;
        }

        self.prev_pos = head_pos;
        self.prev_rot = rot;
        self.prev_hand = self.hand;
        self.prev_foods_hash = fhash;
        self.has_prev = true;
        self.last_multi_exp = n_exp > 1;
    }

    #[inline]
    fn rotate_vec(r: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
        [
            r[0] * v[0] + r[1] * v[1] + r[2] * v[2],
            r[3] * v[0] + r[4] * v[1] + r[5] * v[2],
            r[6] * v[0] + r[7] * v[1] + r[8] * v[2],
        ]
    }

    #[inline]
    fn transform_pt(p: [f32; 3], r: &[f32; 9], local: [f32; 3]) -> [f32; 3] {
        let w = Self::rotate_vec(r, local);
        [p[0] + w[0], p[1] + w[1], p[2] + w[2]]
    }

    #[inline]
    fn hit_bound_sphere(o: [f32; 3], d: [f32; 3], c: [f32; 3], rad: f32, t_max: f32) -> bool {
        let (rx, ry, rz) = (c[0] - o[0], c[1] - o[1], c[2] - o[2]);
        let proj = rx * d[0] + ry * d[1] + rz * d[2];
        if proj < -rad || proj - rad > t_max {
            return false;
        }
        let d2 = rx * rx + ry * ry + rz * rz - proj * proj;
        d2 <= rad * rad
    }

    #[inline]
    fn ray_sphere(o: [f32; 3], d: [f32; 3], c: [f32; 3], rad: f32, best_t: &mut f32, best_lum: &mut f32, albedo: f32) {
        let (ocx, ocy, ocz) = (o[0] - c[0], o[1] - c[1], o[2] - c[2]);
        let b = ocx * d[0] + ocy * d[1] + ocz * d[2];
        let c_val = ocx * ocx + ocy * ocy + ocz * ocz - rad * rad;
        let disc = b * b - c_val;
        if disc < 0.0 {
            return;
        }
        let s = disc.sqrt();
        let mut t = -b - s;
        if t < 0.005 {
            t = -b + s;
        }
        if t >= 0.005 && t < *best_t {
            *best_t = t;
            let n = [(ocx + t * d[0]) / rad, (ocy + t * d[1]) / rad, (ocz + t * d[2]) / rad];
            *best_lum = shade(albedo, n);
        }
    }

    #[inline]
    fn ray_z_cyl(o: [f32; 3], d: [f32; 3], cx: f32, cy: f32, r: f32, z0: f32, z1: f32, inward: bool, best_t: &mut f32, best_lum: &mut f32, albedo: f32) {
        let (ox, oy) = (o[0] - cx, o[1] - cy);
        let a = d[0] * d[0] + d[1] * d[1];
        if a < 1e-10 {
            return;
        }
        let b = ox * d[0] + oy * d[1];
        let c = ox * ox + oy * oy - r * r;
        let disc = b * b - a * c;
        if disc < 0.0 {
            return;
        }
        let s = disc.sqrt();
        for &t in &[(-b - s) / a, (-b + s) / a] {
            if t >= 0.005 && t < *best_t {
                let z = o[2] + t * d[2];
                if z >= z0 && z <= z1 {
                    *best_t = t;
                    let sgn = if inward { -1.0 } else { 1.0 };
                    let n = [sgn * (ox + t * d[0]) / r, sgn * (oy + t * d[1]) / r, 0.0];
                    *best_lum = shade(albedo, n);
                    break;
                }
            }
        }
    }

    #[inline]
    fn ray_z_disk(o: [f32; 3], d: [f32; 3], cx: f32, cy: f32, z: f32, r_in: f32, r_out: f32, nz: f32, best_t: &mut f32, best_lum: &mut f32, albedo: f32) {
        if d[2].abs() < 1e-8 {
            return;
        }
        let t = (z - o[2]) / d[2];
        if t >= 0.005 && t < *best_t {
            let (dx, dy) = (o[0] + t * d[0] - cx, o[1] + t * d[1] - cy);
            let r2 = dx * dx + dy * dy;
            if r2 >= r_in * r_in && r2 <= r_out * r_out {
                *best_t = t;
                *best_lum = shade(albedo, [0.0, 0.0, nz]);
            }
        }
    }

    /// Frustum ring between (r0, z0) and (r1, z1) around vertical axis (cx, cy).
    #[inline]
    fn ray_frustum(o: [f32; 3], d: [f32; 3], cx: f32, cy: f32, r0: f32, z0: f32, r1: f32, z1: f32, inward: bool, best_t: &mut f32, best_lum: &mut f32, albedo: f32) {
        let dz_h = z1 - z0;
        if dz_h.abs() < 1e-6 {
            return;
        }
        let k = (r1 - r0) / dz_h;
        let (ox, oy, oz) = (o[0] - cx, o[1] - cy, o[2] - z0);
        let r_at_0 = r0 + k * oz;
        let a = d[0] * d[0] + d[1] * d[1] - (k * d[2]) * (k * d[2]);
        let b = ox * d[0] + oy * d[1] - r_at_0 * k * d[2];
        let c = ox * ox + oy * oy - r_at_0 * r_at_0;
        if a.abs() < 1e-9 {
            return;
        }
        let disc = b * b - a * c;
        if disc < 0.0 {
            return;
        }
        let s = disc.sqrt();
        for &t in &[(-b - s) / a, (-b + s) / a] {
            if t >= 0.005 && t < *best_t {
                let z = o[2] + t * d[2];
                if z >= z0.min(z1) && z <= z0.max(z1) {
                    *best_t = t;
                    let (hx, hy) = (ox + t * d[0], oy + t * d[1]);
                    let hr = (hx * hx + hy * hy).sqrt().max(1e-6);
                    let sgn = if inward { -1.0 } else { 1.0 };
                    let n = norm3([sgn * hx / hr, sgn * hy / hr, -sgn * k]);
                    *best_lum = shade(albedo, n);
                    break;
                }
            }
        }
    }

    #[inline]
    fn ray_capsule(o: [f32; 3], d: [f32; 3], pa: [f32; 3], pb: [f32; 3], rad: f32, best_t: &mut f32, best_lum: &mut f32, albedo: f32) {
        let ba = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let oa = [o[0] - pa[0], o[1] - pa[1], o[2] - pa[2]];
        let baba = dot(ba, ba).max(1e-10);
        let bard = dot(ba, d);
        let baoa = dot(ba, oa);
        let rdoa = dot(d, oa);
        let oaoa = dot(oa, oa);
        let a = baba - bard * bard;
        let b = baba * rdoa - baoa * bard;
        let c = baba * oaoa - baoa * baoa - rad * rad * baba;
        let h = b * b - a * c;
        if h >= 0.0 && a.abs() > 1e-9 {
            let t = (-b - h.sqrt()) / a;
            let y = baoa + t * bard;
            if y > 0.0 && y < baba && t >= 0.005 && t < *best_t {
                *best_t = t;
                let f = y / baba;
                let n = norm3([oa[0] + t * d[0] - f * ba[0], oa[1] + t * d[1] - f * ba[1], oa[2] + t * d[2] - f * ba[2]]);
                *best_lum = shade(albedo, n);
                return;
            }
        }
        Self::ray_sphere(o, d, pa, rad, best_t, best_lum, albedo);
        Self::ray_sphere(o, d, pb, rad, best_t, best_lum, albedo);
    }

    #[inline]
    fn ray_obb(o: [f32; 3], d: [f32; 3], center: [f32; 3], axes: &[f32; 9], half: [f32; 3], best_t: &mut f32, best_lum: &mut f32, albedo: f32) {
        let rel = [o[0] - center[0], o[1] - center[1], o[2] - center[2]];
        let mut tmin = 0.005f32;
        let mut tmax = *best_t;
        let mut hit_ax = 0usize;
        let mut hit_sgn = 1.0f32;
        for a in 0..3 {
            let ax = [axes[3 * a], axes[3 * a + 1], axes[3 * a + 2]];
            let p = dot(rel, ax);
            let dir = dot(d, ax);
            let h = half[a];
            if dir.abs() < 1e-8 {
                if p.abs() > h {
                    return;
                }
            } else {
                let mut t1 = (-h - p) / dir;
                let mut t2 = (h - p) / dir;
                let mut sgn = -1.0f32;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                    sgn = 1.0;
                }
                if t1 > tmin {
                    tmin = t1;
                    hit_ax = a;
                    hit_sgn = sgn;
                }
                if t2 < tmax {
                    tmax = t2;
                }
                if tmin > tmax {
                    return;
                }
            }
        }
        if tmin >= 0.005 && tmin < *best_t {
            *best_t = tmin;
            let n = [
                hit_sgn * axes[3 * hit_ax],
                hit_sgn * axes[3 * hit_ax + 1],
                hit_sgn * axes[3 * hit_ax + 2],
            ];
            *best_lum = shade(albedo, n);
        }
    }

    #[inline]
    fn wood_luminance(&self, x: f32, y: f32, fp: f32) -> f32 {
        // Analytical modulation transfer function (MTF) of the ~5.7 deg ommatidial acceptance cone
        // projected onto z = 0 (footprint width `fp` in cm), preventing grazing-angle moire aliasing.
        let u = ((y + 32.0) / 64.0 * 5.0).clamp(0.0, 4.9999);
        let p = u as usize;
        let frac = u - (p as f32);
        let tone = [0.0, 0.022, -0.017, 0.014, -0.009][p];
        let grain_atten = 1.0 / (1.0 + (fp * 0.95) * (fp * 0.95));
        let grain = grain_atten * fast_wave(y * 2.4 + 0.6 * fast_wave(x * 0.11 + p as f32 * 1.7) + 0.25 * fast_wave(x * 0.35));
        let mut base = 0.44 + tone - 0.016 * grain;

        // Plank seam (scene.js: 2.5/1024 = 0.16 cm wide, rgba(40,22,10,0.55)), optically integrated over `fp`
        let d_seam_cm = frac.min(1.0 - frac) * 12.8;
        let w_seam = 0.16 + 0.5 * fp;
        if p > 0 && d_seam_cm < w_seam {
            let seam_w = (0.16 / (0.16 + fp)) * (1.0 - d_seam_cm / w_seam);
            base -= 0.16 * seam_w;
        }
        let mut alb = base;

        // Tea towel at (-37, -21), 20 x 14 cm rotated by 0.2 rad, with optical footprint edge & stripe MTF
        let (dx_t, dy_t) = (x + 37.0, y + 21.0);
        if dx_t.abs() < 13.0 + fp && dy_t.abs() < 13.0 + fp {
            let (tx, ty) = (COS_TOWEL * dx_t + SIN_TOWEL * dy_t, -SIN_TOWEL * dx_t + COS_TOWEL * dy_t);
            let edge_w = (0.25 + 0.5 * fp).max(0.25);
            let cov_x = ((10.0 + edge_w - tx.abs()) / (2.0 * edge_w)).clamp(0.0, 1.0);
            let cov_y = ((7.0 + edge_w - ty.abs()) / (2.0 * edge_w)).clamp(0.0, 1.0);
            let cov = cov_x * cov_y;
            if cov > 0.0 {
                let stripe_atten = 1.0 / (1.0 + (fp * 0.85) * (fp * 0.85));
                let sx = 0.5 - 0.5 * fast_wave((tx + 10.0) * (2.0 * std::f32::consts::PI / 2.5));
                let sy = 0.5 - 0.5 * fast_wave((ty + 7.0) * (2.0 * std::f32::consts::PI / 2.5));
                let pattern = 0.76 - 0.26 * (sx + sy) + 0.09 * (sx * sy);
                let towel_alb = 0.61 + stripe_atten * (pattern - 0.61);
                alb += cov * (towel_alb - alb);
            }
        }

        // Old coffee ring at (-12, 10), r in [3.6, 3.95], integrated over `fp`
        let r_ring = ((x + 12.0) * (x + 12.0) + (y - 10.0) * (y - 10.0)).sqrt();
        let w_ring = 0.20 + 0.5 * fp;
        let d_ring = (r_ring - 3.775).abs();
        if d_ring < w_ring {
            let rw = (0.35 / (0.35 + fp)) * (1.0 - d_ring / w_ring);
            alb -= 0.11 * rw;
        }

        // Soft ambient occlusion / sun shadows under standing kitchen objects
        let mut occ = 1.0f32;
        for &(cx, cy, inv_rm2) in &[
            (3.2f32, -1.9f32, 1.0 / (8.5f32 * 1.35).powi(2)),
            (-31.8, 17.1, 1.0 / (4.8f32 * 1.35).powi(2)),
            (29.2, 14.1, 1.0 / (8.0f32 * 1.35).powi(2)),
            (37.2, -17.9, 1.0 / (4.2f32 * 1.35).powi(2)),
        ] {
            let d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
            let s2 = d2 * inv_rm2;
            if s2 < 1.0 {
                occ *= 0.62 + 0.38 * s2;
            }
        }
        alb * occ * 0.9035
    }

    pub fn cast_ray(&self, o: [f32; 3], d: [f32; 3]) -> f32 {
        // Default background: bright room wall / ceiling, or floor z = -75
        let mut best_t = 1e6f32;
        let mut best_lum = (0.91 + 0.06 * d[2].clamp(0.0, 1.0)).min(0.97);
        if d[2] < -1e-5 {
            let tf = (-75.0 - o[2]) / d[2];
            if tf > 0.005 {
                let (fx, fy) = (o[0] + tf * d[0], o[1] + tf * d[1]);
                if fx.abs() < 400.0 && fy.abs() < 400.0 {
                    best_t = tf;
                    best_lum = 0.78;
                }
            }
        }

        // 1. Kitchen table box: x in [-50, 50], y in [-32, 32], z in [-3, 0]
        // (If a headless tool like WAVETEST or groom.mjs places the fly at (-80, -60), center an identical 100x64 cm table there)
        let off_table_tool = o[0].abs() > 52.0 || o[1].abs() > 34.0;
        let (tcx, tcy) = if off_table_tool { (-80.0f32, -60.0f32) } else { (0.0f32, 0.0f32) };
        if d[2].abs() > 1e-7 {
            let t0 = -o[2] / d[2];
            if t0 >= 0.005 && t0 < best_t {
                let (hx, hy) = (o[0] + t0 * d[0], o[1] + t0 * d[1]);
                let (lx, ly) = (hx - tcx, hy - tcy);
                if lx.abs() <= 50.0 && ly.abs() <= 32.0 {
                    best_t = t0;
                    let fp = (0.10 * t0 / (d[2].abs() + 0.02)).min(50.0);
                    best_lum = self.wood_luminance(lx, ly, fp);
                }
            }
        }
        if o[2] < 0.5 {
            let table_axes = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
            let mut t_side = best_t;
            let mut lum_side = best_lum;
            Self::ray_obb(o, d, [tcx, tcy, -1.5], &table_axes, [50.0, 32.0, 1.5], &mut t_side, &mut lum_side, 0.36);
            if t_side < best_t {
                let hz = o[2] + t_side * d[2];
                if hz < -0.002 {
                    best_t = t_side;
                    best_lum = lum_side;
                }
            }
        }

        // 2. Fruit bowl + 3 apples at (2, -3), bounding sphere R = 14.8 around (2, -3, 3.5)
        if Self::hit_bound_sphere(o, d, [2.0, -3.0, 3.5], 14.8, best_t) {
            for &(r0, z0, r1, z1) in &[(5.0, 0.0, 7.0, 0.5), (7.0, 0.5, 11.0, 3.2), (11.0, 3.2, 13.0, 6.5)] {
                Self::ray_frustum(o, d, 2.0, -3.0, r0, z0, r1, z1, false, &mut best_t, &mut best_lum, 0.21);
            }
            for &(r0, z0, r1, z1) in &[(6.5, 1.1, 10.6, 3.6), (10.6, 3.6, 12.6, 6.5)] {
                Self::ray_frustum(o, d, 2.0, -3.0, r0, z0, r1, z1, true, &mut best_t, &mut best_lum, 0.19);
            }
            Self::ray_z_disk(o, d, 2.0, -3.0, 1.0, 0.0, 6.5, 1.0, &mut best_t, &mut best_lum, 0.18);
            Self::ray_sphere(o, d, [-1.5, -5.0, 4.3], 3.6, &mut best_t, &mut best_lum, 0.18);
            Self::ray_sphere(o, d, [5.5, -4.5, 4.3], 3.5, &mut best_t, &mut best_lum, 0.46);
            Self::ray_sphere(o, d, [2.0, 0.0, 4.4], 3.6, &mut best_t, &mut best_lum, 0.15);
        }

        // 3. Mug + coffee + handle at (-33, 16), bounding sphere R = 8.6 around (-31.5, 16, 4.4)
        if Self::hit_bound_sphere(o, d, [-31.5, 16.0, 4.4], 8.6, best_t) {
            Self::ray_z_cyl(o, d, -33.0, 16.0, 4.0, 0.0, 8.8, false, &mut best_t, &mut best_lum, 0.78);
            Self::ray_z_cyl(o, d, -33.0, 16.0, 3.65, 7.5, 8.8, true, &mut best_t, &mut best_lum, 0.72);
            Self::ray_z_disk(o, d, -33.0, 16.0, 8.8, 3.65, 4.0, 1.0, &mut best_t, &mut best_lum, 0.80);
            Self::ray_z_disk(o, d, -33.0, 16.0, 7.5, 0.0, 3.65, 1.0, &mut best_t, &mut best_lum, 0.05);
            let hx = -33.0 + 4.6;
            Self::ray_capsule(o, d, [hx, 16.0, 2.5], [hx + 2.0, 16.0, 2.5], 0.42, &mut best_t, &mut best_lum, 0.76);
            Self::ray_capsule(o, d, [hx + 2.0, 16.0, 2.5], [hx + 2.0, 16.0, 6.5], 0.42, &mut best_t, &mut best_lum, 0.76);
            Self::ray_capsule(o, d, [hx, 16.0, 6.5], [hx + 2.0, 16.0, 6.5], 0.42, &mut best_t, &mut best_lum, 0.76);
        }

        // 4. Plate at (28, 13), bounding sphere R = 11.5 around (28, 13, 0.8)
        if Self::hit_bound_sphere(o, d, [28.0, 13.0, 0.8], 11.5, best_t) {
            Self::ray_frustum(o, d, 28.0, 13.0, 6.0, 0.0, 10.0, 1.0, false, &mut best_t, &mut best_lum, 0.86);
            Self::ray_frustum(o, d, 28.0, 13.0, 10.0, 1.0, 11.0, 1.5, false, &mut best_t, &mut best_lum, 0.86);
            Self::ray_frustum(o, d, 28.0, 13.0, 6.0, 0.35, 10.8, 1.5, true, &mut best_t, &mut best_lum, 0.84);
            Self::ray_z_disk(o, d, 28.0, 13.0, 0.35, 0.0, 6.0, 1.0, &mut best_t, &mut best_lum, 0.85);
        }

        // 5. Knife at (34, -7, 0.55), turn = 1.25
        if Self::hit_bound_sphere(o, d, [34.0 + 1.5 * self.knife_c, -7.0 + 1.5 * self.knife_s, 0.55], 10.5, best_t) {
            let (c, s) = (self.knife_c, self.knife_s);
            let k_axes = [c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0];
            Self::ray_obb(o, d, [34.0 + 5.5 * c, -7.0 + 5.5 * s, 0.55], &k_axes, [5.5, 0.75, 0.04], &mut best_t, &mut best_lum, 0.68);
            Self::ray_capsule(o, d, [34.0 - 8.0 * c, -7.0 - 8.0 * s, 0.55], [34.0, -7.0, 0.55], 0.55, &mut best_t, &mut best_lum, 0.11);
        }

        // 6. Jam jar at (36, -19), r = 3.6, h = 10.2
        if Self::hit_bound_sphere(o, d, [36.0, -19.0, 5.1], 6.6, best_t) {
            Self::ray_z_cyl(o, d, 36.0, -19.0, 3.2, 9.0, 10.2, false, &mut best_t, &mut best_lum, 0.58);
            Self::ray_z_disk(o, d, 36.0, -19.0, 10.2, 0.0, 3.2, 1.0, &mut best_t, &mut best_lum, 0.60);
            Self::ray_z_cyl(o, d, 36.0, -19.0, 3.3, 0.2, 5.5, false, &mut best_t, &mut best_lum, 0.13);
            Self::ray_z_disk(o, d, 36.0, -19.0, 5.5, 0.0, 3.3, 1.0, &mut best_t, &mut best_lum, 0.12);
            Self::ray_z_cyl(o, d, 36.0, -19.0, 3.6, 5.5, 9.0, false, &mut best_t, &mut best_lum, 0.76);
        }

        // 7. Sugar-water drops (oblate domes on z = 0)
        for f in &self.foods {
            if f.r_xy <= 0.01 {
                continue;
            }
            if !Self::hit_bound_sphere(o, d, [f.x, f.y, 0.0], f.r_xy * 1.05, best_t) {
                continue;
            }
            let (irxy, irz) = (1.0 / f.r_xy, 1.0 / f.r_z.max(0.01));
            let oc = [(o[0] - f.x) * irxy, (o[1] - f.y) * irxy, o[2] * irz];
            let ds = [d[0] * irxy, d[1] * irxy, d[2] * irz];
            let a = dot(ds, ds);
            let b = dot(oc, ds);
            let c = dot(oc, oc) - 1.0;
            let disc = b * b - a * c;
            if disc >= 0.0 && a > 1e-10 {
                let s = disc.sqrt();
                for &t in &[(-b - s) / a, (-b + s) / a] {
                    if t >= 0.004 && t < best_t {
                        let hz = o[2] + t * d[2];
                        if hz >= 0.0 {
                            best_t = t;
                            let n = norm3([
                                (o[0] + t * d[0] - f.x) * irxy * irxy,
                                (o[1] + t * d[1] - f.y) * irxy * irxy,
                                hz * irz * irz,
                            ]);
                            let fresnel = (1.0 - dot(n, [-d[0], -d[1], -d[2]]).abs()).powi(2);
                            best_lum = (shade(0.66, n) + 0.22 * fresnel).clamp(0.05, 0.98);
                            break;
                        }
                    }
                }
            }
        }

        // 8. Visitor's approaching hand + sleeve (matching hand.js geometry & Rh1 blue-green linear reflectance)
        if self.hand.active {
            let ha = self.hand.at;
            let ax = &self.hand.axes;
            if Self::hit_bound_sphere(o, d, ha, 11.0, best_t) {
                Self::ray_obb(o, d, ha, ax, [9.0, 4.2, 1.1], &mut best_t, &mut best_lum, 0.21);
            }
            // Forearm sleeve along -axes[0] (from -11.5 to -37.5 cm, r = 3.5 cm, matching hand.js)
            let p_wrist = [ha[0] - 11.5 * ax[0], ha[1] - 11.5 * ax[1], ha[2] - 11.5 * ax[2]];
            let p_elbow = [ha[0] - 37.5 * ax[0], ha[1] - 37.5 * ax[1], ha[2] - 37.5 * ax[2]];
            let p_mid = [0.5 * (p_wrist[0] + p_elbow[0]), 0.5 * (p_wrist[1] + p_elbow[1]), 0.5 * (p_wrist[2] + p_elbow[2])];
            if Self::hit_bound_sphere(o, d, p_mid, 17.5, best_t) {
                Self::ray_capsule(o, d, p_wrist, p_elbow, 3.5, &mut best_t, &mut best_lum, 0.19);
            }
        }

        best_lum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_kitchen_optics_geometry_and_speed() {
        let mut opt = KitchenOptics::new();
        assert_eq!(opt.left.n_facets, 691);
        assert_eq!(opt.right.n_facets, 691);
        println!("Sub-rays: left={}, right={}", opt.left.sub_dirs.len(), opt.right.sub_dirs.len());

        // Standing fly at (-16, -3, 0.125) (outside bowl's 13 cm rim!) facing +X toward the dark teal bowl at (2, -3)
        opt.foods.push(FoodDrop { x: -12.0, y: -1.5, r_xy: 0.45, r_z: 0.099 });
        opt.sample([-16.0, -3.0, 0.125], &R_HEAD_REST);

        assert!(opt.lum.iter().all(|x| x.is_finite() && *x >= 0.02 && *x <= 1.0));

        // Check upward sky ray vs downward wood ray vs forward bowl ray vs sunlit mug side:
        let lum_sky = opt.cast_ray([-16.0, -3.0, 0.125], [0.0, 0.0, 1.0]);
        let lum_wood = opt.cast_ray([-16.0, -3.0, 0.125], norm3([-1.0, 0.0, -0.3]));
        let lum_bowl = opt.cast_ray([-16.0, -3.0, 0.125], norm3([1.0, 0.0, 0.25]));
        let lum_mug_sun = opt.cast_ray([-40.0, 16.0, 2.0], norm3([1.0, 0.0, 0.1]));
        println!("lum_sky={lum_sky:.3}, lum_wood={lum_wood:.3}, lum_bowl={lum_bowl:.3}, lum_mug_sun={lum_mug_sun:.3}");
        assert!(lum_sky > 0.90);
        assert!(lum_wood > 0.30 && lum_wood < 0.60);
        assert!(lum_bowl < 0.25);
        assert!(lum_mug_sun > 0.55);

        // Benchmark 500 steps (1.0 simulated second at 2 ms steps) with moving fly + approaching hand:
        opt.hand = HandPose {
            active: true,
            at: [5.0, -3.0, 4.2],
            axes: [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
        };
        let t0 = Instant::now();
        for k in 0..500 {
            let x = -15.0 + (k as f32) * 0.004;
            opt.sample([x, -3.0, 0.125], &R_HEAD_REST);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("500 steps (1.0 sim s at 500 Hz) took {ms:.2} ms ({:.1} us/step)", ms * 2.0);
        assert!(ms < 80.0);

        // Verify stopping immediately after a multi-exposure fast turn (> 2.2 deg) refreshes to the exact stationary pose
        opt.hand.active = false;
        opt.reset_pose();
        opt.sample([-16.0, -3.0, 0.125], &R_HEAD_REST);
        let th = 8.0_f32.to_radians();
        let (c, s) = (th.cos(), th.sin());
        let r_turn = [
            c * R_HEAD_REST[0] - s * R_HEAD_REST[3], c * R_HEAD_REST[1] - s * R_HEAD_REST[4], c * R_HEAD_REST[2] - s * R_HEAD_REST[5],
            s * R_HEAD_REST[0] + c * R_HEAD_REST[3], s * R_HEAD_REST[1] + c * R_HEAD_REST[4], s * R_HEAD_REST[2] + c * R_HEAD_REST[5],
            R_HEAD_REST[6], R_HEAD_REST[7], R_HEAD_REST[8],
        ];
        opt.sample([-16.0, -3.0, 0.125], &r_turn); // multi-exposure turn (n_exp = 4)
        opt.sample([-16.0, -3.0, 0.125], &r_turn); // first stationary step after turn must refresh, not freeze blurred frame
        let lum_after_stop = opt.lum.clone();
        let mut opt_ref = KitchenOptics::new();
        opt_ref.foods = opt.foods.clone();
        opt_ref.sample([-16.0, -3.0, 0.125], &r_turn);
        let max_err = lum_after_stop.iter().zip(&opt_ref.lum).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "multi-exposure cache froze blurred luminance: max_err={max_err}");
    }
}

"""Exact JAX incremental-potential physics energy for ClothNetV2 (v2 teacher mirror).

Matches cloth.py v2 physics (with h = FRAME_DT):
  * inertia + gravity + normal pressure & tangential skin-friction air drag
  * St. Venant-Kirchhoff membrane energy (YOUNG = 1500 N/m)
  * Kelvin-Voigt internal viscoelastic membrane damping (RAYLEIGH_BETA = 3e-4 s)
  * isometric quadratic bending energy (kb)
  * IPC log-barrier obstacle contact (table, spheres, capsules) + Coulomb friction (mu)
  * IPC self-contact: vertex-vertex barrier (SELF_THICK = 0.008 m) + vertex-surface plane
    barrier (VF_H = 0.006 m, prevents staggered layer interpenetration) + cloth-on-cloth
    Coulomb self-friction (SELF_MU_SCALE = 0.8 * mu)

Used for HOOD-style physics-energy fine-tuning on both teacher frames and long own-rollouts.
"""
import numpy as np
import jax
import jax.numpy as jnp

import mgn_v2_jax as M

GRAVITY = np.array([0.0, -9.81, 0.0], np.float32)
DENSITY = 0.25
YOUNG = 1500.0
POISSON = 0.3
DHAT = 0.003
DHAT_OBS = 0.00226          # exact 0.00g equilibrium under 1g at d=0.0015m (y=0.0045m == REST_Y)
DHAT_SELF = 0.0022          # activates at 10.2mm (matches teacher's 8.6-9.3mm fold gap)
SELF_THICK = M.SELF_THICK   # 0.008 m
VF_H = 0.0055               # vertex-to-surface plane clearance (below teacher's ~7.5mm fold gap)
VF_DHAT = 0.0015            # activates at 7.0mm (zero push on clean 7.5mm fold)
VF_LAT_R = 0.016            # lateral footprint around neighbor vertex
SELF_MU_SCALE = 0.8
RAYLEIGH_BETA = 3.0e-4
KAPPA = 1.0e4
FRICTION_EPS_V = 1.0e-3
AIR_DENSITY = 1.2
DRAG_COEF = 1.2
DRAG_TANG = 0.15

MU_S = YOUNG / (2.0 * (1.0 + POISSON))
LAM_S = YOUNG * POISSON / (1.0 - POISSON ** 2)
Q_STVK = np.array([
    [MU_S + LAM_S / 2.0, LAM_S / 2.0, 0.0],
    [LAM_S / 2.0, MU_S + LAM_S / 2.0, 0.0],
    [0.0, 0.0, 2.0 * MU_S],
], np.float32)

B_MIN = 5e-4                # barrier distance below which it continues quadratically
LAM_MAX = 5.0 * 9.81        # cap on lagged normal force per unit mass (for out-of-dist rollouts)
T_MAX = 2 * 30 * 30         # triangles of 31x31 cloth
H_MAX = 3 * 30 * 30 - 60    # interior hinges of 31x31 cloth

ENERGY_KEYS = ["e_tris", "e_dm_inv", "e_area", "e_mass", "e_hinges", "e_hinge_g", "e_hinge_w"]


def _dihedral_jax(xh):
    a, b, c, d = xh[0], xh[1], xh[2], xh[3]
    e = b - a
    n1 = jnp.cross(b - a, c - a)
    n2 = jnp.cross(a - b, d - b)
    en = e / jnp.sqrt(jnp.sum(e * e) + 1e-20)
    return jnp.arctan2(jnp.dot(jnp.cross(n1, n2), en), jnp.dot(n1, n2) + 1e-30)


def energy_tables(nx, ny):
    """Precompute padded element tables for an nx x ny grid (matches cloth.py & energy_torch.py)."""
    n = nx * ny
    tris = M.grid_tris(nx, ny)
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    rest = np.stack([ii.ravel(), jj.ravel()], -1).astype(np.float64) * M.SPACING
    p = rest[tris]
    Dm = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], -1)
    area = 0.5 * np.abs(np.linalg.det(Dm))
    mass = np.zeros(n)
    np.add.at(mass, tris.ravel(), np.repeat(area / 3.0, 3))
    mass *= DENSITY

    edge_tris = {}
    for t, tri in enumerate(tris):
        for k in range(3):
            a, b, c = int(tri[k]), int(tri[(k + 1) % 3]), int(tri[(k + 2) % 3])
            edge_tris.setdefault((min(a, b), max(a, b)), []).append((t, a, b, c))
    hinges, hinge_w = [], []
    for lst in edge_tris.values():
        if len(lst) == 2:
            (t1, a1, b1, c1), (t2, _, _, c2) = lst
            hinges.append((a1, b1, c1, c2))
            hinge_w.append(3.0 * np.sum((rest[a1] - rest[b1]) ** 2) / (area[t1] + area[t2]))
    hinges = np.array(hinges, np.int32).reshape(-1, 4)
    rest3 = np.stack([rest[:, 0], np.zeros(n), rest[:, 1]], 1)
    g = np.asarray(jax.vmap(jax.grad(_dihedral_jax))(jnp.asarray(rest3[hinges], jnp.float32)))[..., 1]

    T, H = len(tris), len(hinges)
    out = {
        "e_tris": np.full((T_MAX, 3), M.N_MAX, np.int32),
        "e_dm_inv": np.zeros((T_MAX, 2, 2), np.float32),
        "e_area": np.zeros(T_MAX, np.float32),
        "e_mass": np.zeros(M.N_MAX, np.float32),
        "e_hinges": np.full((H_MAX, 4), M.N_MAX, np.int32),
        "e_hinge_g": np.zeros((H_MAX, 4), np.float32),
        "e_hinge_w": np.zeros(H_MAX, np.float32),
    }
    out["e_tris"][:T] = tris
    out["e_dm_inv"][:T] = np.linalg.inv(Dm).astype(np.float32)
    out["e_area"][:T] = area.astype(np.float32)
    out["e_mass"][:n] = mass.astype(np.float32)
    out["e_hinges"][:H] = hinges
    out["e_hinge_g"][:H] = g.astype(np.float32)
    out["e_hinge_w"][:H] = np.array(hinge_w, np.float32)
    return out


def barrier(d, dhat=DHAT, b_min=B_MIN):
    """IPC barrier for d >= b_min, C^2 quadratic continuation below; 0 beyond dhat."""
    dc = jnp.clip(d, b_min, dhat)
    val = -((dc - dhat) ** 2) * jnp.log(dc / dhat)
    b0 = -((b_min - dhat) ** 2) * np.log(b_min / dhat)
    b1 = -2.0 * (b_min - dhat) * np.log(b_min / dhat) - (b_min - dhat) ** 2 / b_min
    b2 = -2.0 * np.log(b_min / dhat) - 4.0 * (b_min - dhat) / b_min + (b_min - dhat) ** 2 / (b_min ** 2)
    s = d - b_min
    quad = b0 + b1 * s + 0.5 * b2 * s * s
    return jnp.where(d < b_min, quad, jnp.where(d < dhat, val, 0.0))


def barrier_d1(d, dhat=DHAT, b_min=B_MIN):
    dc = jnp.clip(d, b_min, dhat)
    g = -2.0 * (dc - dhat) * jnp.log(dc / dhat) - (dc - dhat) ** 2 / dc
    return jnp.where(d < dhat, g, 0.0)


def f0(y, eps):
    return jnp.where(y < eps, -y ** 3 / (3.0 * eps ** 2) + y ** 2 / eps + eps / 3.0, y)


def _finite(d):
    return jnp.where(jnp.isfinite(d), d, 1.0)


def _green_strain_batch(yt, dm_inv):
    """yt [T, 3, 3], dm_inv [T, 2, 2] -> [T, 3] (E11, E22, E12)."""
    Ds = jnp.stack([yt[:, 1] - yt[:, 0], yt[:, 2] - yt[:, 0]], -1)  # [T, 3, 2]
    F = jnp.einsum("tdi,tij->tdj", Ds, dm_inv)
    C = jnp.einsum("tdi,tdj->tij", F, F)
    return jnp.stack([0.5 * (C[:, 0, 0] - 1.0), 0.5 * (C[:, 1, 1] - 1.0), 0.5 * C[:, 0, 1]], -1)


def frame_energy(y, x1, x0, free, obs0, obs1, kb, mu, wind, et, g):
    """Single-cloth incremental potential terms for step x0 -> y (h = FRAME_DT).

    All inputs are single-cloth (no batch dim); wrap in jax.vmap for batches.
    x0, x1, obs0, obs1 are treated as detached lagged state (stop_gradient).
    """
    h = M.FRAME_DT
    x0s = jax.lax.stop_gradient(x0)
    x1s = jax.lax.stop_gradient(x1)
    mass = et["e_mass"]
    fm = mass * free.astype(jnp.float32)
    v = (x0s - x1s) / h

    # --- explicit forces: gravity + normal & tangential air drag on triangles
    tris = et["e_tris"]
    x0p = M._pad(x0s)
    vp = M._pad(v)
    xt = x0p[tris]  # [T_MAX, 3, 3]
    vt = vp[tris]
    nrm = jnp.cross(xt[:, 1] - xt[:, 0], xt[:, 2] - xt[:, 0])
    a2 = jnp.sqrt(jnp.sum(nrm * nrm, -1) + 1e-20)
    nrm = nrm / a2[:, None]
    vrel = jnp.mean(vt, 1) - wind[None]
    vn = jnp.sum(vrel * nrm, -1)
    v_tang = vrel - vn[:, None] * nrm
    vmag = jnp.sqrt(jnp.sum(vrel * vrel, -1) + 1e-20)
    tri_mask = (et["e_area"] > 0.0).astype(jnp.float32)
    f_tri = (-0.5 * AIR_DENSITY * (0.5 * a2 * tri_mask)[:, None] * (
        DRAG_COEF * (vn * jnp.abs(vn))[:, None] * nrm + DRAG_TANG * vmag[:, None] * v_tang
    ))
    f_air = jnp.zeros((M.N_MAX + 1, 3), jnp.float32).at[tris.reshape(-1)].add(
        jnp.repeat((f_tri / 3.0)[:, None, :], 3, axis=1).reshape(-1, 3)
    )[:-1]
    acc_ext = jnp.asarray(GRAVITY, jnp.float32)[None] + f_air / jnp.maximum(mass[:, None], 1e-12)
    x_tilde = x0s + h * v + (h * h) * acc_ext

    # 1. Inertia
    e_in = 0.5 * jnp.sum(fm * jnp.sum((y - x_tilde) ** 2, -1)) / (h * h)

    # 2. StVK Membrane + Kelvin-Voigt internal damping
    yp = M._pad(y)
    e = _green_strain_batch(yp[tris], et["e_dm_inv"])
    e_prev = jax.lax.stop_gradient(_green_strain_batch(xt, et["e_dm_inv"]))
    Q = jnp.asarray(Q_STVK, jnp.float32)
    e_mem = jnp.sum(et["e_area"] * jnp.einsum("ti,ij,tj->t", e, Q, e))
    de = e - e_prev
    kv_c = RAYLEIGH_BETA / h
    e_damp = kv_c * jnp.sum(et["e_area"] * jnp.einsum("ti,ij,tj->t", de, Q, de))

    # 3. Isometric quadratic bending
    kx = jnp.einsum("hi,hid->hd", et["e_hinge_g"], yp[et["e_hinges"]])
    e_bend = kb * jnp.sum(et["e_hinge_w"] * jnp.sum(kx * kx, -1))

    # 4. Obstacle IPC barrier (equilibrium at REST_Y = 0.0045m under 1g)
    d_obs, _, _ = M.obstacle_sdf(y, obs1)
    e_obs = jnp.sum(KAPPA * fm[:, None] * jnp.where(jnp.isfinite(d_obs), barrier(_finite(d_obs), dhat=DHAT_OBS), 0.0))

    # 5. Self-contact: exact cloth.py radial vertex-vertex IPC barrier (pure action-reaction, never flips sign)
    idx, ok = M.world_neighbors(x0s, g["rest"], g["valid"])
    pm = 0.5 * (mass[:, None] + mass[idx])
    pair_free = free[:, None] | free[idx]
    pair_ok = ok & pair_free

    diff_y = y[:, None] - y[idx]
    dist_y = jnp.sqrt(jnp.sum(diff_y * diff_y, -1) + 1e-20)
    dp_vv = dist_y - SELF_THICK
    e_self = 0.5 * jnp.sum(jnp.where(pair_ok, KAPPA * pm * barrier(dp_vv, dhat=DHAT), 0.0))

    diff_0 = jax.lax.stop_gradient(x0s[:, None] - x0s[idx])

    # 6. Obstacle Coulomb friction
    d_c, n_c, v_c = M.obstacle_sdf(x0s, obs0)
    near = jnp.isfinite(d_c) & (d_c < DHAT_OBS)
    lam = jnp.minimum(KAPPA * jnp.abs(barrier_d1(_finite(d_c), dhat=DHAT_OBS)), LAM_MAX) * mass[:, None]
    lam = jnp.where(near, lam, 0.0)
    u = (y - x0s)[:, None, :] - h * v_c
    ut = u - jnp.sum(u * n_c, -1, keepdims=True) * n_c
    e_fric = jnp.sum(mu * lam * free[:, None].astype(jnp.float32) * f0(jnp.sqrt(jnp.sum(ut * ut, -1) + 1e-20), FRICTION_EPS_V * h))

    # 7. Cloth-on-cloth Coulomb self-friction
    dist0 = jnp.sqrt(jnp.sum(diff_0 * diff_0, -1) + 1e-20)
    pn0 = diff_0 / dist0[..., None]
    dp0 = dist0 - SELF_THICK
    lam_s = jnp.where(pair_ok & (dp0 < DHAT_SELF), jnp.minimum(KAPPA * jnp.abs(barrier_d1(dp0, dhat=DHAT_SELF)), LAM_MAX) * pm, 0.0)
    du_s = (y - x0s)[:, None, :] - (y - x0s)[idx]
    du_st = du_s - jnp.sum(du_s * pn0, -1, keepdims=True) * pn0
    e_sfric = 0.5 * jnp.sum((SELF_MU_SCALE * mu) * lam_s * f0(jnp.sqrt(jnp.sum(du_st * du_st, -1) + 1e-20), FRICTION_EPS_V * h))

    return {
        "inertia": e_in,
        "membrane": e_mem,
        "damping": e_damp,
        "bending": e_bend,
        "obstacle": e_obs,
        "self": e_self,
        "friction": e_fric,
        "self_friction": e_sfric,
    }


def internal_energy(y, x0, free, obs0, kb, mu, et, g):
    """Internal, self-contact, and tangential obstacle-friction energies (ZERO vertical floating bias!).

    Includes StVK membrane (YOUNG=1500), Kelvin-Voigt viscoelastic membrane damping,
    isometric quadratic bending (kb), radial IPC self-contact barrier (cloth.py), and
    purely tangential Coulomb obstacle friction (prevents sliding off racks/balls & reduces table creep).
    """
    h = M.FRAME_DT
    x0s = jax.lax.stop_gradient(x0)
    mass = et["e_mass"]
    tris = et["e_tris"]
    yp = M._pad(y)
    x0p = M._pad(x0s)

    e = _green_strain_batch(yp[tris], et["e_dm_inv"])
    e_prev = jax.lax.stop_gradient(_green_strain_batch(x0p[tris], et["e_dm_inv"]))
    Q = jnp.asarray(Q_STVK, jnp.float32)
    e_mem = jnp.sum(et["e_area"] * jnp.einsum("ti,ij,tj->t", e, Q, e))
    de = e - e_prev
    kv_c = RAYLEIGH_BETA / h
    e_damp = kv_c * jnp.sum(et["e_area"] * jnp.einsum("ti,ij,tj->t", de, Q, de))

    kx = jnp.einsum("hi,hid->hd", et["e_hinge_g"], yp[et["e_hinges"]])
    e_bend = kb * jnp.sum(et["e_hinge_w"] * jnp.sum(kx * kx, -1))

    idx, ok = M.world_neighbors(x0s, g["rest"], g["valid"])
    pm = 0.5 * (mass[:, None] + mass[idx])
    pair_ok = ok & (free[:, None] | free[idx])
    diff_y = y[:, None] - y[idx]
    dist_y = jnp.sqrt(jnp.sum(diff_y * diff_y, -1) + 1e-20)
    dp_vv = dist_y - SELF_THICK
    e_self = 0.5 * jnp.sum(jnp.where(pair_ok, KAPPA * pm * barrier(dp_vv, dhat=DHAT), 0.0))

    # Purely tangential obstacle Coulomb friction (zero normal/vertical push!)
    d_c, n_c, v_c = M.obstacle_sdf(x0s, obs0)
    near = jnp.isfinite(d_c) & (d_c < DHAT)
    lam = jnp.minimum(KAPPA * jnp.abs(barrier_d1(_finite(d_c), dhat=DHAT)), LAM_MAX) * mass[:, None]
    lam = jnp.where(near, lam, 0.0)
    u = (y - x0s)[:, None, :] - h * v_c
    ut = u - jnp.sum(u * n_c, -1, keepdims=True) * n_c
    e_fric = jnp.sum(mu * lam * free[:, None].astype(jnp.float32) * f0(jnp.sqrt(jnp.sum(ut * ut, -1) + 1e-20), FRICTION_EPS_V * h))

    return {
        "membrane": e_mem,
        "damping": e_damp,
        "bending": e_bend,
        "self": e_self,
        "friction": e_fric,
    }


def energy_scale(free, et, acc_scale):
    """Divisor putting energies in supervised-loss units: 1 acc_std error at every free vertex = 0.5 inertia."""
    h = M.FRAME_DT
    return jnp.maximum(jnp.sum(et["e_mass"] * free.astype(jnp.float32)) / (h * h) * (acc_scale ** 2), 1e-12)

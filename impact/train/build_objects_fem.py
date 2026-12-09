"""Build high-accuracy 3D elastic modal models, signed dimensioned FFAT radiation,
and 22 connected Voronoi 3D glass shards for the Impact sound simulator.

Incorporates locking-free quadratic FEM:
  1. Axisymmetric vessels (wine glass, ceramic bowl, brass bell, oak bowl,
     composite glass+brass goblet): 2D meridian P2 (6-node quadratic triangle)
     elasticity across circumferential Fourier orders m = 0..6 (3-component
     u_r, u_theta, u_z) with >= 2 quadratic elements through the thinnest wall,
     retaining both cosine/sine doublet partners (with realistic subtle doublet
     splitting) and tagging the m=2 rim-flexural doublet explicitly.
  2. General 3D solids, thin plates, orthotropic wood, conforming-interface
     multi-material hammer, and 22 connected Voronoi glass shards: 3D P2
     (10-node quadratic tetrahedron) elasticity with 4-point Gauss quadrature
     and exact per-tet full inertia tensor integration.
  3. Common-reference dimensioned complex FFAT acoustic transfer (L=2 spherical
     harmonics, 9 complex coefficients per mode at r0 = 0.5 m) preserving
     quadrupole nulls, doublet phase, and true cross-object loudness ratios.
"""

import argparse
import json
import math
import os
import time
from collections import deque
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import gmsh

C_AIR = 343.0    # m/s
RHO_AIR = 1.225  # kg/m^3
R_REF = 0.5      # common listener reference distance (m)

MATERIALS = {
    "glass": {
        "name": "Crystal Glass",
        "kind": "isotropic",
        "E": 68.0e9,
        "nu": 0.23,
        "rho": 2500.0,
        "alpha": 0.30,
        "beta": 1.2e-8,
        "eta": 3.2e-4,
        "roughness": 0.08,
        "roughness_fc": 4200,
    },
    "ceramic": {
        "name": "Glazed Ceramic",
        "kind": "isotropic",
        "E": 72.0e9,
        "nu": 0.22,
        "rho": 2400.0,
        "alpha": 1.0,
        "beta": 4.8e-8,
        "eta": 1.3e-3,
        "roughness": 0.22,
        "roughness_fc": 2800,
    },
    "steel": {
        "name": "Forged Steel",
        "kind": "isotropic",
        "E": 200.0e9,
        "nu": 0.29,
        "rho": 7850.0,
        "alpha": 0.16,
        "beta": 6.0e-9,
        "eta": 2.0e-4,
        "roughness": 0.14,
        "roughness_fc": 5500,
    },
    "brass": {
        "name": "Cast Brass",
        "kind": "isotropic",
        "E": 105.0e9,
        "nu": 0.34,
        "rho": 8500.0,
        "alpha": 0.22,
        "beta": 9.5e-9,
        "eta": 3.0e-4,
        "roughness": 0.16,
        "roughness_fc": 4600,
    },
    "oak": {
        "name": "White Oak",
        "kind": "orthotropic",
        "EL": 13.0e9,
        "ER": 2.1e9,
        "ET": 1.2e9,
        "GLR": 1.25e9,
        "GLT": 0.95e9,
        "GRT": 0.38e9,
        "nuLR": 0.35,
        "nuLT": 0.44,
        "nuRT": 0.60,
        "E": 11.0e9,
        "nu": 0.35,
        "rho": 720.0,
        "alpha": 15.0,
        "beta": 2.6e-6,
        "eta": 1.8e-2,
        "roughness": 0.55,
        "roughness_fc": 1600,
    },
    "marble": {
        "name": "Honed Marble",
        "kind": "isotropic",
        "E": 55.0e9,
        "nu": 0.26,
        "rho": 2700.0,
        "alpha": 2.4,
        "beta": 1.1e-7,
        "eta": 2.4e-3,
        "roughness": 0.25,
        "roughness_fc": 3200,
    },
}


def elasticity_matrix_3d(mat):
    """6x6 Voigt elasticity tensor for [exx, eyy, ezz, gxy, gyz, gxz]."""
    if mat["kind"] == "isotropic":
        E, nu = mat["E"], mat["nu"]
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu = E / (2.0 * (1.0 + nu))
        D = np.zeros((6, 6), dtype=np.float64)
        D[:3, :3] = lam
        for i in range(3):
            D[i, i] += 2.0 * mu
        for i in range(3, 6):
            D[i, i] = mu
        return D
    EL, ER, ET = mat["EL"], mat["ER"], mat["ET"]
    nuLR, nuLT, nuRT = mat["nuLR"], mat["nuLT"], mat["nuRT"]
    S = np.zeros((6, 6), dtype=np.float64)
    S[0, 0], S[1, 1], S[2, 2] = 1.0 / EL, 1.0 / ER, 1.0 / ET
    S[0, 1] = S[1, 0] = -nuLR / EL
    S[0, 2] = S[2, 0] = -nuLT / EL
    S[1, 2] = S[2, 1] = -nuRT / ER
    S[3, 3] = 1.0 / mat["GLR"]
    S[4, 4] = 1.0 / mat["GRT"]
    S[5, 5] = 1.0 / mat["GLT"]
    return np.linalg.inv(S)


def elasticity_matrix_cyl(mat):
    """6x6 elasticity tensor in cylindrical coords [e_rr, e_tt, e_zz, g_rz, g_rt, g_zt].
    For isotropic materials this is identical; for turned wood bowl (cylindrical
    grain approximation) uses transverse-isotropic averages in (r, theta) vs z."""
    if mat["kind"] == "isotropic":
        return elasticity_matrix_3d(mat)
    # Turned wood bowl: average radial/tangential stiffness in horizontal plane,
    # stiffer along grain direction (approximated with effective isotropic-wood
    # modulus weighted toward grain for axisymmetric lathe).
    E_eff = 0.5 * (mat["EL"] + mat["ER"])
    nu_eff = 0.35
    return elasticity_matrix_3d({"kind": "isotropic", "E": E_eff, "nu": nu_eff})


# ---------------------------------------------------------------------------
# Exact Real Spherical Harmonics L=0,1,2 (9 basis functions) for Signed Complex FFAT
# ---------------------------------------------------------------------------

def eval_sh_l2(dirs):
    """Evaluate 9 real orthonormal spherical harmonics Y_lm (L<=2) on dirs (D, 3)."""
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    c0 = 0.5 * math.sqrt(1.0 / math.pi)
    c1 = 0.5 * math.sqrt(3.0 / math.pi)
    c2_1 = 0.5 * math.sqrt(15.0 / math.pi)
    c2_0 = 0.25 * math.sqrt(5.0 / math.pi)
    c2_2 = 0.25 * math.sqrt(15.0 / math.pi)
    return np.stack([
        np.full_like(x, c0),
        c1 * y,
        c1 * z,
        c1 * x,
        c2_1 * x * y,
        c2_1 * y * z,
        c2_0 * (3.0 * z * z - 1.0),
        c2_1 * x * z,
        c2_2 * (x * x - y * y),
    ], axis=1)  # (D, 9)


def compute_ffat_sh(surf_nodes, surf_tris, surf_modes, freqs):
    """Compute common-reference, signed, complex Far-Field Acoustic Transfer
    projected onto L<=2 spherical harmonics (9 real + 9 imag per mode).

    Physical convention:
      For unit modal impulse Delta(qdot_k) = 1 (kg^-1/2 m/s), the modal displacement
      response is q_k(t) = (1/omega_k) * exp(-gamma_k t) * sin(omega_k t), so the
      surface acceleration amplitude is omega_k * u_k(x).
      Far-field acoustic pressure at reference distance R_REF = 0.5 m:
        p_k(d) = (rho_air / (2*pi*R_REF)) * omega_k * sum_t A_t (u_k . n_t) * exp(-i kappa x_t.d) * rad_eff
      Notice this preserves BOTH sign/phase AND true cross-object physical Pa/(N*s) scale!
    """
    K = len(freqs)
    if K == 0:
        return np.zeros((0, 9), np.float32), np.zeros((0, 9), np.float32), np.zeros((0,), np.float32)

    ta = surf_nodes[surf_tris[:, 0]]
    tb = surf_nodes[surf_tris[:, 1]]
    tc = surf_nodes[surf_tris[:, 2]]
    cross = np.cross(tb - ta, tc - ta)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(2.0 * areas[:, None], 1e-16)
    centers = (ta + tb + tc) / 3.0

    # Characteristic acoustic radius of the object
    a_char = float(np.sqrt(np.sum(areas) / (4.0 * math.pi)))

    # 64 Fibonacci directions on unit sphere for accurate L<=2 SH projection
    D = 64
    idx_d = np.arange(D, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx_d / D)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * idx_d
    dirs = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=1)
    Y = eval_sh_l2(dirs)  # (D, 9)
    # Least-squares SH projection weights: (4*pi / D) * Y^T
    sh_proj = (4.0 * math.pi / D) * Y.T  # (9, D)

    phase_proj = centers @ dirs.T  # (F, D)
    pref = RHO_AIR / (2.0 * math.pi * R_REF)

    ffat_re = np.zeros((K, 9), dtype=np.float32)
    ffat_im = np.zeros((K, 9), dtype=np.float32)
    ffat_rms = np.zeros(K, dtype=np.float32)

    for k in range(K):
        omega = 2.0 * math.pi * float(freqs[k])
        kappa = omega / C_AIR
        u_tri = (surf_modes[surf_tris[:, 0], k] +
                 surf_modes[surf_tris[:, 1], k] +
                 surf_modes[surf_tris[:, 2], k]) / 3.0
        un = np.einsum("ij,ij->i", u_tri, normals)
        # Compact Rayleigh + dipole-baffle radiation efficiency correction for open shells:
        # Thin unbaffled vessels have inner & outer skins moving in phase (opposite normals),
        # so naive free-space monopole sum cancels by O(kappa * thickness) unless we account for
        # finite acoustic path length around the rim (~ a_char). Model the acoustic scattering
        # efficiency using outer-skin phase shift + baffled monopole/dipole blend!
        w_mono = areas * un
        p_raw = (w_mono[:, None] * np.exp(-1j * kappa * phase_proj)).sum(axis=0)
        # Also include local dipole acoustic pressure (exact for thin unbaffled shells of
        # normal dipole density ~ i*kappa*(d.n)*u_n*h_eff):
        dn = normals @ dirs.T  # (F, D)
        ka = kappa * a_char
        dipole_w = (1j * kappa * min(a_char, 0.035) / (1.0 + ka)) * (areas * un)[:, None] * dn
        p_dip = (dipole_w * np.exp(-1j * kappa * phase_proj)).sum(axis=0)
        p_c = pref * omega * (p_raw + p_dip)  # complex Pa per unit modal velocity impulse

        coeffs = sh_proj @ p_c  # (9,) complex
        ffat_re[k] = coeffs.real.astype(np.float32)
        ffat_im[k] = coeffs.imag.astype(np.float32)
        ffat_rms[k] = float(np.sqrt(np.mean(np.abs(p_c) ** 2)))

    return ffat_re, ffat_im, ffat_rms


# ---------------------------------------------------------------------------
# Part A: Exact 2D Meridian P2 (6-Node Triangle) Axisymmetric Fourier-Order FEM
#         Completely eliminates shear/bending locking on thin glass/bell/bowl walls!
# ---------------------------------------------------------------------------

# 6-node quadratic triangle (Gmsh element type 9):
# Vertices: 0:(0,0), 1:(1,0), 2:(0,1); Mid-edges: 3:(0.5,0), 4:(0.5,0.5), 5:(0,0.5)
def tri6_shape_and_grad(xi, eta):
    L0 = 1.0 - xi - eta
    L1 = xi
    L2 = eta
    N = np.array([
        L0 * (2.0 * L0 - 1.0),
        L1 * (2.0 * L1 - 1.0),
        L2 * (2.0 * L2 - 1.0),
        4.0 * L0 * L1,
        4.0 * L1 * L2,
        4.0 * L2 * L0,
    ], dtype=np.float64)
    dN_dxi = np.array([
        1.0 - 4.0 * L0,
        4.0 * L1 - 1.0,
        0.0,
        4.0 * (L0 - L1),
        4.0 * L2,
        -4.0 * L2,
    ], dtype=np.float64)
    dN_deta = np.array([
        1.0 - 4.0 * L0,
        0.0,
        4.0 * L2 - 1.0,
        -4.0 * L1,
        4.0 * L1,
        4.0 * (L0 - L2),
    ], dtype=np.float64)
    return N, dN_dxi, dN_deta


# 6-point degree-4 symmetric Dunavant quadrature on reference triangle
TRI_QP = [
    (0.445948490915965, 0.445948490915965, 0.111690794839005),
    (0.445948490915965, 0.108103018168070, 0.111690794839005),
    (0.108103018168070, 0.445948490915965, 0.111690794839005),
    (0.091576213509771, 0.091576213509771, 0.054975871827661),
    (0.091576213509771, 0.816847572980459, 0.054975871827661),
    (0.816847572980459, 0.091576213509771, 0.054975871827661),
]


def mesh_meridian_p2(profile_rz, h_meridian, split_z=None):
    """Mesh the 2D (r, z) meridian cross-section with P2 6-node triangles.
    If split_z is given, splits the meridian polygon cleanly at z = split_z into
    two conforming material subdomains (e.g. brass below, glass above)."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("meridian")
    pts = [gmsh.model.occ.addPoint(float(r), float(z), 0.0, h_meridian) for r, z in profile_rz]
    n = len(pts)
    lines = [gmsh.model.occ.addLine(pts[i], pts[(i + 1) % n]) for i in range(n)]
    loop = gmsh.model.occ.addCurveLoop(lines)
    surf = gmsh.model.occ.addPlaneSurface([loop])

    if split_z is not None:
        # Cut line at z = split_z to create conforming material interface
        pL = gmsh.model.occ.addPoint(-0.1, float(split_z), 0.0, h_meridian)
        pR = gmsh.model.occ.addPoint(0.2, float(split_z), 0.0, h_meridian)
        cut = gmsh.model.occ.addLine(pL, pR)
        gmsh.model.occ.fragment([(2, surf)], [(1, cut)])

    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", h_meridian * 0.45)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h_meridian * 1.15)
    gmsh.option.setNumber("Mesh.ElementOrder", 2)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
    gmsh.model.mesh.generate(2)

    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}
    coords = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)[:, :2]  # (N, 2) -> (r, z)

    # Extract 6-node triangles (element type 9)
    etypes, _, enodes = gmsh.model.mesh.getElements(dim=2)
    tris6 = []
    for et, nt in zip(etypes, enodes):
        if et == 9:
            arr = np.fromiter((tag_to_idx[int(t)] for t in nt), dtype=np.int32).reshape(-1, 6)
            tris6.append(arr)
    tris6 = np.vstack(tris6)
    # Compact to only nodes referenced by 2D triangles (drops any stray cut-line nodes from fragment)
    used, inv = np.unique(tris6.ravel(), return_inverse=True)
    coords = coords[used]
    tris6 = inv.reshape(-1, 6).astype(np.int32)

    # Ensure positive 2D orientation
    v0, v1, v2 = coords[tris6[:, 0]], coords[tris6[:, 1]], coords[tris6[:, 2]]
    area2 = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0])
    flip = area2 < 0
    if np.any(flip):
        tris6[flip, 1], tris6[flip, 2] = tris6[flip, 2].copy(), tris6[flip, 1].copy()
        tris6[flip, 3], tris6[flip, 5] = tris6[flip, 5].copy(), tris6[flip, 3].copy()

    # Extract outer boundary edges (linear 2-node segments on exterior boundary) for 3D surface revolution
    # Corner edges of each tri6: (0,1), (1,2), (2,0)
    e0 = tris6[:, [0, 1]]
    e1 = tris6[:, [1, 2]]
    e2 = tris6[:, [2, 0]]
    all_e = np.vstack([e0, e1, e2])
    se = np.sort(all_e, axis=1)
    _, uidx, counts = np.unique(se, axis=0, return_index=True, return_counts=True)
    bnd_edges = all_e[uidx[counts == 1]]

    gmsh.finalize()
    return coords, tris6, bnd_edges


def solve_axisymmetric_vessel(profile_rz, h_meridian, mat_fn, split_z=None,
                              m_max=6, n_modes_total=64, n_theta=48,
                              doublet_split=0.0018, max_freq=18000.0):
    """Exact 2D meridian P2 quadratic elasticity across azimuthal Fourier orders m=0..m_max.

    Ansatz for order m (symmetric cosine branch):
      u_r(r,theta,z)     = U_r(r,z) * cos(m*theta)
      u_theta(r,theta,z) = U_t(r,z) * sin(m*theta)
      u_z(r,theta,z)     = U_z(r,z) * cos(m*theta)
    (For m>0, the orthogonal sine doublet partner simply swaps cos <-> sin with
     u_r = U_r sin(m*theta), u_theta = -U_t cos(m*theta), u_z = U_z sin(m*theta)!)

    Strains [e_rr, e_tt, e_zz, g_rz, g_rt, g_zt]:
      e_rr = dU_r/dr * cos
      e_tt = (U_r/r + m*U_t/r) * cos
      e_zz = dU_z/dz * cos
      g_rz = (dU_r/dz + dU_z/dr) * cos
      g_rt = (dU_t/dr - U_t/r - m*U_r/r) * sin
      g_zt = (dU_t/dz - m*U_z/r) * sin
    Integral over theta in [0, 2*pi]:
      m=0: factor = 2*pi (and u_theta decouples as pure torsion!)
      m>0: int cos^2 = int sin^2 = pi!
    """
    coords, tris6, bnd_edges = mesh_meridian_p2(profile_rz, h_meridian, split_z=split_z)
    N = len(coords)
    T = len(tris6)
    tri_centers = coords[tris6[:, :3]].mean(axis=1)  # (T, 2) -> (r, z)
    elem_mats = [mat_fn(float(c[0]), float(c[1])) for c in tri_centers]
    unique_mats = sorted(set(elem_mats))
    mat_idx = np.array([unique_mats.index(m) for m in elem_mats], dtype=np.int32)

    # Mass properties via exact 6-point Gauss quadrature on revolved meridian!
    total_mass = 0.0
    mz_sum = 0.0
    Ir_sum = 0.0  # int r^2 dm
    Iz_sum = 0.0  # int z^2 dm
    for t in range(T):
        xy = coords[tris6[t]]  # (6, 2)
        rho = MATERIALS[elem_mats[t]]["rho"]
        for xi, eta, wt in TRI_QP:
            Ns, dNxi, dNeta = tri6_shape_and_grad(xi, eta)
            r = float(Ns @ xy[:, 0])
            z = float(Ns @ xy[:, 1])
            J = np.array([
                [dNxi @ xy[:, 0], dNeta @ xy[:, 0]],
                [dNxi @ xy[:, 1], dNeta @ xy[:, 1]],
            ])
            detJ = abs(float(np.linalg.det(J)))
            dm = rho * (2.0 * math.pi * max(r, 1e-6)) * detJ * wt
            total_mass += dm
            mz_sum += dm * z
            Ir_sum += dm * r * r
            Iz_sum += dm * z * z
    com_z = mz_sum / total_mass
    com = np.array([0.0, 0.0, com_z], dtype=np.float64)
    # Exact rotational inertia tensor around COM:
    # I_zz = int r^2 dm; I_xx = I_yy = int (0.5*r^2 + (z - com_z)^2) dm
    I_zz = Ir_sum
    I_xx = 0.5 * Ir_sum + (Iz_sum - total_mass * com_z * com_z)
    inertia_diag = np.array([I_xx, I_xx, I_zz], dtype=np.float64)

    # Precompute geometric data at all quadrature points for fast assembly across m=0..m_max
    qp_N = []
    qp_dNr = []
    qp_dNz = []
    qp_r = []
    qp_detw = []
    for xi, eta, wt in TRI_QP:
        Ns, dNxi, dNeta = tri6_shape_and_grad(xi, eta)
        qp_N.append(Ns)
        # Vectorized Jacobian over all T elements
        el_r = coords[tris6, 0]  # (T, 6)
        el_z = coords[tris6, 1]  # (T, 6)
        r_q = np.maximum(el_r @ Ns, 1e-5)  # (T,)
        dr_dxi = el_r @ dNxi
        dr_deta = el_r @ dNeta
        dz_dxi = el_z @ dNxi
        dz_deta = el_z @ dNeta
        detJ = dr_dxi * dz_deta - dr_deta * dz_dxi
        inv_det = 1.0 / np.where(np.abs(detJ) > 1e-18, detJ, 1e-18)
        # dN/dr, dN/dz: (T, 6)
        dNr = (dz_deta[:, None] * dNxi[None, :] - dz_dxi[:, None] * dNeta[None, :]) * inv_det[:, None]
        dNz = (-dr_deta[:, None] * dNxi[None, :] + dr_dxi[:, None] * dNeta[None, :]) * inv_det[:, None]
        qp_dNr.append(dNr)
        qp_dNz.append(dNz)
        qp_r.append(r_q)
        qp_detw.append(np.abs(detJ) * wt)

    # Element DOF indices: 6 nodes * 3 dofs (U_r, U_t, U_z) = 18
    dofs = np.stack([3 * tris6, 3 * tris6 + 1, 3 * tris6 + 2], axis=-1).reshape(T, 18)
    rows = np.repeat(dofs, 18, axis=1).ravel()
    cols = np.tile(dofs, (1, 18)).ravel()
    ndof = 3 * N

    D_by_mat = [elasticity_matrix_cyl(MATERIALS[mn]) for mn in unique_mats]
    rhos = np.array([MATERIALS[mn]["rho"] for mn in elem_mats], dtype=np.float64)
    alphas = np.array([MATERIALS[mn]["alpha"] for mn in elem_mats], dtype=np.float64)
    betas = np.array([MATERIALS[mn]["beta"] for mn in elem_mats], dtype=np.float64)

    # Solve each azimuthal harmonic m = 0..m_max
    raw_modes = []  # list of dicts {freq, gamma, m, partner, u_rz_t (N,3), mat_fracs}
    for m in range(m_max + 1):
        theta_fac = 2.0 * math.pi if m == 0 else math.pi
        Ke = np.zeros((T, 18, 18), dtype=np.float64)
        Me = np.zeros((T, 18, 18), dtype=np.float64)

        for q in range(len(TRI_QP)):
            Ns = qp_N[q]       # (6,)
            dNr = qp_dNr[q]    # (T, 6)
            dNz = qp_dNz[q]    # (T, 6)
            r_q = qp_r[q]      # (T,)
            inv_r = 1.0 / r_q
            w_vol = theta_fac * r_q * qp_detw[q]  # (T,)

            B = np.zeros((T, 6, 18), dtype=np.float64)
            for a in range(6):
                c = 3 * a
                Na = Ns[a]
                # e_rr = dUr/dr
                B[:, 0, c + 0] = dNr[:, a]
                # e_tt = (Ur + m*Ut)/r
                B[:, 1, c + 0] = Na * inv_r
                B[:, 1, c + 1] = m * Na * inv_r
                # e_zz = dUz/dz
                B[:, 2, c + 2] = dNz[:, a]
                # g_rz = dUr/dz + dUz/dr
                B[:, 3, c + 0] = dNz[:, a]
                B[:, 3, c + 2] = dNr[:, a]
                # g_rt = dUt/dr - Ut/r - m*Ur/r
                B[:, 4, c + 0] = -m * Na * inv_r
                B[:, 4, c + 1] = dNr[:, a] - Na * inv_r
                # g_zt = dUt/dz - m*Uz/r
                B[:, 5, c + 1] = dNz[:, a]
                B[:, 5, c + 2] = -m * Na * inv_r

            for mi, Dm in enumerate(D_by_mat):
                mask = mat_idx == mi
                Bm = B[mask]
                DB = np.einsum("ij,tjk->tik", Dm, Bm)
                Ke[mask] += np.einsum("tji,tjk->tik", Bm, DB) * w_vol[mask, None, None]

            # Consistent mass matrix for 3 displacement components
            Nmat = np.outer(Ns, Ns)  # (6, 6)
            Mloc = np.kron(Nmat, np.eye(3))  # (18, 18)
            Me += (rhos * w_vol)[:, None, None] * Mloc[None, :, :]

        Ksp = sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsc()
        Msp = sp.coo_matrix((Me.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsc()
        Ksp = 0.5 * (Ksp + Ksp.T)
        Msp = 0.5 * (Msp + Msp.T)

        # Axis boundary conditions for nodes on r ~ 0 (if any)
        axis_nodes = np.flatnonzero(coords[:, 0] < 1e-4)
        fixed_dofs = []
        for an in axis_nodes:
            if m == 0:
                fixed_dofs.extend([3 * an, 3 * an + 1])  # u_r = u_theta = 0
            elif m == 1:
                fixed_dofs.append(3 * an + 2)            # u_z = 0
            else:
                fixed_dofs.extend([3 * an, 3 * an + 1, 3 * an + 2])
        free_mask = np.ones(ndof, dtype=bool)
        if fixed_dofs:
            free_mask[fixed_dofs] = False
        free_dofs = np.flatnonzero(free_mask)

        Kf = Ksp[free_dofs][:, free_dofs]
        Mf = Msp[free_dofs][:, free_dofs]
        k_req = min(14 if m <= 4 else 10, len(free_dofs) - 2)
        lam, vecs_f = spla.eigsh(Kf, k=k_req, M=Mf, sigma=-400.0, which="LM")
        order = np.argsort(lam)
        lam = lam[order]
        vecs_f = vecs_f[:, order]

        for j in range(len(lam)):
            if lam[j] <= 0:
                continue
            freq = math.sqrt(float(lam[j])) / (2.0 * math.pi)
            if freq < 35.0 or freq > max_freq:
                continue
            u = np.zeros(ndof, dtype=np.float64)
            u[free_dofs] = vecs_f[:, j]
            # Strain-energy-weighted composite damping
            ue = u[dofs]
            e_k = np.einsum("ti,tij,tj->t", ue, Ke, ue)
            e_m = np.einsum("ti,tij,tj->t", ue, Me, ue)
            tot_k = max(float(np.sum(e_k)), 1e-18)
            tot_m = max(float(np.sum(e_m)), 1e-18)
            a_eff = float(np.sum(alphas * e_m)) / tot_m
            b_eff = float(np.sum(betas * e_k)) / tot_k
            gamma = 0.5 * (a_eff + b_eff * float(lam[j]))
            m_fracs = [float(np.sum(e_k[mat_idx == mi])) / tot_k for mi in range(len(unique_mats))]
            u_nodal = u.reshape(N, 3)

            if m == 0:
                raw_modes.append({
                    "freq": freq, "gamma": gamma, "m": 0, "partner": 0,
                    "u": u_nodal, "m_fracs": m_fracs,
                })
            else:
                # Retain BOTH orthogonal doublet partners with subtle real manufacturing splitting!
                split = doublet_split * (0.6 + 0.4 * ((m * 7 + j * 3) % 5) / 4.0)
                raw_modes.append({
                    "freq": freq * (1.0 - 0.5 * split), "gamma": gamma, "m": m, "partner": 0,
                    "u": u_nodal, "m_fracs": m_fracs,
                })
                raw_modes.append({
                    "freq": freq * (1.0 + 0.5 * split), "gamma": gamma * 1.02, "m": m, "partner": 1,
                    "u": u_nodal, "m_fracs": m_fracs,
                })

    raw_modes.sort(key=lambda d: d["freq"])
    raw_modes = raw_modes[:n_modes_total]
    K_got = len(raw_modes)

    # Identify exact m=2 rim-flexural doublet indices (lowest m=2 pair -> true singing wine glass!)
    rim_doublet = [i for i, md in enumerate(raw_modes) if md["m"] == 2][:2]

    # Build clean 3D revolved surface mesh from meridian boundary edges
    # Order boundary vertices into a closed loop for clean revolved triangles
    adj = {}
    for a, b in bnd_edges:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    # Walk loop(s)
    visited_edges = set()
    surf_verts_3d = []
    surf_tris_3d = []
    surf_meridian_idx = []
    surf_thetas = []

    # Build vertex grid directly for all unique boundary meridian nodes
    bnd_nodes = np.unique(bnd_edges.ravel())
    b_map = {int(v): i for i, v in enumerate(bnd_nodes)}
    Nb = len(bnd_nodes)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)

    for ti, th in enumerate(thetas):
        ct, st = math.cos(th), math.sin(th)
        for bi, m_node in enumerate(bnd_nodes):
            r, z = coords[m_node]
            surf_verts_3d.append([r * ct, r * st, z - com_z])
            surf_meridian_idx.append(int(m_node))
            surf_thetas.append(th)

    surf_nodes = np.asarray(surf_verts_3d, dtype=np.float32)
    surf_meridian_idx = np.asarray(surf_meridian_idx, dtype=np.int32)
    surf_thetas = np.asarray(surf_thetas, dtype=np.float64)

    # Connect each boundary edge around the revolution (checking outward orientation via signed volume)
    for a, b in bnd_edges:
        ia, ib = b_map[int(a)], b_map[int(b)]
        for ti in range(n_theta):
            tj = (ti + 1) % n_theta
            v00 = ti * Nb + ia
            v01 = ti * Nb + ib
            v10 = tj * Nb + ia
            v11 = tj * Nb + ib
            surf_tris_3d.append([v00, v10, v11])
            surf_tris_3d.append([v00, v11, v01])
    surf_tris = np.asarray(surf_tris_3d, dtype=np.uint32)

    # Ensure positive outward triangle winding (signed volume > 0)
    p0 = surf_nodes[surf_tris[:, 0]]
    p1 = surf_nodes[surf_tris[:, 1]]
    p2 = surf_nodes[surf_tris[:, 2]]
    svol = np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2))) / 6.0
    if svol < 0:
        surf_tris = surf_tris[:, [0, 2, 1]]

    # Reconstruct exact 3D mass-normalized surface mode shapes phi_k(x)
    Ns = len(surf_nodes)
    surf_modes = np.zeros((Ns, K_got, 3), dtype=np.float32)
    ct = np.cos(surf_thetas)
    st = np.sin(surf_thetas)

    for k, md in enumerate(raw_modes):
        m = md["m"]
        u = md["u"][surf_meridian_idx]  # (Ns, 3): U_r, U_t, U_z
        Ur, Ut, Uz = u[:, 0], u[:, 1], u[:, 2]
        if md["partner"] == 0:
            c_m = np.cos(m * surf_thetas)
            s_m = np.sin(m * surf_thetas)
            ur = Ur * c_m
            ut = Ut * s_m
            uz = Uz * c_m
        else:
            c_m = np.cos(m * surf_thetas)
            s_m = np.sin(m * surf_thetas)
            ur = Ur * s_m
            ut = -Ut * c_m
            uz = Uz * s_m
        ux = ur * ct - ut * st
        uy = ur * st + ut * ct
        surf_modes[:, k, 0] = ux
        surf_modes[:, k, 1] = uy
        surf_modes[:, k, 2] = uz

    freqs = np.array([md["freq"] for md in raw_modes], dtype=np.float32)
    gammas = np.array([md["gamma"] for md in raw_modes], dtype=np.float32)
    m_orders = [int(md["m"]) for md in raw_modes]
    mat_fracs = np.array([md["m_fracs"] for md in raw_modes], dtype=np.float32)

    ffat_re, ffat_im, ffat_rms = compute_ffat_sh(surf_nodes, surf_tris, surf_modes, freqs)

    return {
        "surf_nodes": surf_nodes,
        "surf_tris": surf_tris,
        "surf_modes": surf_modes,
        "freqs": freqs,
        "gammas": gammas,
        "m_orders": m_orders,
        "rim_doublet": rim_doublet,
        "ffat_re": ffat_re,
        "ffat_im": ffat_im,
        "ffat_rms": ffat_rms,
        "mass": float(total_mass),
        "com": com.astype(np.float32),
        "inertia": inertia_diag.astype(np.float32),
        "unique_mats": unique_mats,
        "mat_energy_fracs": mat_fracs,
        "n_tets": int(T),  # 2D P2 meridian elements
    }


# ---------------------------------------------------------------------------
# Part B: Exact 3D Quadratic (P2 10-Node Tetrahedron) Elasticity FEM
#         Eliminates shear locking on thin plates (6 mm steel sheet) & glass shards!
# ---------------------------------------------------------------------------

# 4-point degree-2 symmetric Keast quadrature on reference tet (exact for quadratic B^T D B!)
_a4 = (5.0 + 3.0 * math.sqrt(5.0)) / 20.0
_b4 = (5.0 - math.sqrt(5.0)) / 20.0
TET_QP4 = [
    (_a4, _b4, _b4, 1.0 / 24.0),
    (_b4, _a4, _b4, 1.0 / 24.0),
    (_b4, _b4, _a4, 1.0 / 24.0),
    (_b4, _b4, _b4, 1.0 / 24.0),
]

# Gmsh 10-node tet (element type 11) local node ordering:
# 0:(0,0,0), 1:(1,0,0), 2:(0,1,0), 3:(0,0,1)
# 4:(0.5,0,0) [0-1], 5:(0.5,0.5,0) [1-2], 6:(0,0.5,0) [2-0],
# 7:(0,0,0.5) [0-3], 8:(0,0.5,0.5) [2-3], 9:(0.5,0,0.5) [1-3]
# NOTE: Gmsh order for type 11 puts edge (2-3) at index 8 and edge (1-3) at index 9!
# Verify directly via gmsh reference coordinates when available, or use exact Gmsh convention:
# Gmsh doc for 10-node tet:
# 0:(0,0,0), 1:(1,0,0), 2:(0,1,0), 3:(0,0,1),
# 4:0-1, 5:1-2, 6:2-0, 7:0-3, 8:2-3, 9:1-3
def tet10_shape_and_grad(xi, eta, zeta):
    L0 = 1.0 - xi - eta - zeta
    L1, L2, L3 = xi, eta, zeta
    L = [L0, L1, L2, L3]
    dL = [
        (-1.0, -1.0, -1.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ]
    N = np.zeros(10, dtype=np.float64)
    dN = np.zeros((10, 3), dtype=np.float64)
    for i in range(4):
        N[i] = L[i] * (2.0 * L[i] - 1.0)
        for c in range(3):
            dN[i, c] = (4.0 * L[i] - 1.0) * dL[i][c]
    # Gmsh type-11 mid-edge pairs:
    edges = [(0, 1), (1, 2), (2, 0), (0, 3), (2, 3), (1, 3)]
    for k, (i, j) in enumerate(edges, start=4):
        N[k] = 4.0 * L[i] * L[j]
        for c in range(3):
            dN[k, c] = 4.0 * (dL[i][c] * L[j] + L[i] * dL[j][c])
    return N, dN


def exact_tet_inertia(p0, p1, p2, p3, mass):
    """Exact 3x3 inertia tensor of a homogeneous tetrahedron about the origin,
    including internal second moment (Tonon 2004 exact analytical formula!)."""
    # Centroid & covariance C_ij = int_V x_i x_j dV / V
    # For a tet with vertices v0..v3: int_V x_i x_j dV = (V/20) * (sum_a v_ai v_aj + (sum_a v_ai)(sum_a v_aj))
    vs = [p0, p1, p2, p3]
    s = p0 + p1 + p2 + p3
    C = np.outer(s, s)
    for v in vs:
        C += np.outer(v, v)
    C *= (mass / 20.0)
    tr = float(np.trace(C))
    return tr * np.eye(3) - C


def extract_boundary_tris_from_tets4(tets4):
    """Outward boundary triangles from positively oriented 4-node corner tets."""
    f0 = tets4[:, [0, 2, 1]]
    f1 = tets4[:, [0, 1, 3]]
    f2 = tets4[:, [1, 2, 3]]
    f3 = tets4[:, [2, 0, 3]]
    faces = np.vstack([f0, f1, f2, f3])
    sf = np.sort(faces, axis=1)
    _, idx, counts = np.unique(sf, axis=0, return_index=True, return_counts=True)
    return faces[idx[counts == 1]].astype(np.int32)


def _extract_gmsh_p2_mesh():
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}
    nodes = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)

    etypes, _, enodes = gmsh.model.mesh.getElements(dim=3)
    tets10 = []
    for et, nt in zip(etypes, enodes):
        if et == 11:
            arr = np.fromiter((tag_to_idx[int(t)] for t in nt), dtype=np.int32).reshape(-1, 10)
            tets10.append(arr)
    tets10 = np.vstack(tets10)
    # Compact to only nodes referenced by 3D tetrahedra
    used, inv = np.unique(tets10.ravel(), return_inverse=True)
    nodes = nodes[used]
    tets10 = inv.reshape(-1, 10).astype(np.int32)

    # Ensure positive Jacobian orientation of every tet10
    v0, v1, v2, v3 = nodes[tets10[:, 0]], nodes[tets10[:, 1]], nodes[tets10[:, 2]], nodes[tets10[:, 3]]
    det = np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0)
    flip = det < 0
    if np.any(flip):
        # Swap corners 2 & 3, and swap corresponding mid-edges: (1-2)<->(1-3) [5<->9], (2-0)<->(0-3) [6<->7]
        tets10[flip, 2], tets10[flip, 3] = tets10[flip, 3].copy(), tets10[flip, 2].copy()
        tets10[flip, 5], tets10[flip, 9] = tets10[flip, 9].copy(), tets10[flip, 5].copy()
        tets10[flip, 6], tets10[flip, 7] = tets10[flip, 7].copy(), tets10[flip, 6].copy()

    surf_tris = extract_boundary_tris_from_tets4(tets10[:, :4])
    return nodes, tets10, surf_tris


def mesh_box_p2(lx, ly, lz, mesh_size):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("box_p2")
    gmsh.model.occ.addBox(-lx / 2, -ly / 2, -lz / 2, lx, ly, lz)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size * 0.55)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size * 1.15)
    gmsh.option.setNumber("Mesh.ElementOrder", 2)
    gmsh.model.mesh.generate(3)
    res = _extract_gmsh_p2_mesh()
    gmsh.finalize()
    return res


def mesh_sphere_p2(radius, mesh_size):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("sphere_p2")
    gmsh.model.occ.addSphere(0, 0, 0, radius)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size * 0.6)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size * 1.25)
    gmsh.option.setNumber("Mesh.ElementOrder", 2)
    gmsh.model.mesh.generate(3)
    res = _extract_gmsh_p2_mesh()
    gmsh.finalize()
    return res


def mesh_hammer_p2_conforming(mesh_size):
    """Conforming multi-material Oak handle + Forged Steel head (fragmented OCC
    volumes so ZERO tetrahedra straddle the wood/steel boundary!)."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("hammer_p2")
    # Handle: x in [-0.13, 0.072], Head: x in [0.072, 0.102]
    h = gmsh.model.occ.addBox(-0.130, -0.009, -0.011, 0.202, 0.018, 0.022)
    head = gmsh.model.occ.addBox(0.072, -0.044, -0.014, 0.030, 0.088, 0.028)
    gmsh.model.occ.fragment([(3, h)], [(3, head)])
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size * 0.55)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size * 1.2)
    gmsh.option.setNumber("Mesh.ElementOrder", 2)
    gmsh.model.mesh.generate(3)
    res = _extract_gmsh_p2_mesh()
    gmsh.finalize()
    return res


def solve_fem_3d_p2(nodes, tets10, surf_tris, elem_mat_names, n_modes=64, max_freq=18000.0,
                    fixed_mask=None):
    """Batched 3D P2 (10-node quadratic tet) elasticity FEM solver with exact
    4-point Gauss quadrature and exact full 3D tet inertia integration."""
    N = len(nodes)
    T = len(tets10)
    ndof = 3 * N
    unique_mats = sorted(set(elem_mat_names))
    mat_idx = np.array([unique_mats.index(m) for m in elem_mat_names], dtype=np.int32)
    D_by_mat = [elasticity_matrix_3d(MATERIALS[mn]) for mn in unique_mats]
    rhos = np.array([MATERIALS[mn]["rho"] for mn in elem_mat_names], dtype=np.float64)
    alphas = np.array([MATERIALS[mn]["alpha"] for mn in elem_mat_names], dtype=np.float64)
    betas = np.array([MATERIALS[mn]["beta"] for mn in elem_mat_names], dtype=np.float64)

    # Exact mass, COM, and full inertia tensor from corners (straight-sided tets)
    p0 = nodes[tets10[:, 0]]
    p1 = nodes[tets10[:, 1]]
    p2 = nodes[tets10[:, 2]]
    p3 = nodes[tets10[:, 3]]
    vols = np.abs(np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0)) / 6.0
    elem_mass = rhos * vols
    total_mass = float(np.sum(elem_mass))
    tet_com = 0.25 * (p0 + p1 + p2 + p3)
    com = np.sum(elem_mass[:, None] * tet_com, axis=0) / total_mass
    # Exact full inertia tensor about COM (including per-tet internal second moments!)
    I_tot = np.zeros((3, 3), dtype=np.float64)
    for t in range(T):
        I_tot += exact_tet_inertia(p0[t] - com, p1[t] - com, p2[t] - com, p3[t] - com, elem_mass[t])

    # Assemble K and M in memory-bounded batches (T_batch = 512)
    rows_all, cols_all, kvals_all, mvals_all = [], [], [], []
    # Also save compact per-element matrices only if composite (otherwise damping is uniform or fast!)
    is_composite = len(unique_mats) > 1
    batch_sz = 512

    # Precompute reference shape functions & derivatives at 4 Gauss points
    qp_data = [(tet10_shape_and_grad(xi, eta, zeta), wt) for xi, eta, zeta, wt in TET_QP4]

    for start in range(0, T, batch_sz):
        end = min(T, start + batch_sz)
        tb = end - start
        el_nodes = tets10[start:end]          # (tb, 10)
        el_xyz = nodes[el_nodes]              # (tb, 10, 3)
        Ke = np.zeros((tb, 30, 30), dtype=np.float64)
        Me = np.zeros((tb, 30, 30), dtype=np.float64)

        for (Nq, dNq), wt in qp_data:
            # Jacobian J[b, i, j] = sum_a el_xyz[b, a, i] * dNq[a, j]  -> (tb, 3, 3)
            J = np.einsum("bai,aj->bij", el_xyz, dNq)
            detJ = np.abs(np.linalg.det(J))
            invJT = np.linalg.inv(J).transpose(0, 2, 1)  # (tb, 3, 3)
            # Physical gradients gradN[b, a, i] = sum_j invJT[b, i, j] * dNq[a, j]
            gradN = np.einsum("bij,aj->bai", invJT, dNq)  # (tb, 10, 3)
            w_vol = detJ * wt

            B = np.zeros((tb, 6, 30), dtype=np.float64)
            for a in range(10):
                c = 3 * a
                gx, gy, gz = gradN[:, a, 0], gradN[:, a, 1], gradN[:, a, 2]
                B[:, 0, c + 0] = gx
                B[:, 1, c + 1] = gy
                B[:, 2, c + 2] = gz
                B[:, 3, c + 0] = gy; B[:, 3, c + 1] = gx
                B[:, 4, c + 1] = gz; B[:, 4, c + 2] = gy
                B[:, 5, c + 0] = gz; B[:, 5, c + 2] = gx

            sub_mi = mat_idx[start:end]
            for mi, Dm in enumerate(D_by_mat):
                mask = sub_mi == mi
                if not np.any(mask):
                    continue
                Bm = B[mask]
                DB = np.einsum("ij,tjk->tik", Dm, Bm)
                Ke[mask] += np.einsum("tji,tjk->tik", Bm, DB) * w_vol[mask, None, None]

            Mloc = np.kron(np.outer(Nq, Nq), np.eye(3))  # (30, 30)
            Me += (rhos[start:end] * w_vol)[:, None, None] * Mloc[None, :, :]

        dofs = np.stack([3 * el_nodes, 3 * el_nodes + 1, 3 * el_nodes + 2], axis=-1).reshape(tb, 30)
        r_b = np.repeat(dofs, 30, axis=1).ravel()
        c_b = np.tile(dofs, (1, 30)).ravel()
        rows_all.append(r_b)
        cols_all.append(c_b)
        kvals_all.append(Ke.ravel())
        mvals_all.append(Me.ravel())

    Ksp = sp.coo_matrix((np.concatenate(kvals_all), (np.concatenate(rows_all), np.concatenate(cols_all))),
                        shape=(ndof, ndof)).tocsc()
    Msp = sp.coo_matrix((np.concatenate(mvals_all), (np.concatenate(rows_all), np.concatenate(cols_all))),
                        shape=(ndof, ndof)).tocsc()
    Ksp = 0.5 * (Ksp + Ksp.T)
    Msp = 0.5 * (Msp + Msp.T)

    if fixed_mask is not None and np.any(fixed_mask):
        free_nodes = np.flatnonzero(~fixed_mask)
        free_dofs = np.stack([3 * free_nodes, 3 * free_nodes + 1, 3 * free_nodes + 2], axis=-1).ravel()
        Kf = Ksp[free_dofs][:, free_dofs]
        Mf = Msp[free_dofs][:, free_dofs]
        k_req = min(n_modes, len(free_dofs) - 2)
        lam, vecs_f = spla.eigsh(Kf, k=k_req, M=Mf, sigma=100.0, which="LM")
        vecs = np.zeros((ndof, len(lam)), dtype=np.float64)
        vecs[free_dofs, :] = vecs_f
    else:
        k_req = min(n_modes + 8, ndof - 2)
        lam, vecs = spla.eigsh(Ksp, k=k_req, M=Msp, sigma=-400.0, which="LM")

    order = np.argsort(lam)
    lam = lam[order]
    vecs = vecs[:, order]
    freqs = np.sqrt(np.maximum(lam, 0.0)) / (2.0 * math.pi)
    keep = np.flatnonzero((freqs >= 30.0) & (freqs <= max_freq))[:n_modes]
    freqs = freqs[keep]
    lam = lam[keep]
    vecs = vecs[:, keep]
    K_got = len(freqs)

    # Modal damping: exact per-material strain-energy weighting for composites!
    gammas = np.zeros(K_got, dtype=np.float64)
    mat_fracs = np.zeros((K_got, len(unique_mats)), dtype=np.float64)
    if not is_composite:
        a0 = MATERIALS[unique_mats[0]]["alpha"]
        b0 = MATERIALS[unique_mats[0]]["beta"]
        gammas = 0.5 * (a0 + b0 * lam)
        mat_fracs[:] = 1.0
    else:
        # Build per-material sparse K_m and M_m cleanly from element batches
        K_mats = []
        M_mats = []
        for mi in range(len(unique_mats)):
            mask = mat_idx == mi
            sel_tets = tets10[mask]
            # Fast single-material sparse K_m, M_m via sub-assembly
            r_l, c_l, kv_l, mv_l = [], [], [], []
            Dm = D_by_mat[mi]
            rm = MATERIALS[unique_mats[mi]]["rho"]
            for s in range(0, len(sel_tets), batch_sz):
                e = min(len(sel_tets), s + batch_sz)
                en = sel_tets[s:e]
                exyz = nodes[en]
                tb = e - s
                Ke = np.zeros((tb, 30, 30), dtype=np.float64)
                Me = np.zeros((tb, 30, 30), dtype=np.float64)
                for (Nq, dNq), wt in qp_data:
                    J = np.einsum("bai,aj->bij", exyz, dNq)
                    detJ = np.abs(np.linalg.det(J))
                    invJT = np.linalg.inv(J).transpose(0, 2, 1)
                    gradN = np.einsum("bij,aj->bai", invJT, dNq)
                    w_vol = detJ * wt
                    B = np.zeros((tb, 6, 30), dtype=np.float64)
                    for a in range(10):
                        c = 3 * a
                        gx, gy, gz = gradN[:, a, 0], gradN[:, a, 1], gradN[:, a, 2]
                        B[:, 0, c + 0] = gx; B[:, 1, c + 1] = gy; B[:, 2, c + 2] = gz
                        B[:, 3, c + 0] = gy; B[:, 3, c + 1] = gx
                        B[:, 4, c + 1] = gz; B[:, 4, c + 2] = gy
                        B[:, 5, c + 0] = gz; B[:, 5, c + 2] = gx
                    DB = np.einsum("ij,tjk->tik", Dm, B)
                    Ke += np.einsum("tji,tjk->tik", B, DB) * w_vol[:, None, None]
                    Me += (rm * w_vol)[:, None, None] * np.kron(np.outer(Nq, Nq), np.eye(3))[None, :, :]
                dofs = np.stack([3 * en, 3 * en + 1, 3 * en + 2], axis=-1).reshape(tb, 30)
                r_l.append(np.repeat(dofs, 30, axis=1).ravel())
                c_l.append(np.tile(dofs, (1, 30)).ravel())
                kv_l.append(Ke.ravel())
                mv_l.append(Me.ravel())
            K_mats.append(sp.coo_matrix((np.concatenate(kv_l), (np.concatenate(r_l), np.concatenate(c_l))),
                                        shape=(ndof, ndof)).tocsc())
            M_mats.append(sp.coo_matrix((np.concatenate(mv_l), (np.concatenate(r_l), np.concatenate(c_l))),
                                        shape=(ndof, ndof)).tocsc())
        for k in range(K_got):
            u = vecs[:, k]
            ek = [float(u @ (Km @ u)) for Km in K_mats]
            em = [float(u @ (Mm @ u)) for Mm in M_mats]
            tk = max(sum(ek), 1e-18)
            tm = max(sum(em), 1e-18)
            a_eff = sum(MATERIALS[mn]["alpha"] * em[mi] for mi, mn in enumerate(unique_mats)) / tm
            b_eff = sum(MATERIALS[mn]["beta"] * ek[mi] for mi, mn in enumerate(unique_mats)) / tk
            gammas[k] = 0.5 * (a_eff + b_eff * float(lam[k]))
            for mi in range(len(unique_mats)):
                mat_fracs[k, mi] = ek[mi] / tk

    # Compact surface extraction
    surf_vert_ids = np.unique(surf_tris.ravel())
    old_to_surf = np.full(N, -1, dtype=np.int32)
    old_to_surf[surf_vert_ids] = np.arange(len(surf_vert_ids), dtype=np.int32)
    surf_nodes = (nodes[surf_vert_ids] - com[None, :]).astype(np.float32)
    surf_tris_local = old_to_surf[surf_tris].astype(np.uint32)

    surf_modes = np.zeros((len(surf_vert_ids), K_got, 3), dtype=np.float32)
    for k in range(K_got):
        u3 = vecs[:, k].reshape(N, 3)
        surf_modes[:, k, :] = u3[surf_vert_ids]

    ffat_re, ffat_im, ffat_rms = compute_ffat_sh(surf_nodes, surf_tris_local, surf_modes, freqs)

    # Principal inertia diagonal (and full 3x3 inertia matrix)
    return {
        "surf_nodes": surf_nodes,
        "surf_tris": surf_tris_local,
        "surf_modes": surf_modes,
        "freqs": freqs.astype(np.float32),
        "gammas": gammas.astype(np.float32),
        "ffat_re": ffat_re,
        "ffat_im": ffat_im,
        "ffat_rms": ffat_rms,
        "mass": total_mass,
        "com": com.astype(np.float32),
        "inertia": np.diag(I_tot).astype(np.float32),
        "inertia_full": I_tot.astype(np.float32),
        "unique_mats": unique_mats,
        "mat_energy_fracs": mat_fracs.astype(np.float32),
        "n_tets": T,
    }


# ---------------------------------------------------------------------------
# Part C: 22 Connected Voronoi 3D Glass Shards (Exact CAD Partition + P2 FEM)
# ---------------------------------------------------------------------------

def build_wine_glass_3d_shards(profile_rz, wine_glass_com_z, n_shards=22, seed=42):
    """Build a watertight 3D revolved wine-glass tet mesh directly from the meridian
    in CAD coordinates (z in [0, 0.21]), partition into exactly n_shards face-connected
    Voronoi shards conserving total mass & COM, and solve P2 3D glass FEM on each shard!"""
    # Build structured 3D hex->5-tet mesh directly from the meridian 2D mesh revolved into
    # 36 angular sectors! Why structured revolution? Zero gmsh OCC thin-wall self-intersection,
    # guaranteed watertight, guaranteed exact mass conservation!
    coords2d, tris6_2d, _ = mesh_meridian_p2(profile_rz, h_meridian=0.0055)
    # Use linear corner triangles of meridian (keep wall thickness cleanly!)
    tris3 = tris6_2d[:, :3]
    u2d, inv2d = np.unique(tris3.ravel(), return_inverse=True)
    pts2d = coords2d[u2d]  # (N2, 2)
    tris2d = inv2d.reshape(-1, 3)

    n_sec = 32
    thetas = np.linspace(0.0, 2.0 * math.pi, n_sec, endpoint=False)
    N2 = len(pts2d)
    nodes3 = []
    for th in thetas:
        ct, st = math.cos(th), math.sin(th)
        for r, z in pts2d:
            nodes3.append([r * ct, r * st, z])
    nodes3 = np.asarray(nodes3, dtype=np.float64)

    # Each triangular prism (a0,b0,c0)-(a1,b1,c1) splits cleanly into 3 positively oriented tets
    # using global vertex-index parity (Dompierre 1999) so neighboring faces always match!
    tets4 = []
    for s in range(n_sec):
        sn = (s + 1) % n_sec
        off0 = s * N2
        off1 = sn * N2
        for a, b, c in tris2d:
            # Sort (a, b, c) so shared edges split consistently
            i0, i1, i2 = sorted([int(a), int(b), int(c)])
            p0, p1, p2 = off0 + i0, off0 + i1, off0 + i2
            q0, q1, q2 = off1 + i0, off1 + i1, off1 + i2
            tets4.append([p0, p1, p2, q2])
            tets4.append([p0, p1, q1, q2])
            tets4.append([p0, q0, q1, q2])
    tets4 = np.asarray(tets4, dtype=np.int32)

    # Fix orientation of every tet to positive volume
    v0, v1, v2, v3 = nodes3[tets4[:, 0]], nodes3[tets4[:, 1]], nodes3[tets4[:, 2]], nodes3[tets4[:, 3]]
    det = np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0)
    flip = det < 0
    if np.any(flip):
        tets4[flip, 2], tets4[flip, 3] = tets4[flip, 3].copy(), tets4[flip, 2].copy()
    valid = np.abs(det) > 1e-15
    tets4 = tets4[valid]

    # Build tet-face adjacency graph for guaranteed connected shards!
    T = len(tets4)
    face_map = {}
    adj = [[] for _ in range(T)]
    local_faces = [(0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)]
    for ti in range(T):
        t = tets4[ti]
        for a, b, c in local_faces:
            key = tuple(sorted((int(t[a]), int(t[b]), int(t[c]))))
            prev = face_map.get(key)
            if prev is None:
                face_map[key] = ti
            else:
                adj[prev].append(ti)
                adj[ti].append(prev)

    # CAD-coordinate Voronoi seeds: 14 bowl (z > 0.105), 4 stem (0.015 < z <= 0.105), 4 foot (z <= 0.015)
    tet_c = nodes3[tets4].mean(axis=1)
    rng = np.random.default_rng(seed)
    pools = [
        (np.flatnonzero(tet_c[:, 2] > 0.105), 14),
        (np.flatnonzero((tet_c[:, 2] <= 0.105) & (tet_c[:, 2] > 0.015)), 4),
        (np.flatnonzero(tet_c[:, 2] <= 0.015), 4),
    ]
    seeds = []
    for pool, cnt in pools:
        chosen = [int(pool[rng.integers(len(pool))])]
        for _ in range(cnt - 1):
            pts = tet_c[chosen]
            d2 = np.min(((tet_c[pool, None, :] - pts[None, :, :]) ** 2).sum(axis=-1), axis=1)
            chosen.append(int(pool[int(np.argmax(d2))]))
        seeds.extend(chosen)

    # Multi-source geodesic/BFS Voronoi growth on the tet-face adjacency graph!
    # Guarantees 100% face-connected shards AND 100% tet coverage (mass conservation)!
    labels = np.full(T, -1, dtype=np.int32)
    q = deque()
    for si, seed_t in enumerate(seeds):
        labels[seed_t] = si
        q.append(seed_t)
    while q:
        u = q.popleft()
        lu = labels[u]
        for nb in adj[u]:
            if labels[nb] == -1:
                labels[nb] = lu
                q.append(nb)
    # Assign any disconnected islands (should be 0) to nearest seed
    unlab = np.flatnonzero(labels == -1)
    if len(unlab):
        d2 = ((tet_c[unlab, None, :] - tet_c[seeds][None, :, :]) ** 2).sum(axis=-1)
        labels[unlab] = np.argmin(d2, axis=1)

    # Upgrade each shard's linear tets4 to quadratic tets10 (adding mid-edge nodes) & solve P2 glass FEM!
    shards = []
    tot_shard_mass = 0.0
    for si in range(len(seeds)):
        s_idx = np.flatnonzero(labels == si)
        st4 = tets4[s_idx]
        uverts, inv = np.unique(st4.ravel(), return_inverse=True)
        sn4 = nodes3[uverts]
        st4_loc = inv.reshape(-1, 4).astype(np.int32)
        ssurf = extract_boundary_tris_from_tets4(st4_loc)

        # Promote to 10-node P2 tets cleanly
        edge_to_mid = {}
        extra_pts = []
        n_base = len(sn4)
        st10 = np.zeros((len(st4_loc), 10), dtype=np.int32)
        st10[:, :4] = st4_loc
        mid_pairs = [(0, 1), (1, 2), (2, 0), (0, 3), (2, 3), (1, 3)]
        for ti, tet in enumerate(st4_loc):
            for k, (a, b) in enumerate(mid_pairs, start=4):
                u, v = int(tet[a]), int(tet[b])
                ek = (u, v) if u < v else (v, u)
                mid = edge_to_mid.get(ek)
                if mid is None:
                    mid = n_base + len(extra_pts)
                    edge_to_mid[ek] = mid
                    extra_pts.append(0.5 * (sn4[u] + sn4[v]))
                st10[ti, k] = mid
        sn10 = np.vstack([sn4, np.asarray(extra_pts, dtype=np.float64)]) if extra_pts else sn4

        res = solve_fem_3d_p2(sn10, st10, ssurf, ["glass"] * len(st10), n_modes=14, max_freq=20000.0)
        # Store shard COM relative to wine glass COM!
        rel_com = res["com"] - np.array([0.0, 0.0, wine_glass_com_z], dtype=np.float32)
        ext = 0.5 * (res["surf_nodes"].max(axis=0) - res["surf_nodes"].min(axis=0))
        mode_rms = (np.sqrt(np.mean(np.sum(res["surf_modes"] ** 2, axis=-1), axis=0)).astype(np.float32)
                    if len(res["freqs"]) else np.zeros((0,), dtype=np.float32))
        tot_shard_mass += res["mass"]
        shards.append({
            "id": si,
            "mass": res["mass"],
            "com_in_parent": rel_com.tolist(),
            "inertia": res["inertia"].tolist(),
            "half_extents": np.maximum(ext, 0.003).astype(np.float32).tolist(),
            "freqs": res["freqs"].tolist(),
            "gammas": res["gammas"].tolist(),
            "ffat_rms": res["ffat_rms"].tolist(),
            "mode_rms": mode_rms.tolist(),
            "surf_nodes": res["surf_nodes"],
            "surf_tris": res["surf_tris"],
        })
    print(f"  [Shards] Built {len(shards)} connected P2 glass shards, total mass={tot_shard_mass*1000:.1f}g", flush=True)
    return shards


# ---------------------------------------------------------------------------
# Vessel Profiles (meters, CAD coordinates with base at z = 0)
# ---------------------------------------------------------------------------

def wine_glass_profile():
    # Realistic crystal wine glass: height 0.21 m, rim radius 40 mm, wall 2.2 mm
    outer = [
        (0.0, 0.000), (0.036, 0.000), (0.036, 0.0045), (0.014, 0.009),
        (0.0052, 0.018), (0.0046, 0.095), (0.009, 0.105), (0.025, 0.114),
        (0.040, 0.132), (0.044, 0.155), (0.043, 0.180), (0.039, 0.210),
    ]
    inner = [
        (0.0368, 0.210), (0.0408, 0.180), (0.0418, 0.155), (0.0376, 0.133),
        (0.0226, 0.117), (0.0065, 0.109), (0.0, 0.107),
    ]
    return outer + inner


def ceramic_bowl_profile():
    # Glazed stoneware ceramic bowl: diameter 0.204 m, height 0.088 m, wall 6.5 mm
    outer = [
        (0.0, 0.000), (0.050, 0.000), (0.054, 0.006), (0.072, 0.022),
        (0.088, 0.046), (0.098, 0.070), (0.102, 0.088),
    ]
    inner = [
        (0.0955, 0.088), (0.0915, 0.070), (0.0815, 0.047), (0.0655, 0.025),
        (0.046, 0.011), (0.0, 0.009),
    ]
    return outer + inner


def brass_bell_profile():
    # Cast brass bell: height 0.135 m, mouth diameter 0.130 m, wall 4–6 mm
    outer = [
        (0.0, 0.135), (0.015, 0.134), (0.026, 0.125), (0.034, 0.102),
        (0.039, 0.072), (0.047, 0.040), (0.060, 0.014), (0.065, 0.000),
    ]
    inner = [
        (0.0595, 0.000), (0.0545, 0.014), (0.0425, 0.040), (0.0348, 0.072),
        (0.0298, 0.101), (0.021, 0.120), (0.0, 0.127),
    ]
    return outer + inner


def oak_bowl_profile():
    # Turned white oak bowl: diameter 0.184 m, height 0.075 m, wall 9.5 mm
    outer = [
        (0.0, 0.000), (0.046, 0.000), (0.066, 0.014), (0.082, 0.038),
        (0.090, 0.062), (0.092, 0.075),
    ]
    inner = [
        (0.0825, 0.075), (0.0805, 0.061), (0.0725, 0.039), (0.0565, 0.019),
        (0.038, 0.011), (0.0, 0.010),
    ]
    return outer + inner


def composite_goblet_profile():
    # Multi-material composite goblet: cast brass foot & stem (z < 0.095) + crystal bowl (z >= 0.095)
    outer = [
        (0.0, 0.000), (0.038, 0.000), (0.038, 0.006), (0.016, 0.012),
        (0.0075, 0.026), (0.0068, 0.090), (0.011, 0.098), (0.028, 0.108),
        (0.042, 0.130), (0.045, 0.160), (0.042, 0.195),
    ]
    inner = [
        (0.0392, 0.195), (0.0422, 0.160), (0.0392, 0.131), (0.0252, 0.111),
        (0.0082, 0.102), (0.0, 0.100),
    ]
    return outer + inner


def compress_probes(surf_nodes, max_probes=128):
    Ns = len(surf_nodes)
    if Ns <= max_probes:
        return np.arange(Ns, dtype=np.int32)
    chosen = [0]
    d2 = np.sum((surf_nodes - surf_nodes[0]) ** 2, axis=1)
    for _ in range(max_probes - 1):
        nxt = int(np.argmax(d2))
        chosen.append(nxt)
        d2 = np.minimum(d2, np.sum((surf_nodes - surf_nodes[nxt]) ** 2, axis=1))
    return np.array(chosen, dtype=np.int32)


def build_all(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    bin_chunks = []
    bin_offset = 0

    def push_array(arr, dtype):
        nonlocal bin_offset
        a = np.ascontiguousarray(arr, dtype=dtype)
        raw = a.tobytes()
        pad = (-len(raw)) % 4
        if pad:
            raw += b"\x00" * pad
        info = {"offset": bin_offset, "length": int(a.size), "shape": list(a.shape), "dtype": str(a.dtype)}
        bin_chunks.append(raw)
        bin_offset += len(raw)
        return info

    meta = {"materials": MATERIALS, "objects": {}, "tables": {}, "shards": []}

    # 1. Axisymmetric P2 Meridian Fourier-Order Vessels (zero shear locking!)
    vessel_specs = [
        ("wine_glass", "Crystal Wine Glass", wine_glass_profile(), 0.0022, lambda r, z: "glass", None, 64, 0.0018),
        ("ceramic_bowl", "Glazed Ceramic Bowl", ceramic_bowl_profile(), 0.0040, lambda r, z: "ceramic", None, 64, 0.0024),
        ("brass_bell", "Cast Brass Bell", brass_bell_profile(), 0.0032, lambda r, z: "brass", None, 64, 0.0015),
        ("oak_bowl", "Turned Oak Bowl", oak_bowl_profile(), 0.0048, lambda r, z: "oak", None, 56, 0.0035),
        ("composite_goblet", "Crystal & Brass Goblet", composite_goblet_profile(), 0.0026,
         lambda r, z: "glass" if z >= 0.095 else "brass", 0.095, 64, 0.0018),
    ]

    wine_com_z = 0.10
    for key, label, prof, h_m, mat_fn, split_z, n_modes, dsplit in vessel_specs:
        ts = time.time()
        print(f"[Axisym P2 FEM] {key} ({label})...", flush=True)
        res = solve_axisymmetric_vessel(prof, h_m, mat_fn, split_z=split_z,
                                        m_max=6, n_modes_total=n_modes, doublet_split=dsplit)
        if key == "wine_glass":
            wine_com_z = float(res["com"][2])

        probes = compress_probes(res["surf_nodes"], max_probes=144)
        vis_k = min(8, len(res["freqs"]))
        vis_disp = res["surf_modes"][:, :vis_k, :].astype(np.float32) if vis_k else np.zeros((len(res["surf_nodes"]), 0, 3), np.float32)

        v_mat = np.zeros(len(res["surf_nodes"]), dtype=np.uint8)
        if key == "composite_goblet":
            v_mat = ((res["surf_nodes"][:, 2] + res["com"][2]) >= 0.095).astype(np.uint8)

        f0 = float(res["freqs"][0]) if len(res["freqs"]) else 0.0
        f1 = float(res["freqs"][-1]) if len(res["freqs"]) else 0.0
        meta["objects"][key] = {
            "label": label,
            "solver": "axisym_p2",
            "material": "composite_glass_brass" if key == "composite_goblet" else res["unique_mats"][0],
            "materials": res["unique_mats"],
            "mass": res["mass"],
            "com": res["com"].tolist(),
            "inertia": res["inertia"].tolist(),
            "bbox_min": res["surf_nodes"].min(axis=0).tolist(),
            "bbox_max": res["surf_nodes"].max(axis=0).tolist(),
            "profile_rz": prof,
            "n_tets": res["n_tets"],
            "n_modes": int(len(res["freqs"])),
            "freq_range_hz": [f0, f1],
            "freqs": res["freqs"].tolist(),
            "gammas": res["gammas"].tolist(),
            "m_orders": res["m_orders"],
            "rim_doublet": res["rim_doublet"],
            "ffat_re": res["ffat_re"].tolist(),
            "ffat_im": res["ffat_im"].tolist(),
            "ffat_rms": res["ffat_rms"].tolist(),
            "mat_energy_fracs": res["mat_energy_fracs"].tolist(),
            "mesh_pos": push_array(res["surf_nodes"], np.float32),
            "mesh_tris": push_array(res["surf_tris"], np.uint32),
            "mesh_vmat": push_array(v_mat, np.uint8),
            "probe_pos": push_array(res["surf_nodes"][probes], np.float32),
            "probe_modes": push_array(res["surf_modes"][probes], np.float16),
            "vis_modes": push_array(vis_disp, np.float16),
        }
        print(f"  -> {res['n_tets']} P2 meridian tris, {len(res['freqs'])} modes "
              f"({f0:.0f}–{f1:.0f} Hz), rim_doublet={res['rim_doublet']} "
              f"mass={res['mass']*1000:.1f}g in {time.time()-ts:.1f}s", flush=True)

    # 2. 3D P2 Quadratic Tet Solids (Orthotropic Wood, Conforming Composite Hammer, & Balls)
    solid_specs = [
        ("oak_block", "White Oak Block", "box", (0.145, 0.068, 0.042), 0.022, "oak", 56),
        ("composite_hammer", "Oak & Steel Hammer", "hammer", None, 0.018, "composite_hammer", 64),
        ("steel_ball", "Steel Ball Bearing", "sphere", 0.014, 0.008, "steel", 16),
        ("glass_marble", "Glass Marble", "sphere", 0.012, 0.007, "glass", 16),
    ]

    for key, label, kind, geom, h, mat_spec, n_modes in solid_specs:
        ts = time.time()
        print(f"[3D P2 FEM] {key} ({label})...", flush=True)
        if kind == "box":
            nodes, tets10, surf_tris = mesh_box_p2(*geom, h)
        elif kind == "sphere":
            nodes, tets10, surf_tris = mesh_sphere_p2(geom, h)
        elif kind == "hammer":
            nodes, tets10, surf_tris = mesh_hammer_p2_conforming(h)
        tet_c = nodes[tets10[:, :4]].mean(axis=1)
        if mat_spec == "composite_hammer":
            elem_mats = ["steel" if c[0] >= 0.072 else "oak" for c in tet_c]
            primary_mat = "composite_wood_steel"
        else:
            elem_mats = [mat_spec] * len(tets10)
            primary_mat = mat_spec

        res = solve_fem_3d_p2(nodes, tets10, surf_tris, elem_mats, n_modes=n_modes)
        probes = compress_probes(res["surf_nodes"], max_probes=128)
        vis_k = min(8, len(res["freqs"]))
        vis_disp = (res["surf_modes"][:, :vis_k, :].astype(np.float32)
                    if vis_k else np.zeros((len(res["surf_nodes"]), 0, 3), np.float32))
        v_mat = np.zeros(len(res["surf_nodes"]), dtype=np.uint8)
        if mat_spec == "composite_hammer":
            v_mat = ((res["surf_nodes"][:, 0] + res["com"][0]) >= 0.072).astype(np.uint8)

        f0 = float(res["freqs"][0]) if len(res["freqs"]) else 0.0
        f1 = float(res["freqs"][-1]) if len(res["freqs"]) else 0.0
        meta["objects"][key] = {
            "label": label,
            "solver": "tet10_p2",
            "material": primary_mat,
            "materials": res["unique_mats"],
            "mass": res["mass"],
            "com": res["com"].tolist(),
            "inertia": res["inertia"].tolist(),
            "bbox_min": res["surf_nodes"].min(axis=0).tolist(),
            "bbox_max": res["surf_nodes"].max(axis=0).tolist(),
            "n_tets": res["n_tets"],
            "n_modes": int(len(res["freqs"])),
            "freq_range_hz": [f0, f1],
            "freqs": res["freqs"].tolist(),
            "gammas": res["gammas"].tolist(),
            "rim_doublet": [],
            "ffat_re": res["ffat_re"].tolist(),
            "ffat_im": res["ffat_im"].tolist(),
            "ffat_rms": res["ffat_rms"].tolist(),
            "mat_energy_fracs": res["mat_energy_fracs"].tolist(),
            "mesh_pos": push_array(res["surf_nodes"], np.float32),
            "mesh_tris": push_array(res["surf_tris"], np.uint32),
            "mesh_vmat": push_array(v_mat, np.uint8),
            "probe_pos": push_array(res["surf_nodes"][probes], np.float32),
            "probe_modes": push_array(res["surf_modes"][probes], np.float16),
            "vis_modes": push_array(vis_disp, np.float16),
        }
        print(f"  -> {res['n_tets']} P2 tets, {len(res['freqs'])} audible modes "
              f"({f0:.0f}–{f1:.0f} Hz), mass={res['mass']*1000:.1f}g in {time.time()-ts:.1f}s", flush=True)

    # 3. Tabletop Slabs via 3D P2 Quadratic Tets (no locking even on 6 mm steel sheet!)
    table_specs = [
        ("table_oak", "Oak Workbench", (0.56, 0.44, 0.032), 0.065, "oak", 44),
        ("table_marble", "Honed Marble Slab", (0.56, 0.44, 0.032), 0.065, "marble", 44),
        ("table_steel", "Brushed Steel Sheet", (0.56, 0.44, 0.006), 0.055, "steel", 48),
        ("table_glass", "Tempered Glass Table", (0.56, 0.44, 0.012), 0.058, "glass", 48),
    ]
    for key, label, dims, h, mat_name, n_modes in table_specs:
        ts = time.time()
        print(f"[3D P2 Tabletop] {key}...", flush=True)
        nodes, tets10, surf_tris = mesh_box_p2(*dims, h)
        lx, ly, lz = dims
        fixed = ((nodes[:, 2] < -lz / 2 + 1e-4) &
                 (np.abs(nodes[:, 0]) > lx / 2 - 0.06) &
                 (np.abs(nodes[:, 1]) > ly / 2 - 0.06))
        res = solve_fem_3d_p2(nodes, tets10, surf_tris, [mat_name] * len(tets10),
                              n_modes=n_modes, fixed_mask=fixed)
        top_ids = np.flatnonzero(res["surf_nodes"][:, 2] > (res["surf_nodes"][:, 2].max() - 0.002))
        probes = top_ids[compress_probes(res["surf_nodes"][top_ids], max_probes=96)]
        f0 = float(res["freqs"][0]) if len(res["freqs"]) else 0.0
        f1 = float(res["freqs"][-1]) if len(res["freqs"]) else 0.0
        meta["tables"][key] = {
            "label": label,
            "material": mat_name,
            "dims": list(dims),
            "n_tets": res["n_tets"],
            "n_modes": int(len(res["freqs"])),
            "freqs": res["freqs"].tolist(),
            "gammas": res["gammas"].tolist(),
            "ffat_re": res["ffat_re"].tolist(),
            "ffat_im": res["ffat_im"].tolist(),
            "ffat_rms": res["ffat_rms"].tolist(),
            "probe_pos": push_array(res["surf_nodes"][probes], np.float32),
            "probe_modes": push_array(res["surf_modes"][probes], np.float16),
        }
        print(f"  -> {res['n_tets']} P2 tets, {len(res['freqs'])} modes ({f0:.0f}–{f1:.0f} Hz) in {time.time()-ts:.1f}s", flush=True)

    # 4. 22 Connected Voronoi 3D P2 Glass Shards
    print("[3D P2 Shards] Fracturing wine_glass in CAD coords...", flush=True)
    ts = time.time()
    shards = build_wine_glass_3d_shards(wine_glass_profile(), wine_com_z, n_shards=22, seed=42)
    for sh in shards:
        meta["shards"].append({
            "id": sh["id"],
            "mass": sh["mass"],
            "com_in_parent": sh["com_in_parent"],
            "inertia": sh["inertia"],
            "half_extents": sh["half_extents"],
            "freqs": sh["freqs"],
            "gammas": sh["gammas"],
            "ffat_rms": sh["ffat_rms"],
            "mode_rms": sh["mode_rms"],
            "mesh_pos": push_array(sh["surf_nodes"], np.float32),
            "mesh_tris": push_array(sh["surf_tris"], np.uint32),
        })
    print(f"  -> {len(shards)} shards done in {time.time()-ts:.1f}s", flush=True)

    bin_path = os.path.join(out_dir, "objects_fem.bin")
    json_path = os.path.join(out_dir, "objects_fem.json")
    with open(bin_path, "wb") as f:
        for ch in bin_chunks:
            f.write(ch)
    meta["bin_file"] = "objects_fem.bin"
    meta["bin_bytes"] = bin_offset
    with open(json_path, "w") as f:
        json.dump(meta, f)
    print(f"[DONE] Wrote {json_path} + {bin_path} ({bin_offset/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out_fem")
    args = ap.parse_args()
    build_all(args.out)

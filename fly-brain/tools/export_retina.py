"""Export BANC v888's graded-potential optic-lobe connectome (`RET1` binary, gzipped to `model/retina.gz`).

    python tools/export_retina.py [--out model/retina.gz] [--mode anatomical|whole_ct1|ct1_shuf|ct1_ablate|mi9_ablate|full_rewire|interface_shuf] [--seed 0]

Partitions BANC's early visual system (`L1, L2, L3` -> `Mi1, L5, Tm3, Mi4, Mi9, Tm1, Tm2, Tm4, Tm9` +
3D-EM-compartmentalized `CT1_ME` & `CT1_LO` + `TmY15` -> `T2, T2a, TmY3, Y3, Tm2_term, Tm4_term` +
wide-field lobula surround `Li_wf` & whole-eye `Li_giant` (`Li22, Li26`) + two-compartment `T4` & `T5`
dendrites/terminals <-> `LPi_loc` (`LPi01..11`), whole-eye `LPi_wf` (`LPi12..15, Am1`), and `Y_lop` (`Y1, Y11, Y12`)
opponency) into a push-CSC conductance-shunting graph for `engine/src/retina.rs`.

All circuit parameters and normalizations are 100% subtype-blind (`T4` shares one parameter set; `T5` shares one
parameter set; `out_layer` directional display bins are measured via a subtype-blind 4-direction moving-bar probe).
Every graded BANC neuron (including both giant `CT1` IDs `32708` and `40025`) is registered in `glow_brain_id` /
`out_brain_id` so `Brain` marks it `graded_owned` and excludes it from duplicate LIF spiking.
"""
import argparse
import gzip
import os
import struct
import time
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import rankdata

MAGIC_RET1 = 0x31544552  # "RET1"
SCALE_UM = np.array([0.020, 0.020, 0.045], dtype=np.float64)

DEFAULT_GEOM = os.path.expanduser("~/play/fly/retina/optic_syn_geometry.npz")
DEFAULT_CACHE = os.path.expanduser("~/play/fly/retina/medulla_cache.npz")
DEFAULT_EDGES = os.path.expanduser("~/play/fly/reward/edges.npz")


def make_facet_dirs(side, n_sphere=1450):
    golden = (1.0 + 5.0 ** 0.5) * 0.5
    i = np.arange(n_sphere)
    z_ = 1.0 - 2.0 * (i + 0.5) / n_sphere
    r = np.sqrt(np.maximum(0.0, 1.0 - z_ * z_))
    phi = 2.0 * np.pi * i / golden
    x, y = r * np.cos(phi), r * np.sin(phi)
    az = np.degrees(np.arctan2(y, x))
    el = np.degrees(np.arcsin(np.clip(z_, -1.0, 1.0)))
    keep = ((az >= -18.0) & (az <= 162.0) if side == "left" else (az >= -162.0) & (az <= 18.0)) & (el >= -72.0) & (el <= 72.0)
    return np.stack([x[keep], y[keep], z_[keep]], axis=1), az[keep], el[keep]


def equalize_2d_spherical(raw_az, raw_el, side):
    sgn = 1.0 if side == "left" else -1.0
    q_ap = (rankdata(raw_az * sgn) - 0.5) / len(raw_az)
    az_eq = sgn * (-18.0 + 180.0 * q_ap)
    el_eq = np.zeros_like(raw_el)
    bins = np.minimum(11, (q_ap * 12).astype(int))
    sin_max = np.sin(np.radians(72.0))
    for b in range(12):
        m = bins == b
        if m.any():
            q_dv = (rankdata(raw_el[m]) - 0.5) / m.sum()
            el_eq[m] = np.degrees(np.arcsin(np.clip(-sin_max + 2.0 * sin_max * q_dv, -1.0, 1.0)))
    return az_eq, el_eq


def pad4(buf):
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def build_retina_bytes(geom_path, cache_path, edges_path, mode="anatomical", seed=0):
    t0 = time.time()
    g = np.load(geom_path)
    centroids_um = g["centroids"].astype(np.float64) * SCALE_UM[None, None, :]
    counts = g["counts"]
    ct1_syn = g["ct1_syn"]

    z = np.load(edges_path)
    c = np.load(cache_path)
    T_rec = c["T_rec"].copy()
    # Erase any directional subtype suffix unconditionally so no code path in export_retina.py can ever see a/b/c/d
    T_rec = np.where(
        np.isin(T_rec, ["T4a", "T4b", "T4c", "T4d"]), "T4",
        np.where(np.isin(T_rec, ["T5a", "T5b", "T5c", "T5d"]), "T5", T_rec),
    )
    sides = c["sides"].copy()
    super_cls = c["super_class"].copy() if "super_class" in c else np.full(len(T_rec), "", dtype="U24")
    N = len(T_rec)
    W_abs = sp.csr_matrix((np.abs(z["w"]).astype(np.float32), (z["post"], z["pre"])), shape=(N, N))
    W_inh = sp.csr_matrix((np.maximum(-z["w"], 0).astype(np.float32), (z["post"], z["pre"])), shape=(N, N))

    # Subtype-blind recovery of untyped L3 cells (strictly LA/ME -> Mi9/Tm9, zero LO/LOP contacts, zero subtype labels!)
    for sd in ["left", "right"]:
        un = np.flatnonzero((T_rec == "") & (sides == sd) & ((counts[0] + counts[1]) >= 10) & (counts[2] <= 2) & (counts[3] == 0))
        mi9_tm9 = np.flatnonzero(np.isin(T_rec, ["Mi9", "Tm9"]) & (sides == sd))
        mi1_l5  = np.flatnonzero(np.isin(T_rec, ["Mi1", "L5"])  & (sides == sd))
        tm1_tm2 = np.flatnonzero(np.isin(T_rec, ["Tm1", "Tm2"]) & (sides == sd))
        w_to_9  = np.asarray(W_abs[mi9_tm9][:, un].sum(0)).ravel()
        w_to_m1 = np.asarray(W_abs[mi1_l5][:, un].sum(0)).ravel()
        w_to_tm = np.asarray(W_abs[tm1_tm2][:, un].sum(0)).ravel()
        T_rec[un[(w_to_9 >= 12) & (w_to_9 > 1.5 * w_to_m1) & (w_to_9 > 1.5 * w_to_tm)]] = "L3"

    # Global photoreceptor & reversal parameters (9 f32s)
    TAU_FAST    = np.float32(6.0)
    TAU_ADAPT   = np.float32(200.0)
    ADAPT_FLOOR = np.float32(0.03)
    GAIN_12     = np.float32(4.20)
    GAIN_3      = np.float32(3.20)
    SUST_FRAC_3 = np.float32(0.00)  # purely temporal photoreceptor adaptation -> exact 0.000000 static leak on any stationary scene!
    G_PHOTO_0   = np.float32(1.50)
    E_EXC       = np.float32(1.00)
    E_INH       = np.float32(-0.60)

    # Subtype-blind per-class physiology: (v_rest, tau_m, tau_s, rel_base, rel_slope, rel_pow2)
    CLASS_BIO = {
        "L1":      (0.00,  6.0,  4.0,  0.45, 1.50, 0),
        "L2":      (0.00,  6.0,  4.0,  0.00, 1.80, 0),
        "L3":      (0.00, 15.0, 25.0,  0.30, 1.40, 0),
        "Mi1":     (0.00,  8.0,  8.0,  0.00, 2.60, 0),
        "L5":      (0.00,  8.0,  8.0,  0.00, 2.60, 0),
        "Tm3":     (0.00,  8.0,  8.0,  0.00, 2.40, 0),
        "Mi4":     (0.00, 12.0, 40.0,  0.00, 2.20, 0),
        "Mi9":     (0.16, 15.0, 45.0,  0.00, 2.20, 0),
        "Tm1":     (0.00,  8.0,  8.0,  0.00, 2.40, 0),
        "Tm2":     (0.00,  8.0,  8.0,  0.00, 2.40, 0),
        "Tm4":     (0.00,  8.0, 10.0,  0.00, 2.40, 0),
        "Tm9":     (0.00, 15.0, 50.0,  0.00, 2.60, 0),
        "CT1_ME":  (0.00,  3.5,  9.0,  0.00,  2.50, 0),  # local <3 um M10 bouton compartment (Meier & Borst 2019)
        "CT1_LO":  (0.00,  3.5,  9.0,  0.00,  2.60, 0),  # local <3 um Lo1 bouton compartment (Braun et al. 2023 delayed null veto)
        "TmY15":   (0.00,  6.0, 12.0, -0.25,  2.40, 1),  # medium-field (~65-col) GABAergic surround across ME, LO & LOP1-4
        # Second-order columnar & wide-field (>=65-partner) lobula surround interneurons
        "T2":      (0.00,  8.0, 10.0, -0.132, 2.35, 1),
        "T2a":     (0.00,  8.0, 10.0, -0.132, 2.35, 1),
        "TmY3":    (0.00,  8.0, 10.0, -0.132, 2.35, 1),
        "Y3":      (0.00,  8.0, 10.0, -0.118, 2.42, 1),
        "Tm2_out": (0.00,  6.0, 10.0, -0.23,  2.12, 1),  # looming-thresholded terminal of Tm2/Tm4 (Tm4 drives DNp11_left +198 syn)
        "Li_wf":   (0.00,  5.0,  8.0, -1.00,  7.00, 1),  # medium/wide-field (65..239-partner Li*/LMa*/LT*): V_th=0.143
        "Li_giant":(0.00,  4.0,  8.0, -0.75,  8.00, 1),  # giant whole-eye lobula Li22/Li26 (>=240 1st-order partners -> -2,690 syn on LC4): V_th=0.094
        # Two-compartment T4 & T5 (dendrite in ME/LO -> axon terminal in LOP) + LOP opponency
        "T4_dend": (0.00,  8.0,  6.0, -0.06,  2.80, 1),
        "T5_dend": (0.00,  8.0,  6.0, -0.12,  2.80, 1),
        "T4_term": (0.00,  6.0, 14.0, -0.070, 2.40, 0),  # linear terminal (dendrite already has quadratic threshold!)
        "T5_term": (0.00,  6.0, 14.0, -0.070, 2.40, 0),
        "LPi_loc": (0.00,  2.5,  5.0, -0.04,  2.48, 0),  # fast local ~20 deg LPi01..11 opponency (cancels simultaneous flashes)
        "LPi_wf":  (0.00,  5.0,  8.0, -0.76,  9.50, 1),  # 6 giant whole-eye LOP cells/eye (>=1000 T4/T5 partners): V_th=0.080
        "Y_lop":   (0.00,  5.0,  8.0, -0.62,  7.50, 1),
    }

    LPI_LOC_NAMES = [f"LPi{k:02d}" for k in range(1, 12)]
    LPI_WF_NAMES = [f"LPi{k:02d}" for k in range(12, 16)]
    LPI_NAMES = LPI_LOC_NAMES + LPI_WF_NAMES
    WF_SURR_PREFIXES = ("Li", "LMa", "LT", "Am1")
    WF_SURR_ALL = sorted({str(t) for t in T_rec if any(str(t).startswith(p) for p in WF_SURR_PREFIXES) and str(t) != "Li05"})
    DMPM_ALL = sorted({str(t) for t in T_rec if any(str(t).startswith(p) for p in ("Dm", "Pm"))})
    Y_LOP_NAMES = ["Y1", "Y11", "Y12"]

    all_e_rows, all_e_cols, all_e_vals = [], [], []
    all_i_rows, all_i_cols, all_i_vals = [], [], []
    lam_comp, lam_facet, lam_kind = [], [], []
    out_comp, out_brain_id, out_max_hz, out_facet, out_layer = [], [], [], [], []
    glow_comp, glow_brain_id = [], []
    e_leak_list, tau_m_list, tau_s_list, r_base_list, r_slope_list, r_pow2_list = [], [], [], [], [], []

    comp_offset = 0
    modeled_banc_ids = set()
    n_synth_couplings = 0
    for eye_idx, (sd, ct1_id) in enumerate([("left", 40025), ("right", 32708)]):
        facet_base = 0 if sd == "left" else 691
        rng = np.random.default_rng(1000 + seed * 37 + eye_idx * 101)

        # 1. Layer M10 & Lo1 3D EM column surfaces (100% subtype-blind!)
        t4_any = np.flatnonzero((T_rec == "T4") & (sides == sd) & (counts[1] >= 10))
        mi1_raw = np.flatnonzero((T_rec == "Mi1") & (sides == sd) & (counts[1] >= 10))
        sub_t4_mi1 = W_abs[t4_any][:, mi1_raw].T.astype(np.float64)
        w_sum = np.asarray(sub_t4_mi1.sum(1)).ravel()
        has_t4 = w_sum >= 3
        mi1_anc = mi1_raw[has_t4]
        mi1_m10_xyz = (sp.diags(1.0 / w_sum[has_t4]) @ sub_t4_mi1[has_t4]) @ centroids_um[1, t4_any]
        dnn0, _ = cKDTree(mi1_m10_xyz).query(mi1_m10_xyz, k=2)
        keep_m = dnn0[:, 1] <= 3.5 * np.median(dnn0[:, 1])
        mi1_anc = mi1_anc[keep_m]
        mi1_m10_xyz = mi1_m10_xyz[keep_m]
        tree_me = cKDTree(mi1_m10_xyz)

        tm2_anc = np.flatnonzero((T_rec == "Tm2") & (sides == sd) & (counts[2] >= 10))
        tm2_lo_xyz = centroids_um[2, tm2_anc]
        dnn1, _ = cKDTree(tm2_lo_xyz).query(tm2_lo_xyz, k=2)
        keep_l = dnn1[:, 1] <= 3.5 * np.median(dnn1[:, 1])
        tm2_anc = tm2_anc[keep_l]
        tm2_lo_xyz = tm2_lo_xyz[keep_l]
        tree_lo = cKDTree(tm2_lo_xyz)

        ct1_parts = {}
        for np_code, np_name, tree, n_cols in [(1, "ME", tree_me, len(mi1_anc)), (2, "LO", tree_lo, len(tm2_anc))]:
            m_in = (ct1_syn[:, 1] == ct1_id) & (ct1_syn[:, 5] == np_code)
            m_out = (ct1_syn[:, 0] == ct1_id) & (ct1_syn[:, 5] == np_code)
            in_r, out_r = ct1_syn[m_in], ct1_syn[m_out]
            if mode == "whole_ct1":
                W_in = sp.csr_matrix((np.ones(len(in_r), dtype=np.float32), (np.zeros(len(in_r), dtype=int), in_r[:, 0])), shape=(1, N))
                W_out = sp.csr_matrix((np.ones(len(out_r), dtype=np.float32), (out_r[:, 1], np.zeros(len(out_r), dtype=int))), shape=(N, 1))
                ct1_parts[np_name] = (W_in, W_out, 1)
            else:
                _, c_in = tree.query(in_r[:, 2:5] * SCALE_UM, k=1)
                _, c_out = tree.query(out_r[:, 2:5] * SCALE_UM, k=1)
                W_in = sp.csr_matrix((np.ones(len(in_r), dtype=np.float32), (c_in, in_r[:, 0])), shape=(n_cols, N))
                W_out = sp.csr_matrix((np.ones(len(out_r), dtype=np.float32), (out_r[:, 1], c_out)), shape=(N, n_cols))
                ct1_parts[np_name] = (W_in, W_out, n_cols)

        # 2. 3D M10 surface Isomap + M1/M2 layer-matched L1/L2/L3 column pairing
        dists_k, nbrs_k = tree_me.query(mi1_m10_xyz, k=7)
        G_3d = sp.csr_matrix(
            (dists_k[:, 1:].ravel(), (np.repeat(np.arange(len(mi1_anc)), 6), nbrs_k[:, 1:].ravel())),
            shape=(len(mi1_anc), len(mi1_anc)),
        )
        G_3d = G_3d.minimum(G_3d.T)
        D_geo = sp.csgraph.shortest_path(G_3d, directed=False)
        finite = np.isfinite(D_geo)
        if not finite.all():
            D_geo = np.where(finite, D_geo, np.nanmax(D_geo[finite]))
        n_a = len(mi1_anc)
        H_c = np.eye(n_a) - np.ones((n_a, n_a)) / n_a
        evals, evecs = np.linalg.eigh(-0.5 * (H_c @ (D_geo ** 2) @ H_c))
        xy_m10 = evecs[:, -2:] * np.sqrt(np.maximum(evals[-2:], 1e-9))

        pos_2d = np.full((N, 2), np.nan)
        pos_2d[mi1_anc] = xy_m10
        for wave_t, ref_t in [
            (["L1", "L5", "C2", "C3", "Tm3", "Mi4", "Mi9"], ["Mi1"]),
            (["L2", "L3"], ["L1", "C2", "C3", "L5", "Mi9"]),
        ]:
            refs = np.flatnonzero(np.isin(T_rec, ref_t) & (sides == sd) & ~np.isnan(pos_2d[:, 0]))
            tgts = np.flatnonzero(np.isin(T_rec, wave_t) & (sides == sd) & np.isnan(pos_2d[:, 0]))
            M_tr = W_abs[tgts][:, refs] + W_abs[refs][:, tgts].T
            for ki, tc in enumerate(tgts):
                row = M_tr[ki]
                if row.nnz > 0:
                    top3 = np.argsort(-row.data)[:3]
                    pos_2d[tc] = np.average(pos_2d[refs[row.indices[top3]]], 0, row.data[top3])

        l1_mapped = np.flatnonzero((T_rec == "L1") & (sides == sd) & ~np.isnan(pos_2d[:, 0]) & (counts[1] >= 5))
        tree_l1_m12 = cKDTree(centroids_um[1, l1_mapped])
        for lam_t in ["L1", "L2", "L3"]:
            unm = np.flatnonzero((T_rec == lam_t) & (sides == sd) & np.isnan(pos_2d[:, 0]) & (counts[1] >= 3))
            if len(unm):
                _, near_l1 = tree_l1_m12.query(centroids_um[1, unm], k=1)
                pos_2d[unm] = pos_2d[l1_mapped[near_l1]]
            chk = np.flatnonzero((T_rec == lam_t) & (sides == sd) & ~np.isnan(pos_2d[:, 0]) & (counts[1] >= 5))
            if len(chk) and lam_t != "L1":
                d_m12, near_l1 = tree_l1_m12.query(centroids_um[1, chk], k=1)
                close = d_m12 < 8.0
                pos_2d[chk[close]] = pos_2d[l1_mapped[near_l1[close]]]

        for wave_t, ref_t in [
            (["Tm1", "Tm2", "Tm4", "Tm9"], ["L2", "L3", "C2", "C3", "Mi9", "Mi4"]),
            (["T2", "T2a", "T3", "TmY3", "Y3", "TmY4", "TmY11", "TmY15", "TmY20", "TmY31", "Li05"], ["L1", "L2", "L3", "Mi1", "Tm1", "Tm2", "Tm3", "Tm4", "Tm9"]),
            (["T4", "T5"], ["Mi1", "Tm3", "Mi4", "Mi9", "Tm1", "Tm2", "Tm4", "Tm9"]),
            (LPI_NAMES + WF_SURR_ALL + Y_LOP_NAMES, ["T4", "T5", "T2", "T2a", "Tm2", "Tm3", "Tm4"]),
        ]:
            refs = np.flatnonzero(np.isin(T_rec, ref_t) & (sides == sd) & ~np.isnan(pos_2d[:, 0]))
            tgts = np.flatnonzero(np.isin(T_rec, wave_t) & (sides == sd) & np.isnan(pos_2d[:, 0]))
            if len(tgts) == 0 or len(refs) == 0:
                continue
            M_tr = W_abs[tgts][:, refs] + W_abs[refs][:, tgts].T
            for ki, tc in enumerate(tgts):
                row = M_tr[ki]
                if row.nnz > 0:
                    top3 = np.argsort(-row.data)[:3]
                    pos_2d[tc] = np.average(pos_2d[refs[row.indices[top3]]], 0, row.data[top3])

        rem_me = np.flatnonzero((sides == sd) & np.isnan(pos_2d[:, 0]) & (counts[1] >= 5))
        if len(rem_me):
            _, near_m = tree_me.query(centroids_um[1, rem_me], k=1)
            pos_2d[rem_me] = xy_m10[near_m]
        tm2_mapped = np.flatnonzero((T_rec == "Tm2") & (sides == sd) & ~np.isnan(pos_2d[:, 0]) & (counts[2] >= 5))
        tree_tm2_lo = cKDTree(centroids_um[2, tm2_mapped])
        rem_lo = np.flatnonzero((sides == sd) & np.isnan(pos_2d[:, 0]) & (counts[2] >= 5))
        if len(rem_lo):
            _, near_l = tree_tm2_lo.query(centroids_um[2, rem_lo], k=1)
            pos_2d[rem_lo] = pos_2d[tm2_mapped[near_l]]

        # Global 2D orientation strictly from external anatomical landmarks (3D physical dorsal + Dombrovski DNp04/DNp11 AP gradient)
        dnp04, dnp11 = np.flatnonzero(T_rec == "DNp04"), np.flatnonzero(T_rec == "DNp11")
        lplc2 = np.flatnonzero((T_rec == "LPLC2") & (sides == sd))
        lc4 = np.flatnonzero((T_rec == "LC4") & (sides == sd))
        all_col_mapped = np.flatnonzero((sides == sd) & ~np.isnan(pos_2d[:, 0]))

        def cell_rf_2d(targets):
            pts, keep = [], np.zeros(len(targets), dtype=bool)
            M_sub = W_abs[targets][:, all_col_mapped]
            for idx_t in range(len(targets)):
                row = M_sub[idx_t]
                if row.data.sum() > 0:
                    pts.append(np.average(pos_2d[all_col_mapped[row.indices]], 0, row.data))
                    keep[idx_t] = True
            return np.array(pts), keep

        p_lplc2, kl = cell_rf_2d(lplc2)
        p_lc4, kc = cell_rf_2d(lc4)
        vf_raw = np.average(p_lplc2, 0, np.asarray(W_abs[dnp04][:, lplc2[kl]].sum(0)).ravel() + 1e-3) - \
                 np.average(p_lc4, 0, np.asarray(W_abs[dnp11][:, lc4[kc]].sum(0)).ravel() + 1e-3)
        dorsal_3d = mi1_m10_xyz[:, 2] - 0.5 * mi1_m10_xyz[:, 1]
        vu, _, _, _ = np.linalg.lstsq(xy_m10 - xy_m10.mean(0), dorsal_3d - dorsal_3d.mean(), rcond=None)
        vu /= np.linalg.norm(vu)
        vf = vf_raw - (vf_raw @ vu) * vu
        vf /= np.linalg.norm(vf)

        mapped = np.flatnonzero((sides == sd) & ~np.isnan(pos_2d[:, 0]))
        sgn = 1.0 if sd == "left" else -1.0
        az_eq, el_eq = equalize_2d_spherical(sgn * (-(pos_2d[mapped] @ vf)), pos_2d[mapped] @ vu, sd)
        el_r, az_r = np.radians(el_eq), np.radians(az_eq)
        cdirs = np.stack([np.cos(el_r) * np.cos(az_r), np.cos(el_r) * np.sin(az_r), np.sin(el_r)], axis=1)
        fdirs, faz, fel = make_facet_dirs(sd)
        facets = np.full(N, -1, dtype=np.int32)
        facets[mapped] = np.argmax(cdirs @ fdirs.T, axis=1)

        def idx_of(ct, require_facet=True):
            m = (T_rec == ct) & (sides == sd)
            if require_facet:
                m &= (facets >= 0)
            arr = np.flatnonzero(m)
            if require_facet and len(arr) > 1:
                arr = arr[np.argsort(facets[arr], kind="stable")]
            return arr

        def idx_of_list(cts, require_facet=False):
            m = np.isin(T_rec, cts) & (sides == sd)
            if require_facet:
                m &= (facets >= 0)
            return np.flatnonzero(m)

        L1, L2, L3, L5 = idx_of("L1"), idx_of("L2"), idx_of("L3"), idx_of("L5")
        C2, C3 = idx_of("C2", False), idx_of("C3", False)
        Mi1, Tm3, Mi4, Mi9 = idx_of("Mi1"), idx_of("Tm3"), idx_of("Mi4"), idx_of("Mi9")
        Tm1, Tm2, Tm4, Tm9 = idx_of("Tm1"), idx_of("Tm2"), idx_of("Tm4"), idx_of("Tm9")
        TmY15 = idx_of("TmY15", False)
        T2, T2a, TmY3, Y3 = idx_of("T2"), idx_of("T2a"), idx_of("TmY3"), idx_of("Y3")
        TmY4, TmY11, TmY20, TmY31, Li05 = idx_of("TmY4"), idx_of("TmY11"), idx_of("TmY20"), idx_of("TmY31"), idx_of("Li05")
        wf_cand = idx_of_list(WF_SURR_ALL, False)
        dmpm_cand = idx_of_list(DMPM_ALL, False)
        col_first_order = np.concatenate([Mi1, L5, Tm1, Tm2, Tm3, Tm4])
        col_pool_for_wf = np.concatenate([T2, T2a, Tm2, Tm4, TmY3, Y3])
        wf_in_deg = np.diff(W_abs[wf_cand][:, col_first_order].tocsr().indptr) if len(wf_cand) else np.zeros(0, dtype=int)
        wf_inh_ok = np.asarray(W_inh[col_pool_for_wf][:, wf_cand].sum(0)).ravel() >= 20
        Li_giant = wf_cand[(wf_in_deg >= 240) & wf_inh_ok]
        Li_wf = wf_cand[(wf_in_deg >= 65) & (wf_in_deg < 240) & wf_inh_ok]
        LPi_loc = idx_of_list(LPI_LOC_NAMES, False)
        T4_cells = idx_of("T4", True)
        T5_cells = idx_of("T5", True)
        T45_all = np.concatenate([T4_cells, T5_cells])
        lpi_wf_cand = idx_of_list(LPI_WF_NAMES + ["Am1"], False)
        lpi_wf_deg = np.diff(W_abs[lpi_wf_cand][:, T45_all].tocsr().indptr) if len(lpi_wf_cand) else np.zeros(0, dtype=int)
        # Put ALL 6 true whole-eye (>=1000 T4/T5 partners) giant LOP inhibitors (LPi12..15 + Am1) into LPi_wf!
        LPi_wf = lpi_wf_cand[lpi_wf_deg >= 900]
        Li_wf = np.setdiff1d(Li_wf, LPi_wf)
        Li_giant = np.setdiff1d(Li_giant, LPi_wf)
        Y_lop = idx_of_list(Y_LOP_NAMES, False)
        non_loom_col = np.concatenate([TmY4, TmY11, TmY20, TmY31, Li05])

        W_in_me, W_out_me, n_c_me = ct1_parts["ME"]
        W_in_lo, W_out_lo, n_c_lo = ct1_parts["LO"]

        blocks = [
            ("L1", "L1", L1), ("L2", "L2", L2), ("L3", "L3", L3),
            ("Mi1", "Mi1", Mi1), ("L5", "L5", L5), ("Tm3", "Tm3", Tm3), ("Mi4", "Mi4", Mi4), ("Mi9", "Mi9", Mi9),
            ("Tm1", "Tm1", Tm1), ("Tm2", "Tm2", Tm2), ("Tm4", "Tm4", Tm4), ("Tm9", "Tm9", Tm9),
            ("CT1_ME", "CT1_ME", np.arange(n_c_me)), ("CT1_LO", "CT1_LO", np.arange(n_c_lo)),
            ("TmY15", "TmY15", TmY15),
            ("T2", "T2", T2), ("T2a", "T2a", T2a), ("TmY3", "TmY3", TmY3), ("Y3", "Y3", Y3),
            ("Tm2_term", "Tm2_out", Tm2), ("Tm4_term", "Tm2_out", Tm4),
            ("Li_wf", "Li_wf", Li_wf), ("Li_giant", "Li_giant", Li_giant),
            ("T4_dend", "T4_dend", T4_cells), ("T5_dend", "T5_dend", T5_cells),
            ("T4_term", "T4_term", T4_cells), ("T5_term", "T5_term", T5_cells),
            ("LPi_loc", "LPi_loc", LPi_loc), ("LPi_wf", "LPi_wf", LPi_wf), ("Y_lop", "Y_lop", Y_lop),
        ]
        sl = {}
        local_n = 0
        for bname, bio_key, arr in blocks:
            sl[bname] = (local_n, local_n + len(arr), arr, bio_key)
            local_n += len(arr)

        def norm_w(sub, gain, min_syn=2):
            if min_syn > 1 and sub.nnz > 0:
                sub = sub.copy()
                sub.data[sub.data < min_syn] = 0.0
                sub.eliminate_zeros()
            rs = np.asarray(sub.sum(1)).ravel()
            pos = rs[rs > 0]
            ref = float(np.median(pos)) if len(pos) else 1.0
            return (sub * np.float32(gain / max(ref, 1.0))).tocsr()

        def norm_per_cell(sub, gain, min_syn=2):
            if min_syn > 1 and sub.nnz > 0:
                sub = sub.copy()
                sub.data[sub.data < min_syn] = 0.0
                sub.eliminate_zeros()
            rs = np.asarray(sub.sum(1)).ravel()
            pos = rs[rs > 0]
            floor = float(np.percentile(pos, 25)) if len(pos) else 1.0
            scale = np.where(rs > 0, gain / np.maximum(rs, max(floor, 1.0)), 0.0).astype(np.float32)
            return (sp.diags(scale) @ sub).tocsr()

        def add_combined_Edge(dst_name, src_names, gain, is_exc, use_w_inh=False, per_cell=False, min_syn=2):
            da, db, d_ids, _ = sl[dst_name]
            if db <= da:
                return
            M_src = W_inh if use_w_inh else W_abs
            sub_cols, comp_cols = [], []
            for es in src_names:
                sa, sb, s_ids, _ = sl[es]
                if sb > sa:
                    m_es = M_src[d_ids][:, s_ids]
                    if rw:
                        m_es = m_es[:, rng.permutation(sb - sa)]
                    sub_cols.append(m_es)
                    comp_cols.append(np.arange(sa, sb, dtype=np.int32))
            if sub_cols:
                comb = sp.hstack(sub_cols, format="csr")
                M = (norm_per_cell(comb, gain, min_syn=min_syn) if per_cell else norm_w(comb, gain, min_syn=min_syn)).tocoo()
                all_c = np.concatenate(comp_cols)
                if M.nnz > 0:
                    (e_blks if is_exc else i_blks).append((M.row + da, all_c[M.col], M.data))

        def add_combined_exc(dst_name, src_names, gain, per_cell=False):
            add_combined_Edge(dst_name, src_names, gain, True, use_w_inh=False, per_cell=per_cell)

        e_blks, i_blks = [], []

        def add_edge(dst_name, src_name, gain, is_exc, custom_sub=None, rewire_src=False, min_syn=2):
            da, db, d_ids, _ = sl[dst_name]
            sa, sb, s_ids, _ = sl[src_name]
            if db == da or sb == sa:
                return
            sub = W_abs[d_ids][:, s_ids] if custom_sub is None else custom_sub
            if rewire_src:
                sub = sub[:, rng.permutation(sb - sa)]
            M = norm_w(sub, gain, min_syn=1 if custom_sub is not None else min_syn).tocoo()
            if M.nnz == 0:
                return
            (e_blks if is_exc else i_blks).append((M.row + da, M.col + sa, M.data))

        rw = (mode == "full_rewire")

        # 1. Early Lamina -> Medulla/Lobula ON & OFF motion pathway
        add_edge("Mi1", "L1",  1.55, False, rewire_src=rw)
        add_edge("L5",  "L1",  1.55, False, rewire_src=rw)
        add_edge("Tm3", "L1",  1.35, False, rewire_src=rw)
        add_edge("Tm3", "Mi1", 0.90, True,  rewire_src=rw)
        add_edge("Tm3", "L5",  0.50, True,  rewire_src=rw)
        add_edge("Mi4", "L5",  1.20, True,  rewire_src=rw)
        add_edge("Mi4", "Mi1", 0.80, True,  rewire_src=rw)
        add_edge("Mi9", "L3",  1.10, True,  rewire_src=rw)
        if mode != "mi9_ablate":
            add_edge("Mi9", "Mi4", 1.10, False, rewire_src=rw)

        add_edge("Tm1", "L2",  1.80, True,  rewire_src=rw)
        add_edge("Tm2", "L2",  1.80, True,  rewire_src=rw)
        add_edge("Tm4", "L2",  1.80, True,  rewire_src=rw)
        add_edge("Tm9", "L3",  1.35, True,  rewire_src=rw)
        add_edge("Tm9", "Mi4", 0.70, False, rewire_src=rw)

        # 2. Combined medium-field surround TmY15 (normalized once over all combined inputs, not 6x!)
        add_combined_exc("TmY15", ["Mi1", "Tm2", "Tm3", "Tm4", "T4_dend", "T5_dend"], 2.80, per_cell=True)

        # 3. Compartmentalized CT1_ME and CT1_LO (fast Tm1/Tm2 + sustained Tm9 onto CT1_LO, Braun et al. 2023)
        add_edge("CT1_ME", "Mi1",     1.50, True, custom_sub=W_in_me[:, Mi1],      rewire_src=rw)
        add_edge("CT1_ME", "Tm3",     0.60, True, custom_sub=W_in_me[:, Tm3],      rewire_src=rw)
        add_edge("CT1_ME", "T4_dend", 0.60, True, custom_sub=W_in_me[:, T4_cells], rewire_src=rw)

        add_edge("CT1_LO", "Tm9",     1.45, True, custom_sub=W_in_lo[:, Tm9],      rewire_src=rw)
        add_edge("CT1_LO", "Tm1",     1.45, True, custom_sub=W_in_lo[:, Tm1],      rewire_src=rw)
        add_edge("CT1_LO", "Tm2",     0.70, True, custom_sub=W_in_lo[:, Tm2],      rewire_src=rw)
        add_edge("CT1_LO", "T5_dend", 0.50, True, custom_sub=W_in_lo[:, T5_cells], rewire_src=rw)

        # 4. T4 & T5 Dendrites (subtype-blind!)
        add_edge("T4_dend", "Mi1",   1.40, True,  rewire_src=rw)
        add_edge("T4_dend", "Tm3",   0.65, True,  rewire_src=rw)
        if mode != "mi9_ablate":
            add_edge("T4_dend", "Mi9", 2.20, False, rewire_src=rw)
        add_edge("T4_dend", "Mi4",   2.40, False, rewire_src=rw)
        add_edge("T4_dend", "TmY15", 0.55, False, rewire_src=rw)

        add_edge("T5_dend", "Tm2",   0.85, True,  rewire_src=rw)
        add_edge("T5_dend", "Tm1",   0.75, True,  rewire_src=rw)
        add_edge("T5_dend", "Tm4",   0.45, True,  rewire_src=rw)
        add_edge("T5_dend", "Tm9",   0.85, True,  rewire_src=rw)
        add_edge("T5_dend", "TmY15", 0.55, False, rewire_src=rw)

        if mode != "ct1_ablate":
            out_me = W_out_me[T4_cells, :]
            out_lo = W_out_lo[T5_cells, :]
            if mode in ("ct1_shuf", "full_rewire"):
                out_me = out_me[:, rng.permutation(n_c_me)]
                out_lo = out_lo[:, rng.permutation(n_c_lo)]
            add_edge("T4_dend", "CT1_ME", 2.20, False, custom_sub=out_me)
            add_edge("T5_dend", "CT1_LO", 4.20, False, custom_sub=out_lo)

        # 5. Dendrite -> Terminal axial coupling + Lobula Plate LPi / Y_lop opponency (Ammer et al. 2023; Klapoetke et al. 2017)
        n_t4 = len(T4_cells)
        n_t5 = len(T5_cells)
        e_blks.append((np.arange(n_t4) + sl["T4_term"][0], np.arange(n_t4) + sl["T4_dend"][0], np.full(n_t4, 2.85, dtype=np.float32)))
        e_blks.append((np.arange(n_t5) + sl["T5_term"][0], np.arange(n_t5) + sl["T5_dend"][0], np.full(n_t5, 2.85, dtype=np.float32)))

        add_combined_exc("LPi_loc", ["T4_term", "T5_term"], 3.20, per_cell=False)
        add_edge("LPi_loc", "LPi_loc", 0.45, False, rewire_src=rw)
        add_combined_exc("LPi_wf",  ["T4_term", "T5_term"], 6.20, per_cell=True)
        add_combined_exc("Y_lop",   ["T4_term", "T5_term"], 4.80, per_cell=True)

        add_edge("T4_term", "LPi_loc", 2.35, False, rewire_src=rw)
        add_edge("T5_term", "LPi_loc", 2.35, False, rewire_src=rw)
        add_edge("T4_term", "LPi_wf",  6.80, False, custom_sub=W_inh[T4_cells][:, LPi_wf], rewire_src=rw)
        add_edge("T5_term", "LPi_wf",  6.80, False, custom_sub=W_inh[T5_cells][:, LPi_wf], rewire_src=rw)
        add_edge("T4_term", "Y_lop",   1.80, False, rewire_src=rw)
        add_edge("T5_term", "Y_lop",   1.80, False, rewire_src=rw)
        add_edge("T4_term", "TmY15",   0.55, False, custom_sub=W_abs[T4_cells][:, TmY15],  rewire_src=rw)
        add_edge("T5_term", "TmY15",   0.55, False, custom_sub=W_abs[T5_cells][:, TmY15],  rewire_src=rw)

        # 6. Second-order columnar channels + wide-field (>=65-partner Li*/LMa*/LT*) + giant Am1 (in LPi_wf) surround
        n_tm2, n_tm4 = len(Tm2), len(Tm4)
        e_blks.append((np.arange(n_tm2) + sl["Tm2_term"][0], np.arange(n_tm2) + sl["Tm2"][0], np.full(n_tm2, 2.00, dtype=np.float32)))
        e_blks.append((np.arange(n_tm4) + sl["Tm4_term"][0], np.arange(n_tm4) + sl["Tm4"][0], np.full(n_tm4, 1.85, dtype=np.float32)))
        add_combined_Edge("Tm2_term", ["Li_wf", "Li_giant"], 6.60, False, use_w_inh=True, min_syn=1)
        add_combined_Edge("Tm4_term", ["Li_wf", "Li_giant"], 6.60, False, use_w_inh=True, min_syn=1)
        add_edge("Tm2_term", "LPi_wf",   4.50, False, custom_sub=W_inh[Tm2][:, LPi_wf],   rewire_src=rw)
        add_edge("Tm4_term", "LPi_wf",   4.50, False, custom_sub=W_inh[Tm4][:, LPi_wf],   rewire_src=rw)

        col_exc_Names = ["L5", "Mi1", "Tm1", "Tm2", "Tm3", "Tm4", "T4_term", "T5_term"]
        for col_dst in ["T2", "T2a", "TmY3", "Y3"]:
            add_combined_exc(col_dst, col_exc_Names, 3.05, per_cell=False)
            add_edge(col_dst, "Mi4",      0.68, False, rewire_src=rw)
            add_combined_Edge(col_dst, ["Li_wf", "Li_giant"], 6.25, False, use_w_inh=True, min_syn=1)
            add_edge(col_dst, "LPi_wf",   4.50, False, custom_sub=W_inh[sl[col_dst][2]][:, LPi_wf],   rewire_src=rw)

        add_combined_exc("Li_wf",    ["T4_dend", "T5_dend", "T2", "T2a", "TmY3"], 5.80, per_cell=True)
        add_combined_exc("Li_giant", ["Mi1", "L5", "Tm3", "T4_dend", "T5_dend", "T2", "T2a", "TmY3"], 6.60, per_cell=True)

        def pack_local(blks):
            if not blks:
                return sp.csr_matrix((local_n, local_n), dtype=np.float32)
            rr = np.concatenate([b[0] for b in blks])
            cc = np.concatenate([b[1] for b in blks])
            dd = np.concatenate([b[2] for b in blks]).astype(np.float32)
            return sp.csr_matrix((dd, (rr, cc)), shape=(local_n, local_n))

        W_E_loc = pack_local(e_blks)
        W_I_loc = pack_local(i_blks)

        # 7. Analytic gray-adapted homeostatic resting leak `e_leak` (identical procedure across all variants!)
        el_loc = np.zeros(local_n, dtype=np.float32)
        tm_loc = np.zeros(local_n, dtype=np.float32)
        ts_loc = np.zeros(local_n, dtype=np.float32)
        rb_loc = np.zeros(local_n, dtype=np.float32)
        rs_loc = np.zeros(local_n, dtype=np.float32)
        pw_loc = np.zeros(local_n, dtype=np.uint8)
        for bname, (a, b, _, bio_key) in sl.items():
            _, tm_, ts_, rb_, rs_, pw_ = CLASS_BIO[bio_key]
            tm_loc[a:b] = tm_
            ts_loc[a:b] = ts_
            rb_loc[a:b] = rb_
            rs_loc[a:b] = rs_
            pw_loc[a:b] = pw_

        lam12_loc = np.concatenate([np.arange(*sl["L1"][:2]), np.arange(*sl["L2"][:2])])
        lam3_loc = np.arange(*sl["L3"][:2])
        el_loc[lam12_loc] = -G_PHOTO_0 * E_INH
        el_loc[lam3_loc] = -G_PHOTO_0 * E_INH

        q_lam = np.zeros(local_n, dtype=np.float32)
        q_lam[sl["L1"][0]:sl["L1"][1]] = 0.45
        q_lam[sl["L3"][0]:sl["L3"][1]] = 0.30
        ge_0 = W_E_loc @ q_lam
        gi_0 = W_I_loc @ q_lam
        for bname in ["Mi1", "L5", "Tm3", "Tm9"]:
            a, b = sl[bname][:2]
            el_loc[a:b] = -ge_0[a:b] * E_EXC - gi_0[a:b] * E_INH
        a9, b9 = sl["Mi9"][:2]
        vr9 = np.float32(CLASS_BIO["Mi9"][0])
        has_l3 = ge_0[a9:b9] > 1e-5
        el_loc[a9:b9] = np.where(has_l3, vr9 * (1.0 + ge_0[a9:b9] + gi_0[a9:b9]) - ge_0[a9:b9] * E_EXC - gi_0[a9:b9] * E_INH, 0.0)

        # Verify stationary high-contrast silence (half eye 0.05 dark, half eye 0.95 bright, 250 steps = 0.5 s stationary!)
        lum_hc = np.where(np.arange(691) < 345, 0.05, 0.95).astype(np.float32)
        c_ph_0 = np.zeros(691, dtype=np.float32)
        ml_hc = float(lum_hc.mean())
        sust_hc = (lum_hc - ml_hc) / (ml_hc + float(ADAPT_FLOOR))
        gp12_hc = np.full(691, float(G_PHOTO_0), dtype=np.float32)
        gp3_hc = np.clip(float(G_PHOTO_0) + float(GAIN_3) * float(SUST_FRAC_3) * sust_hc, 0.0, 5.0).astype(np.float32)
        v_chk = el_loc.copy()
        q_chk = np.zeros(local_n, dtype=np.float32)
        itm_chk = 1.0 / tm_loc
        as_chk = 1.0 - np.exp(-2.0 / ts_loc)
        fac_12_loc = np.concatenate([facets[L1], facets[L2]])
        fac_3_loc = facets[L3]
        for _ in range(250):
            ge_c = W_E_loc @ q_chk
            gi_c = W_I_loc @ q_chk
            gi_c[lam12_loc] += gp12_hc[fac_12_loc]
            gi_c[lam3_loc] += gp3_hc[fac_3_loc]
            gt_c = 1.0 + ge_c + gi_c
            vi_c = (el_loc + ge_c * E_EXC + gi_c * E_INH) / gt_c
            v_chk = vi_c + (v_chk - vi_c) * np.exp(-2.0 * gt_c * itm_chk)
            rr_c = np.clip(rb_loc + rs_loc * v_chk, 0.0, 1.0)
            r_c = np.where(pw_loc != 0, rr_c * rr_c, rr_c)
            q_chk += as_chk * (r_c - q_chk)
        max_t4_hc = float(q_chk[sl["T4_term"][0]:sl["T4_term"][1]].max())
        max_t5_hc = float(q_chk[sl["T5_term"][0]:sl["T5_term"][1]].max())
        print(f"  [{sd.upper()}] local_n={local_n} | Static high-contrast (0.05 vs 0.95) max leak: T4_term={max_t4_hc:.6f}, T5_term={max_t5_hc:.6f}")
        assert max_t4_hc < 1e-6 and max_t5_hc < 1e-6, f"Non-zero static high-contrast leak: T4={max_t4_hc}, T5={max_t5_hc}"

        # Subtype-blind 4-cardinal-direction moving-bar probe for `out_layer` display orientation marks
        # (0 = front-to-back 0 deg, 1 = back-to-front 180 deg, 2 = upward 90 deg, 3 = downward 270 deg; 8 = unoriented)
        card_ths = np.radians(np.array([0.0, 180.0, 90.0, 270.0], dtype=np.float32))[None, None, :]
        u_f = (sgn * faz - 72.0).astype(np.float32)
        v_f = fel.astype(np.float32)
        t_bar = (np.arange(380, dtype=np.float32) * 0.002)[:, None, None]
        pos_bar = -85.0 + 225.0 * t_bar
        proj_bar = u_f[None, :, None] * np.cos(card_ths) + v_f[None, :, None] * np.sin(card_ths)
        bar_env = np.exp(-0.5 * ((proj_bar - pos_bar) / 5.0) ** 2)
        cm_loc = (np.maximum(tm_loc, 0.5) / 2.0).astype(np.float32)[:, None]
        af_p = np.float32(1.0 - np.exp(-2.0 / float(TAU_FAST)))
        aa_p = np.float32(1.0 - np.exp(-2.0 / float(TAU_ADAPT)))

        def probe_cardinal(pol, comp_slice):
            mov = np.clip(0.5 + 0.48 * pol * bar_env, 0.02, 1.0).astype(np.float32)
            fl = np.full((691, 4), 0.5, dtype=np.float32)
            sl_p = np.full((691, 4), 0.5, dtype=np.float32)
            vp = np.zeros((local_n, 4), dtype=np.float32)
            qp = np.maximum(rb_loc, 0.0)[:, None].repeat(4, axis=1).astype(np.float32)
            for _ in range(30):
                ge_p = W_E_loc @ qp
                gi_p = W_I_loc @ qp
                gi_p[lam12_loc] += G_PHOTO_0
                gi_p[lam3_loc] += G_PHOTO_0
                vp = (cm_loc * vp + el_loc[:, None] + ge_p * E_EXC + gi_p * E_INH) / (cm_loc + 1.0 + ge_p + gi_p)
                rr_p = np.clip(rb_loc[:, None] + rs_loc[:, None] * vp, 0.0, 1.0)
                r_p = np.where(pw_loc[:, None] != 0, rr_p * rr_p, rr_p)
                qp += as_chk[:, None] * (r_p - qp)
            acc = np.zeros((comp_slice[1] - comp_slice[0], 4), dtype=np.float32)
            for st in range(mov.shape[0]):
                lum_s = mov[st]
                fl += af_p * (lum_s - fl)
                sl_p += aa_p * (lum_s - sl_p)
                c_raw = (fl - sl_p) / (sl_p + ADAPT_FLOOR)
                c_glob = (fl.mean(axis=0, keepdims=True) - sl_p.mean(axis=0, keepdims=True)) / (sl_p.mean(axis=0, keepdims=True) + ADAPT_FLOOR)
                same = (c_raw * c_glob) > 0.0
                c_disc = np.where(c_raw > 0.0, np.maximum(c_raw - np.float32(0.97) * c_glob, 0.0), np.minimum(c_raw - np.float32(0.97) * c_glob, 0.0))
                c_s = np.where(same, c_disc, c_raw)
                gp12 = np.clip(G_PHOTO_0 + GAIN_12 * c_s, 0.0, 5.0)
                gp3 = np.clip(G_PHOTO_0 + GAIN_3 * c_s, 0.0, 5.0)
                ge_p = W_E_loc @ qp
                gi_p = W_I_loc @ qp
                gi_p[lam12_loc] += gp12[fac_12_loc]
                gi_p[lam3_loc] += gp3[fac_3_loc]
                vp = (cm_loc * vp + el_loc[:, None] + ge_p * E_EXC + gi_p * E_INH) / (cm_loc + 1.0 + ge_p + gi_p)
                rr_p = np.clip(rb_loc[:, None] + rs_loc[:, None] * vp, 0.0, 1.0)
                r_p = np.where(pw_loc[:, None] != 0, rr_p * rr_p, rr_p)
                qp += as_chk[:, None] * (r_p - qp)
                acc += qp[comp_slice[0]:comp_slice[1]]
            pref = np.argmax(acc, axis=1)
            opp = np.array([1, 0, 3, 2])[pref]
            r_max = acc[np.arange(len(pref)), pref]
            r_null = acc[np.arange(len(pref)), opp]
            dsi = (r_max - r_null) / (r_max + r_null + 1e-6)
            return pref.astype(np.uint8), (r_max > 1e-3) & (dsi >= 0.15)

        t4_pref, t4_sel = probe_cardinal(+1.0, sl["T4_dend"][:2])
        t5_pref, t5_sel = probe_cardinal(-1.0, sl["T5_dend"][:2])
        # out_layer codes: 0..3 = oriented T4, 4..7 = oriented T5, 8 = unoriented T4, 9 = unoriented T5, 10 = other classes
        T4_layers = np.where(t4_sel, t4_pref, 8).astype(np.uint8)
        T5_layers = np.where(t5_sel, 4 + t5_pref, 9).astype(np.uint8)

        # Append edges with global compartment offset
        coo_e = W_E_loc.tocoo()
        all_e_rows.append(coo_e.row + comp_offset)
        all_e_cols.append(coo_e.col + comp_offset)
        all_e_vals.append(coo_e.data)

        coo_i = W_I_loc.tocoo()
        all_i_rows.append(coo_i.row + comp_offset)
        all_i_cols.append(coo_i.col + comp_offset)
        all_i_vals.append(coo_i.data)

        # Lamina photoreceptor inputs
        for bname, kind in [("L1", 0), ("L2", 0), ("L3", 1)]:
            a, b, bids, _ = sl[bname]
            lam_comp.append(np.arange(a, b, dtype=np.uint32) + comp_offset)
            lam_facet.append((facets[bids] + facet_base).astype(np.uint16))
            lam_kind.append(np.full(b - a, kind, dtype=np.uint8))

        # Graded -> Spiking Brain outputs (`interface_shuf` permutes BANC target IDs strictly within each class & measured bin, 100% subtype-blind!)
        def add_outputs(bname, max_hz, layers_arr=None):
            a, b, bids, _ = sl[bname]
            if b == a:
                return
            lay_arr = layers_arr if layers_arr is not None else np.full(b - a, 10, dtype=np.uint8)
            bids_out = bids.copy()
            if mode == "interface_shuf":
                for ul in np.unique(lay_arr):
                    m_u = np.flatnonzero(lay_arr == ul)
                    if len(m_u) > 1:
                        bids_out[m_u] = bids_out[m_u[rng.permutation(len(m_u))]]
            f_arr = np.where(facets[bids] >= 0, facets[bids], 0) + facet_base
            out_comp.append(np.arange(a, b, dtype=np.uint32) + comp_offset)
            out_brain_id.append(bids_out.astype(np.uint32))
            out_max_hz.append(np.full(b - a, max_hz, dtype=np.float32))
            out_facet.append(f_arr.astype(np.uint16))
            out_layer.append(lay_arr)

        add_outputs("T4_term", 408.0, T4_layers)
        add_outputs("T5_term", 408.0, T5_layers)
        for col_out, hz in [
            ("Tm2_term", 72.0), ("Tm4_term", 96.0),
            ("T2", 180.0), ("T2a", 162.0), ("TmY3", 170.0), ("Y3", 188.0),
            ("LPi_loc", 105.0), ("LPi_wf", 235.0), ("Y_lop", 165.0), ("Li_wf", 198.0), ("Li_giant", 430.0),
        ]:
            add_outputs(col_out, hz)

        # Register ALL graded-owned BANC neuron IDs (including LPi, Li_wf, Li_giant, Y3, L1..Mi9, Tm1..Tm4, C2, C3, Y_lop, giant CT1,
        # non-looming TmY4/11/20/31/Li05, local Li/Dm/Pm, and dead-end untyped LA/ME/LO/LOP intrinsic fragments!)
        for bname in ["L1", "L2", "L3", "Mi1", "L5", "Tm1", "Tm2", "Tm3", "Tm4", "Mi4", "Mi9", "Tm9", "TmY15", "LPi_loc", "LPi_wf", "Li_wf", "Li_giant", "Y3", "Y_lop"]:
            a, b, bids, _ = sl[bname]
            if b > a:
                glow_comp.append(np.arange(a, b, dtype=np.uint32) + comp_offset)
                glow_brain_id.append(bids.astype(np.uint32))
        vpn_ids = np.flatnonzero(np.isin(T_rec, ["LPLC2", "LC4", "LPLC1", "LPLC4", "DNp11", "DNp04", "DNp03", "DNp01"]))
        to_vpn = np.asarray(W_abs[vpn_ids, :].sum(0)).ravel()
        tot_out_syn = np.asarray(W_abs.sum(0)).ravel()
        opt_syn = counts[0] + counts[1] + counts[2] + counts[3]
        untyped_dead_oli = np.flatnonzero((T_rec == "") & (sides == sd) & (opt_syn >= 5) & (opt_syn >= 0.85 * tot_out_syn) & (to_vpn == 0))
        raw_extra = np.concatenate([C2, C3, non_loom_col, wf_cand, lpi_wf_cand, dmpm_cand, untyped_dead_oli])
        # Exclude unmodeled optic-lobe intrinsic interneurons AND the 502 unmodeled LT*/Li* visual_projection (466)
        # and visual_centrifugal (36) cells from the uniform-weight LIF loop: without their local <65-partner Li*
        # lobula inhibitors, leaving unmodeled LT* active in LIF makes sideways 55/120 deg/s hands fire GF in 16/16 runs.
        extra_owned = np.concatenate([raw_extra, np.array([ct1_id], dtype=np.int64)])
        glow_comp.append(np.full(len(extra_owned), sl["CT1_LO"][0] + comp_offset, dtype=np.uint32))
        glow_brain_id.append(extra_owned.astype(np.uint32))

        modeled_banc_ids.add(int(ct1_id))
        for bname, (a, b, bids, _) in sl.items():
            if bname not in ("CT1_ME", "CT1_LO") and b > a:
                modeled_banc_ids.update(int(x) for x in bids)
        n_synth_couplings += int(n_t4 + n_t5 + n_tm2 + n_tm4)

        e_leak_list.append(el_loc)
        tau_m_list.append(tm_loc)
        tau_s_list.append(ts_loc)
        r_base_list.append(rb_loc)
        r_slope_list.append(rs_loc)
        r_pow2_list.append(pw_loc)
        comp_offset += local_n

    n_comp = comp_offset
    W_E_all = sp.csc_matrix(
        (np.concatenate(all_e_vals), (np.concatenate(all_e_rows), np.concatenate(all_e_cols))),
        shape=(n_comp, n_comp), dtype=np.float32,
    )
    W_I_all = sp.csc_matrix(
        (np.concatenate(all_i_vals), (np.concatenate(all_i_rows), np.concatenate(all_i_cols))),
        shape=(n_comp, n_comp), dtype=np.float32,
    )
    W_E_all.sort_indices()
    W_I_all.sort_indices()

    lam_comp_a = np.concatenate(lam_comp)
    lam_facet_a = np.concatenate(lam_facet)
    lam_kind_a = np.concatenate(lam_kind)

    out_comp_a = np.concatenate(out_comp)
    out_bid_a = np.concatenate(out_brain_id)
    out_hz_a = np.concatenate(out_max_hz)
    out_fac_a = np.concatenate(out_facet)
    out_lay_a = np.concatenate(out_layer)

    glow_comp_a = np.concatenate(glow_comp)
    glow_bid_a = np.concatenate(glow_brain_id)

    n_exc = int(W_E_all.nnz)
    n_inh = int(W_I_all.nnz)
    n_lam = int(len(lam_comp_a))
    n_out = int(len(out_comp_a))
    n_glow = int(len(glow_comp_a))

    buf = bytearray()
    buf.extend(struct.pack("<7I", MAGIC_RET1, n_comp, n_exc, n_inh, n_lam, n_out, n_glow))
    buf.extend(struct.pack("<9f", TAU_FAST, TAU_ADAPT, ADAPT_FLOOR, GAIN_12, GAIN_3, SUST_FRAC_3, G_PHOTO_0, E_EXC, E_INH))

    buf.extend(W_E_all.indptr.astype("<u4").tobytes())
    buf.extend(W_E_all.indices.astype("<u4").tobytes())
    buf.extend(W_E_all.data.astype("<f4").tobytes())

    buf.extend(W_I_all.indptr.astype("<u4").tobytes())
    buf.extend(W_I_all.indices.astype("<u4").tobytes())
    buf.extend(W_I_all.data.astype("<f4").tobytes())

    buf.extend(lam_comp_a.astype("<u4").tobytes())
    buf.extend(lam_facet_a.astype("<u2").tobytes()); pad4(buf)
    buf.extend(lam_kind_a.astype("<u1").tobytes()); pad4(buf)

    buf.extend(out_comp_a.astype("<u4").tobytes())
    buf.extend(out_bid_a.astype("<u4").tobytes())
    buf.extend(out_hz_a.astype("<f4").tobytes())
    buf.extend(out_fac_a.astype("<u2").tobytes()); pad4(buf)
    buf.extend(out_lay_a.astype("<u1").tobytes()); pad4(buf)

    buf.extend(glow_comp_a.astype("<u4").tobytes())
    buf.extend(glow_bid_a.astype("<u4").tobytes())

    buf.extend(np.concatenate(e_leak_list).astype("<f4").tobytes())
    buf.extend(np.concatenate(tau_m_list).astype("<f4").tobytes())
    buf.extend(np.concatenate(tau_s_list).astype("<f4").tobytes())
    buf.extend(np.concatenate(r_base_list).astype("<f4").tobytes())
    buf.extend(np.concatenate(r_slope_list).astype("<f4").tobytes())
    buf.extend(np.concatenate(r_pow2_list).astype("<u1").tobytes()); pad4(buf)

    all_owned_ids = set(out_bid_a.tolist()) | set(glow_bid_a.tolist())
    unique_owned = len(all_owned_ids)
    n_modeled_cells = len(modeled_banc_ids)
    excl_ids = np.array(sorted(all_owned_ids - modeled_banc_ids), dtype=np.int64)
    n_excl_extra = len(excl_ids)
    n_excl_intr = int(np.sum(super_cls[excl_ids] == "optic_lobe_intrinsic"))
    n_excl_uncl = int(np.sum(super_cls[excl_ids] == ""))
    n_excl_proj = int(np.sum(super_cls[excl_ids] == "visual_projection"))
    n_excl_cent = int(np.sum(super_cls[excl_ids] == "visual_centrifugal"))
    n_chem_edges = n_exc + n_inh - n_synth_couplings
    print(f"Built RET1 (mode={mode}, seed={seed}) in {time.time()-t0:.1f}s: "
          f"n_comp={n_comp:,}, n_exc={n_exc:,}, n_inh={n_inh:,} "
          f"(banc_chem={n_chem_edges:,} + internal_couplings={n_synth_couplings:,}), "
          f"n_lam={n_lam:,}, n_out={n_out:,}, modeled_banc_cells={n_modeled_cells:,}, "
          f"silenced_extra={n_excl_extra:,} (optic_lobe_intrinsic={n_excl_intr:,}, unclassified={n_excl_uncl:,}, "
          f"visual_projection={n_excl_proj:,}, visual_centrifugal={n_excl_cent:,}; "
          f"total_graded_owned={unique_owned:,}), raw={len(buf)/1e6:.2f} MB")
    return bytes(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="model/retina.gz")
    ap.add_argument("--geom", default=DEFAULT_GEOM)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--edges", default=DEFAULT_EDGES)
    ap.add_argument("--mode", default="anatomical", choices=["anatomical", "whole_ct1", "ct1_shuf", "ct1_ablate", "mi9_ablate", "full_rewire", "interface_shuf"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    raw = build_retina_bytes(args.geom, args.cache, args.edges, args.mode, args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=9, mtime=0) as f:
            f.write(raw)
    gz_mb = os.path.getsize(args.out) / 1e6
    print(f"Wrote {args.out} ({gz_mb:.2f} MB gzipped)")


if __name__ == "__main__":
    main()

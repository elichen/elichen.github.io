"""BANC optic-lobe retinotopy -> compact base64 neuron-to-facet table in eye.js.

    python tools/export_eye.py <banc_neurons.parquet> <banc_888_meta.feather> <banc.gz> <eye.js>

Recovers columnar optic-lobe cell types (using BANC's fafb_alignment_cell_type and fafb_cell_type where
BANC's primary cell_type is blank on the left optic lobe, plus untyped optic-lobe cells with >= 3 excitatory
synapses onto looming VPNs and low wide-field LT/Li projection), computes the 2D normalized graph Laplacian
on each eye's columnar graph, orients anterior and dorsal axes from LPLC2's outward T4/T5 cruciform arbors
(Klapoetke et al. 2017), rank-equalizes onto the 691-facet golden-spiral eye grid in eye.js, and writes the
varint-packed base64 MAP constant into eye.js.
"""
import base64
import gzip
import re
import struct
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.stats import rankdata

parquet_path, meta_path, conn_path, out_js = sys.argv[1:5]

if conn_path.endswith(".npz"):
    z = np.load(conn_path)
    pre_all, post_all, w_int = z["pre"], z["post"], z["w"]
    N = int(max(pre_all.max(), post_all.max()) + 1)
else:
    raw = gzip.open(conn_path, "rb").read()
    assert raw[:4] == b"FLY2"
    N, E = struct.unpack_from("<II", raw, 4)
    offsets = np.frombuffer(raw, dtype="<u4", count=N + 1, offset=12)
    pre_all = np.repeat(np.arange(N, dtype=np.int32), np.diff(offsets))
    arr = np.frombuffer(raw, dtype=np.uint8, offset=12 + 4 * (N + 1))
    ends = np.flatnonzero((arr & 0x80) == 0)
    assert len(ends) == 2 * E
    starts = np.concatenate([[0], ends[:-1] + 1])
    lens = ends - starts + 1
    vals = np.zeros(2 * E, dtype=np.uint64)
    for k in range(int(lens.max())):
        m = lens > k
        vals[m] |= (arr[starts[m] + k].astype(np.uint64) & np.uint64(0x7F)) << np.uint64(7 * k)
    delta = vals[:E].astype(np.int64)
    # Within each non-empty presynaptic row, first entry is absolute and rest are deltas
    first = offsets[:-1][np.diff(offsets) > 0]
    row_id = pre_all
    # Vectorized segmented cumsum
    cs = np.cumsum(delta)
    base_idx = offsets[pre_all]
    post_all = (cs - cs[base_idx] + delta[base_idx]).astype(np.int32)
    zz = vals[E:]
    w_int = ((zz >> np.uint64(1)).astype(np.int64) ^ -(zz & np.uint64(1)).astype(np.int64)).astype(np.int32)

tab = pd.read_pickle(parquet_path) if parquet_path.endswith(".pkl") else pd.read_parquet(parquet_path)
N = len(tab)
W_abs = sp.csr_matrix((np.abs(w_int).astype(np.float64), (post_all, pre_all)), shape=(N, N))
W_pos = sp.csr_matrix((np.maximum(w_int, 0).astype(np.float64), (post_all, pre_all)), shape=(N, N))
sides = tab["side"].replace("nan", "").fillna("").astype(str).to_numpy()
supers = tab["super_class"].replace("nan", "").fillna("").astype(str).to_numpy()
t_raw = tab["cell_type"].replace("nan", "").fillna("").astype(str).to_numpy()

fm = (
    pd.read_feather(meta_path, columns=["banc_888_id", "fafb_alignment_cell_type", "fafb_cell_type"])
    .drop_duplicates("banc_888_id")
    .set_index("banc_888_id")
    .reindex(tab["banc_888_id"])
    .reset_index()
)
fa = fm["fafb_alignment_cell_type"].fillna("").astype(str).to_numpy()
fc = fm["fafb_cell_type"].fillna("").astype(str).str.replace("^auto:", "", regex=True).to_numpy()
T = np.where(t_raw != "", t_raw, np.where(fa != "", fa, fc)).astype(object)

COLUMNAR_TYPES = [
    "L1", "L2", "L3", "L4", "L5",
    "Mi1", "Mi4", "Mi9",
    "Tm1", "Tm2", "Tm3", "Tm4", "Tm9", "Tm20", "Tm21", "Tm27",
    "TmY3", "TmY4", "TmY10", "TmY11", "TmY20", "TmY31", "Y3", "Li05",
    "T2", "T2a", "T3",
    "T4a", "T4b", "T4c", "T4d",
    "T5a", "T5b", "T5c", "T5d",
]
T45_CHANNELS = ["T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d"]
COL_TYPES = ["T2", "Tm2", "Tm4", "TmY3", "TmY4", "TmY11", "TmY20", "TmY31", "Li05"]

vpn_all = np.flatnonzero(np.isin(T, ["LPLC2", "LC4", "LPLC1", "LPLC4"]))
to_vpn_pos = np.asarray(W_pos[vpn_all, :].sum(0)).ravel()
untyped_oli = (T == "") & np.isin(supers, ["", "optic_lobe_intrinsic"]) & (to_vpn_pos >= 3)
vpn_L = np.flatnonzero(np.isin(T, ["LPLC2", "LC4", "LPLC1", "LPLC4"]) & (sides == "left"))
vpn_R = np.flatnonzero(np.isin(T, ["LPLC2", "LC4", "LPLC1", "LPLC4"]) & (sides == "right"))
to_L = np.asarray(W_pos[vpn_L, :].sum(0)).ravel()
to_R = np.asarray(W_pos[vpn_R, :].sum(0)).ravel()
sides = np.where((sides == "") & untyped_oli, np.where(to_L >= to_R, "left", "right"), sides)


def make_facet_dirs(side, n_sphere=1450):
    golden = (1 + 5 ** 0.5) / 2
    i = np.arange(n_sphere)
    z = 1 - 2 * (i + 0.5) / n_sphere
    r = np.sqrt(np.maximum(0.0, 1 - z * z))
    phi = 2 * np.pi * i / golden
    x, y = r * np.cos(phi), r * np.sin(phi)
    az = np.degrees(np.arctan2(y, x))
    el = np.degrees(np.arcsin(np.clip(z, -1, 1)))
    keep = ((az >= -18.0) & (az <= 162.0) if side == "left" else (az >= -162.0) & (az <= 18.0)) & (el >= -72.0) & (el <= 72.0)
    return np.stack([x[keep], y[keep], z[keep]], axis=1)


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
            el_eq[m] = np.degrees(np.arcsin(np.clip(-sin_max + 2 * sin_max * q_dv, -1.0, 1.0)))
    return az_eq, el_eq


def put_varint(buf, val):
    v = int(val)
    while v >= 128:
        buf.append((v & 0x7F) | 0x80)
        v >>= 7
    buf.append(v)


payload = bytearray()
for sd in ["left", "right"]:
    col_idx = np.flatnonzero((np.isin(T, COLUMNAR_TYPES) | untyped_oli) & (sides == sd))
    A = W_abs[col_idx][:, col_idx].copy()
    A.data = np.minimum(A.data, 30.0)
    A = A + A.T
    _, labels = sp.csgraph.connected_components(A, directed=False)
    keep = labels == np.argmax(np.bincount(labels))
    sub_idx = col_idx[keep]
    A_sub = A[keep][:, keep]

    deg = np.asarray(A_sub.sum(1)).ravel()
    d_inv = 1.0 / np.sqrt(np.maximum(deg, 1e-9))
    L_sym = sp.eye(len(sub_idx)) - sp.diags(d_inv) @ A_sub @ sp.diags(d_inv)
    # Fixed deterministic starting vector so eigsh sign/subspace is 100% reproducible across platforms
    v0 = np.sin(np.arange(len(sub_idx), dtype=np.float64) * 0.1 + 1.0)
    vals, vecs = spla.eigsh(L_sym, k=6, which="SM", v0=v0)
    order = np.argsort(vals)
    coords = d_inv[:, None] * vecs[:, order[1:4]]
    coords = (coords - np.median(coords, axis=0)) / (np.percentile(coords, 84, axis=0) - np.percentile(coords, 16, axis=0) + 1e-9)

    node_pos = np.zeros((N, 3))
    has_c = np.zeros(N, dtype=bool)
    node_pos[sub_idx] = coords
    has_c[sub_idx] = True

    lplc2 = np.flatnonzero((T == "LPLC2") & (sides == sd))
    off_ab, off_cd = [], []
    for j in lplc2:
        rw = W_pos[j, :].toarray().ravel()
        pa = np.flatnonzero((rw > 0) & has_c & np.isin(T, ["T4a", "T5a"]))
        pb = np.flatnonzero((rw > 0) & has_c & np.isin(T, ["T4b", "T5b"]))
        pc = np.flatnonzero((rw > 0) & has_c & np.isin(T, ["T4c", "T5c"]))
        pd_ = np.flatnonzero((rw > 0) & has_c & np.isin(T, ["T4d", "T5d"]))
        if len(pa) >= 2 and len(pb) >= 2:
            off_ab.append(np.average(node_pos[pb], axis=0, weights=rw[pb]) - np.average(node_pos[pa], axis=0, weights=rw[pa]))
        if len(pc) >= 2 and len(pd_) >= 2:
            off_cd.append(np.average(node_pos[pc], axis=0, weights=rw[pc]) - np.average(node_pos[pd_], axis=0, weights=rw[pd_]))
    off_ab, off_cd = np.array(off_ab), np.array(off_cd)
    v_front = off_ab.mean(0); v_front /= np.linalg.norm(v_front)
    v_up = off_cd.mean(0); v_up_orth = v_up - (v_up @ v_front) * v_front; v_up_orth /= np.linalg.norm(v_up_orth)
    align_ab = 100.0 * np.mean((off_ab @ v_front) > 0)
    align_cd = 100.0 * np.mean((off_cd @ v_up_orth) > 0)

    u_front = coords @ v_front
    v_dorsal = coords @ v_up_orth

    lplc2_u = np.array([np.average(u_front, weights=r) if r.sum() > 0 else 0.0 for r in [W_pos[j, sub_idx].toarray().ravel() for j in lplc2]])
    lplc2_v = np.array([np.average(v_dorsal, weights=r) if r.sum() > 0 else 0.0 for r in [W_pos[j, sub_idx].toarray().ravel() for j in lplc2]])
    lc_other = np.flatnonzero(np.isin(T, ["LC4", "LPLC1", "LPLC4"]) & (sides == sd))
    lt_wf = np.flatnonzero(np.isin(T, ["LT1", "LT1d", "LT83", "LT61b", "LT62", "Li33"]) & (sides == sd))

    for loc_i, gid in enumerate(sub_idx):
        if T[gid] != "":
            continue
        w_lp = W_pos[lplc2, gid].toarray().ravel()
        s_lp, s_oth = w_lp.sum(), W_pos[lc_other, gid].sum()
        s_lt = W_pos[lt_wf, gid].sum() if len(lt_wf) else 0
        if s_lp >= s_oth and s_lp >= 3:
            du = u_front[loc_i] - np.average(lplc2_u, weights=w_lp)
            dv = v_dorsal[loc_i] - np.average(lplc2_v, weights=w_lp)
            T[gid] = ("T5b" if du > 0 else "T5a") if abs(du) >= abs(dv) else ("T5c" if dv > 0 else "T5d")
        elif s_oth >= 3 and s_lt <= 0.25 * s_oth:
            T[gid] = "Col_u"

    u_lo, u_hi = np.percentile(u_front, [2, 98])
    v_lo, v_hi = np.percentile(v_dorsal, [2, 98])
    az_mag = 160.0 - 178.0 * np.clip((u_front - u_lo) / (u_hi - u_lo), -0.05, 1.05)
    raw_az = az_mag if sd == "left" else -az_mag
    raw_el = -72.0 + 144.0 * np.clip((v_dorsal - v_lo) / (v_hi - v_lo), -0.05, 1.05)

    az_eq, el_eq = equalize_2d_spherical(raw_az, raw_el, sd)
    az_r, el_r = np.radians(az_eq), np.radians(el_eq)
    n_dirs = np.stack([np.cos(el_r) * np.cos(az_r), np.cos(el_r) * np.sin(az_r), np.sin(el_r)], axis=1)
    f_dirs = make_facet_dirs(sd)
    nearest = np.argmax(n_dirs @ f_dirs.T, axis=1)

    types_sub = T[sub_idx]
    ALL_CHANNELS = T45_CHANNELS + COL_TYPES + ["Col_u"]
    groups = [(ch, types_sub == ch) for ch in ALL_CHANNELS]
    counts = {}
    for name, mask in groups:
        cids = sub_idx[mask].astype(np.int32)
        fids = nearest[mask].astype(np.int32)
        order_c = np.argsort(cids)
        cids, fids = cids[order_c], fids[order_c]
        counts[name] = len(cids)
        put_varint(payload, len(cids))
        prev = 0
        for c in cids:
            put_varint(payload, c - prev)
            prev = int(c)
        for f in fids:
            put_varint(payload, f)
    print(f"{sd:5s}: nodes={len(sub_idx)}, LPLC2 cruciform align={align_ab:.1f}%/{align_cd:.1f}%, facets={len(f_dirs)} | " +
          ", ".join(f"{k}:{v}" for k, v in counts.items()))

b64 = base64.b64encode(bytes(payload)).decode("ascii")
print(f"Packed payload: {len(payload)} bytes raw -> {len(b64)} chars base64")

src = open(out_js, "r", encoding="utf-8").read()
updated, n_rep = re.subn(r"const MAP = '[A-Za-z0-9+/=]*';", f"const MAP = '{b64}';", src, count=1)
assert n_rep == 1, "Could not find `const MAP = '...';` placeholder in eye.js"
open(out_js, "w", encoding="utf-8").write(updated)
print(f"Updated {out_js}")

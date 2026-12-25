"""Extract 3D EM optic-lobe synapse centroids (`LA, ME, LO, LOP, AME`) and individual `CT1`
(`32708` right, `40025` left) synapse coordinates from BANC v888 (`banc_888_synapses_v3_enriched.parquet`),
plus cell-type/hemisphere metadata (`medulla_cache.npz`) for `tools/export_retina.py`.

    python tools/retina_geometry.py [--out-dir ~/play/fly/retina] [--synapses gs|path]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp

GCS_PARQUET = "lee-lab_brain-and-nerve-cord-fly-connectome/compiled_data/banc_888/banc_888_synapses_v3_enriched.parquet"
NP_MAP = {"LA": 0, "ME": 1, "LO": 2, "LOP": 3, "AME": 4}
KEEP_NPS = list(NP_MAP.keys())

TARGET_TYPES = [
    "L1", "L2", "L3", "L4", "L5", "C2", "C3", "Mi1", "Mi4", "Mi9", "Mi13", "Mi15",
    "Tm1", "Tm2", "Tm3", "Tm4", "Tm9", "Tm16", "Tm20", "TmY3", "TmY4", "TmY14", "TmY15",
    "Dm2", "Dm9", "Dm12", "Dm15", "Pm01", "Pm02", "Pm03", "Pm08", "Y1", "Y3", "Y12",
    "T1", "T2", "T2a", "T3", "T4", "T5",
    "LPi01", "LPi02", "LPi03", "LPi04", "LPi05", "LPi06", "LPi07", "LPi08",
    "LPi09", "LPi10", "LPi11", "LPi12", "LPi13", "LPi14", "LPi15",
]


def build_medulla_cache(page_meta_path, banc_meta_path, edges_path, out_path):
    t0 = time.time()
    z = np.load(edges_path)
    M = pd.read_pickle(page_meta_path)
    fm = (
        pd.read_feather(banc_meta_path)
        .drop_duplicates("banc_888_id")
        .set_index("banc_888_id")
        .reindex(M["banc_888_id"])
        .reset_index()
    )
    t_raw = M["cell_type"].replace("nan", "").fillna("").astype(str).to_numpy()
    fa = fm["fafb_alignment_cell_type"].fillna("").astype(str).to_numpy()
    fc = fm["fafb_cell_type"].fillna("").astype(str).str.replace("^auto:", "", regex=True).to_numpy()
    mc = fm["malecns_cell_type"].fillna("").astype(str).to_numpy() if "malecns_cell_type" in fm else np.full(len(M), "")
    T_gt = np.where(t_raw != "", t_raw, np.where(fa != "", fa, np.where(fc != "", fc, mc))).astype(object)
    # Pool T4a-d -> "T4" and T5a-d -> "T5" BEFORE connectivity-template recovery so subtype labels never enter T_rec!
    T_pooled = np.where(
        np.isin(T_gt, ["T4a", "T4b", "T4c", "T4d"]), "T4",
        np.where(np.isin(T_gt, ["T5a", "T5b", "T5c", "T5d"]), "T5", T_gt),
    ).astype(object)
    sides = M["side"].replace("nan", "").fillna("").astype(str).to_numpy()
    super_cls = M["super_class"].replace("nan", "").fillna("").astype(str).to_numpy()
    region = fm["region"].replace("nan", "").fillna("").astype(str).to_numpy()
    N = len(T_gt)

    W_abs = sp.csr_matrix((np.abs(z["w"]).astype(np.float64), (z["post"], z["pre"])), shape=(N, N))
    T_rec = T_pooled.copy()
    tot_syn = np.asarray(W_abs.sum(0)).ravel() + np.asarray(W_abs.sum(1)).ravel()
    untyped_ol = np.flatnonzero((T_rec == "") & (region == "optic_lobe") & (tot_syn >= 25) & (tot_syn < 3500))

    for _ in range(3):
        feat_cols = []
        for ct in TARGET_TYPES:
            idx_all = np.flatnonzero(T_rec == ct)
            feat_cols.append(np.asarray(W_abs[:, idx_all].sum(1)).ravel())
            feat_cols.append(np.asarray(W_abs[idx_all, :].sum(0)).ravel())
        F = np.stack(feat_cols, axis=1)
        F_norm = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
        templates = np.stack([
            F_norm[np.flatnonzero((T_pooled == ct) & (sides == "right"))].mean(0)
            if ((T_pooled == ct) & (sides == "right")).any() else np.zeros(F.shape[1])
            for ct in TARGET_TYPES
        ])
        templates /= (np.linalg.norm(templates, axis=1, keepdims=True) + 1e-9)
        sc = F_norm[untyped_ol] @ templates.T
        ok = sc.max(1) >= 0.72
        T_rec[untyped_ol[ok]] = np.array(TARGET_TYPES)[np.argmax(sc, axis=1)][ok]

    np.savez_compressed(
        out_path,
        T_rec=T_rec.astype("U20"),
        T_gt=T_gt.astype("U20"),
        sides=sides.astype("U8"),
        super_class=super_cls.astype("U24"),
    )
    print(f"Wrote {out_path} in {time.time() - t0:.1f}s (subtype-blind T_rec + held-out T_gt)")
    return M["banc_888_id"].astype(str).tolist()


def extract_synapse_geometry(banc_ids, synapses_src, out_path, n_workers=6):
    import pyarrow.fs as pafs
    import pyarrow.parquet as pq

    t0 = time.time()
    N = len(banc_ids)
    id_index = pd.Index(banc_ids, dtype="object")
    use_gcs = synapses_src == "gs"
    pf_main = pq.ParquetFile(GCS_PARQUET, filesystem=pafs.GcsFileSystem(anonymous=True)) if use_gcs else pq.ParquetFile(synapses_src)
    n_rg = pf_main.num_row_groups
    print(f"Scanning {n_rg} row groups ({pf_main.metadata.num_rows:,} synapses)...")

    def proc_chunk(rg_list):
        pf = pq.ParquetFile(GCS_PARQUET, filesystem=pafs.GcsFileSystem(anonymous=True)) if use_gcs else pq.ParquetFile(synapses_src)
        pos_sum = np.zeros((5, N, 3), dtype=np.float64)
        pos_cnt = np.zeros((5, N), dtype=np.int32)
        ct1_rows = []
        for rg in rg_list:
            tbl = pf.read_row_group(rg, columns=["pre_root_id", "post_root_id", "neuropil", "X", "Y", "Z"])
            np_col = tbl["neuropil"].to_numpy(zero_copy_only=False)
            mask = np.isin(np_col, KEEP_NPS)
            if not mask.any():
                continue
            pre_s = tbl["pre_root_id"].to_numpy(zero_copy_only=False)[mask]
            post_s = tbl["post_root_id"].to_numpy(zero_copy_only=False)[mask]
            nps = np_col[mask]
            xs = tbl["X"].to_numpy(zero_copy_only=False)[mask].astype(np.float64)
            ys = tbl["Y"].to_numpy(zero_copy_only=False)[mask].astype(np.float64)
            zs = tbl["Z"].to_numpy(zero_copy_only=False)[mask].astype(np.float64)

            pre_i = id_index.get_indexer(pre_s).astype(np.int32)
            post_i = id_index.get_indexer(post_s).astype(np.int32)
            np_i = pd.Index(KEEP_NPS, dtype="object").get_indexer(nps).astype(np.int8)

            for code in range(5):
                for idx_arr in (pre_i, post_i):
                    mc = (np_i == code) & (idx_arr >= 0)
                    if mc.any():
                        idx = idx_arr[mc]
                        np.add.at(pos_cnt[code], idx, 1)
                        np.add.at(pos_sum[code, :, 0], idx, xs[mc])
                        np.add.at(pos_sum[code, :, 1], idx, ys[mc])
                        np.add.at(pos_sum[code, :, 2], idx, zs[mc])

            m_ct1 = ((pre_i == 32708) | (pre_i == 40025) | (post_i == 32708) | (post_i == 40025)) & (pre_i >= 0) & (post_i >= 0)
            if m_ct1.any():
                ct1_rows.append(np.stack([
                    pre_i[m_ct1], post_i[m_ct1],
                    xs[m_ct1].astype(np.int32), ys[m_ct1].astype(np.int32), zs[m_ct1].astype(np.int32),
                    np_i[m_ct1].astype(np.int32),
                ], axis=1))
        ct1_arr = np.concatenate(ct1_rows, axis=0) if ct1_rows else np.zeros((0, 6), dtype=np.int32)
        return pos_sum, pos_cnt, ct1_arr

    shards = [list(range(i, n_rg, n_workers)) for i in range(n_workers)]
    with ThreadPoolExecutor(n_workers) as pool:
        res = list(pool.map(proc_chunk, shards))

    tot_sum = sum(r[0] for r in res)
    tot_cnt = sum(r[1] for r in res)
    ct1_all = np.concatenate([r[2] for r in res if len(r[2]) > 0], axis=0)

    centroids = np.full((5, N, 3), np.nan, dtype=np.float32)
    for code in range(5):
        ok = tot_cnt[code] > 0
        centroids[code, ok] = (tot_sum[code, ok] / tot_cnt[code, ok, None]).astype(np.float32)

    np.savez_compressed(out_path, centroids=centroids, counts=tot_cnt, ct1_syn=ct1_all)
    print(f"Wrote {out_path} (ct1_syn={len(ct1_all):,}) in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.expanduser("~/play/fly/retina"))
    ap.add_argument("--page-meta", default=os.path.expanduser("~/play/fly/reward/page_meta.pkl"))
    ap.add_argument("--banc-meta", default=os.path.expanduser("~/play/fly/banc/meta.feather"))
    ap.add_argument("--edges", default=os.path.expanduser("~/play/fly/reward/edges.npz"))
    ap.add_argument("--synapses", default="gs", help="'gs' for anonymous GCS parquet or path to local parquet")
    ap.add_argument("--skip-synapses", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    banc_ids = build_medulla_cache(
        args.page_meta, args.banc_meta, args.edges, os.path.join(args.out_dir, "medulla_cache.npz")
    )
    if not args.skip_synapses:
        extract_synapse_geometry(
            banc_ids, args.synapses, os.path.join(args.out_dir, "optic_syn_geometry.npz")
        )


if __name__ == "__main__":
    main()

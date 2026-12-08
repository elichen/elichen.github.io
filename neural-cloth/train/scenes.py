"""Random robot-manipulation and draping scenarios for the upgraded cloth teacher.

Every scene has a table (the plane y = 0) and a cloth that starts flat, either
lying on the table or dropped from a height. Covers:
  * lift_release: lift corner/edge/center from table (tent or hang), hold still, release
  * fold: single half-fold or diagonal/tight fold (rich cloth-on-cloth self-contact & friction)
  * fling: two-handed energetic fling and settle
  * place: pick, carry and set down
  * ball_drape: drop directly onto a sphere, drape, and optionally drag off by a corner
  * rack_drape: drop directly onto a horizontal rod/towel rack, drape, and optionally pull off
  * pin_wind: 1 or 2 corners held in mid-air while swinging/billowing in wind, then released
  * drag_crumple: drag across table, shake, or bunch two corners together to crumple
"""
import numpy as np

import cloth as C

SIZES = [(16, 16), (21, 16), (21, 21), (26, 21), (26, 26), (31, 21), (31, 26), (31, 31)]
SIZE_PROBS = [0.06, 0.06, 0.08, 0.10, 0.14, 0.16, 0.18, 0.22]
KB_RANGE = (3e-7, 3e-5)
MU_RANGE = (0.2, 0.8)
REST_Y = C.OBS_OFFSET + 0.5 * C.DHAT


def min_jerk(t):
    t = np.clip(t, 0, 1)
    return 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5


def path_from_waypoints(waypoints, durations, t0, frames):
    """Displacements [frames+1, 3] relative to the anchor, starting at frame t0 (zero before)."""
    disp = np.zeros((frames + 1, 3))
    f = t0
    pts = [np.zeros(3)] + [np.asarray(w, float) for w in waypoints]
    for k, dur in enumerate(durations):
        n = max(1, int(round(dur / C.FRAME_DT)))
        for i in range(n):
            if f + i + 1 > frames:
                break
            s = min_jerk((i + 1) / n)
            disp[f + i + 1] = pts[k] + (pts[k + 1] - pts[k]) * s
        f += n
        if f >= frames:
            break
    if f < frames:
        disp[f + 1:] = pts[-1]
    return disp, min(f, frames)


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_axis(axis, a):
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def pick_size(rng):
    return SIZES[int(rng.choice(len(SIZES), p=SIZE_PROBS))]


def random_scene(rng, frames, size=None, kind=None):
    """Generate one random cloth scenario."""
    nx, ny = size or pick_size(rng)
    mesh = C.grid_mesh(nx, ny)
    rest = mesh["rest"].astype(np.float64)
    rest = rest - rest.mean(0)
    flat = np.stack([rest[:, 0], np.zeros(len(rest)), rest[:, 1]], 1)

    if kind is None:
        kind = str(rng.choice(
            ["lift_release", "fold", "fling", "place", "ball_drape", "rack_drape", "pin_wind", "drag_crumple"],
            p=[0.16, 0.15, 0.12, 0.12, 0.13, 0.12, 0.10, 0.10],
        ))

    S, Cc, H = C.MAX_SPHERES, C.MAX_CAPSULES, C.MAX_HANDLES
    sph_c = np.zeros((frames + 1, S, 3))
    sph_r = np.zeros(S)
    sph_on = np.zeros(S)
    cap_a = np.zeros((frames + 1, Cc, 3))
    cap_b = np.zeros((frames + 1, Cc, 3))
    cap_r = np.zeros(Cc)
    cap_on = np.zeros(Cc)

    center = np.array([rng.uniform(-0.12, 0.12), 0.0, rng.uniform(-0.12, 0.12)])
    R = rot_y(rng.uniform(0, 2 * np.pi))

    # ---- initial cloth pose & dedicated obstacles for drape scenes
    if kind == "ball_drape":
        r = rng.uniform(0.06, 0.14)
        bc = np.array([center[0] + rng.uniform(-0.07, 0.07), r, center[2] + rng.uniform(-0.07, 0.07)])
        sph_c[:, 0], sph_r[0], sph_on[0] = bc, r, 1.0
        tilt = rng.uniform(0, 0.25)
        if tilt > 0.02:
            R = rot_axis(np.array([rng.normal(), 0, rng.normal()]), tilt) @ R
        x0 = flat @ R.T + center
        x0[:, 1] += 2 * r + C.OBS_OFFSET + rng.uniform(0.05, 0.18) - x0[:, 1].min()
        on_table = False
    elif kind == "rack_drape":
        yaw = rng.uniform(0, np.pi)
        r = rng.uniform(0.008, 0.024)
        ry = rng.uniform(0.24, 0.38)
        half = rng.uniform(0.35, 0.5) * np.array([np.cos(yaw), 0.0, np.sin(yaw)])
        # Small lateral offset perpendicular to the rod creates natural asymmetric drape or slide-off
        perp = np.array([-np.sin(yaw), 0.0, np.cos(yaw)])
        mid = np.array([center[0], ry, center[2]]) + perp * rng.uniform(-0.08, 0.08)
        cap_a[:, 0], cap_b[:, 0], cap_r[0], cap_on[0] = mid - half, mid + half, r, 1.0
        # Orient cloth roughly aligned or angled relative to rod
        R = rot_y(yaw + rng.uniform(-0.6, 0.6))
        x0 = flat @ R.T + center
        x0[:, 1] = ry + r + C.OBS_OFFSET + rng.uniform(0.04, 0.14)
        on_table = False
    elif kind == "pin_wind":
        # Start flat or tilted in mid-air (like holding/pinning corners) or vertical hanging
        if rng.random() < 0.6:
            # Near-vertical hanging start
            R = rot_axis(np.array([1.0, 0.0, 0.0]), rng.uniform(0.75, 1.45)) @ R
        else:
            R = rot_axis(np.array([rng.normal(), 0, rng.normal()]), rng.uniform(0.0, 0.7)) @ R
        x0 = flat @ R.T + center
        x0[:, 1] += REST_Y - x0[:, 1].min() + rng.uniform(0.18, 0.40)
        on_table = False
    else:
        on_table = rng.random() < (0.85 if kind in ("lift_release", "fold", "drag_crumple") else 0.55)
        if not on_table:
            tilt = rng.uniform(0, np.pi / 2) if rng.random() < 0.7 else rng.uniform(np.pi / 2, np.pi * 0.9)
            R = rot_axis(np.array([rng.normal(), 0, rng.normal()]), tilt) @ R
        x0 = flat @ R.T + center
        if on_table:
            x0[:, 1] = REST_Y
        else:
            x0[:, 1] += REST_Y - x0[:, 1].min() + rng.uniform(0.04, 0.42)

    def clear_of_cloth(sdf_fn):
        return np.all(sdf_fn(x0) > 0.015)

    def capsule_sdf(a, b, r):
        def f(x):
            ab = b - a
            t = np.clip(((x - a) @ ab) / (ab @ ab + 1e-12), 0, 1)
            return np.linalg.norm(x - (a + t[:, None] * ab), axis=1) - r - C.OBS_OFFSET
        return f

    # Optional extra obstacles in non-drape scenes
    if kind not in ("ball_drape", "rack_drape"):
        if rng.random() < 0.25:
            for _ in range(20):
                r = rng.uniform(0.05, 0.13)
                c = np.array([center[0] + rng.uniform(-0.22, 0.22), r, center[2] + rng.uniform(-0.22, 0.22)])
                if clear_of_cloth(lambda x: np.linalg.norm(x - c, axis=1) - r - C.OBS_OFFSET):
                    sph_c[:, 0] = c
                    if rng.random() < 0.30:
                        d = rng.normal(size=3)
                        d[1] = 0
                        d *= rng.uniform(0.1, 0.35) / (np.linalg.norm(d) + 1e-8)
                        lift = np.array([0.0, 0.025, 0.0])
                        sph_c[:, 0] = c + lift + np.outer(np.arange(frames + 1) * C.FRAME_DT, d)
                    sph_r[0], sph_on[0] = r, 1.0
                    break
        if rng.random() < 0.15:
            for _ in range(20):
                r = rng.uniform(0.015, 0.04)
                length = rng.uniform(0.2, 0.45)
                direction = rng.normal(size=3)
                direction /= np.linalg.norm(direction)
                start = np.array([rng.uniform(-0.4, 0.4), rng.uniform(0.08, 0.38), rng.uniform(-0.4, 0.4)])
                vel = rng.normal(size=3)
                vel[1] *= 0.25
                vel *= rng.uniform(0.2, 0.7) / (np.linalg.norm(vel) + 1e-8)
                a0, b0 = start - 0.5 * length * direction, start + 0.5 * length * direction
                if a0[1] - r < 0.015 or b0[1] - r < 0.015 or not clear_of_cloth(capsule_sdf(a0, b0, r)):
                    continue
                ts = np.arange(frames + 1)[:, None] * C.FRAME_DT
                a_t, b_t = a0 + ts * vel, b0 + ts * vel
                low = np.minimum(a_t[:, 1], b_t[:, 1]) - r
                lift = np.maximum(0.015 - low, 0)[:, None] * np.array([0, 1, 0])
                cap_a[:, 0], cap_b[:, 0] = a_t + lift, b_t + lift
                cap_r[0], cap_on[0] = r, 1.0
                break

    # ---- grippers
    h_vid = -np.ones(H, np.int64)
    h_t0 = np.full(H, frames + 1, np.int64)
    h_t1 = np.full(H, frames + 1, np.int64)
    h_disp = np.zeros((frames + 1, H, 3))
    corners = [0, ny - 1, (nx - 1) * ny, nx * ny - 1]
    edge_pairs = [(corners[0], corners[1]), (corners[2], corners[3]),
                  (corners[0], corners[2]), (corners[1], corners[3])]

    def pick_vertex(interior_bias=False):
        r = rng.random()
        if interior_bias:
            if r < 0.25:
                return int(rng.choice(corners))
            if r < 0.50:
                i, j = rng.integers(nx), rng.integers(ny)
                return int(rng.choice([i * ny, i * ny + ny - 1, j, (nx - 1) * ny + j]))
            return int(rng.integers(2, nx - 2)) * ny + int(rng.integers(2, ny - 2))
        if r < 0.50:
            return int(rng.choice(corners))
        if r < 0.78:
            i, j = rng.integers(nx), rng.integers(ny)
            return int(rng.choice([i * ny, i * ny + ny - 1, j, (nx - 1) * ny + j]))
        return int(rng.integers(nx * ny))

    settle = 0 if on_table else int(rng.integers(45, 95))
    t0 = settle + int(rng.integers(5, 30))
    yaw = rng.uniform(0, 2 * np.pi)
    fwd = np.array([np.cos(yaw), 0.0, np.sin(yaw)])

    if kind == "lift_release":
        v = pick_vertex(interior_bias=True)
        lift = rng.uniform(0.12, 0.52)
        move = fwd * rng.uniform(0.0, 0.25)
        wps = [[0, lift, 0], [move[0], lift, move[2]]]
        durs = [lift / rng.uniform(0.35, 1.0), max(0.2, float(np.linalg.norm(move)) / 0.35)]
        disp, end = path_from_waypoints(wps, durs, t0, frames)
        h_vid[0], h_t0[0], h_disp[:, 0] = v, t0, disp
        # Hold anywhere from brief (5f) to long (75f) so cloth hangs still before release, leaving >=70f to fall & settle
        hold_f = int(rng.integers(5, 75))
        h_t1[0] = min(end + hold_f, frames - 70)

    elif kind == "place":
        v = pick_vertex()
        lift = rng.uniform(0.16, 0.50)
        move = fwd * rng.uniform(0.10, 0.38)
        wps = [[0, lift, 0], [move[0], lift, move[2]], [move[0], 0.02, move[2]]]
        durs = [lift / rng.uniform(0.35, 0.85), rng.uniform(0.4, 1.0), lift / rng.uniform(0.35, 0.85)]
        disp, end = path_from_waypoints(wps, durs, t0, frames)
        h_vid[0], h_t0[0], h_disp[:, 0] = v, t0, disp
        h_t1[0] = min(end + int(rng.integers(5, 35)), frames - 30)

    elif kind == "fold":
        va, vb = edge_pairs[int(rng.integers(4))]
        mid = 0.5 * (x0[va] + x0[vb])
        across = x0.mean(0) - mid
        across[1] = 0
        span = np.linalg.norm(across)
        fdir = across / span if span > 1e-6 else fwd
        dist = span * rng.uniform(1.4, 2.05)
        h = rng.uniform(0.08, 0.20)
        if rng.random() < 0.65:
            # Standard two-corner fold
            wps = [[0.5 * dist * fdir[0], h, 0.5 * dist * fdir[2]], [dist * fdir[0], 0.015, dist * fdir[2]]]
            durs = [rng.uniform(0.65, 1.1), rng.uniform(0.55, 0.95)]
            disp, end = path_from_waypoints(wps, durs, t0, frames)
            rel = min(end + int(rng.integers(5, 25)), frames - 40)
            for k, v in enumerate((va, vb)):
                h_vid[k], h_t0[k], h_t1[k], h_disp[:, k] = v, t0, rel, disp
        else:
            # Diagonal corner-to-corner fold (creates rich diagonal crease & layered self-contact)
            opp = {corners[0]: corners[3], corners[3]: corners[0], corners[1]: corners[2], corners[2]: corners[1]}
            v = int(rng.choice(corners))
            delta = x0[opp[v]] - x0[v]
            delta[1] = 0.0
            frac = rng.uniform(0.75, 1.02)
            wps = [[0.5 * frac * delta[0], h, 0.5 * frac * delta[2]],
                   [frac * delta[0], 0.015, frac * delta[2]]]
            durs = [rng.uniform(0.6, 1.0), rng.uniform(0.5, 0.9)]
            disp, end = path_from_waypoints(wps, durs, t0, frames)
            h_vid[0], h_t0[0], h_t1[0], h_disp[:, 0] = v, t0, min(end + int(rng.integers(5, 25)), frames - 40), disp

    elif kind == "fling":
        va, vb = edge_pairs[int(rng.integers(4))]
        h = rng.uniform(0.35, 0.62)
        reach = rng.uniform(0.18, 0.35)
        wps = [[0, h, 0], [reach * fwd[0], h + 0.05, reach * fwd[2]], [-0.24 * fwd[0], 0.04, -0.24 * fwd[2]]]
        durs = [rng.uniform(0.75, 1.2), rng.uniform(0.18, 0.35), rng.uniform(0.32, 0.55)]
        disp, end = path_from_waypoints(wps, durs, t0, frames)
        rel = min(end + int(rng.integers(3, 25)), frames - 45)
        for k, v in enumerate((va, vb)):
            h_vid[k], h_t0[k], h_t1[k], h_disp[:, k] = v, t0, rel, disp

    elif kind in ("ball_drape", "rack_drape"):
        # Let cloth drop and drape first; 60% of the time grab a corner/edge and pull it off!
        if rng.random() < 0.60:
            v = pick_vertex()
            t_grab = int(rng.integers(95, 145))
            pull_dist = rng.uniform(0.22, 0.50)
            lift = rng.uniform(0.05, 0.25)
            wps = [[0.5 * pull_dist * fwd[0], lift, 0.5 * pull_dist * fwd[2]],
                   [pull_dist * fwd[0], rng.uniform(-0.05, 0.15), pull_dist * fwd[2]]]
            durs = [rng.uniform(0.5, 0.9), rng.uniform(0.5, 0.9)]
            disp, end = path_from_waypoints(wps, durs, t_grab, frames)
            h_vid[0], h_t0[0], h_disp[:, 0] = v, t_grab, disp
            h_t1[0] = min(end + int(rng.integers(5, 25)), frames - 35)

    elif kind == "pin_wind":
        # Pin 1 or 2 top-most corners immediately (frame 0..rel) while cloth swings/billows in wind!
        top_order = np.argsort(-x0[corners, 1])
        if rng.random() < 0.65:
            # Pin two adjacent highest corners
            v0 = corners[int(top_order[0])]
            # pick adjacent corner with highest y
            adj = [b for a, b in edge_pairs if a == v0] + [a for a, b in edge_pairs if b == v0]
            v1 = max(adj, key=lambda c: x0[c, 1])
            g_verts = [v0, v1]
        else:
            g_verts = [corners[int(top_order[0])]]
        # Optionally move pinned grip slightly, then release one or both
        t_start = 0
        move_dur = rng.uniform(0.4, 1.0)
        amp = rng.uniform(0.0, 0.12)
        wps = [[amp * fwd[0], rng.uniform(-0.04, 0.08), amp * fwd[2]]]
        disp, _ = path_from_waypoints(wps, [move_dur], t_start, frames)
        rel_main = int(rng.integers(110, 210))
        for k, v in enumerate(g_verts):
            h_vid[k], h_t0[k], h_disp[:, k] = v, t_start, disp
            # Sometimes stagger release of 2nd corner so cloth swings from 1 pin before falling!
            h_t1[k] = rel_main if k == 0 else min(frames - 40, rel_main + int(rng.choice([0, 30, 50])))

    elif kind == "drag_crumple":
        mode = int(rng.integers(3))
        if mode == 0:  # drag across table
            v = pick_vertex()
            h = rng.uniform(0.02, 0.10)
            dist = rng.uniform(0.20, 0.48)
            wps = [[0, h, 0], [dist * fwd[0], h, dist * fwd[2]]]
            durs = [0.25, dist / rng.uniform(0.20, 0.55)]
            disp, end = path_from_waypoints(wps, durs, t0, frames)
            h_vid[0], h_t0[0], h_t1[0], h_disp[:, 0] = v, t0, min(end + int(rng.integers(5, 35)), frames - 30), disp
        elif mode == 1:  # shake in air then drop
            v = pick_vertex()
            lift = rng.uniform(0.30, 0.55)
            disp, end = path_from_waypoints([[0, lift, 0]], [lift / 0.65], t0, frames)
            amp = rng.uniform(0.05, 0.12)
            freq = rng.uniform(1.2, 2.8)
            dur = int(rng.uniform(0.8, 1.6) / C.FRAME_DT)
            for f in range(end, min(frames + 1, end + dur + 1)):
                disp[f] = disp[end] + amp * np.sin(2 * np.pi * freq * (f - end) * C.FRAME_DT) * fwd
            if end + dur + 1 <= frames:
                disp[end + dur + 1:] = disp[end + dur]
            h_vid[0], h_t0[0], h_t1[0], h_disp[:, 0] = v, t0, min(frames - 45, end + dur + int(rng.integers(0, 20))), disp
        else:  # bunch two opposite corners together and drop into a crumpled pile!
            va, vb = (corners[0], corners[3]) if rng.random() < 0.5 else (corners[1], corners[2])
            mid = 0.5 * (x0[va] + x0[vb])
            h = rng.uniform(0.10, 0.25)
            for k, v in enumerate((va, vb)):
                to_mid = (mid - x0[v]) * rng.uniform(0.65, 0.88)
                wps = [[0.5 * to_mid[0], h, 0.5 * to_mid[2]], [to_mid[0], 0.04, to_mid[2]]]
                durs = [rng.uniform(0.45, 0.8), rng.uniform(0.45, 0.8)]
                disp, end = path_from_waypoints(wps, durs, t0, frames)
                h_vid[k], h_t0[k], h_t1[k], h_disp[:, k] = v, t0, min(end + int(rng.integers(5, 25)), frames - 45), disp

    wind = np.zeros((frames, 3))
    wind_p = 0.80 if kind == "pin_wind" else 0.25
    if rng.random() < wind_p:
        d = rng.normal(size=3)
        d[1] = 0.0
        wind[:] = d / (np.linalg.norm(d) + 1e-8) * rng.uniform(0.8, 4.0)

    kb = float(np.exp(rng.uniform(*np.log(KB_RANGE))))
    mu = float(rng.uniform(*MU_RANGE))
    scene = dict(
        x0=x0.astype(np.float32), h_vid=h_vid.astype(np.int32), h_t0=h_t0.astype(np.int32),
        h_t1=h_t1.astype(np.int32), h_disp=h_disp.astype(np.float32),
        sph_c=sph_c.astype(np.float32), sph_r=sph_r.astype(np.float32), sph_on=sph_on.astype(np.float32),
        cap_a=cap_a.astype(np.float32), cap_b=cap_b.astype(np.float32), cap_r=cap_r.astype(np.float32),
        cap_on=cap_on.astype(np.float32), wind=wind.astype(np.float32),
        kb=np.float32(kb), mu=np.float32(mu),
    )
    return mesh, scene, kind

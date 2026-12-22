"""Table geometry and puck physics for the MuJoCo scene, measured from the real recordings (airhockey/sim/scene.py).

    python -m airhockey.sim.fit_table --slot-cache data/airhockey_slots --out output/airhockey/sim/table_fit.json

Inputs: the slot cache's 60 Hz detector puck labels (crop pixels) and measured mallet telemetry (metres) of all rallies,
and the table calibration (pixels <-> metres). Outputs (JSON): puck-centre extents (-> walls and puck radius), the
puck-mallet contact distance (-> mallet radius), goal-mouth entry positions, the free-slide deceleration law
(-> drag 0.119 /s on 5,596 slides), side-wall restitution (-> 0.69 on 1,350 bounces) and mallet-strike restitution
(-> 0.70 on 890 strikes). The labels are detector pseudo-labels (about 0.25 px = 1.5 mm noise), so every number here is
a rough fit, not a calibration. The MuJoCo contact parameters reaching these restitutions were then tuned by hand
against CPU MuJoCo (the solref values in scene.py).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from airhockey.world import SLOT_CACHE, calibration

FPS = 60


def load(cache):
    cal = calibration()
    scale = np.array([cal["pixel_per_metre_x"], cal["pixel_per_metre_y"]])
    offset = np.array([cal["pixel_offset_x"], cal["pixel_offset_y"]])
    meta = json.loads((cache / "metadata.json").read_text())
    episodes = []
    for e in meta["episodes"]:
        with np.load(cache / (e["key"] + ".npz")) as d:
            episodes.append(dict(key=e["key"], split=e["split"], xy_px=d["xy"].astype(np.float64),
                                 valid=d["xy_valid"] & (d["confidence"] > 0.92),
                                 mallets=d["actions"].astype(np.float64).reshape(-1, 2, 2),
                                 goal_frame=int(d["goal_frame"]), goal_side=int(d["goal_side"])))
    for e in episodes:
        e["xy"] = (e["xy_px"] - offset) / scale
    return cal, scale, offset, episodes


def runs(mask):
    """(start, stop) of maximal True runs."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slot-cache", type=Path, default=SLOT_CACHE)
    parser.add_argument("--out", type=Path, default=Path("output/airhockey/sim/table_fit.json"))
    args = parser.parse_args()
    cal, scale, offset, episodes = load(args.slot_cache)
    t = cal["table_metres"]
    out = dict(source=f"{args.slot_cache} (detector pseudo-labels, 60 Hz) + the table calibration", table_metres=t)
    xy = np.concatenate([e["xy"][e["valid"]] for e in episodes])
    ypx = xy[:, 1] * scale[1] + offset[1]
    off_mouth = (ypx < 16) | (ypx > 56)
    ext = dict(x_min=float(np.percentile(xy[off_mouth, 0], 0.01)), x_max=float(np.percentile(xy[off_mouth, 0], 99.99)),
               y_min=float(np.percentile(xy[:, 1], 0.01)), y_max=float(np.percentile(xy[:, 1], 99.99)))
    out["puck_centre_extent_m"] = ext
    out["puck_radius_from_walls_m"] = dict(left=ext["x_min"] - t["x_low"], right=t["x_high"] - ext["x_max"],
                                          bottom=ext["y_min"] - t["y_low"], top=t["y_high"] - ext["y_max"])
    # Contact distance: the lower edge of the puck-mallet centre distance (half of the plateau density).
    contact = {}
    for k, name in enumerate(("left", "right")):
        d = np.concatenate([np.linalg.norm(e["xy"] - e["mallets"][:, k], axis=1)[e["valid"]] for e in episodes])
        h, b = np.histogram(d, bins=np.arange(0.03, 0.12, 0.001))
        plateau = np.median(h[(b[:-1] > 0.08) & (b[:-1] < 0.11)])
        edge = b[np.nonzero(h >= plateau / 2)[0][0]]
        contact[name] = dict(half_plateau_m=float(edge), p01=float(np.percentile(d, 0.1)), p1=float(np.percentile(d, 1)))
    out["puck_mallet_contact"] = contact
    # Goal mouth: last confident puck centre before each recorded goal.
    entries = {-1: [], 1: []}
    for e in episodes:
        if e["goal_frame"] >= 0:
            idx = np.nonzero(e["valid"][:e["goal_frame"]])[0]
            if len(idx):
                entries[e["goal_side"]].append(e["xy"][idx[-1]])
    out["goal_entries"] = {("left" if s < 0 else "right"): dict(
        count=len(v), y_m_pct_2_50_98=np.percentile(np.array(v)[:, 1], [2, 50, 98]).tolist(),
        x_m_median=float(np.median(np.array(v)[:, 0]))) for s, v in entries.items()}

    # Free slides: valid, smooth, far from both mallets and every wall, at least 24 frames.
    r_contact = 0.075
    margin = 0.045
    speeds, accels, segments = [], [], 0
    for e in episodes:
        p = e["xy"]
        far = e["valid"].copy()
        for k in range(2):
            far &= np.linalg.norm(p - e["mallets"][:, k], axis=1) > r_contact
        far &= (p[:, 0] > t["x_low"] + margin) & (p[:, 0] < t["x_high"] - margin)
        far &= (p[:, 1] > t["y_low"] + margin) & (p[:, 1] < t["y_high"] - margin)
        for a, b in runs(far):
            if b - a < 24:
                continue
            seg = p[a:b]
            v = savgol_filter(seg, 11, 2, deriv=1, axis=0) * FPS
            acc = savgol_filter(seg, 11, 2, deriv=2, axis=0) * FPS ** 2
            sp = np.linalg.norm(v, axis=1)
            keep = slice(6, -6)
            sp, v, acc = sp[keep], v[keep], acc[keep]
            ok = sp > 0.08
            if ok.sum() < 6:
                continue
            segments += 1
            speeds.append(sp[ok])
            accels.append((acc[ok] * v[ok]).sum(1) / sp[ok])       # along the motion
    sp, at = np.concatenate(speeds), np.concatenate(accels)
    # Robust fit a_t = -(mu_g + c |v|) on speed bins (medians).
    bins = np.arange(0.08, 1.2, 0.04)
    centres, med, cnt = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (sp >= lo) & (sp < hi)
        if m.sum() >= 30:
            centres.append((lo + hi) / 2); med.append(float(np.median(at[m]))); cnt.append(int(m.sum()))
    centres, med, cnt = np.array(centres), np.array(med), np.array(cnt)
    w = np.sqrt(cnt)
    A = np.stack([np.ones_like(centres), centres], 1) * w[:, None]
    coef, *_ = np.linalg.lstsq(A, -med * w, rcond=None)
    out["free_slide"] = dict(segments=segments, samples=int(len(sp)), speed_bins=centres.round(3).tolist(),
                             median_decel=(-med).round(4).tolist(), counts=cnt.tolist(),
                             fit_decel_const_mps2=float(coef[0]), fit_decel_per_speed_per_s=float(coef[1]),
                             note="decel = const + per_speed * |v|; const ~ Coulomb (mu*g), per_speed ~ viscous drag / mass")

    # Side-wall bounces (y walls) with both mallets far: e_n = -v_n after / v_n before, tangential ratio.
    bounces = []
    for e in episodes:
        p, valid = e["xy"], e["valid"]
        n = len(p)
        for wall, sign in ((t["y_low"], -1), (t["y_high"], 1)):
            gap = sign * (wall - p[:, 1])                                # distance of the centre from the wall
            near = valid & (gap < 0.045)
            for a, b in runs(near):
                lo, hi = a - 10, b + 10
                if lo < 0 or hi > n or not valid[lo:hi].all():
                    continue
                k = a + int(np.argmin(gap[a:b]))
                if any(np.linalg.norm(p[lo:hi] - e["mallets"][lo:hi, j], axis=1).min() < 0.11 for j in range(2)):
                    continue
                if (p[lo:hi, 0] < t["x_low"] + 0.05).any() or (p[lo:hi, 0] > t["x_high"] - 0.05).any():
                    continue
                before = np.polyfit(np.arange(k - 9, k - 2), p[k - 9:k - 2], 1)[0] * FPS
                after = np.polyfit(np.arange(k + 3, k + 10), p[k + 3:k + 10], 1)[0] * FPS
                vn_b, vn_a = sign * before[1], sign * after[1]
                if vn_b < 0.08 or vn_a > 0:
                    continue
                bounces.append(dict(vn_in=vn_b, vn_out=-vn_a, vt_in=before[0], vt_out=after[0], min_gap=float(gap[k])))
    if bounces:
        en = np.array([b["vn_out"] / b["vn_in"] for b in bounces])
        vt = np.array([(b["vt_in"], b["vt_out"]) for b in bounces])
        moving = np.abs(vt[:, 0]) > 0.1
        out["side_wall_bounces"] = dict(count=len(bounces), restitution_median=float(np.median(en)),
                                        restitution_iqr=np.percentile(en, [25, 75]).tolist(),
                                        tangential_ratio_median=float(np.median(vt[moving, 1] / vt[moving, 0])) if moving.any() else None,
                                        vn_in_median=float(np.median([b["vn_in"] for b in bounces])),
                                        min_gap_median_m=float(np.median([b["min_gap"] for b in bounces])))
    # Mallet strikes: closest approach in each contact run with a clear velocity change, walls and the
    # other mallet far. Relative normal velocity (puck - mallet) before/after over 3-8 frame windows.
    strikes = []
    for e in episodes:
        p, valid, mal = e["xy"], e["valid"], e["mallets"]
        n = len(p)
        for k in range(2):
            dist = np.linalg.norm(p - mal[:, k], axis=1)
            for a, b in runs(valid & (dist < 0.075)):
                c = a + int(np.argmin(dist[a:b]))
                lo, hi = c - 9, c + 10
                if lo < 0 or hi > n or not valid[lo:hi].all():
                    continue
                if np.linalg.norm(p[lo:hi] - mal[lo:hi, 1 - k], axis=1).min() < 0.12:
                    continue
                if ((p[lo:hi, 0] < t["x_low"] + 0.045) | (p[lo:hi, 0] > t["x_high"] - 0.045)
                        | (p[lo:hi, 1] < t["y_low"] + 0.045) | (p[lo:hi, 1] > t["y_high"] - 0.045)).any():
                    continue
                fit = lambda arr, s, f: np.polyfit(np.arange(s, f), arr[s:f], 1)[0] * FPS
                vp_b, vp_a = fit(p, c - 8, c - 2), fit(p, c + 3, c + 9)
                vm_b, vm_a = fit(mal[:, k], c - 8, c - 2), fit(mal[:, k], c + 3, c + 9)
                normal = (p[c] - mal[c, k]) / max(dist[c], 1e-6)
                vin, vout = (vp_b - vm_b) @ normal, (vp_a - vm_a) @ normal
                if vin > -0.15 or np.linalg.norm(vp_a - vp_b) < 0.15:
                    continue
                strikes.append(dict(vin=-vin, vout=vout, dist=float(dist[c]), mallet_speed=float(np.linalg.norm(vm_b))))
    if strikes:
        e_pm = np.array([s["vout"] / s["vin"] for s in strikes])
        out["mallet_strikes"] = dict(count=len(strikes), restitution_median=float(np.median(e_pm)),
                                     restitution_iqr=np.percentile(e_pm, [25, 75]).tolist(),
                                     vin_median=float(np.median([s["vin"] for s in strikes])),
                                     contact_dist_median=float(np.median([s["dist"] for s in strikes])),
                                     mallet_speed_median=float(np.median([s["mallet_speed"] for s in strikes])))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

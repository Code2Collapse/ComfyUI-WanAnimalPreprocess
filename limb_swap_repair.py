"""Left/right limb-swap repair for AP10k / APT36k animal poses (L9.450 idea #14, EXPERIMENTAL, opt-in).

Quadruped pose models often trade the left and right front legs (or hind legs) between frames during a gallop or an
occlusion, and sometimes hang one paw on the wrong leg. The existing symmetry code in retarget_pose.py does not catch
this: fix_lack_keypoints_use_sym() only fills MISSING joints from the other side and rescale_shorten_skeleton() only
equalises the retarget bone ratios. This pass relabels the joints themselves.

For every left/right leg pair (front: shoulder/elbow/paw from the neck, hind: hip/knee/paw from the tail root) and
every joint level, top-down, it solves a 2 x 2 assignment of the two detected joints to the two limb identities. The
cost of putting detection j on limb i is

    temporal  = |predicted position of limb i's joint - detection j| / scale
    bone      = | |detection j - limb i's repaired parent joint| - reference bone length | / reference bone length

    cost      = temporal + bone_weight * bone

where the prediction is constant velocity from the two previous frames' repaired positions (the last position when
either is missing - legs that cross mid-stride are told apart by where they are heading, not only where they were),
scale is the median neck-to-tail length of the clip and the reference bone length is the median of the LEFT
and RIGHT bone together over the clip (bone-length symmetry: both sides share one reference). A swap is accepted only
when it beats the detector's own labelling by more than min_gain (hysteresis, so legs that really cross do not
flicker). Solving level by level catches whole-limb swaps (every level swaps) and one-joint swaps (a paw on the other
leg) alike. Joints below conf_threshold are never moved.

The joint names come from retarget_pose.keypoint_list, the pack's single keypoint definition.
"""

from __future__ import annotations

import itertools
import json

import numpy as np

try:
    from .retarget_pose import keypoint_list
except ImportError:  # loaded as a top-level module (tests, scripts)
    from retarget_pose import keypoint_list

try:
    from scipy.optimize import linear_sum_assignment as _lsa
except Exception:  # scipy is not a pack requirement: exact enumeration below gives the same answer
    _lsa = None


def _idx(name: str) -> int:
    return keypoint_list.index(name)


#: (pair name, root joint, left chain, right chain) - chains are ordered root-side first.
LIMB_PAIRS = (
    ("front", _idx("Neck"),
     (_idx("L_Shoulder"), _idx("L_Elbow"), _idx("L_F_Paw")),
     (_idx("R_Shoulder"), _idx("R_Elbow"), _idx("R_F_Paw"))),
    ("hind", _idx("Root_of_tail"),
     (_idx("L_Hip"), _idx("L_Knee"), _idx("L_B_Paw")),
     (_idx("R_Hip"), _idx("R_Knee"), _idx("R_B_Paw"))),
)
_NECK, _TAIL = _idx("Neck"), _idx("Root_of_tail")


def solve_assignment(cost) -> tuple[int, ...]:
    """Minimum-cost assignment of columns to rows (Hungarian). Returns perm with row i -> column perm[i]."""
    cost = np.asarray(cost, dtype=np.float64)
    n = cost.shape[0]
    if cost.shape != (n, n):
        raise ValueError(f"solve_assignment needs a square cost matrix, got shape {cost.shape}.")
    if _lsa is not None:
        rows, cols = _lsa(cost)
        perm = [0] * n
        for r, c in zip(rows, cols):
            perm[int(r)] = int(c)
        return tuple(perm)
    best = min(itertools.permutations(range(n)), key=lambda p: sum(cost[i, p[i]] for i in range(n)))
    return tuple(best)


def _valid(kp, j, thr):
    p = kp[j]
    return bool(np.isfinite(p[:2]).all() and p[2] >= thr and p[0] >= 0 and p[1] >= 0)


def _median_or_none(values):
    return float(np.median(values)) if values else None


def repair_limb_swaps(pose_metas, conf_threshold: float = 0.3, bone_weight: float = 1.0, min_gain: float = 0.1):
    """Return (repaired copies of pose_metas, report dict). pose_metas themselves are not modified.

    pose_metas: list of {"width", "height", "keypoints_body": (17, 3) normalised [x, y, conf]} as made by
    pose_utils.pose2d_utils.load_pose_metas_from_kp2ds_seq.
    """
    if conf_threshold < 0 or bone_weight < 0 or min_gain < 0:
        raise ValueError(
            "Limb swap repair: conf_threshold, bone_weight and min_gain must be 0 or more "
            f"(got {conf_threshold}, {bone_weight}, {min_gain}).")
    out = []
    for meta in pose_metas:
        m = dict(meta)
        m["keypoints_body"] = np.array(meta["keypoints_body"], copy=True)
        out.append(m)
    report = {"enabled": True, "experimental": True, "frames": len(out), "swaps": [],
              "counts": {name: 0 for name, *_ in LIMB_PAIRS}}
    if not out:
        return out, report

    # Work in pixels so the x and y units match; write back normalised.
    kps = []
    for m in out:
        k = m["keypoints_body"].astype(np.float64)
        if k.shape[0] < len(keypoint_list) or k.shape[1] < 3:
            raise ValueError(
                f"Limb swap repair expects AP10k/APT36k poses (17 keypoints x [x, y, conf]); got {k.shape}.")
        k[:, 0] *= float(m["width"])
        k[:, 1] *= float(m["height"])
        kps.append(k)

    spines = [float(np.hypot(*(k[_NECK, :2] - k[_TAIL, :2]))) for k in kps
              if _valid(k, _NECK, conf_threshold) and _valid(k, _TAIL, conf_threshold)]
    spines = [s for s in spines if s > 1e-6]
    scale = _median_or_none(spines) or float(max(out[0]["width"], out[0]["height"]))
    report["scale_px"] = round(scale, 3)

    for name, root, left, right in LIMB_PAIRS:
        chains = (left, right)
        # Reference bone length per level from BOTH sides (species bone-length symmetry).
        refs = []
        for lvl in range(3):
            vals = []
            for k in kps:
                for chain in chains:
                    a = root if lvl == 0 else chain[lvl - 1]
                    b = chain[lvl]
                    if _valid(k, a, conf_threshold) and _valid(k, b, conf_threshold):
                        vals.append(float(np.hypot(*(k[a, :2] - k[b, :2]))))
            vals = [v for v in vals if v > 1e-6]
            refs.append(_median_or_none(vals))

        hist = [[[] for _ in range(3)] for _ in range(2)]   # (frame, repaired pixel position) per limb per level

        def _remember(i, lvl, t, pos):
            h = hist[i][lvl]
            h.append((t, pos.copy()))
            del h[:-2]

        def _predict(i, lvl, t):
            h = hist[i][lvl]
            if not h:
                return None
            if len(h) == 2 and h[1][0] == t - 1 and h[0][0] == t - 2:
                return h[1][1] + (h[1][1] - h[0][1])
            return h[-1][1]
        for t, k in enumerate(kps):
            for lvl in range(3):
                ja, jb = left[lvl], right[lvl]
                if not (_valid(k, ja, conf_threshold) and _valid(k, jb, conf_threshold)):
                    for i, j in enumerate((ja, jb)):
                        if _valid(k, j, conf_threshold):
                            _remember(i, lvl, t, k[j, :2])
                    continue
                det = (k[ja, :2].copy(), k[jb, :2].copy())
                cost = np.zeros((2, 2))
                pred = (_predict(0, lvl, t), _predict(1, lvl, t))
                for i in range(2):
                    parent = root if lvl == 0 else chains[i][lvl - 1]
                    has_parent = _valid(k, parent, conf_threshold) and refs[lvl]
                    for j in range(2):
                        c = 0.0
                        if pred[i] is not None:
                            c += float(np.hypot(*(pred[i] - det[j]))) / scale
                        if has_parent:
                            bone = float(np.hypot(*(k[parent, :2] - det[j])))
                            c += bone_weight * abs(bone - refs[lvl]) / refs[lvl]
                        cost[i, j] = c
                perm = solve_assignment(cost)
                identity = cost[0, 0] + cost[1, 1]
                swapped = cost[0, 1] + cost[1, 0]
                if perm == (1, 0) and identity - swapped > min_gain:
                    k[[ja, jb]] = k[[jb, ja]]
                    kb = out[t]["keypoints_body"]          # swap the stored rows too: values move, never re-rounded
                    kb[[ja, jb]] = kb[[jb, ja]]
                    report["swaps"].append([t, name, keypoint_list[ja][2:]])
                    report["counts"][name] += 1
                _remember(0, lvl, t, k[ja, :2])
                _remember(1, lvl, t, k[jb, :2])

    return out, report


def report_json(report) -> str:
    return json.dumps(report)

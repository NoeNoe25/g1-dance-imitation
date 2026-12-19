#!/usr/bin/env python3
"""Convert a GMR retarget result (unitree_g1, 29-DoF pickle) to the 23-DoF CSV
that unitree_rl_mjlab/scripts/csv_to_npz.py reads.

  python gmr_to_csv23.py dance_g1.pkl dance23.csv [--start 0 --end -1 --smooth 5 --z-offset 0]

CSV row = root pos xyz (3), root quat xyzw (4), 23 joint angles = 30 columns.
Dropped from 29-DoF: waist_roll, waist_pitch, L/R wrist_pitch, L/R wrist_yaw.
"""
import argparse, pickle
import numpy as np

DROP_29 = [13, 14, 20, 21, 27, 28]

ap = argparse.ArgumentParser()
ap.add_argument("pkl"); ap.add_argument("csv")
ap.add_argument("--start", type=int, default=0, help="first frame to keep")
ap.add_argument("--end", type=int, default=-1, help="last frame (exclusive), -1 = all")
ap.add_argument("--smooth", type=int, default=0, help="moving-average window in frames (odd, 0 = off)")
ap.add_argument("--z-offset", type=float, default=0.0, help="add to root height if feet float or sink")
ap.add_argument("--settle", type=float, default=0.0, help="seconds of still first frame added at the start")
a = ap.parse_args()

with open(a.pkl, "rb") as f:
  d = pickle.load(f)
fps = float(d.get("fps", 30))
pos = np.asarray(d["root_pos"], float)
quat = np.asarray(d["root_rot"], float)      # xyzw
dof = np.asarray(d["dof_pos"], float)
print(f"loaded {len(pos)} frames @ {fps} fps, dof {dof.shape[1]}")
end = len(pos) if a.end < 0 else a.end
pos, quat, dof = pos[a.start:end], quat[a.start:end], dof[a.start:end]
if dof.shape[1] == 29:
  dof = np.delete(dof, DROP_29, axis=1)
assert dof.shape[1] == 23, f"expected 23 joints after drop, got {dof.shape[1]}"

if a.smooth and a.smooth > 1:
  k = a.smooth | 1
  ker = np.ones(k) / k
  pad = lambda x: np.pad(x, ((k // 2, k // 2), (0, 0)), mode="edge")
  sm = lambda x: np.stack([np.convolve(pad(x)[:, i], ker, "valid") for i in range(x.shape[1])], 1)
  pos, dof = sm(pos), sm(dof)
  # keep quaternion sign continuous, then smooth and renormalise
  for i in range(1, len(quat)):
    if np.dot(quat[i], quat[i - 1]) < 0: quat[i] = -quat[i]
  quat = sm(quat); quat /= np.linalg.norm(quat, axis=1, keepdims=True)

pos[:, 2] += a.z_offset
n0 = int(round(a.settle * fps))
if n0 > 0:
  pos = np.vstack([np.repeat(pos[:1], n0, 0), pos])
  quat = np.vstack([np.repeat(quat[:1], n0, 0), quat])
  dof = np.vstack([np.repeat(dof[:1], n0, 0), dof])

out = np.hstack([pos, quat, dof])
np.savetxt(a.csv, out, delimiter=",", fmt="%.6f")
print(f"wrote {a.csv}: {out.shape[0]} frames x {out.shape[1]} cols ({out.shape[0]/fps:.1f} s @ {fps:g} fps)")
print(f"root z range {pos[:,2].min():.3f}..{pos[:,2].max():.3f} m (G1 pelvis standing is ~0.75-0.8)")

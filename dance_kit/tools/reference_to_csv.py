#!/usr/bin/env python3
"""Organiser reference (reference-R1.json / R2) -> 30-column CSV for csv_to_npz.py.

The reference gives joints (N x 23), base_up (N x 3), stance (N) and fps, but no root
trajectory. We rebuild one with forward kinematics on the G1 23-DoF model:
  * root orientation: smallest rotation taking z-up to base_up (yaw kept at 0)
  * root height: lowest foot contact point sits on the floor (z = 0)
  * root x,y: the stance foot stays where it landed (no sliding)

  python reference_to_csv.py reference-R1.json ~/dance/unitree_rl_mjlab/src/assets/robots/unitree_g1/xmls/g1_23dof.xml out.csv
Then: csv_to_npz.py --robot g1_23dof --input-file out.csv --output-name r1.npz --input-fps 40 --output-fps 40
"""
import json, sys
import numpy as np
import mujoco

ref_path, xml_path, out_csv = sys.argv[1:4]
d = json.load(open(ref_path))
J = np.asarray(d["joints"], float)            # N x 23
up = np.asarray(d["base_up"], float)          # N x 3
N, fps = len(J), d.get("fps", 40)
assert J.shape[1] == 23, J.shape


def stance_lr(s):
  """Return (left_down, right_down) from whatever form a stance entry takes."""
  if isinstance(s, (list, tuple)) and len(s) == 2:
    return bool(s[0]), bool(s[1])
  if isinstance(s, dict):
    return bool(s.get("left", s.get("l", 1))), bool(s.get("right", s.get("r", 1)))
  if isinstance(s, str):
    s = s.lower()
    if s in ("both", "double", "lr", "b"): return True, True
    if s.startswith("l"): return True, False
    if s.startswith("r"): return False, True
    if s in ("none", "air", "flight", "-"): return False, False
  if isinstance(s, (int, float)):            # 0 both, 1 left, 2 right (guess), print below
    return {0: (True, True), 1: (True, False), 2: (False, True)}.get(int(s), (True, True))
  return True, True

st = [stance_lr(s) for s in d.get("stance", [[1, 1]] * N)]
print("stance examples:", d.get("stance", [None])[:3], "->", st[:3])

m = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(m)
names = d.get("joint_order")
jadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names]
feet = {side: [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot{i}_collision") for i in range(1, 5)]
        for side in ("left", "right")}


def quat_from_up(u):
  u = u / np.linalg.norm(u); z = np.array([0, 0, 1.0])
  c = float(np.dot(z, u)); ax = np.cross(z, u); s = np.linalg.norm(ax)
  if s < 1e-9: return np.array([1.0, 0, 0, 0])
  ang = np.arctan2(s, c); ax /= s
  return np.array([np.cos(ang / 2), *(np.sin(ang / 2) * ax)])   # wxyz


rows, root_xy = [], np.zeros(2)
prev = None
for t in range(N):
  qw = quat_from_up(up[t])
  data.qpos[:] = 0; data.qpos[3:7] = qw
  for a, v in zip(jadr, J[t]): data.qpos[a] = v
  mujoco.mj_kinematics(m, data)
  pts = {k: data.geom_xpos[ids].copy() for k, ids in feet.items()}   # root at origin
  low = min(p[:, 2].min() for p in pts.values()) - 0.005
  ctr = {k: p[:, :2].mean(0) for k, p in pts.items()}
  if prev is not None:
    down = [k for k, on in zip(("left", "right"), st[t]) if on and st[t - 1][("left", "right").index(k)]]
    if down:   # keep planted feet still: shift root by how much they moved relative to it
      root_xy = root_xy + np.mean([prev[k] - ctr[k] for k in down], axis=0)
  prev = ctr
  z = -low
  rows.append([root_xy[0], root_xy[1], z, qw[1], qw[2], qw[3], qw[0], *J[t]])   # quat xyzw

out = np.asarray(rows)
np.savetxt(out_csv, out, delimiter=",", fmt="%.6f")
print(f"wrote {out_csv}: {N} frames @ {fps} fps = {N/fps:.1f} s")
print(f"root z {out[:,2].min():.3f}..{out[:,2].max():.3f} m, xy drift {np.linalg.norm(out[-1,:2]):.3f} m")
ps = d.get("pose_starts")
if ps:
  for p in ps:
    q = p.get("qpos") if isinstance(p, dict) else None
    if q: print("pose_start root z (organiser)", round(q[2], 3), " keys", list(p))

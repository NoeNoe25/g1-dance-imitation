#!/usr/bin/env python3
"""Watch an ONNX dance policy in the interactive MuJoCo viewer (approximation of the official runner).

  pip install mujoco onnxruntime numpy
  python play_onnx.py policy.onnx interface.json path/to/unitree_g1/xmls/g1_23dof.xml [--start 0] [--loops 1]
  (--headless N  : run N policy steps without a window, for testing)

Uses interface.json for default pose, action scale, kp/kd, armature, joint limits, 40/400 Hz, reset pose
and the 22.4 s phase. Physics/terrain/noise differ slightly from runner.py, so scores come from runner.py only.
"""
import argparse, json, math, time
import numpy as np, mujoco, onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument("onnx"); ap.add_argument("interface"); ap.add_argument("xml")
ap.add_argument("--start", type=float, default=0.0, help="start time in the routine (s)")
ap.add_argument("--period", type=float, default=None, help="routine length (default R1 from interface)")
ap.add_argument("--headless", type=int, default=0)
a = ap.parse_args()

I = json.load(open(a.interface))
names = I["joint_order"]; D = np.array(I["default_joint_pos"]); S = np.array(I["output"]["scale"])
KP = np.array(I["kp"]); KD = np.array(I["kd"]); LIM = np.array(I["output"]["joint_limits"])
period = a.period or I.get("phase_period_s", {}).get("R1", 22.4)
ctrl_hz, phys_hz = I.get("control_hz", 40), I.get("physics_hz", 400)
TAU = np.array([88 if ("hip_pitch" in n or "hip_yaw" in n or "waist" in n) else 139 if ("hip_roll" in n or "knee" in n)
                else 50 if "ankle" in n else 25 for n in names], float)

spec = mujoco.MjSpec.from_file(a.xml)
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], friction=[0.9, 0.005, 0.0001])
spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1])
m = spec.compile(); m.opt.timestep = 1.0 / phys_hz
jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
qa = np.array([m.jnt_qposadr[j] for j in jid]); va = np.array([m.jnt_dofadr[j] for j in jid])
for v, arm in zip(va, I.get("joint_armature", [])): m.dof_armature[v] = arm
gyro = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
d = mujoco.MjData(m)

sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"]); iname = sess.get_inputs()[0].name


def reset():
  mujoco.mj_resetData(m, d)
  r = I["reset"]; d.qpos[0:3] = r["base_xyz_m"]; d.qpos[3:7] = r["base_quaternion_wxyz"]
  d.qpos[qa] = r["joint_rad"]; mujoco.mj_forward(m, d)
  return np.zeros(23, np.float32)


def obs(last, t):
  w = d.qpos[3:7]; R = np.zeros(9); mujoco.mju_quat2Mat(R, w); R = R.reshape(3, 3)
  g = R.T @ np.array([0, 0, -1.0])
  angv = d.sensordata[m.sensor_adr[gyro]:m.sensor_adr[gyro] + 3] if gyro >= 0 else R.T @ d.qvel[3:6]
  ang = 2 * math.pi * t / period
  o = np.concatenate([angv, g, [0, 0, 0], [math.sin(ang), math.cos(ang)], d.qpos[qa] - D, d.qvel[va], last])
  return o.astype(np.float32)[None]


last = reset(); t = a.start; dec = phys_hz // ctrl_hz


def step():
  global last, t
  act = sess.run(None, {iname: obs(last, t)})[0][0]
  tgt = np.clip(D + S * act, LIM[:, 0], LIM[:, 1])
  for _ in range(dec):
    tau = KP * (tgt - d.qpos[qa]) - KD * d.qvel[va]
    d.qfrc_applied[:] = 0; d.qfrc_applied[va] = np.clip(tau, -TAU, TAU)
    mujoco.mj_step(m, d)
  last = act.astype(np.float32); t += 1.0 / ctrl_hz
  return d.qpos[2] > 0.42


if a.headless:
  for k in range(a.headless):
    if not step(): print(f"fell at t={t:.2f}s"); break
  print(f"ran to t={t:.2f}s, root z {d.qpos[2]:.3f}")
else:
  import mujoco.viewer
  with mujoco.viewer.launch_passive(m, d) as v:
    while v.is_running():
      t0 = time.time()
      ok = step(); v.sync()
      if not ok or t >= period:
        print(("fell" if not ok else "finished") + f" at t={t:.2f}s, restarting"); time.sleep(1.0)
        last = reset(); t = a.start
      time.sleep(max(0, 1.0 / ctrl_hz - (time.time() - t0)))

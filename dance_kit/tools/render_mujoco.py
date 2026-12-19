"""Render an ONNX dance policy on the G1 23-DoF model to an MP4 video (offscreen MuJoCo).

  pip install mujoco onnxruntime numpy      # plus ffmpeg on PATH
  MUJOCO_GL=egl python render_mujoco.py policy.onnx interface.json path/to/g1_23dof.xml out.mp4


Same control loop as dance_kit/tools/play_onnx.py: 40 Hz policy, 400 Hz physics, PD torques."""
import argparse, json, math, subprocess
import numpy as np, mujoco, onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument("onnx"); ap.add_argument("interface"); ap.add_argument("xml"); ap.add_argument("out")
ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=720)
ap.add_argument("--seconds", type=float, default=None)
a = ap.parse_args()

I = json.load(open(a.interface))
names = I["joint_order"]; D = np.array(I["default_joint_pos"]); S = np.array(I["output"]["scale"])
KP = np.array(I["kp"]); KD = np.array(I["kd"]); LIM = np.array(I["output"]["joint_limits"])
period = I.get("phase_period_s", {}).get("R1", 22.4)
ctrl_hz, phys_hz = I.get("control_hz", 40), I.get("physics_hz", 400)
TAU = np.array([88 if ("hip_pitch" in n or "hip_yaw" in n or "waist" in n) else 139 if ("hip_roll" in n or "knee" in n)
                else 50 if "ankle" in n else 25 for n in names], float)

spec = mujoco.MjSpec.from_file(a.xml)
spec.visual.global_.offwidth = a.width; spec.visual.global_.offheight = a.height
spec.visual.quality.shadowsize = 4096
spec.visual.rgba.haze = [0.08, 0.1, 0.15, 1]
spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                 rgb1=[0.16, 0.2, 0.28], rgb2=[0.04, 0.05, 0.08], width=512, height=3072)
spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                 rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], mark=mujoco.mjtMark.mjMARK_EDGE,
                 markrgb=[0.8, 0.8, 0.8], width=300, height=300)
mat = spec.add_material(name="grid", texuniform=True, texrepeat=[5, 5], reflectance=0.2)
mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], friction=[0.9, 0.005, 0.0001], material="grid")
spec.worldbody.add_light(pos=[1, -1, 4], dir=[-0.2, 0.2, -1], castshadow=True, diffuse=[0.8, 0.8, 0.8])
spec.worldbody.add_light(pos=[-2, 2, 3], dir=[0.5, -0.5, -1], castshadow=False, diffuse=[0.3, 0.3, 0.35])
m = spec.compile(); m.opt.timestep = 1.0 / phys_hz
jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
qa = np.array([m.jnt_qposadr[j] for j in jid]); va = np.array([m.jnt_dofadr[j] for j in jid])
for v, arm in zip(va, I.get("joint_armature", [])): m.dof_armature[v] = arm
gyro = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
d = mujoco.MjData(m)
sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"]); iname = sess.get_inputs()[0].name

mujoco.mj_resetData(m, d)
r = I["reset"]; d.qpos[0:3] = r["base_xyz_m"]; d.qpos[3:7] = r["base_quaternion_wxyz"]; d.qpos[qa] = r["joint_rad"]
mujoco.mj_forward(m, d)
last = np.zeros(23, np.float32); t = 0.0; dec = phys_hz // ctrl_hz

def obs():
  R = np.zeros(9); mujoco.mju_quat2Mat(R, d.qpos[3:7]); R = R.reshape(3, 3)
  g = R.T @ np.array([0, 0, -1.0])
  angv = d.sensordata[m.sensor_adr[gyro]:m.sensor_adr[gyro] + 3]
  ang = 2 * math.pi * t / period
  return np.concatenate([angv, g, [0, 0, 0], [math.sin(ang), math.cos(ang)], d.qpos[qa] - D, d.qvel[va], last]).astype(np.float32)[None]

cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance = 2.7; cam.azimuth = 155; cam.elevation = -10
look = d.xpos[pelvis].copy()
ren = mujoco.Renderer(m, a.height, a.width)
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.width}x{a.height}",
                       "-r", str(ctrl_hz), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                       "-preset", "slow", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
dur = a.seconds or period; fell = None
while t < dur:
  look = 0.9 * look + 0.1 * d.xpos[pelvis]; cam.lookat[:] = [look[0], look[1], 0.62]
  ren.update_scene(d, cam); ff.stdin.write(ren.render().tobytes())
  act = sess.run(None, {iname: obs()})[0][0]
  tgt = np.clip(D + S * act, LIM[:, 0], LIM[:, 1])
  for _ in range(dec):
    tau = KP * (tgt - d.qpos[qa]) - KD * d.qvel[va]
    d.qfrc_applied[:] = 0; d.qfrc_applied[va] = np.clip(tau, -TAU, TAU)
    mujoco.mj_step(m, d)
  last = act.astype(np.float32); t += 1.0 / ctrl_hz
  if fell is None and d.qpos[2] < 0.42: fell = t
ff.stdin.close(); ff.wait()
print(f"rendered {t:.2f}s -> {a.out}; " + (f"FELL at {fell:.2f}s" if fell else "no fall, min check ok"))

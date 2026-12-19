#!/usr/bin/env python3
"""Check an ONNX policy against the competition interface before submitting.

  python check_onnx.py policy.onnx --interface interface.json [--obs-dim 80 --act-dim 23 --opset 18]

Checks: opset, single input/output, shapes [*,80] -> [*,23], self-contained
(no external-data files), file size <= 100 MB, runs in onnxruntime, outputs finite,
deterministic. Prints SHA-256 for the submission receipt.
"""
import argparse, hashlib, json, os, sys
import numpy as np
import onnx, onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument("onnx_path")
ap.add_argument("--interface", default=None, help="official interface.json (or interface_guess.json)")
ap.add_argument("--obs-dim", type=int, default=None)
ap.add_argument("--act-dim", type=int, default=None)
ap.add_argument("--opset", type=int, default=None)
a = ap.parse_args()

spec = {}
if a.interface:
  with open(a.interface) as f:
    spec = json.load(f)
  print(f"interface keys: {sorted(spec)}  <- check names if the official file differs")
obs_dim = a.obs_dim or spec.get("obs_dim") or spec.get("num_obs") or 80
act_dim = a.act_dim or spec.get("action_dim") or spec.get("num_actions") or 23
opset = a.opset or spec.get("opset") or spec.get("opset_version") or 18

ok = True
def check(cond, msg):
  global ok
  print(("PASS " if cond else "FAIL ") + msg)
  ok &= bool(cond)

size = os.path.getsize(a.onnx_path)
check(size <= 100 * 1024 * 1024, f"size {size/1e6:.2f} MB <= 100 MB")
m = onnx.load(a.onnx_path, load_external_data=False)
ext = [t.name for t in m.graph.initializer if t.data_location == onnx.TensorProto.EXTERNAL]
check(not ext, f"self-contained (external tensors: {len(ext)})")
onnx.checker.check_model(m)
ops = {o.domain or "ai.onnx": o.version for o in m.opset_import}
check(ops.get("ai.onnx") == opset, f"opset ai.onnx = {ops.get('ai.onnx')} (want {opset})")
check(len(m.graph.input) == 1 and len(m.graph.output) == 1,
      f"1 input / 1 output (got {len(m.graph.input)} / {len(m.graph.output)})")

sess = ort.InferenceSession(a.onnx_path, providers=["CPUExecutionProvider"])
inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
print(f"input  {inp.name} {inp.shape} {inp.type}\noutput {out.name} {out.shape} {out.type}")
check(inp.shape[-1] == obs_dim, f"input last dim {inp.shape[-1]} == {obs_dim}")
rng = np.random.default_rng(0)
x = rng.standard_normal((1, obs_dim)).astype(np.float32)
y1 = sess.run(None, {inp.name: x})[0]
y2 = sess.run(None, {inp.name: x})[0]
check(y1.shape == (1, act_dim), f"output shape {y1.shape} == (1, {act_dim})")
check(np.isfinite(y1).all(), "outputs finite")
check(np.array_equal(y1, y2), "deterministic")
z = sess.run(None, {inp.name: np.zeros((1, obs_dim), np.float32)})[0]
print(f"action at zero obs: min {z.min():.3f} max {z.max():.3f} (should be small, near the default pose)")

h = hashlib.sha256(open(a.onnx_path, "rb").read()).hexdigest()
print(f"SHA-256 {h}  {os.path.basename(a.onnx_path)}")
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)

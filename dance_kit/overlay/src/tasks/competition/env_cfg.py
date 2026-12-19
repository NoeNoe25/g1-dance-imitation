"""Env config: BeyondMimic-style tracking rewards + competition actor obs."""
import json, os
from pathlib import Path

from mjlab.envs import mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from src.tasks.tracking.config.g1_23dof.env_cfgs import unitree_g1_23dof_flat_tracking_env_cfg
from . import obs as cobs

_REPO = Path(__file__).resolve().parents[3]


def load_interface() -> dict:
  p = os.environ.get("COMP_INTERFACE", str(_REPO / "interface_guess.json"))
  with open(p) as f:
    return json.load(f)


def _term(name: str, scale: float, play: bool) -> ObservationTermCfg:
  noise = (lambda a: None if play else Unoise(n_min=-a, n_max=a))
  if name == "base_ang_vel":
    return ObservationTermCfg(func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"},
                              scale=scale, noise=noise(0.2))
  if name == "projected_gravity":
    return ObservationTermCfg(func=mdp.projected_gravity, scale=scale, noise=noise(0.05))
  if name == "zeros_command":
    return ObservationTermCfg(func=cobs.zeros_command, params={"size": 3})
  if name == "joint_pos_rel":
    return ObservationTermCfg(func=mdp.joint_pos_rel, params={"biased": True}, scale=scale, noise=noise(0.01))
  if name == "joint_vel":
    return ObservationTermCfg(func=mdp.joint_vel_rel, scale=scale, noise=noise(0.5))
  if name == "last_action":
    return ObservationTermCfg(func=mdp.last_action, scale=scale)
  if name == "phase_sin_cos":
    return ObservationTermCfg(func=cobs.phase_sin_cos, params={"command_name": "motion"})
  raise ValueError(f"unknown obs term {name!r}: add it to src/tasks/competition/env_cfg.py")


def comp_dance_env_cfg(play: bool = False):
  spec = load_interface()
  cfg = unitree_g1_23dof_flat_tracking_env_cfg(has_state_estimation=False, play=play)
  terms = {}
  for t in spec["obs_layout"]:
    terms[t["name"]] = _term(t["name"], float(t.get("scale", 1.0)), play)
  cfg.observations["actor"] = ObservationGroupCfg(
    terms=terms, concatenate_terms=True, enable_corruption=not play)
  act = cfg.actions["joint_pos"]
  assert isinstance(act, JointPositionActionCfg)
  s = spec.get("action", {}).get("scale")
  if isinstance(s, (int, float)):
    act.scale = float(s)
  # Competition timing: policy 40 Hz, physics 400 Hz (handoff p.11).
  phys = float(spec.get("physics_dt", 0.0025)); ctrl = float(spec.get("control_dt", 0.025))
  cfg.sim.mujoco.timestep = phys
  cfg.decimation = int(round(ctrl / phys))
  cfg.episode_length_s = max(cfg.episode_length_s, float(spec.get("routine_s", 22.4)) + 2.0)
  # Extra robustness for the hidden portal environments (COMP_ROBUST=1).
  level = int(os.environ.get("COMP_ROBUST", "0"))
  # level 1 = moderate, level 2 = harsh
  P = {1: dict(push=0.8, every=(1.0, 2.5), fric=(0.25, 1.2), gain=(0.8, 1.2), com=0.07),
       2: dict(push=1.0, every=(0.8, 2.0), fric=(0.2, 1.2), gain=(0.75, 1.25), com=0.08)}.get(level)
  if P and not play:
    from mjlab.envs.mdp import dr
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    cfg.events["pd_gains"] = EventTermCfg(
      mode="startup", func=dr.pd_gains,
      params={"kp_range": P["gain"], "kd_range": P["gain"], "asset_cfg": SceneEntityCfg("robot")})
    push = cfg.events["push_robot"]
    vr = dict(push.params["velocity_range"])
    vr["x"] = (-P["push"], P["push"]); vr["y"] = (-P["push"], P["push"])
    push.params["velocity_range"] = vr
    push.interval_range_s = P["every"]
    cfg.events["foot_friction"].params["ranges"] = P["fric"]
    if "base_com" in cfg.events:
      cfg.events["base_com"].params["ranges"] = {i: (-P["com"], P["com"]) for i in range(3)}
  if play:
    cfg.events.pop("push_robot", None)
  return cfg

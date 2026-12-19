"""Competition dance-imitation task (G1 23-DoF, configurable 80-dim actor obs).

Registers:
  Comp-G1-23DOF-Dance        (train)
The actor observation layout comes from the JSON file in env var COMP_INTERFACE
(default: interface_guess.json in the repo root). Change the JSON, not the code.
"""
from mjlab.tasks.registry import register_mjlab_task
from src.tasks.tracking.rl import MotionTrackingOnPolicyRunner
from src.tasks.tracking.config.g1_23dof.rl_cfg import unitree_g1_23dof_tracking_ppo_runner_cfg
from .env_cfg import comp_dance_env_cfg

register_mjlab_task(
  task_id="Comp-G1-23DOF-Dance",
  env_cfg=comp_dance_env_cfg(play=False),
  play_env_cfg=comp_dance_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

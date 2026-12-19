"""Extra observation terms for the competition interface."""
import math
import torch


def zeros_command(env, size: int = 3) -> torch.Tensor:
  return torch.zeros(env.num_envs, size, device=env.device)


def phase_sin_cos(env, command_name: str = "motion") -> torch.Tensor:
  """Clip progress phase in [0,1): sin/cos(2*pi*t/T). Must match the official runner."""
  cmd = env.command_manager.get_term(command_name)
  phase = cmd.time_steps.float() / float(max(cmd.motion.time_step_total, 1))
  ang = 2.0 * math.pi * phase
  return torch.stack([torch.sin(ang), torch.cos(ang)], dim=-1)

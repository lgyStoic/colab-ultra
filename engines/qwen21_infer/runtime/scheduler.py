"""Indexed flow-matching Euler steps on the distilled sigma grid."""

import torch

from ..config import QwenImage21TurboScheduleConfig


class QwenImage21TurboScheduler:
    def __init__(self, config=None):
        self.config = config or QwenImage21TurboScheduleConfig()
        sigmas = (*self.config.sample_sigmas, 0.0)
        if len(sigmas) < 2 or not all(1 >= a > b >= 0 for a, b in zip(sigmas, sigmas[1:])):
            raise ValueError("sample_sigmas must decrease in (0, 1]")
        self.sigmas = torch.tensor(sigmas, dtype=torch.float32, device="cpu")
        self.timesteps = self.sigmas[:-1] * self.config.num_train_timesteps
        self.num_inference_steps = len(sigmas) - 1

    def step(self, noise_pred, step_index, latents):
        if not 0 <= step_index < self.num_inference_steps:
            raise IndexError(f"Step {step_index} outside sampling grid")
        delta = self.sigmas[step_index + 1] - self.sigmas[step_index]
        return (latents.float() + delta * noise_pred.float()).to(latents.dtype)

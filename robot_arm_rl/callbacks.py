"""Training callbacks for rolling success metrics and curriculum progression."""
from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


def _iter_wrapper_chain(env: Any):
    cur = env
    while cur is not None:
        yield cur
        cur = getattr(cur, "env", None)


class SuccessMetricsCallback(BaseCallback):
    """Logs rolling episode success rate, return, length, and action jerk to TensorBoard."""

    def __init__(self, window_size: int = 100, log_freq: int = 1000, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.window_size = int(window_size)
        self.log_freq = int(log_freq)
        self._successes: deque[float] = deque(maxlen=self.window_size)
        self._returns: deque[float] = deque(maxlen=self.window_size)
        self._lengths: deque[float] = deque(maxlen=self.window_size)
        self._jerks: deque[float] = deque(maxlen=self.window_size)
        self._last_logged_step = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "action_jerk" in info:
                self._jerks.append(float(info["action_jerk"]))
            ep_info = info.get("episode")
            if ep_info is not None:
                if "is_success" in info:
                    self._successes.append(float(info["is_success"]))
                elif "is_success" in ep_info:
                    self._successes.append(float(ep_info["is_success"]))
                self._returns.append(float(ep_info["r"]))
                self._lengths.append(float(ep_info["l"]))

        if self.num_timesteps - self._last_logged_step >= self.log_freq:
            self._last_logged_step = self.num_timesteps
            if self._successes:
                self.logger.record("train/success_rate", float(np.mean(self._successes)))
            if self._returns:
                self.logger.record("train/ep_rew_mean", float(np.mean(self._returns)))
            if self._lengths:
                self.logger.record("train/ep_len_mean", float(np.mean(self._lengths)))
            if self._jerks:
                self.logger.record("train/action_jerk_mean", float(np.mean(self._jerks)))
        return True


class CurriculumCallback(BaseCallback):
    """Advances curriculum and reward-shaping progress from 0.0 to 1.0 over training."""

    def __init__(self, total_timesteps: int, update_freq: int = 2000, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.total_timesteps = max(1, int(total_timesteps))
        self.update_freq = int(update_freq)
        self._last_update_step = -update_freq

    def _apply_progress(self, progress: float) -> None:
        vec_env = self.training_env
        envs = getattr(vec_env, "envs", None)
        if envs is not None:
            for env in envs:
                for wrapper in _iter_wrapper_chain(env):
                    if hasattr(wrapper, "set_progress"):
                        wrapper.set_progress(progress)
        else:
            # SubprocVecEnv fallback: call exposed helper if present
            try:
                vec_env.env_method("set_progress", progress)
            except AttributeError:
                pass

    def _on_training_start(self) -> None:
        self._apply_progress(0.0)

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_update_step >= self.update_freq:
            self._last_update_step = self.num_timesteps
            progress = min(1.0, float(self.num_timesteps) / float(self.total_timesteps))
            self._apply_progress(progress)
            self.logger.record("train/curriculum_progress", progress)
        return True

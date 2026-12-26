"""Dataclass-backed YAML configuration management and run metadata utilities."""
from __future__ import annotations

import json
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EnvConfig:
    env_id: str = "FetchReach-v4"
    n_envs: int = 4
    vec_env_type: str = "dummy"  # "dummy" or "subproc"
    reward_type: str = "sparse"  # "sparse" or "dense"


@dataclass
class AlgoConfig:
    name: str = "sac"  # "sac", "td3", "tqc", "ddpg", "ppo"
    learning_rate: float = 1e-3
    batch_size: int = 256
    buffer_size: int = 1_000_000
    learning_starts: int = 1000
    gamma: float = 0.95
    tau: float = 0.05
    train_freq: int = 1
    gradient_steps: int = 1
    ent_coef: str | float = "auto"
    net_arch: list[int] = field(default_factory=lambda: [256, 256])
    # PPO-specific
    n_steps: int = 2048
    n_epochs: int = 10
    clip_range: float = 0.2
    gae_lambda: float = 0.95
    # TQC-specific
    top_quantiles_to_drop_per_net: int = 2
    n_quantiles: int = 25
    # Multi-modal vision extractor
    features_dim: int = 256
    # Observation normalization (used when HER is off or for PPO)
    vec_normalize: bool = False


@dataclass
class HerConfig:
    enabled: bool = False
    n_sampled_goal: int = 4
    goal_selection_strategy: str = "future"  # "future", "final", "episode"


@dataclass
class WrapperConfig:
    action_smoothing: float = 0.0
    smoothness_penalty: float = 0.0
    reward_shaping_weight: float = 0.0
    reward_shaping_final_weight: float = 0.0
    grasp_bonus: float = 0.0
    obs_noise_std: float = 0.0
    domain_randomization: bool = False
    mass_range: tuple[float, float] = (0.75, 1.5)
    friction_range: tuple[float, float] = (0.7, 1.4)
    damping_range: tuple[float, float] = (0.85, 1.15)
    curriculum: bool = False
    curriculum_min_scale: float = 0.35
    use_images: bool = False
    image_size: int = 84
    camera_name: str | None = "external_camera_0"


@dataclass
class TrainConfig:
    total_timesteps: int = 100_000
    seed: int = 0
    eval_freq: int = 10_000
    eval_episodes: int = 20
    checkpoint_freq: int = 50_000
    save_replay_buffer: bool = False
    out_dir: str = "runs"
    device: str = "auto"
    run_name: str | None = None


@dataclass
class ExperimentConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    algo: AlgoConfig = field(default_factory=AlgoConfig)
    her: HerConfig = field(default_factory=HerConfig)
    wrappers: WrapperConfig = field(default_factory=WrapperConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self) -> None:
        valid_algos = {"sac", "td3", "tqc", "ddpg", "ppo"}
        algo = self.algo.name.lower()
        if algo not in valid_algos:
            raise ValueError(f"Unsupported algo '{self.algo.name}'. Choose from {sorted(valid_algos)}.")
        self.algo.name = algo

        if self.her.enabled and algo == "ppo":
            raise ValueError("HER requires an off-policy algorithm (sac, td3, tqc, or ddpg).")

        if self.env.n_envs < 1:
            raise ValueError(f"n_envs must be >= 1, got {self.env.n_envs}.")
        if self.env.vec_env_type not in {"dummy", "subproc"}:
            raise ValueError(f"vec_env_type must be 'dummy' or 'subproc', got '{self.env.vec_env_type}'.")
        if not (0.0 <= self.wrappers.action_smoothing < 1.0):
            raise ValueError("action_smoothing must be in [0.0, 1.0).")
        if self.wrappers.obs_noise_std < 0.0:
            raise ValueError("obs_noise_std must be >= 0.0.")
        if not (0.0 < self.wrappers.curriculum_min_scale <= 1.0):
            raise ValueError("curriculum_min_scale must be in (0.0, 1.0].")

    def run_tag(self) -> str:
        if self.train.run_name:
            return self.train.run_name
        parts = [self.algo.name]
        if self.her.enabled:
            parts.append("her")
        if self.wrappers.curriculum:
            parts.append("curr")
        if self.wrappers.domain_randomization:
            parts.append("dr")
        if self.wrappers.use_images:
            parts.append("vis")
        return "_".join(parts)

    def run_dir(self) -> Path:
        return Path(self.train.out_dir) / self.env.env_id / self.run_tag() / f"seed{self.train.seed}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # Convert tuples to lists for clean YAML serialization
        for key in ("mass_range", "friction_range", "damping_range"):
            data["wrappers"][key] = list(data["wrappers"][key])
        return data

    def save_yaml(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
        return path


def _update_dataclass(instance: Any, updates: dict[str, Any]) -> Any:
    for key, val in updates.items():
        if not hasattr(instance, key):
            raise ValueError(f"Unknown configuration key '{key}' for {type(instance).__name__}.")
        if val is None:
            continue
        current = getattr(instance, key)
        if isinstance(current, tuple) and isinstance(val, list):
            val = tuple(float(x) for x in val)
        setattr(instance, key, val)
    return instance


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, dict[str, Any]] | None = None,
) -> ExperimentConfig:
    """Load an ExperimentConfig from optional YAML file and apply nested overrides."""
    cfg = ExperimentConfig()
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        for section_name, section_vals in raw.items():
            if not hasattr(cfg, section_name):
                raise ValueError(f"Unknown config section '{section_name}' in {path}.")
            if isinstance(section_vals, dict):
                _update_dataclass(getattr(cfg, section_name), section_vals)

    if overrides:
        for section_name, section_vals in overrides.items():
            if not hasattr(cfg, section_name) or not section_vals:
                continue
            _update_dataclass(getattr(cfg, section_name), section_vals)

    cfg.validate()
    return cfg


def save_run_metadata(out_dir: Path, cfg: ExperimentConfig) -> Path:
    """Persist resolved config and runtime environment metadata alongside checkpoints."""
    cfg.save_yaml(out_dir / "config.yaml")
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "run_tag": cfg.run_tag(),
        "env_id": cfg.env.env_id,
        "algo": cfg.algo.name,
        "her": cfg.her.enabled,
        "seed": cfg.train.seed,
    }
    meta_path = out_dir / "metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta_path

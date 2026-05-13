"""MetaWorld benchmark implementation (MT10 / MT50).

Tabletop manipulation suite using MuJoCo. Action space is 4-D
``[dx, dy, dz, gripper]``. Our action heads output 7-D
``[dx, dy, dz, drx, dry, drz, gripper]`` for compatibility with the LIBERO
training pipeline — we ignore the 3 rotation channels at step time.

Camera: ``corner`` (a fixed corner-of-table view) at 256x256, matched to LIBERO.

Success: ``info["success"]`` (1.0 indicates task complete).

Non-obvious behaviors:
  - **MetaWorld v2 API**: ``env.set_task(task_obj)`` MUST be called before
    each ``env.reset()`` for task-conditioned envs. The benchmark loops over
    pre-sampled tasks per episode index, deterministic given seed.
  - **Action range**: MetaWorld actions are in [-1, 1]; gripper is
    continuous (-1 = open, +1 = close). We do not binarize.
  - **Observation**: 39-D state vector. We include only the first 4-D
    (xyz + 1 placeholder) padded to 8-D for LIBERO compatibility. Adjust if
    the head expects full state.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from vla_eval.benchmarks.base import StepBenchmark, StepResult
from vla_eval.specs import (
    GRIPPER_CLOSE_POS,
    IMAGE_RGB,
    LANGUAGE,
    POSITION_DELTA,
    ROTATION_EULER,
    STATE_EEF_POS_QUAT_GRIP,
    DimSpec,
)
from vla_eval.types import Action, EpisodeResult, Observation, Task

# EGL for headless rendering (matches LIBERO setup)
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

# MetaWorld 3.0 uses v3 task IDs. We don't hardcode them — discover via
# metaworld.MT10().train_classes.keys() at init.

# MT50 = full MetaWorld suite. Populated lazily from metaworld package.
DEFAULT_RESOLUTION = (256, 256)
DEFAULT_CAMERA = "corner"


class MetaWorldBenchmark(StepBenchmark):
    """MetaWorld manipulation benchmark.

    Args:
        suite: ``"mt10"`` (default), ``"mt50"``, or ``"ml10"``.
        tasks: Override task list (e.g. ``["reach-v2"]`` for single-task).
        episodes_per_task: Number of episodes per task (default 50).
        max_episode_steps: Max steps per episode (default 200).
        render_resolution: ``(W, H)`` for rendered images (default 256x256).
        camera_name: MuJoCo camera name (default ``"corner"``).
        seed: Random seed for env init + task sampling.
    """

    def __init__(
        self,
        suite: str = "mt10",
        tasks: list[str] | None = None,
        episodes_per_task: int = 50,
        max_episode_steps: int = 200,
        render_resolution: list[int] | tuple[int, int] = DEFAULT_RESOLUTION,
        camera_name: str = DEFAULT_CAMERA,
        seed: int = 7,
    ) -> None:
        super().__init__()
        self.suite = suite
        self.episodes_per_task = episodes_per_task
        self.max_episode_steps = max_episode_steps
        self.render_resolution = tuple(render_resolution)
        self.camera_name = camera_name
        self.seed = seed
        self._explicit_tasks = tasks

        self._env = None
        self._task_classes: dict[str, Any] | None = None
        self._tasks_by_env: dict[str, list[Any]] | None = None
        self._current_env_name: str | None = None
        self._step_count: int = 0
        self._last_image: np.ndarray | None = None

    def _init_metaworld(self) -> None:
        """Lazy-import metaworld (heavy)."""
        if self._task_classes is not None:
            return
        import metaworld

        if self.suite == "mt10":
            ml = metaworld.MT10(seed=self.seed)
        elif self.suite == "mt50":
            ml = metaworld.MT50(seed=self.seed)
        elif self.suite == "ml10":
            ml = metaworld.ML10(seed=self.seed)
        else:
            raise ValueError(f"Unknown suite: {self.suite}")

        self._task_classes = dict(ml.train_classes)
        self._tasks_by_env = {}
        for t in ml.train_tasks:
            self._tasks_by_env.setdefault(t.env_name, []).append(t)

    def cleanup(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None

    def get_tasks(self) -> list[Task]:
        self._init_metaworld()
        assert self._task_classes is not None
        names = self._explicit_tasks or list(self._task_classes.keys())
        out: list[Task] = []
        for env_name in names:
            if env_name not in self._task_classes:
                raise ValueError(f"Task {env_name!r} not in {self.suite}")
            out.append({
                "name": env_name,
                "env_name": env_name,
                "language": _humanize(env_name),
            })
        return out

    def reset(self, task: Task) -> Any:
        self._init_metaworld()
        assert self._task_classes is not None and self._tasks_by_env is not None
        env_name = task["env_name"]

        if self._env is None or self._current_env_name != env_name:
            if self._env is not None:
                try:
                    self._env.close()
                except Exception:
                    pass
            EnvCls = self._task_classes[env_name]
            # MetaWorld 3.0 envs accept render args at init.
            self._env = EnvCls(
                render_mode="rgb_array",
                camera_name=self.camera_name,
                height=self.render_resolution[1],
                width=self.render_resolution[0],
            )
            self._current_env_name = env_name

        # Pick deterministic task variant based on episode index
        variants = self._tasks_by_env[env_name]
        ep_idx = getattr(self, "_episode_counter", {}).get(env_name, 0)
        variant = variants[ep_idx % len(variants)]
        if not hasattr(self, "_episode_counter"):
            self._episode_counter = {}
        self._episode_counter[env_name] = ep_idx + 1
        self._env.set_task(variant)

        # gymnasium API: reset returns (obs, info)
        out = self._env.reset()
        obs = out[0] if isinstance(out, tuple) else out

        self._step_count = 0
        self._last_image = self._render_rgb()
        return obs

    def step(self, action: Action) -> StepResult:
        raw = action.get("actions", action.get("action"))
        if isinstance(raw, np.ndarray):
            raw = raw.tolist()
        assert len(raw) >= 4, f"Action must be ≥4-D, got {len(raw)}"

        # Map our 7-D action [dx, dy, dz, drx, dry, drz, gripper] →
        # MetaWorld 4-D [dx, dy, dz, gripper]. Discard rotation.
        if len(raw) == 7:
            mw_action = np.array([raw[0], raw[1], raw[2], raw[6]], dtype=np.float32)
        else:
            mw_action = np.array(raw[:4], dtype=np.float32)

        # Clip to MetaWorld action range [-1, 1]
        mw_action = np.clip(mw_action, -1.0, 1.0)

        assert self._env is not None
        out = self._env.step(mw_action)
        # Handle gym vs gymnasium return signature
        if len(out) == 4:
            obs, reward, done, info = out
            terminated, truncated = done, False
        else:
            obs, reward, terminated, truncated, info = out

        self._step_count += 1
        timeout = self._step_count >= self.max_episode_steps
        done = bool(terminated or truncated or timeout)
        self._last_image = self._render_rgb()
        return StepResult(obs=obs, reward=float(reward), done=done, info=info)

    def make_obs(self, raw_obs: Any, task: Task) -> Observation:
        # raw_obs is MetaWorld 39-D state vector
        # Cached image lives on self._last_image (rendered in reset/step)
        img = self._last_image if self._last_image is not None else self._render_rgb()
        # Pad / project state to 8-D LIBERO shape so existing heads/cache work:
        #   [eef_x, eef_y, eef_z, gripper_pos] from MetaWorld obs[:4],
        #   pad rest with 0 to get 8-D.
        state8 = np.zeros(8, dtype=np.float32)
        state_arr = np.asarray(raw_obs, dtype=np.float32).flatten()
        n_copy = min(state_arr.shape[0], 8)
        state8[:n_copy] = state_arr[:n_copy]
        return {
            "images": {"corner": img},
            "state": state8,
            "task_description": task.get("language", _humanize(task["env_name"])),
        }

    def check_done(self, step_result: StepResult) -> bool:
        return step_result.done

    def get_step_result(self, step_result: StepResult) -> EpisodeResult:
        # MetaWorld returns success as 1.0/0.0 in info["success"]
        success = float(step_result.info.get("success", 0.0)) >= 0.5
        return {"success": bool(success)}

    def get_metadata(self) -> dict[str, Any]:
        return {"max_steps": self.max_episode_steps, "suite": self.suite}

    def get_action_spec(self) -> dict[str, DimSpec]:
        return {
            "position": POSITION_DELTA,
            "rotation": ROTATION_EULER,  # ignored — pad to 7-D
            "gripper": GRIPPER_CLOSE_POS,
        }

    def get_observation_spec(self) -> dict[str, DimSpec]:
        return {
            "corner": IMAGE_RGB,
            "state": STATE_EEF_POS_QUAT_GRIP,
            "language": LANGUAGE,
        }

    def _render_rgb(self) -> np.ndarray:
        """Render the current environment to an RGB image at the configured resolution.

        MetaWorld 3.0 returns RGB uint8 of shape (H, W, 3) in "natural" orientation
        (no flip needed) when env was created with ``render_mode="rgb_array"``.
        """
        assert self._env is not None
        img = self._env.render()
        return np.ascontiguousarray(img).astype(np.uint8)


def _humanize(env_name: str) -> str:
    """Convert ``"pick-place-v2"`` → ``"pick place"``."""
    base = env_name.replace("-v2", "").replace("-", " ")
    return base

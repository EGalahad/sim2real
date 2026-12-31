"""C11 shared-library inference wrapper for the heuristic-humanoid G1 tracker (g1.c)."""

from __future__ import annotations

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from typing import Dict, Tuple, Union

import numpy as np

OBS_WIDTH = 763
NUM_JOINTS = 29


@lru_cache(maxsize=8)
def _load_g1_library(source_path: str) -> ct.CDLL:
    source = Path(source_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Heuristic tracker source/library not found: {source}")

    if source.suffix.lower() in {".so", ".dylib", ".dll"}:
        target = source
    else:
        version = sha256(source.read_bytes()).hexdigest()[:20]
        win = sys.platform == "win32"
        cache = Path(
            os.environ.get("G1_CACHE", Path.home() / ".cache" / "g1-tracker")
        ).expanduser().resolve()
        cache.mkdir(parents=True, exist_ok=True)
        suffix = ".dll" if win else ".dylib" if sys.platform == "darwin" else ".so"
        target = cache / f"{sys.platform}-{platform.machine()}-{version}{suffix}"
        if not target.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                output = Path(tmp) / ("tracker" + suffix)
                env = dict(os.environ)
                flags = ["-O3", "-std=c11", "-fno-math-errno", "-march=native"]
                if win:
                    env.setdefault("ZIG_GLOBAL_CACHE_DIR", str(cache / "zig"))
                    cmd = [
                        sys.executable,
                        "-m",
                        "ziglang",
                        "cc",
                        "-target",
                        "x86_64-windows-gnu",
                        "-shared",
                    ]
                else:
                    cmd = [
                        env.get("CC", "cc"),
                        "-fPIC",
                        "-dynamiclib" if sys.platform == "darwin" else "-shared",
                    ]
                    if platform.machine() in {"arm64", "aarch64"}:
                        flags.remove("-march=native")
                try:
                    subprocess.run(
                        cmd + flags + [str(source), "-o", str(output)] + ([] if win else ["-lm"]),
                        env=env,
                        cwd=tmp,
                        check=True,
                    )
                except (OSError, subprocess.CalledProcessError) as exc:
                    raise RuntimeError(
                        f"Failed to compile heuristic tracker C source {source}"
                    ) from exc
                try:
                    os.replace(output, target)
                except OSError:
                    if not target.is_file():
                        raise

    lib = ct.CDLL(str(target))
    ptr = ct.c_void_p
    for name, argtypes, restype in [
        ("g1_bytes", [], ct.c_int),
        ("g1_reset", [ptr], None),
        ("g1_scale", [ptr, ptr], None),
        ("g1_step", [ptr, ptr, ptr], ct.c_int),
    ]:
        func = getattr(lib, name)
        func.argtypes = argtypes
        func.restype = restype
    return lib


class HeuristicHumanoidCModule:
    """Stateful inference module wrapping the compiled g1.c feedback controller."""

    def __init__(self, source_path: str, *, obs_key: str = "policy") -> None:
        self.source_path = str(Path(source_path).expanduser().resolve())
        self.obs_key = obs_key
        self._lib = _load_g1_library(self.source_path)
        self._memory = ct.create_string_buffer(self._lib.g1_bytes())
        self.neutral = np.empty(NUM_JOINTS, dtype=np.float64)
        self.scale = np.empty(NUM_JOINTS, dtype=np.float64)
        self._lib.g1_scale(self.neutral.ctypes.data, self.scale.ctypes.data)
        self.neutral.flags.writeable = False
        self.scale.flags.writeable = False
        self.in_keys = [self.obs_key]
        self.out_keys = ["action"]
        self.reset()

    def reset(self) -> None:
        self._lib.g1_reset(self._memory)

    def _extract_obs(self, input_dict: Dict[Union[str, Tuple[str, str]], np.ndarray]) -> np.ndarray:
        if self.obs_key in input_dict:
            raw = input_dict[self.obs_key]
        elif "obs" in input_dict:
            raw = input_dict["obs"]
        else:
            raise KeyError(
                f"Missing observation key {self.obs_key!r} (available: {list(input_dict.keys())})"
            )
        obs = np.require(raw, dtype=np.float64, requirements=("C", "A"))
        if obs.ndim == 2 and obs.shape == (1, OBS_WIDTH):
            obs = np.ascontiguousarray(obs[0], dtype=np.float64)
        if obs.shape != (OBS_WIDTH,) or not np.isfinite(obs).all():
            raise ValueError(
                f"HeuristicHumanoidCModule expects finite obs with shape ({OBS_WIDTH},), got {obs.shape}"
            )
        if np.linalg.norm(obs[61:64]) < 1e-8:
            raise ValueError("Projected gravity must be a nonzero direction")
        return obs

    def __call__(
        self, input_dict: Dict[Union[str, Tuple[str, str]], np.ndarray]
    ) -> Dict[Union[str, Tuple[str, str]], np.ndarray]:
        obs = self._extract_obs(input_dict)
        targets = np.empty(NUM_JOINTS, dtype=np.float64)
        rc = self._lib.g1_step(self._memory, obs.ctypes.data, targets.ctypes.data)
        if rc != 0:
            self.reset()
            raise FloatingPointError("Invalid motor target from g1_step; controller history reset")
        normalized_action = (targets - self.neutral) / self.scale
        return {"action": normalized_action.astype(np.float32)}

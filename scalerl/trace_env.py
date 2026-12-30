"""Gymnasium environment for cache eviction replay on real or synthetic traces."""

from __future__ import annotations

import tempfile
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces

    _GYM_AVAILABLE = True
except ImportError:
    gym = None
    spaces = None
    _GYM_AVAILABLE = False

from scalerl.config import TraceEnvConfig

_Base = gym.Env if _GYM_AVAILABLE else object

ACTION_NAMES = ("LRU", "LFU", "FIFO", "SIZE")


def _require_libcachesim():
    """Import libcachesim only when trace replay actually needs it."""
    try:
        import libcachesim as lcs
    except ImportError as exc:
        raise ImportError(
            "libcachesim is required for trace replay. Install it with "
            "`pip install libcachesim` (and system GLib if needed)."
        ) from exc
    return lcs


class TraceCacheEnv(_Base):
    """Choose an eviction strategy for each object admitted to a byte-bounded cache."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        reader: Any | None = None,
        *,
        trace_uri: str | None = None,
        trace_type: str = "ORACLE_GENERAL_TRACE",
        config: TraceEnvConfig | None = None,
    ):
        super().__init__()
        self.cfg = config or TraceEnvConfig()
        if self.cfg.cache_size_bytes < 1:
            raise ValueError("cache_size_bytes must be positive")
        if reader is None:
            if trace_uri is None:
                raise ValueError("Provide reader or trace_uri")
            lcs = _require_libcachesim()
            source = lcs.TraceReader(
                trace=trace_uri,
                trace_type=getattr(lcs.TraceType, trace_type),
                reader_init_params=lcs.ReaderInitParam(ignore_obj_size=False),
            )
            source_path = Path(source.trace_path)
            if source.is_zstd_file:
                try:
                    import zstandard
                except ImportError as exc:
                    raise ImportError(
                        "zstandard is required to decompress compressed traces."
                    ) from exc
                self._tempdir = tempfile.TemporaryDirectory(prefix="scalerl-trace-env-")
                decompressed = Path(self._tempdir.name) / "trace.bin"
                with source_path.open("rb") as compressed, decompressed.open("wb") as raw:
                    zstandard.ZstdDecompressor().copy_stream(compressed, raw)
                reader = lcs.TraceReader(
                    trace=str(decompressed),
                    trace_type=getattr(lcs.TraceType, trace_type),
                    reader_init_params=lcs.ReaderInitParam(ignore_obj_size=False),
                )
            else:
                reader = source

        self.reader = reader
        self.cache: OrderedDict[int, dict[str, float | int]] = OrderedDict()
        self.cache_bytes = 0
        self.step_count = 0
        self.request_count = 0
        self.hits = 0
        self._hits_window: list[float] = []
        self._iterator: Iterator[Any] | None = None

        if _GYM_AVAILABLE:
            self.action_space = spaces.Discrete(len(ACTION_NAMES))
            self.observation_space = spaces.Box(
                low=np.zeros(6, dtype=np.float32),
                high=np.ones(6, dtype=np.float32),
                dtype=np.float32,
            )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None and _GYM_AVAILABLE:
            super().reset(seed=seed)

        self.reader.reset()
        self.cache.clear()
        self.cache_bytes = 0
        self.step_count = 0
        self.request_count = 0
        self.hits = 0
        self._hits_window.clear()
        self._iterator = iter(self.reader)

        for _ in range(self.cfg.warmup_steps):
            request = self._next_request()
            if request is None:
                break
            self._process_request(request, action=0)

        self.request_count = 0
        self.hits = 0
        return self._observation(), self._info()

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if action not in range(len(ACTION_NAMES)):
            raise ValueError(
                f"Invalid action {action}; expected 0-{len(ACTION_NAMES) - 1}"
            )

        request = self._next_request()
        if request is None:
            return self._observation(), 0.0, True, False, self._info()

        hit = self._process_request(request, action)
        reward = self.cfg.hit_reward if hit else self.cfg.miss_penalty
        self.step_count += 1
        self.request_count += 1
        if hit:
            self.hits += 1

        self._hits_window.append(1.0 if hit else 0.0)
        if len(self._hits_window) > 100:
            self._hits_window.pop(0)

        truncated = self.step_count >= self.cfg.max_steps
        return self._observation(request=request), float(reward), False, truncated, self._info()

    def _next_request(self) -> Any | None:
        if self._iterator is None:
            return None
        try:
            return next(self._iterator)
        except StopIteration:
            return None

    def _process_request(self, request: Any, action: int) -> bool:
        obj_id = int(request.obj_id)
        obj_size = max(1, int(request.obj_size))

        if obj_id in self.cache:
            metadata = self.cache.pop(obj_id)
            metadata["frequency"] = int(metadata["frequency"]) + 1
            metadata["last_request"] = self.request_count
            self.cache[obj_id] = metadata
            hit = True
        else:
            hit = False
            while self.cache_bytes + obj_size > self.cfg.cache_size_bytes and self.cache:
                victim = self._eviction_victim(action)
                metadata = self.cache.pop(victim)
                self.cache_bytes -= int(metadata["size"])

            self.cache[obj_id] = {
                "size": obj_size,
                "frequency": 1,
                "insertion_request": self.request_count,
                "last_request": self.request_count,
            }
            self.cache_bytes += obj_size
        return hit

    def _eviction_victim(self, action: int) -> int:
        name = ACTION_NAMES[action]
        if name == "LRU":
            return next(iter(self.cache))
        if name == "LFU":
            victim_id = min(
                self.cache,
                key=lambda obj_id: (
                    int(self.cache[obj_id]["frequency"]),
                    int(self.cache[obj_id]["last_request"]),
                ),
            )
        elif name == "FIFO":
            victim_id = min(
                self.cache,
                key=lambda obj_id: int(self.cache[obj_id]["insertion_request"]),
            )
        else:
            victim_id = max(
                self.cache,
                key=lambda obj_id: int(self.cache[obj_id]["size"]),
            )
        return victim_id

    def _observation(self, request: Any | None = None) -> np.ndarray:
        if request is None:
            obj_size_ratio = 0.0
            frequency = 0.0
            recency = 0.0
        else:
            obj_id = int(request.obj_id)
            obj_size = max(1, int(request.obj_size))
            obj_size_ratio = min(1.0, obj_size / self.cfg.cache_size_bytes)
            metadata = self.cache.get(obj_id)
            if metadata is None:
                frequency = 0.0
                recency = 1.0
            else:
                frequency = min(
                    1.0,
                    int(metadata["frequency"]) / 100.0,
                )
                recency = min(
                    1.0,
                    (self.request_count - int(metadata["last_request"])) / 100.0,
                )

        cache_utilization = min(
            1.0,
            self.cache_bytes / self.cfg.cache_size_bytes,
        )
        hit_rate = (
            float(np.mean(self._hits_window)) if self._hits_window else 0.0
        )
        return np.array(
            [
                obj_size_ratio,
                cache_utilization,
                hit_rate,
                frequency,
                recency,
                min(1.0, self.request_count / max(1, self.cfg.max_steps)),
            ],
            dtype=np.float32,
        )

    def _info(self) -> dict[str, Any]:
        return {
            "step": self.step_count,
            "request_count": self.request_count,
            "hits": self.hits,
            "cache_bytes": self.cache_bytes,
            "cache_capacity_bytes": self.cfg.cache_size_bytes,
        }

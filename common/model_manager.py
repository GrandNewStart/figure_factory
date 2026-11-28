"""Keeps only what the current job needs in VRAM.

- One GPU job at a time (`gpu_lock`); other requests wait in line.
- Each registered model declares how much VRAM it holds once loaded (`resident_gb`) and how much it
  needs *while loading* (`load_peak_gb`, e.g. bf16 weights before FP8 quantization).
- Before loading, least-recently-used models are evicted until the load fits in the budget.
"""
from __future__ import annotations

import gc
import logging
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

log = logging.getLogger("vf.models")


@dataclass
class ModelSpec:
    name: str
    loader: Callable[[], Any]
    resident_gb: float
    load_peak_gb: float | None = None
    unloader: Callable[[Any], None] | None = None
    description: str = ""


@dataclass
class _Loaded:
    obj: Any
    spec: ModelSpec
    loaded_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)


class ModelManager:
    def __init__(self, vram_budget_gb: float):
        self.budget = vram_budget_gb
        self.specs: dict[str, ModelSpec] = {}
        self.loaded: OrderedDict[str, _Loaded] = OrderedDict()  # LRU order: oldest first
        self.gpu_lock = threading.Lock()
        self._waiting = 0
        self._waiting_lock = threading.Lock()
        self.current_job: str | None = None

    def register(self, spec: ModelSpec) -> None:
        self.specs[spec.name] = spec

    # ---- introspection -------------------------------------------------------------------------
    @property
    def queue_depth(self) -> int:
        return self._waiting

    def status(self) -> list[dict]:
        out = []
        for name, spec in self.specs.items():
            l = self.loaded.get(name)
            out.append({
                "name": name,
                "description": spec.description,
                "loaded": l is not None,
                "resident_gb": spec.resident_gb,
                "last_used": l.last_used if l else None,
            })
        return out

    # ---- loading / eviction --------------------------------------------------------------------
    def _resident_total(self) -> float:
        return sum(l.spec.resident_gb for l in self.loaded.values())

    def _evict(self, name: str) -> None:
        l = self.loaded.pop(name)
        log.info("unloading %s", name)
        if l.spec.unloader:
            l.spec.unloader(l.obj)
        del l
        gc.collect()
        torch.cuda.empty_cache()

    def _ensure(self, name: str) -> Any:
        if name in self.loaded:
            self.loaded.move_to_end(name)
            return self.loaded[name].obj
        spec = self.specs[name]
        need = spec.load_peak_gb or spec.resident_gb
        while self.loaded and self._resident_total() + need > self.budget:
            self._evict(next(iter(self.loaded)))
        t0 = time.time()
        log.info("loading %s (needs %.1fGB while loading)", name, need)
        obj = spec.loader()
        gc.collect()
        torch.cuda.empty_cache()
        self.loaded[name] = _Loaded(obj, spec)
        log.info("loaded %s in %.1fs", name, time.time() - t0)
        return obj

    @contextmanager
    def use(self, name: str, job: str = ""):
        """Hold the GPU for one job using model `name`."""
        with self._waiting_lock:
            self._waiting += 1
        with self.gpu_lock:
            with self._waiting_lock:
                self._waiting -= 1
            self.current_job = job or name
            try:
                obj = self._ensure(name)
                self.loaded[name].last_used = time.time()
                yield obj
            finally:
                self.current_job = None

    def unload_all(self) -> None:
        with self.gpu_lock:
            for name in list(self.loaded):
                self._evict(name)

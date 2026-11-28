"""Keeps only what the current job needs in VRAM, without ever starving system RAM.

- One GPU job at a time (`gpu_lock`); other requests wait in line.
- Each model declares what it holds once loaded (`resident_gb` VRAM, `ram_gb` CPU RAM) and the
  extra it needs *while loading* (`load_peak_gb` VRAM, `ram_load_peak_gb` RAM).
- Models can depend on others (`requires`): e.g. both Qwen-Image engines need the shared text
  encoder. Dependencies load first; evicting a model also evicts what depends on it.
- Before loading, least-recently-used models are evicted until both the VRAM budget and the RAM
  floor (`RAM_FLOOR_GB` must stay available afterwards) are satisfied. If they can't be, the load
  is refused (InsufficientMemory) instead of risking a frozen machine (see 2026-11-28 incident).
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

import psutil
import torch

log = logging.getLogger("vf.models")
GB = 1024**3


class InsufficientMemory(RuntimeError):
    pass


@dataclass
class ModelSpec:
    name: str
    loader: Callable[["ModelManager"], Any]
    resident_gb: float                       # VRAM held while loaded
    load_peak_gb: float | None = None        # VRAM needed while loading (default: resident_gb)
    ram_gb: float = 0.0                      # CPU RAM held while loaded (pinned/anon)
    ram_load_peak_gb: float = 0.0            # extra CPU RAM needed while loading
    requires: list[str] = field(default_factory=list)
    unloader: Callable[[Any], None] | None = None
    description: str = ""


@dataclass
class _Loaded:
    obj: Any
    spec: ModelSpec
    loaded_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)


class ModelManager:
    def __init__(self, vram_budget_gb: float, ram_floor_gb: float):
        self.budget = vram_budget_gb
        self.ram_floor = ram_floor_gb
        self.specs: dict[str, ModelSpec] = {}
        self.loaded: OrderedDict[str, _Loaded] = OrderedDict()  # LRU order: oldest first
        self.gpu_lock = threading.RLock()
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
            out.append({"name": name, "description": spec.description, "loaded": l is not None,
                        "resident_gb": spec.resident_gb, "ram_gb": spec.ram_gb, "requires": spec.requires,
                        "last_used": l.last_used if l else None})
        return out

    def get(self, name: str) -> Any:
        """A loaded model object (for dependencies, inside a loader)."""
        return self.loaded[name].obj

    # ---- loading / eviction --------------------------------------------------------------------
    def _vram_total(self) -> float:
        return sum(l.spec.resident_gb for l in self.loaded.values())

    @staticmethod
    def _ram_available() -> float:
        return psutil.virtual_memory().available / GB

    def _closure(self, name: str) -> set[str]:
        out, todo = set(), [name]
        while todo:
            n = todo.pop()
            if n not in out:
                out.add(n)
                todo += self.specs[n].requires
        return out

    def _evict(self, name: str) -> None:
        if name not in self.loaded:
            return
        for other, l in list(self.loaded.items()):  # dependents go first
            if name in l.spec.requires:
                self._evict(other)
        l = self.loaded.pop(name)
        log.info("unloading %s", name)
        if l.spec.unloader:
            l.spec.unloader(l.obj)
        del l
        gc.collect()
        torch.cuda.empty_cache()

    def _make_room(self, spec: ModelSpec, protect: set[str]) -> None:
        need_vram = spec.load_peak_gb or spec.resident_gb
        need_ram = spec.ram_gb + spec.ram_load_peak_gb

        def short() -> tuple[bool, bool]:
            return (self._vram_total() + need_vram > self.budget,
                    self._ram_available() - need_ram < self.ram_floor)

        vram_short, ram_short = short()
        for victim in list(self.loaded):  # LRU first
            if not (vram_short or ram_short):
                break
            if victim in protect or victim not in self.loaded:
                continue
            s = self.loaded[victim].spec
            if (vram_short and s.resident_gb > 0) or (ram_short and s.ram_gb > 0):
                self._evict(victim)
                vram_short, ram_short = short()
        if vram_short or ram_short:
            raise InsufficientMemory(
                f"cannot load {spec.name}: needs {need_vram:.1f}GB VRAM (in use {self._vram_total():.1f}/"
                f"{self.budget}GB) and {need_ram:.1f}GB RAM (available {self._ram_available():.1f}GB, "
                f"floor {self.ram_floor}GB)")

    def _ensure(self, name: str, protect: set[str] | None = None) -> Any:
        protect = protect or self._closure(name)
        for dep in self.specs[name].requires:
            self._ensure(dep, protect)
        if name in self.loaded:
            self.loaded.move_to_end(name)
            self.loaded[name].last_used = time.time()
            return self.loaded[name].obj
        spec = self.specs[name]
        self._make_room(spec, protect)
        t0, ram0 = time.time(), self._ram_available()
        log.info("loading %s (VRAM %.1fGB while loading, RAM %.1fGB; available RAM %.1fGB)", name,
                 spec.load_peak_gb or spec.resident_gb, spec.ram_gb + spec.ram_load_peak_gb, ram0)
        obj = spec.loader(self)
        gc.collect()
        torch.cuda.empty_cache()
        self.loaded[name] = _Loaded(obj, spec)
        log.info("loaded %s in %.1fs (RAM used %.1fGB, available %.1fGB; VRAM %.1fGB)", name,
                 time.time() - t0, ram0 - self._ram_available(), self._ram_available(),
                 torch.cuda.memory_allocated() / GB)
        return obj

    @contextmanager
    def use(self, name: str, job: str = ""):
        """Hold the GPU for one job using model `name` (and its dependencies)."""
        with self._waiting_lock:
            self._waiting += 1
        with self.gpu_lock:
            with self._waiting_lock:
                self._waiting -= 1
            self.current_job = job or name
            try:
                yield self._ensure(name)
            finally:
                self.current_job = None

    def unload_all(self) -> None:
        with self.gpu_lock:
            for name in list(self.loaded):
                self._evict(name)

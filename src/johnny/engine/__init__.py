"""Engine — the shared library all front-ends call (§3.5).

Aggregates backend drivers, derives the live fleet view, and exposes placement,
launch/down/swap, resolve, and the reaper. No front-end logic lives here; the CLI,
daemon, TUI, and router are thin clients over this.
"""

from __future__ import annotations

from .. import config as C
from ..backends import get_driver
from ..runtime import probe


def load_config() -> dict:
    return C.load_yaml(C.get_paths().config_file) or {}


def drivers_from_config(cfg: dict | None = None) -> dict:
    cfg = cfg if cfg is not None else load_config()
    roots = cfg.get("roots") or {}
    docker = cfg.get("docker") or {}
    enabled = (cfg.get("backends") or {}).get("enabled") or ["vllm"]
    drivers: dict = {}
    for name in enabled:
        try:
            if name == "vllm":
                drivers[name] = get_driver("vllm", models_dir=roots.get("models_dir"), image=docker.get("vllm_image"))
            elif name == "llamacpp":
                drivers[name] = get_driver("llamacpp", models_dir=roots.get("models_dir"), image=docker.get("llamacpp_image"))
            elif name == "radiance":
                drivers[name] = get_driver("radiance", models_dir=roots.get("models_dir"), image=docker.get("radiance_image"))
            else:
                drivers[name] = get_driver(name)
        except Exception as e:
            probe.log_probe_error("driver", driver=name, where="load", error=repr(e)[:200])
            continue
    return drivers


def all_seats(cfg: dict | None = None) -> list:
    """Live fleet view across all available backends."""
    seats = []
    for name, drv in drivers_from_config(cfg).items():
        try:
            ready = drv.available()
        except Exception as e:
            probe.log_probe_error("driver", driver=name, where="available", error=repr(e)[:200])
            continue
        if not ready:
            continue        # a docker probe that failed has logged itself (probe._probe_docker)
        try:
            seats.extend(drv.runtime_state())
        except Exception as e:
            probe.log_probe_error("driver", driver=name, where="runtime_state", error=repr(e)[:200])
            continue
    return seats


def driver_for(seat, cfg: dict | None = None):
    return drivers_from_config(cfg).get(getattr(seat, "backend", None))

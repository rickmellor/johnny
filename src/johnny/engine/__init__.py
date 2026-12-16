"""Engine — the shared library all front-ends call (§3.5).

Aggregates backend drivers, derives the live fleet view, and exposes placement,
launch/down/swap, resolve, and the reaper. No front-end logic lives here; the CLI,
daemon, TUI, and router are thin clients over this.
"""

from __future__ import annotations

import inspect

from .. import config as C
from ..backends import get_driver
from ..runtime import probe


def load_config() -> dict:
    return C.load_yaml(C.get_paths().config_file) or {}


def _docker_backends() -> set[str]:
    """Backends whose `available()` is really "is docker up?" (see backends/*.py).

    Their False means "the probe failed", which is worth a log line; a non-docker
    backend that reports False (lmstudio without `lms`, systemd with no systemctl)
    is just a backend this box doesn't have, so logging it would spam every resolve.
    """
    names: set[str] = set()
    for name in ("vllm", "llamacpp", "radiance"):
        try:
            if "docker" in inspect.getsource(get_driver(name).available):
                names.add(name)
        except Exception:
            continue
    return names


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
    drivers = drivers_from_config(cfg)
    docker_backends = _docker_backends() if drivers else set()
    for name, drv in drivers.items():
        try:
            ready = drv.available()
        except Exception as e:
            probe.log_probe_error("driver", driver=name, where="available", error=repr(e)[:200])
            continue
        if not ready:
            # A docker-backed seat that says "unavailable" while docker itself says
            # no is the empty-fleet case we could never explain afterwards.
            if name in docker_backends and not probe.docker_available():
                probe.log_probe_error("driver-unavailable", driver=name)
            continue
        try:
            seats.extend(drv.runtime_state())
        except Exception as e:
            probe.log_probe_error("driver", driver=name, where="runtime_state", error=repr(e)[:200])
            continue
    return seats


def driver_for(seat, cfg: dict | None = None):
    return drivers_from_config(cfg).get(getattr(seat, "backend", None))

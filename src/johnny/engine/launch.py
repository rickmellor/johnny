"""Launch engine: build_spec + up / down / swap (§3.5).

Mutations take the lock so two `up`s can't double-claim GPUs/ports. The engine
computes *what* and *where*; the driver renders *how* (compose) and runs it. Teardown
is always a single named seat — never "all" — with a guard that errors rather than
evicting a sibling.
"""

from __future__ import annotations

from .. import config as C
from ..backends import get_driver
from ..backends.base import SeatInfo
from ..runtime import probe
from ..runtime.lock import mutation_lock
from ..telemetry import collect
from . import all_seats, driver_for, load_config
from .placement import allocate_port, assign_gpus, fill_gpus_forced, free_gpus, pick_placement, pin_gpus, role_for, viable
from . import warmup as warmup_mod
from ..hardware import detect as hwdetect
from ..registry import store


class PlacementError(RuntimeError):
    pass


def _container_name(model_id: str, port: int | None) -> str:
    """The docker container name a launch of `model_id` on `port` will use — one
    definition, used both by build_spec and by up()'s running-container guard."""
    return f"johnny-{model_id}-{port}"


def build_spec(model_id: str, model: dict, placement: dict, gpus: list[int], port: int, cfg: dict, hardware) -> dict:
    roots = cfg.get("roots") or {}
    docker = cfg.get("docker") or {}
    ident = model.get("identity") or {}
    extra = placement.get("extra") or {}
    local_path = ident.get("local_path")
    backend = placement.get("backend") or "vllm"
    # llama.cpp placements may override the identity weights with a specific shard
    # (extra.gguf_file, relative to the same roots); that's the file that actually
    # gets loaded, so it's what path resolution (incl. NAS convention) applies to.
    weights_rel = (extra.get("gguf_file") if backend == "llamacpp" else None) or local_path
    nas_dir_needed = None
    weights_dir_needed = None
    if weights_rel and weights_rel.startswith("/"):
        # Absolute path: weights live outside both configured roots (e.g. an
        # oversized quant on a disk models_dir can't hold). Mount the parent dir
        # read-only at /weights instead of resolving against the roots.
        from pathlib import Path as _P

        _p = _P(weights_rel)
        weights_dir_needed = str(_p.parent)
        model_path = f"/weights/{_p.name}"
    elif weights_rel:
        resolved = C.resolve_weights_path(weights_rel, cfg)
        if resolved:
            model_path = resolved.container_path
            if resolved.root == "nas_dir":
                nas_dir_needed = roots.get("nas_dir")
        else:
            # Not found under either configured root (e.g. a root is transiently
            # unmounted) — fall back to the pre-existing blind /models/<rel>
            # behavior rather than failing the launch outright; docker will surface
            # a clear "file not found" if it's genuinely missing.
            model_path = f"/models/{weights_rel}"
    else:
        model_path = None
    # A CPU/pooling placement must launch on the CPU image, not the GPU one.
    device = "cpu" if extra.get("device") == "cpu" else "gpu"
    image = placement.get("image") or C.resolve_image(cfg, device=device, backend=backend)
    visible_env = "HIP_VISIBLE_DEVICES" if (hardware and hardware.vendor == "amd") else "CUDA_VISIBLE_DEVICES"
    return {
        "container_name": _container_name(model_id, port),
        "image": image,
        "served_model_name": model_id,
        "model_path": model_path,
        "models_dir": roots.get("models_dir"),
        "nas_dir": nas_dir_needed,
        "weights_dir": weights_dir_needed,
        "vllm_cache": roots.get("vllm_cache"),
        "port": port,
        "bind_address": (cfg.get("network") or {}).get("bind_address", "127.0.0.1"),
        "gpus": gpus,
        "visible_env": visible_env,
        "shm_size": docker.get("shm_size", "16g"),
        "knobs": placement.get("knobs") or {},
        "extra": extra,
        "env": placement.get("env") or {},
        "labels": {
            "johnny.managed": "1",
            "johnny.backend": backend,
            "johnny.model": model_id,
            "johnny.placement": placement.get("id", ""),
            "johnny.port": str(port),
            "johnny.gpus": " ".join(str(g) for g in gpus),
            "johnny.use_case": str(placement.get("use_case") or ""),
        },
    }


def _up_systemd(model_id: str, placement: dict) -> dict:
    """A `systemctl --user` unit owns its own device + port; johnny only starts it and
    records the seat. Idempotent: `systemctl start` on a running unit is a no-op."""
    drv = get_driver("systemd")
    if not drv.available():
        raise PlacementError("systemd --user is not available on this box")
    extra = placement.get("extra") or {}
    if not extra.get("unit"):
        raise PlacementError(f"placement '{placement.get('id')}' has no extra.unit")
    spec = {"unit": extra["unit"], "seat_name": extra.get("seat_name"), "device": extra.get("device"), "port": extra.get("port"), "model": extra.get("served_model") or model_id,
            "model_id": model_id, "placement": placement.get("id", ""), "image": extra.get("image")}
    seat = drv.launch(spec)
    started = collect.now()
    collect.record_activity(seat.name, ts=started)
    collect.record_load_event(seat.name, model_id, placement.get("id", ""), started, None)
    return {"action": "launched", "seat": seat.name, "port": seat.port, "gpus": [],
            "model": model_id, "placement": placement.get("id"), "state": "loading"}


def _up_lmstudio(model_id: str, model: dict, placement: dict, cfg: dict) -> dict:
    """LM Studio launch: it owns GPU placement + a shared server port, so we skip
    GPU assignment/port allocation and delegate to `lms load` via the driver."""
    drv = get_driver("lmstudio")
    if not drv.available():
        raise PlacementError("LM Studio (`lms`) is not available on this box")
    ident = model.get("identity") or {}
    knobs = placement.get("knobs") or {}
    extra = placement.get("extra") or {}
    spec = {
        "model_key": ident.get("local_path") or ident.get("repo_id") or model_id,
        "identifier": model_id,
        "context_length": knobs.get("max_model_len"),
        "gpu_offload": knobs.get("gpu_offload") or extra.get("gpu_offload") or "max",
        "ttl": extra.get("ttl"),
        "port": (cfg.get("lmstudio") or {}).get("port", 1234),
    }
    seat = drv.launch(spec)
    collect.record_activity(seat.name)
    return {"action": "launched", "seat": seat.name, "port": seat.port, "gpus": [],
            "model": model_id, "placement": placement.get("id"), "state": "loading", "backend": "lmstudio"}


def _find_seat(seats, name_or_model: str, port: int | None = None):
    """Match by exact seat name, else by model id. With `port`, only seats on
    that port count — a fleet may run several seats of one model (scale-out
    profiles), and they are distinct seats, not duplicates of each other."""
    if port is not None:
        seats = [s for s in seats if s.port == port]
    for s in seats:
        if s.name == name_or_model:
            return s
    for s in seats:
        labels = (s.extra or {}).get("labels", {})
        if s.model == name_or_model or labels.get("johnny.model") == name_or_model:
            return s
    return None


def up(
    model_id: str,
    placement_id: str | None = None,
    port: int | None = None,
    swap: str | None = None,
    force: bool = False,
    wait: bool = False,
    # 1200s, not 600: slow-ready seats are real (Qwen3.8 INT4 TP1 takes ~10 min of
    # load + GDN autotune before /v1/models answers) and a wait that silently expires
    # at 600s looks exactly like success to a script (2026-08-19 incident).
    wait_timeout: float = 1200.0,
    warmup: bool = True,
    gpus: list[int] | None = None,   # explicit pin (HIP/CUDA indices); None = auto-place on free GPUs
) -> dict:
    cfg = load_config()
    hardware = hwdetect.detect()
    reg = store.load()
    model = store.get(reg, model_id)
    if not model:
        raise PlacementError(f"no model '{model_id}' in the registry (try `johnny registry import`)")
    try:
        placement = pick_placement(model.get("placements") or [], placement_id, hardware)
    except ValueError as e:
        raise PlacementError(str(e))
    if not placement:
        avail = ", ".join(p.get("id", "") for p in (model.get("placements") or [])) or "none"
        raise PlacementError(
            f"no placement for '{model_id}'"
            + (f" matching '{placement_id}'" if placement_id else "")
            + f" (available: {avail})"
        )

    with mutation_lock():
        seats = all_seats(cfg)
        # Idempotency is per-seat, not per-model: with an explicit port, only a
        # same-model seat on THAT port is "already up" — another seat of the same
        # model elsewhere must not swallow this launch (scale-out profiles).
        existing = _find_seat(seats, model_id, port=port)
        if existing and not swap and not force:
            return {"action": "exists", "seat": existing.name, "port": existing.port, "state": existing.state, "model": model_id}

        if (placement.get("backend") or "vllm") == "lmstudio":
            return _up_lmstudio(model_id, model, placement, cfg)
        if placement.get("backend") == "systemd":
            return _up_systemd(model_id, placement)

        # Second chance at idempotency, docker-backed path only. The probe above can
        # miss a seat that IS up — all_seats swallows every backend error, so a
        # transient `docker ps` failure or a probe gap looks exactly like "nothing
        # running here". Launching then begins with `docker rm -f`, which destroys a
        # healthy seat (2026-12-15: `johnny profile up` recreated a running, ready
        # seat this way). Ask the driver that would launch it about the one container
        # name this launch would use; `alive` is a targeted inspect and never raises.
        # `swap`/`force` deliberately replace a seat, so they keep the launch; so does
        # port=None, where the name isn't known until allocate_port below.
        if port is not None and not swap and not force:
            guard_drv = get_driver(placement.get("backend") or "vllm")
            _alive = getattr(guard_drv, "alive", None)
            name = _container_name(model_id, port)
            if callable(_alive) and _alive(name):
                return {"action": "exists", "seat": name, "port": port, "state": "running",
                        "model": model_id, "note": "container running; fleet probe missed it"}

        if swap:
            target = _find_seat(seats, swap)
            if not target:
                raise PlacementError(f"--swap target '{swap}' is not running")
            drv = driver_for(target, cfg)
            if drv:
                drv.stop(target.name)
            if port is None:
                port = target.port
            seats = [s for s in seats if s.name != target.name]

        knobs = placement.get("knobs") or {}
        gc = knobs.get("gpu_count") or 0
        free = free_gpus(hardware, seats)
        if gpus is not None:
            # Pinned: validate the request instead of picking (viable() still
            # gates the dtype fit, but the free-count check is the pin's own).
            try:
                gpus = pin_gpus(gc, hardware, free, list(gpus), force=force)
            except ValueError as e:
                raise PlacementError(f"cannot place '{model_id}' on GPUs {list(gpus)}: {e}") from None
        else:
            ok, reason = viable(knobs, hardware, free)
            if not ok and not force:
                raise PlacementError(
                    f"cannot place '{model_id}': {reason}. Pass --swap <seat> to free GPUs, or --force."
                )
            gpus = assign_gpus(gc, hardware, free)
        if gc and len(gpus) < gc:
            # Only reachable under --force (viable() blocks the placement
            # otherwise) — pin busy GPUs rather than launch with no mask.
            gpus = fill_gpus_forced(gc, hardware, seats, gpus)
        if port is None:
            port = allocate_port(cfg, seats, role=role_for(placement))

        spec = build_spec(model_id, model, placement, gpus, port, cfg, hardware)
        backend = placement.get("backend") or "vllm"
        drv = get_driver(backend, models_dir=(cfg.get("roots") or {}).get("models_dir"), image=spec["image"])
        started = collect.now()
        seat = drv.launch(spec)
        collect.record_activity(seat.name, ts=started)
        collect.record_load_event(seat.name, model_id, placement.get("id", ""), started, None)

    result = {"action": "launched", "seat": seat.name, "port": port, "gpus": gpus,
              "model": model_id, "placement": placement.get("id"), "state": "loading"}
    if wait:
        outcome = _wait_ready(port, wait_timeout, drv=drv, seat=seat.name)
        if outcome == "ready":
            collect.record_load_event(seat.name, model_id, placement.get("id", ""), started, collect.now())
            result["state"] = "ready"
            result["endpoint"] = f"http://{spec['bind_address']}:{port}/v1"
            if warmup and warmup_mod.needs_gdn_warmup(model, placement):
                # GDN models decode at ~half speed until their first deep prefill
                # (see engine/warmup.py) — fire one before calling the seat warm.
                result["warmup"] = warmup_mod.gdn_warmup(
                    port, spec["served_model_name"],
                    (placement.get("knobs") or {}).get("max_model_len"))
        elif outcome == "exited":
            # The container died during startup — say so now instead of reporting
            # `loading` until the timeout expires.
            result["state"] = "failed"
            result["wait_failed"] = True
            try:
                result["log_tail"] = "\n".join((drv.logs(seat.name, tail=30) or "").splitlines()[-30:])
            except Exception:
                result["log_tail"] = ""
        else:
            result["state"] = "loading"
            result["wait_timed_out"] = wait_timeout
            result["eta_s"] = collect.cold_start_estimate(model_id, placement.get("id"))
    return result


def _saint(args: list[str]) -> bool:
    """Best-effort call of the SAINT CLI (drain/undrain). False when SAINT is not installed or the call fails."""
    import shutil
    import subprocess as _sp

    if not shutil.which("saint"):
        return False
    try:
        return _sp.run(["saint", *args], capture_output=True, text=True, timeout=15).returncode == 0
    except Exception:
        return False


def _drain_and_wait(target, timeout: float) -> None:
    import sys
    import time

    from ..telemetry import sources

    if not _saint(["drain", target.name]):
        print(f"[johnny] no SAINT CLI (or drain failed) — downing {target.name} without draining", file=sys.stderr)
        return
    deadline = time.time() + timeout
    while time.time() < deadline:
        m = sources.metrics_for_port(target.port, timeout=2.0) if target.port else {}
        inflight = (m.get("running") or 0) + (m.get("waiting") or 0)
        if not inflight:
            print(f"[johnny] {target.name} idle — stopping", file=sys.stderr)
            return
        print(f"[johnny] draining {target.name}: {int(inflight)} in flight", file=sys.stderr)
        time.sleep(5)
    print(f"[johnny] drain timeout ({int(timeout)}s) on {target.name} — stopping anyway", file=sys.stderr)


def down(seat_name: str, drain: bool = False, drain_timeout: float = 1800.0) -> dict:
    cfg = load_config()
    with mutation_lock():
        seats = all_seats(cfg)
        target = _find_seat(seats, seat_name)
        if not target:
            raise PlacementError(f"no running seat '{seat_name}'")
        if drain:
            # Graceful: tell SAINT to stop routing NEW requests to this seat (`saint drain <seat>` writes the router's
            # drain file — no restart), then wait until the seat's own /metrics show nothing running or waiting,
            # then stop it and undrain the name so a future seat with the same name is not blocked.
            _drain_and_wait(target, drain_timeout)
        drv = driver_for(target, cfg)
        if not drv:
            raise PlacementError(f"no driver for backend '{target.backend}'")
        drv.stop(target.name)
        collect.remove_pin(target.name)
    if drain:
        _saint(["undrain", target.name])
    return {"action": "down", "seat": target.name, "drain": drain}


def swap(seat_name: str, model_id: str, wait: bool = False) -> dict:
    return up(model_id, swap=seat_name, wait=wait)


def _wait_ready(port: int, timeout: float, drv=None, seat: str | None = None) -> str:
    """Poll the seat until it serves: "ready" | "exited" | "timeout".

    A container that crashes during startup never answers /v1/models, so without the
    driver liveness check `--wait` reported `loading` for the full timeout (1200s
    observed) before failing. `drv`/`seat` are optional — callers that cannot ask stay
    optimistic and only ever see "ready"/"timeout"."""
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        if probe.probe_models(port):
            return "ready"
        if drv and seat and not drv.alive(seat):
            return "exited"
        time.sleep(3)
    return "timeout"

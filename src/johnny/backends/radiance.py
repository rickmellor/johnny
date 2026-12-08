"""Radiance driver — docker-based inference server configured by ONE YAML file.

Radiance (stilldeadcode/radiance) is a self-contained inference engine shipped as a
container image whose whole configuration is a single YAML file, passed as
`--config /etc/radiance/radiance.yaml`. It speaks the OpenAI API (`/v1/models`) and
publishes Prometheus `/metrics` with **vLLM-compatible metric names**, so `telemetry`
and the reaper's busy-check work unchanged.

Because the command line is just `--config <file>`, this driver differs from the other
docker drivers in one structural way: it *writes a host file* before launching
(`state_dir/<container_name>.yaml`, from the pure `render_config`) and bind-mounts it
read-only into the container. `compose()` itself stays pure — it only references the
path `config_path()` would write to — so it can be unit-tested without docker or I/O,
same convention as `vllm.compose`.

GPU pinning uses **ROCR_VISIBLE_DEVICES** (the name Radiance honours), never
HIP_/CUDA_VISIBLE_DEVICES: the engine's `visible_env` is dropped and the three
`*_VISIBLE_DEVICES` names are stripped from placement `env` so exactly one pin is
emitted. Occupancy therefore comes from the `johnny.gpus` label, not env read-back.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from ..runtime import probe
from ..util import run, which
from .base import Capabilities, Driver, ModelInfo, SeatInfo, gpu_group_args

# Radiance listens on this port inside the container (we render server.port = 8000).
_CONTAINER_PORT = 8000
_CONTAINER_CONFIG = "/etc/radiance/radiance.yaml"
# *_VISIBLE_DEVICES names we never emit: the engine's visible_env plus ROCR's own.
_DROP_ENV = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
# knobs that render into the model block of the YAML config.
KNOB_KEYS = (
    "tensor_parallel_size",
    "max_model_len",
    "max_num_seqs",
    "max_num_batched_tokens",
    "kv_cache_dtype",
)


class RadianceDriver(Driver):
    name = "radiance"

    def __init__(
        self,
        models_dir: str | None = None,
        image: str | None = None,
        state_dir: str | None = None,
    ):
        self.models_dir = Path(models_dir).expanduser() if models_dir else None
        self.image = image
        self.state_dir = (
            Path(state_dir).expanduser()
            if state_dir
            else Path.home() / ".local" / "state" / "johnny" / "radiance"
        )

    def available(self) -> bool:
        if not which("docker"):
            return False
        return probe.docker_available()  # memoized: resolve hits this 2x per call

    def capabilities(self) -> Capabilities:
        return Capabilities(
            kind="docker",
            tunable_knobs=True,  # tp / mml / seqs / bt / kv render from knobs
            per_gpu_placement=True,  # pinned via ROCR_VISIBLE_DEVICES
            metrics=True,  # Prometheus /metrics, vLLM-compatible names
            logs=True,
            structured_output=False,  # unverified — not asserting it until measured
            jit_native=False,
            ttl_native=False,
        )

    # ---- discovery ----------------------------------------------------------
    def list_local(self) -> list[ModelInfo]:
        """Scan models_dir for Radiance weight files (`.rad`)."""
        out: list[ModelInfo] = []
        if not self.models_dir or not self.models_dir.exists():
            return out
        for rad in sorted(self.models_dir.rglob("*.rad")):
            try:
                rel = rad.relative_to(self.models_dir)
            except ValueError:
                continue
            out.append(ModelInfo(id=str(rel), path=str(rad), backend="radiance"))
        return out

    def probe_model(self, path: str) -> dict:
        """.rad carries no parseable header here — report the quant family only."""
        return {"quant": "radiance"} if str(path).endswith(".rad") else {}

    # ---- config rendering ---------------------------------------------------
    def render_config(self, spec: dict) -> str:
        """Pure: launch spec -> the Radiance YAML text. No I/O.

        Key order is fixed (server, memory, models) and `sort_keys=False` keeps it,
        which is also what makes the rendered file diffable run to run. Everything
        unset is *absent* rather than null — Radiance rejects a null where it wants a
        value — and `extra.radiance` merges last so a placement can override a knob or
        add a native key the engine knows nothing about.
        """
        extra = spec.get("extra") or {}
        knobs = spec.get("knobs") or {}
        cfg: dict = {"server": {"host": "0.0.0.0", "port": _CONTAINER_PORT}}

        mem = extra.get("radiance_memory")
        if mem:
            cfg["memory"] = mem

        model: dict = {"model": spec["model_path"]}
        model["tp"] = knobs.get("tensor_parallel_size") or 1
        if knobs.get("max_model_len"):
            model["max-model-len"] = knobs["max_model_len"]
        if knobs.get("max_num_seqs"):
            model["max-num-seqs"] = knobs["max_num_seqs"]
        if knobs.get("max_num_batched_tokens"):
            model["max-num-batched-tokens"] = knobs["max_num_batched_tokens"]
        kv = knobs.get("kv_cache_dtype")
        if kv:
            model["kv-cache-dtype"] = kv
        mtp = knobs.get("mtp") or {}
        if mtp.get("enabled"):
            model["num-speculative-tokens"] = mtp.get("num_speculative_tokens") or 2
        for k, v in (extra.get("radiance") or {}).items():
            model[k] = v

        cfg["models"] = {spec.get("served_model_name"): model}
        return yaml.safe_dump(cfg, sort_keys=False)

    def config_path(self, spec: dict) -> Path:
        """Host path of the rendered config for this seat (mounted read-only at
        /etc/radiance/radiance.yaml). One file per container name, so a relaunch of
        the same seat overwrites its own file and nothing else's."""
        return self.state_dir / f"{spec['container_name']}.yaml"

    # ---- runtime ------------------------------------------------------------
    def runtime_state(self) -> list[SeatInfo]:
        seats: list[SeatInfo] = []
        if not probe.docker_available():
            return seats
        for c in probe.docker_ps():
            labels = _labels(c)
            # Claim ONLY containers johnny labelled for this backend. Radiance images
            # have no name heuristic to fall back on, so an unlabelled container is
            # another backend's (or a user's) and must stay out of the fleet view.
            if labels.get("johnny.backend") != "radiance":
                continue
            name = c.get("Names", "")
            ports = probe.host_ports(c.get("Ports", ""))
            jgpus = labels.get("johnny.gpus")
            # No env read-back: we pin with ROCR_VISIBLE_DEVICES, which vllm's /
            # llamacpp's inspector doesn't look for — the label is the source of truth.
            gpus = [int(x) for x in jgpus.split() if x.isdigit()] if jgpus else []
            model, port, state = None, None, "running"
            for p in ports:
                m = probe.probe_models(p)
                if m:
                    model, port = m, p
                    break
            if port is None and ports:
                port = ports[0]
            if model:
                state = "ready"
            else:
                state = "loading"  # labelled by johnny but endpoint silent => still loading
            seats.append(
                SeatInfo("radiance", name, model, port, gpus, state, {"image": c.get("Image", ""), "labels": labels})
            )
        return seats

    # ---- launch mechanics ---------------------------------------------------
    def compose(self, spec: dict) -> list[str]:
        """Pure: launch spec -> `docker run` argv. The image's ENTRYPOINT is the
        Radiance server, so the only thing after the image name is `--config <path>`."""
        extra = spec.get("extra") or {}
        gpus = spec.get("gpus") or []

        args = ["docker", "run", "-d", "--name", spec["container_name"], "--init"]
        args += ["--ulimit", "memlock=-1"]
        # Run as the invoking user: Radiance mmaps weight files and writes its own
        # cache; a root-owned container leaves root-owned files in the models tree.
        args += ["--user", f"{os.getuid()}:{os.getgid()}"]
        args += ["--device=/dev/kfd", "--device=/dev/dri", *gpu_group_args()]
        # extra.security_opts: ["seccomp=unconfined", ...] → docker --security-opt,
        # verbatim; the engine needs it lifted for its device/io paths by default.
        opts = extra.get("security_opts") or ["seccomp=unconfined"]
        for o in opts:
            args += ["--security-opt", str(o)]
        if spec.get("models_dir"):
            # Read-only: Radiance only mmaps weights. A writable /models would let a
            # seat write back into the models tree (see the --user note above).
            args += ["-v", f"{spec['models_dir']}:/models:ro"]
        if spec.get("weights_dir"):
            # Absolute identity.local_path: build_spec points model_path at /weights/<name>.
            args += ["-v", f"{spec['weights_dir']}:/weights:ro"]
        if spec.get("nas_dir"):
            args += ["-v", f"{spec['nas_dir']}:/nas:ro"]
        # Placement-level bind mounts (extra.mounts: ["host:container[:ro]", ...]),
        # host side ~-expanded — same contract as the vllm/llamacpp drivers.
        for m in extra.get("mounts") or []:
            host, _, rest = str(m).partition(":")
            args += ["-v", f"{Path(host).expanduser()}:{rest}"]
        args += ["-v", f"{self.config_path(spec)}:{_CONTAINER_CONFIG}:ro"]
        args += ["-p", f"{spec.get('bind_address', '127.0.0.1')}:{spec['port']}:{_CONTAINER_PORT}"]
        if gpus:
            # Radiance reads ROCR_VISIBLE_DEVICES; the engine's visible_env (HIP_/
            # CUDA_) is deliberately not emitted — see _DROP_ENV.
            args += ["-e", f"ROCR_VISIBLE_DEVICES={','.join(str(g) for g in gpus)}"]
        for k, v in (spec.get("env") or {}).items():
            if k in _DROP_ENV:
                continue
            args += ["-e", f"{k}={v}"]
        for k, v in (spec.get("labels") or {}).items():
            args += ["--label", f"{k}={v}"]
        args += [spec["image"], "--config", _CONTAINER_CONFIG]
        return args

    def launch(self, spec: dict) -> SeatInfo:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = self.config_path(spec)
        cfg_path.write_text(self.render_config(spec))
        run(["docker", "rm", "-f", spec["container_name"]], timeout=20)  # idempotent
        rc, _out, errout = run(self.compose(spec), timeout=120)
        if rc != 0:
            raise RuntimeError(f"docker run failed: {errout.strip() or 'unknown error'}")
        return SeatInfo(
            "radiance",
            spec["container_name"],
            spec["served_model_name"],
            spec.get("port"),
            spec.get("gpus") or [],
            "loading",
            {"image": spec.get("image"), "labels": spec.get("labels", {}), "config": str(cfg_path)},
        )

    def stop(self, seat: str) -> None:
        run(["docker", "rm", "-f", seat], timeout=30)

    def alive(self, seat: str) -> bool:
        """False once the container has exited or was never created; never raises."""
        rc, out, _ = run(["docker", "inspect", "-f", "{{.State.Running}}", seat], timeout=15)
        return rc == 0 and out.strip() == "true"

    def metrics(self, seat: str) -> dict:
        from ..telemetry import sources

        for s in self.runtime_state():
            if s.name == seat and s.port:
                m = sources.metrics_for_port(s.port)
                m["seat"] = seat
                return m
        return {"seat": seat, "source": "unavailable"}

    def logs(self, seat: str, follow: bool = False, tail: int = 200):
        cmd = ["docker", "logs"]
        if follow:
            cmd.append("-f")
        cmd += ["--tail", str(tail), seat]
        if follow:
            import subprocess

            return subprocess.call(cmd)  # streams to terminal
        rc, out, errout = run(cmd, timeout=15)
        return out + errout


def _labels(c: dict) -> dict:
    labels: dict = {}
    for kv in (c.get("Labels", "") or "").split(","):
        if "=" in kv:
            k, v = kv.split("=", 1)
            labels[k.strip()] = v.strip()
    return labels

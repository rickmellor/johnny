"""vLLM driver (#1) — docker-based, Linux only.

P2 implements the read-only surface: capabilities, list_local (scan the models
dir for config.json), runtime_state (docker ps + johnny.* labels or inspect +
/v1/models probe), probe_model (read config.json for arch/quant/context/MTP).
launch/stop/metrics/logs land at P3.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..runtime import probe
from ..util import run, which
from .base import Capabilities, Driver, ModelInfo, SeatInfo, gpu_group_args


_ARCH_CACHE: dict[str, set] = {}  # image -> registered archs (per-process)


class VllmDriver(Driver):
    name = "vllm"

    def __init__(self, models_dir: str | None = None, image: str | None = None):
        self.models_dir = Path(models_dir).expanduser() if models_dir else None
        self.image = image

    def available(self) -> bool:
        if not which("docker"):
            return False
        return probe.docker_available()  # memoized: resolve hits this 2x per call

    def capabilities(self) -> Capabilities:
        return Capabilities(
            kind="docker",
            tunable_knobs=True,
            per_gpu_placement=True,
            metrics=True,  # Prometheus /metrics
            logs=True,
            structured_output=True,
            jit_native=False,
            ttl_native=False,
        )

    def list_local(self) -> list[ModelInfo]:
        out: list[ModelInfo] = []
        if not self.models_dir or not self.models_dir.exists():
            return out
        cands: list[str] = []
        for cfg in self.models_dir.rglob("config.json"):
            d = cfg.parent
            try:
                rel = d.relative_to(self.models_dir)
            except ValueError:
                continue
            # vendor/model layout; skip deep nesting (HF snapshots etc.)
            if len(rel.parts) > 3 or "snapshots" in rel.parts:
                continue
            cands.append(str(rel))
        # Shallowest first: a submodule's own config.json (e.g. sentence-transformers'
        # 1_Pooling/config.json) inside an already-matched model dir isn't a second
        # model — skip anything nested under a dir we've already accepted.
        accepted: list[str] = []
        for key in sorted(set(cands), key=lambda k: k.count("/")):
            if any(key == a or key.startswith(a + "/") for a in accepted):
                continue
            accepted.append(key)
            out.append(ModelInfo(id=key, path=str(self.models_dir / key), backend="vllm"))
        return sorted(out, key=lambda m: m.id)

    def runtime_state(self) -> list[SeatInfo]:
        seats: list[SeatInfo] = []
        if not probe.docker_available():
            return seats
        for c in probe.docker_ps():
            image = c.get("Image", "")
            labels = self._labels(c)
            is_johnny = any(k.startswith("johnny.") for k in labels)
            if "vllm" not in image.lower() and not is_johnny:
                continue
            # don't claim seats another backend owns (e.g. llamacpp) — labels disambiguate
            if labels.get("johnny.backend", "vllm") != "vllm":
                continue
            name = c.get("Names", "")
            ports = probe.host_ports(c.get("Ports", ""))
            # GPU occupancy: johnny label first (P3 stamps it), else inspect env.
            jgpus = labels.get("johnny.gpus")
            gpus = (
                [int(x) for x in jgpus.split() if x.isdigit()]
                if jgpus
                else self._gpus_from_inspect(name)
            )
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
            elif is_johnny:
                state = "loading"  # labelled by johnny but endpoint silent => still loading
            seats.append(
                SeatInfo("vllm", name, model, port, gpus, state, {"image": image, "labels": labels})
            )
        return seats

    @staticmethod
    def _labels(c: dict) -> dict:
        labels: dict = {}
        for kv in (c.get("Labels", "") or "").split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                labels[k.strip()] = v.strip()
        return labels

    @staticmethod
    def _gpus_from_inspect(name: str) -> list[int]:
        rc, out, _ = run(
            ["docker", "inspect", "-f", "{{range .Config.Env}}{{println .}}{{end}}", name], timeout=8
        )
        if rc != 0:
            return []
        for line in out.splitlines():
            for key in ("HIP_VISIBLE_DEVICES=", "CUDA_VISIBLE_DEVICES="):
                if line.startswith(key):
                    v = line.split("=", 1)[1].strip()
                    return [int(x) for x in v.split(",") if x.strip().isdigit()]
        return []

    def supported_archs(self, image: str | None = None) -> set[str] | None:
        """Architectures this image's vLLM registers (cached per-process).

        Returns None when it can't be determined (docker missing, query failed) so
        callers can fail open rather than block. Used for induction's arch pre-flight
        — catches 'unsupported model → doomed sweep → mystery timeout' for free.
        """
        img = image or self.image
        if not img:
            return None
        if img in _ARCH_CACHE:
            return _ARCH_CACHE[img] or None
        if not self.available():
            return None
        code = (
            "import json,sys;"
            "from vllm.model_executor.models.registry import ModelRegistry;"
            "sys.stdout.write('JOHNNY_ARCHS='+json.dumps(sorted(ModelRegistry.get_supported_archs())))"
        )
        rc, out, _ = run(["docker", "run", "--rm", "--entrypoint", "python3", img, "-c", code], timeout=180)
        archs: set[str] = set()
        if rc == 0:
            for line in out.splitlines():
                if line.startswith("JOHNNY_ARCHS="):
                    try:
                        archs = set(json.loads(line.split("=", 1)[1]))
                    except json.JSONDecodeError:
                        archs = set()
                    break
        _ARCH_CACHE[img] = archs
        return archs or None

    def probe_model(self, path: str) -> dict:
        cfg_path = Path(path) / "config.json"
        info: dict = {}
        if not cfg_path.exists():
            return info
        try:
            cfg = json.loads(cfg_path.read_text())
        except (json.JSONDecodeError, OSError):
            return info
        tc = cfg.get("text_config") or {}
        archs = cfg.get("architectures") or tc.get("architectures") or []
        info["arch"] = archs[0] if archs else None
        info["native_context"] = cfg.get("max_position_embeddings") or tc.get("max_position_embeddings")
        info["multimodal"] = bool(cfg.get("vision_config") or cfg.get("vision_tower"))
        info["mtp_head"] = bool(
            cfg.get("num_nextn_predict_layers")
            or tc.get("num_nextn_predict_layers")
            or cfg.get("mtp_num_hidden_layers")
            or tc.get("mtp_num_hidden_layers")
        )
        q = cfg.get("quantization_config") or {}
        info["quant"] = q.get("quant_method")
        return info

    # --- mutating ops (P3) ---
    def compose(self, spec: dict) -> list[str]:
        """Pure: a launch spec -> the `docker run` argv (the proven launcher shape).

        Reproduces device/mount/env/flag conventions; binds to bind_address (localhost
        by default); stamps johnny.* labels for label-derived occupancy.
        """
        extra = spec.get("extra") or {}
        knobs = spec.get("knobs") or {}
        gpus = spec.get("gpus") or []
        pooling = extra.get("runner") == "pooling"
        is_cpu = extra.get("device") == "cpu" or (pooling and not gpus)

        args = ["docker", "run", "-d", "--name", spec["container_name"]]
        for k, v in (spec.get("labels") or {}).items():
            args += ["--label", f"{k}={v}"]
        if is_cpu:
            if extra.get("cpuset"):
                args += ["--cpuset-cpus", str(extra["cpuset"])]
        else:
            args += ["--device=/dev/kfd", "--device=/dev/dri", *gpu_group_args()]
        # extra.shm_size overrides the fleet default (docker.shm_size) for one placement —
        # the tcclaviger Flash-Next recipe wants 32g where the fleet runs 16g.
        args += ["--ipc=host", "--shm-size", extra.get("shm_size") or spec.get("shm_size", "16g")]
        # extra.ulimits: ["memlock=-1:-1", ...] → docker --ulimit, verbatim. Docker's default
        # memlock is 8 MiB; engines that pin large host buffers (expert offload to RAM) need it lifted.
        for u in extra.get("ulimits") or []:
            args += ["--ulimit", str(u)]
        # extra.security_opts: ["seccomp=/path/profile.json", ...] → docker --security-opt, verbatim
        # (host path ~-expanded after "seccomp="). Docker's default seccomp profile denies io_uring,
        # which the tcclaviger engine needs to long-term-pin its host PLE table.
        for o in extra.get("security_opts") or []:
            key, sep, val = str(o).partition("=")
            if key == "seccomp" and sep and val not in ("unconfined", "builtin"):
                val = str(Path(val).expanduser())
            args += ["--security-opt", f"{key}{sep}{val}"]
        if spec.get("models_dir"):
            args += ["-v", f"{spec['models_dir']}:/models"]
        if spec.get("weights_dir"):
            # Absolute identity.local_path: build_spec points model_path at /weights/<name> and
            # hands us the parent dir — mount it read-only, same contract as the llamacpp driver.
            args += ["-v", f"{spec['weights_dir']}:/weights:ro"]
        if spec.get("nas_dir"):
            # Second, read-only mount for weights that resolved onto roots.nas_dir
            # (engine.launch.build_spec / config.resolve_weights_path). Nothing in
            # the vLLM path exercises this today (no vLLM placement references NAS-
            # only weights yet), but build_spec computes it uniformly across
            # backends, so honor it here too for consistency — conditional, same as
            # llamacpp's mount, so a launch that never needs it doesn't get it.
            args += ["-v", f"{spec['nas_dir']}:/nas:ro"]
        if spec.get("vllm_cache"):
            args += ["-v", f"{spec['vllm_cache']}:/root/.cache/vllm"]
        # Placement-level bind mounts (extra.mounts: ["host:container[:ro]", ...]) —
        # the way to run an image with patched vLLM source files without rebuilding
        # it (Qwen3.8-Flash-Next needs four: ~/scratch/fnrepo/*.py over the nightly).
        # Host side is ~-expanded; everything else is passed to docker verbatim.
        for m in extra.get("mounts") or []:
            host, _, rest = str(m).partition(":")
            args += ["-v", f"{Path(host).expanduser()}:{rest}"]
        args += ["-p", f"{spec.get('bind_address', '127.0.0.1')}:{spec['port']}:8000"]
        if gpus:
            args += ["-e", f"{spec.get('visible_env', 'CUDA_VISIBLE_DEVICES')}={','.join(str(g) for g in gpus)}"]
        # The engine owns GPU pinning; drop any *_VISIBLE_DEVICES carried over in env
        # (the importer captures them from the launcher) so we don't emit duplicates.
        for k, v in (spec.get("env") or {}).items():
            if k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
                continue
            args += ["-e", f"{k}={v}"]
        args += [spec["image"], spec["model_path"], "--served-model-name", spec["served_model_name"]]
        if knobs.get("tensor_parallel_size"):
            args += ["--tensor-parallel-size", str(knobs["tensor_parallel_size"])]
        if knobs.get("max_model_len"):
            args += ["--max-model-len", str(knobs["max_model_len"])]
        if knobs.get("gpu_memory_util"):
            args += ["--gpu-memory-utilization", str(knobs["gpu_memory_util"])]
        if not pooling:
            args += ["--enable-prefix-caching"]
        if is_cpu:
            # CPU gains little from graph compilation and its warmup is slow-to-hanging;
            # eager keeps startup usable.
            args += ["--enforce-eager"]
        if knobs.get("max_num_seqs"):
            args += ["--max-num-seqs", str(knobs["max_num_seqs"])]
        if knobs.get("max_num_batched_tokens"):
            args += ["--max-num-batched-tokens", str(knobs["max_num_batched_tokens"])]
        kv = knobs.get("kv_cache_dtype")
        if kv and kv != "auto":
            args += ["--kv-cache-dtype", kv]
        mtp = knobs.get("mtp") or {}
        if mtp.get("enabled"):
            n = mtp.get("num_speculative_tokens") or 2
            args += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": n})]
        if extra.get("tool_call_parser"):
            args += ["--enable-auto-tool-choice", "--tool-call-parser", extra["tool_call_parser"]]
        if extra.get("reasoning_parser"):
            args += ["--reasoning-parser", extra["reasoning_parser"]]
        if extra.get("compilation_config"):
            args += ["--compilation-config", json.dumps(extra["compilation_config"])]
        if extra.get("chat_template"):
            args += ["--chat-template", extra["chat_template"]]
        if pooling:
            args += ["--runner", "pooling"]
        if extra.get("trust_remote_code"):
            args += ["--trust-remote-code"]
        # Raw passthrough for backend-native flags (§3.3) — power users / proven
        # launchers (e.g. --limit-mm-per-prompt). Appended verbatim, last.
        args += list(extra.get("extra_flags") or [])
        return args

    def launch(self, spec: dict) -> SeatInfo:
        run(["docker", "rm", "-f", spec["container_name"]], timeout=20)  # idempotent
        argv = self.compose(spec)
        rc, _out, errout = run(argv, timeout=120)
        if rc != 0:
            raise RuntimeError(f"docker run failed: {errout.strip() or 'unknown error'}")
        return SeatInfo(
            "vllm",
            spec["container_name"],
            spec["served_model_name"],
            spec.get("port"),
            spec.get("gpus") or [],
            "loading",
            {"image": spec.get("image"), "labels": spec.get("labels", {})},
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

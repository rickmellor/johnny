"""Read-only runtime probing: docker introspection + endpoint liveness.

P0 uses this to reproduce "today's view" (what's running right now, derived from
docker + `/v1/models`). The full backend-driver abstraction and label-derived
occupancy land at P2/P3; this is the dependency-light stateless core.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone

from .. import config as C
from ..util import run

# One retry for a docker probe that came back non-zero. Twice a healthy fleet read
# as empty because a single `docker info` / `docker ps` hiccup (daemon busy, a
# transient timeout) returned rc != 0 and nothing was recorded — see
# <state dir>/probe-errors.jsonl. Half a second is enough for a busy daemon to
# breathe and short enough that `resolve` still answers promptly.
RETRY_WAIT_S = 0.5

# The failure log is append-only forever otherwise; rotate once at 1 MiB.
_LOG_NAME = "probe-errors.jsonl"
_LOG_MAX_BYTES = 1024 * 1024


def _log_file():
    return C.get_paths().state_dir / _LOG_NAME


def log_probe_error(what: str, **fields) -> None:
    """Append ONE json line to <state dir>/probe-errors.jsonl. Never raises.

    probes swallow their own failures (that is the point of them), so without this
    an empty fleet view is indistinguishable from a fleet that really is empty.
    Diagnostics only — nothing reads this file back.
    """
    try:
        path = _log_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if path.stat().st_size > _LOG_MAX_BYTES:
                path.replace(path.with_name(path.name + ".1"))
        except OSError:
            pass  # nothing to rotate, or we can't — the append below decides
        rec = {
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "pid": os.getpid(),
            "argv": sys.argv[1:4],
            "what": what,
        }
        rec.update(fields)
        with path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except Exception:
        pass  # a failed diagnostic must never change what a probe returns


def _probe_docker(argv: list[str], *, timeout: float, what: str, parse, on_fail):
    """Run a docker probe once; on a non-zero rc wait RETRY_WAIT_S and run it ONCE more.

    `parse(out)` turns stdout into the probe's value, `on_fail()` is today's failure
    value (False / []) — the public return values are unchanged either way.
    """
    started = time.monotonic()
    rc, out, err = run(argv, timeout=timeout)
    if rc == 0:
        return parse(out)
    first_rc, first_err, first_dur = rc, err, time.monotonic() - started
    if RETRY_WAIT_S > 0:
        time.sleep(RETRY_WAIT_S)
    rc2, out2, _err2 = run(argv, timeout=timeout)
    if rc2 == 0:
        log_probe_error(what, outcome="recovered", rc=first_rc,
                        stderr=str(first_err)[:200], dur_s=round(first_dur, 2))
        return parse(out2)
    log_probe_error(what, outcome="failed", rc=first_rc, rc2=rc2,
                    stderr=str(first_err)[:200])
    return on_fail()


# Short-TTL memo for the docker probes. One resolve walks 2 drivers × (available +
# runtime_state), each hitting docker — that's 4× `docker info` (~100ms each) + 2×
# `docker ps` per call, ~400ms of pure repetition. 2s is well under any state change
# we act on, and one-shot CLI processes just get intra-call dedup.
_PROBE_TTL_S = 2.0
_memo: dict[str, tuple[float, object]] = {}


def _memoized(key: str, fn):
    hit = _memo.get(key)
    if hit and (time.monotonic() - hit[0]) <= _PROBE_TTL_S:
        return hit[1]
    val = fn()
    _memo[key] = (time.monotonic(), val)
    return val


def invalidate() -> None:
    """Drop every memoized probe. Called at mutation boundaries (see
    runtime.lock.mutation_lock): a launch/stop changes exactly the state the memo
    caches, and within the TTL a same-process follow-up (e.g. the next seat of a
    `profile up`) would otherwise plan against the pre-mutation container list —
    two TP2 seats landing on GPUs 0,1 (2026-08-22 incident)."""
    _memo.clear()

# Images that look like an inference seat (best-effort filter for P0 status).
INFER_IMAGE_HINTS = (
    "vllm",
    "ollama",
    "llama",
    "lmstudio",
    "sglang",
    "tgi",
    "text-generation",
    "radiance",
)


def docker_available() -> bool:
    def _probe() -> bool:
        # rc == 0 is the whole answer for `docker info`, so parse ignores stdout.
        return _probe_docker(["docker", "info"], timeout=6, what="docker info",
                             parse=lambda out: True, on_fail=lambda: False)

    return _memoized("docker_available", _probe)


# Only the fields johnny reads, and NOT `{{json .}}`: that renders `.Size`, which makes the docker CLI ask the
# daemon to size every container, and the daemon fails the WHOLE listing ("snapshotter.Usage failed for <id>")
# when one of them is being removed at that moment. With gate and job containers coming and going all day that
# was 585 failed listings in 13 h on specul8 (2026-12-16), 177 of them twice in a row = an empty fleet.
PS_FIELDS = ("ID", "Names", "Image", "Ports", "Labels", "State", "Status")
PS_FORMAT = "{" + ",".join('"%s":{{json .%s}}' % (f, f) for f in PS_FIELDS) + "}"


def docker_ps() -> list[dict]:
    """Running containers as a list of dicts (docker's --format json, one per line)."""

    def _parse(out: str) -> list[dict]:
        rows: list[dict] = []
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows

    def _probe() -> list[dict]:
        return _probe_docker(["docker", "ps", "--format", PS_FORMAT], timeout=10,
                             what="docker ps", parse=_parse, on_fail=list)

    return _memoized("docker_ps", _probe)


def host_ports(ports_field: str | None) -> list[int]:
    """Parse published host ports from docker's Ports field.

    e.g. "0.0.0.0:8000->8000/tcp, :::8000->8000/tcp" -> [8000]
    """
    res: set[int] = set()
    for part in (ports_field or "").split(","):
        part = part.strip()
        if "->" not in part:
            continue
        left = part.split("->", 1)[0]
        if ":" in left:
            hp = left.rsplit(":", 1)[1]
            if hp.isdigit():
                res.add(int(hp))
    return sorted(res)


def probe_models(port: int, host: str = "127.0.0.1", timeout: float = 2.0) -> str | None:
    """First served model id from an OpenAI-compatible /v1/models, or None if unreachable."""
    url = f"http://{host}:{port}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 (localhost)
            data = json.loads(r.read().decode())
        items = data.get("data") or []
        if items:
            return items[0].get("id")
        return None
    except Exception:
        return None


def list_seats() -> list[dict]:
    """Derive the current seat view from docker + endpoint probes.

    Returns dicts: {seat, image, port, model, state}. state is "ready" when an
    endpoint answers /v1/models, else "running" (container up, endpoint silent —
    loading or non-OpenAI). Distinguishing loading vs failed is a P3 concern.
    """
    seats: list[dict] = []
    for c in docker_ps():
        name = c.get("Names", "")
        image = c.get("Image", "")
        ports = host_ports(c.get("Ports", ""))
        looks_infer = any(k in image.lower() for k in INFER_IMAGE_HINTS)

        model = None
        served_port = None
        for p in ports:
            mid = probe_models(p)
            if mid:
                model, served_port = mid, p
                break

        if not looks_infer and model is None:
            continue  # unrelated container

        if served_port is None and ports:
            served_port = ports[0]
        seats.append(
            {
                "seat": name,
                "image": image,
                "port": served_port,
                "model": model,
                "state": "ready" if model else "running",
            }
        )
    return seats

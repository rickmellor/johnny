"""Probe failures must leave evidence behind.

Regression for the "healthy fleet looked empty" class of bug: `docker ps` /
`docker info` failing (or a driver raising) made `all_seats()` return [] with
nothing recorded, so afterwards there was no way to tell WHICH probe failed.
Here the probes retry once and every failure is appended to
<state dir>/probe-errors.jsonl. No real docker is touched.
"""

from __future__ import annotations

import json
from unittest import mock

from johnny import engine
from johnny.runtime import probe


LOG_NAME = "probe-errors.jsonl"


def _env(tmp_path, monkeypatch):
    """All state inside tmp_path (the log lives in the state dir), and no sleeping."""
    monkeypatch.setenv("JOHNNY_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("JOHNNY_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(probe, "RETRY_WAIT_S", 0)
    probe.invalidate()


def _log_lines(tmp_path):
    p = tmp_path / "state" / LOG_NAME
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def _seq(results):
    """A fake probe.run replaying (rc, out, err) tuples; records each argv."""
    calls: list = []

    def fake_run(argv, timeout=10, env=None):
        calls.append(argv)
        return results[min(len(calls) - 1, len(results) - 1)]

    fake_run.calls = calls
    return fake_run


# --- docker_ps ---

def test_docker_ps_recovers_on_second_try(tmp_path, monkeypatch):
    _env(tmp_path, monkeypatch)
    row = {"Names": "johnny-chat-8000", "Image": "vllm", "Ports": "0.0.0.0:8000->8000/tcp"}
    fake = _seq([(1, "", "Cannot connect to the Docker daemon"), (0, json.dumps(row), "")])
    with mock.patch.object(probe, "run", fake):
        assert probe.docker_ps() == [row], "the second attempt's result must be used"
    lines = _log_lines(tmp_path)
    assert len(lines) == 1, f"exactly one log line expected, got {len(lines)}: {lines}"
    assert lines[0]["outcome"] == "recovered", lines[0]
    assert lines[0]["what"] == "docker ps", lines[0]
    assert lines[0]["rc"] == 1, lines[0]
    assert "stderr" in lines[0] and "dur_s" in lines[0], lines[0]
    assert len(fake.calls) == 2, f"expected 2 docker ps invocations, got {len(fake.calls)}"


def test_docker_ps_both_attempts_fail(tmp_path, monkeypatch):
    _env(tmp_path, monkeypatch)
    fake = _seq([(1, "", "boom"), (1, "", "boom")])
    with mock.patch.object(probe, "run", fake):
        assert probe.docker_ps() == [], "the return value must stay today's ([])"
    lines = _log_lines(tmp_path)
    assert len(lines) == 1, f"exactly one log line expected, got {lines}"
    assert lines[0]["outcome"] == "failed", lines[0]
    assert lines[0]["what"] == "docker ps", lines[0]
    assert len(fake.calls) == 2, f"exactly one retry, got {len(fake.calls)} calls"


def test_docker_ps_success_first_time_logs_nothing(tmp_path, monkeypatch):
    _env(tmp_path, monkeypatch)
    row = {"Names": "johnny-chat-8000"}
    fake = _seq([(0, json.dumps(row), "")])
    with mock.patch.object(probe, "run", fake):
        assert probe.docker_ps() == [row]
    assert _log_lines(tmp_path) == [], "a probe that succeeded must not log"
    assert len(fake.calls) == 1, f"no retry on success, got {len(fake.calls)} calls"


# --- docker_available ---

def test_docker_available_recovered(tmp_path, monkeypatch):
    _env(tmp_path, monkeypatch)
    fake = _seq([(1, "", "nope"), (0, "Client: OK\n", "")])
    with mock.patch.object(probe, "run", fake):
        assert probe.docker_available() is True
    lines = _log_lines(tmp_path)
    assert len(lines) == 1 and lines[0]["outcome"] == "recovered", lines
    assert lines[0]["what"] == "docker info", lines[0]


def test_docker_available_failed(tmp_path, monkeypatch):
    _env(tmp_path, monkeypatch)
    fake = _seq([(1, "", "nope"), (1, "", "nope")])
    with mock.patch.object(probe, "run", fake):
        assert probe.docker_available() is False
    lines = _log_lines(tmp_path)
    assert len(lines) == 1 and lines[0]["outcome"] == "failed", lines


def test_docker_available_success_first_time(tmp_path, monkeypatch):
    _env(tmp_path, monkeypatch)
    fake = _seq([(0, "Client: OK\n", "")])
    with mock.patch.object(probe, "run", fake):
        assert probe.docker_available() is True
    assert _log_lines(tmp_path) == [], "a probe that succeeded must not log"
    assert len(fake.calls) == 1


# --- engine: a raising driver must not blank the fleet silently ---

class _Driver:
    name = "ok"

    def __init__(self, seats=(), raise_on=None):
        self._seats = list(seats)
        self._raise_on = raise_on

    def available(self):
        if self._raise_on == "available":
            raise RuntimeError("available exploded")
        return True

    def runtime_state(self):
        if self._raise_on == "runtime_state":
            raise RuntimeError("runtime_state exploded")
        return list(self._seats)


def test_all_seats_survives_a_raising_driver(tmp_path, monkeypatch):
    _env(tmp_path, monkeypatch)
    good = _Driver(seats=["seat-good"])
    bad = _Driver(seats=["seat-bad"], raise_on="runtime_state")
    with mock.patch.object(engine, "drivers_from_config", return_value={"ok": good, "bad": bad}):
        seats = engine.all_seats({})
    assert seats == ["seat-good"], f"the healthy driver's seats must survive, got {seats}"
    lines = _log_lines(tmp_path)
    driver_lines = [ln for ln in lines if ln.get("what") == "driver"]
    assert len(driver_lines) == 1, f"exactly one driver line expected, got {lines}"
    assert driver_lines[0]["driver"] == "bad", driver_lines[0]
    assert driver_lines[0]["where"] == "runtime_state", driver_lines[0]
    assert "runtime_state exploded" in driver_lines[0]["error"], driver_lines[0]


def test_all_seats_logs_a_raising_available(tmp_path, monkeypatch):
    _env(tmp_path, monkeypatch)
    good = _Driver(seats=["seat-good"])
    bad = _Driver(raise_on="available")
    with mock.patch.object(engine, "drivers_from_config", return_value={"ok": good, "bad": bad}):
        seats = engine.all_seats({})
    assert seats == ["seat-good"], seats
    lines = [ln for ln in _log_lines(tmp_path) if ln.get("what") == "driver"]
    assert len(lines) == 1 and lines[0]["where"] == "available", lines


def test_drivers_from_config_logs_a_raising_driver(tmp_path, monkeypatch):
    _env(tmp_path, monkeypatch)

    def boom(name, **kw):
        raise RuntimeError("driver ctor exploded")

    with mock.patch.object(engine, "get_driver", side_effect=boom):
        assert engine.drivers_from_config({"backends": {"enabled": ["vllm"]}}) == {}
    lines = [ln for ln in _log_lines(tmp_path) if ln.get("what") == "driver"]
    assert len(lines) == 1 and lines[0]["driver"] == "vllm", lines
    assert lines[0]["where"] == "load", lines


# --- log_probe_error itself ---

def test_log_probe_error_never_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("JOHNNY_STATE_DIR", str(tmp_path / "locked"))
    (tmp_path / "locked").mkdir()
    (tmp_path / "locked").chmod(0o500)
    try:
        probe.log_probe_error("docker ps", outcome="failed", rc=1)  # must not raise
    finally:
        (tmp_path / "locked").chmod(0o700)


def test_log_probe_error_rotates_a_large_file(tmp_path, monkeypatch):
    monkeypatch.setenv("JOHNNY_STATE_DIR", str(tmp_path / "state"))
    (tmp_path / "state").mkdir(parents=True)
    log = tmp_path / "state" / LOG_NAME
    log.write_text("x" * (1024 * 1024 + 10))
    probe.log_probe_error("docker info", outcome="failed", rc=1)
    rotated = tmp_path / "state" / (LOG_NAME + ".1")
    assert rotated.exists(), "an over-cap file must be rotated to .1"
    assert rotated.read_text().startswith("xxx"), "the rotated file holds the old content"
    lines = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    assert len(lines) == 1 and lines[0]["what"] == "docker info", lines


def test_log_probe_error_line_shape(tmp_path, monkeypatch):
    monkeypatch.setenv("JOHNNY_STATE_DIR", str(tmp_path / "state"))
    probe.log_probe_error("docker ps", outcome="failed", rc=1)
    lines = _log_lines(tmp_path)
    assert len(lines) == 1, lines
    rec = lines[0]
    for key in ("at", "pid", "argv", "what"):
        assert key in rec, f"{key} missing from {rec}"
    assert rec["what"] == "docker ps" and rec["outcome"] == "failed" and rec["rc"] == 1


def test_all_seats_does_not_log_a_disabled_backend(tmp_path, monkeypatch):
    class Disabled(_Driver):
        name = "lmstudio"

        def available(self):
            return False

    with mock.patch.object(engine, "drivers_from_config", return_value={"lmstudio": Disabled()}), \
         mock.patch.object(engine.probe, "docker_available", return_value=False):
        assert engine.all_seats({}) == []
    assert _log_lines(tmp_path) == [], "a backend this box simply lacks must not spam the log"


# --- docker ps must not ask the daemon for container sizes ---

def test_docker_ps_format_never_renders_size(tmp_path, monkeypatch):
    """`{{json .}}` renders .Size, which makes docker size every container and fail the whole
    listing while one is being removed (snapshotter.Usage failed). Only named fields."""
    assert "Size" not in probe.PS_FORMAT
    assert "{{json .}}" not in probe.PS_FORMAT
    for f in ("Names", "Image", "Ports", "Labels"):
        assert "{{json .%s}}" % f in probe.PS_FORMAT
    _env(tmp_path, monkeypatch)
    row = {"ID": "abc", "Names": "n", "Image": "i", "Ports": "", "Labels": "a=b", "State": "running", "Status": "Up"}
    fake = _seq([(0, json.dumps(row), "")])
    with mock.patch.object(probe, "run", fake):
        assert probe.docker_ps() == [row]
    assert len(fake.calls) == 1
    assert probe.PS_FORMAT in str(fake.calls[0]), fake.calls[0]

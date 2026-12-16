"""`launch.up()` must never recreate a container that is already running.

`up`'s idempotency check is the fleet probe (`all_seats`), which swallows every
error a backend raises (`engine/__init__.all_seats`' `except Exception: continue`) —
so a transient `docker ps` failure, or a probe gap, makes a healthy running seat look
absent. `up` then fell through to the driver's launch, which begins with
`docker rm -f <container_name>` and so destroyed the live seat (2026-12-15:
`johnny profile up` recreated a running, ready seat that way).

The guard is a second, cheap question asked inside the mutation lock: is the exact
container this launch would use running? (`drv.alive(name)` — a `docker inspect` of
one name, which never raises.) If it is, report "exists" and launch nothing.

Everything here is mocked: no docker, no network, no real config/registry. The seam
is the one tests/test_radiance_wiring.py::test_launch_up_reaches_the_radiance_driver
uses — tmp_path config/state dirs plus a mocked `engine.launch.get_driver`.
"""
from __future__ import annotations

from unittest import mock

from johnny import config as C
from johnny.backends.base import SeatInfo
from johnny.engine.launch import up as launch_up

MODEL = "guard-model"
PLACEMENT_ID = "guard-tp1-mml8192"
PORT = 8123
CONTAINER = f"johnny-{MODEL}-{PORT}"

REG = {
    "models": {
        MODEL: {
            "identity": {"local_path": "guard-model/model.gguf"},
            "placements": [
                {
                    "id": PLACEMENT_ID,
                    "backend": "vllm",
                    "use_case": "latency",
                    "knobs": {"gpu_count": 1, "tensor_parallel_size": 1, "max_model_len": 8192},
                    "extra": {},
                    "env": {},
                }
            ],
        }
    }
}


class _HW:
    vendor = "amd"
    groups = []  # no homogeneous groups -> assign_gpus falls back to sorted(free)


class FakeDriver:
    """Stands in for a docker-backed driver: records launches, answers `alive`."""

    backend = "vllm"

    def __init__(self, running: bool):
        self.running = running
        self.launched: list[dict] = []
        self.alive_calls: list[str] = []

    def available(self) -> bool:
        return True

    def launch(self, spec: dict) -> SeatInfo:
        self.launched.append(spec)
        return SeatInfo(backend=spec["labels"]["johnny.backend"], name=spec["container_name"],
                        model=spec["served_model_name"], port=spec["port"], gpus=list(spec["gpus"]),
                        state="loading")

    def alive(self, seat: str) -> bool:
        self.alive_calls.append(seat)
        return self.running


def _cfg() -> dict:
    # roots.models_dir deliberately does not exist here, so nothing can reach the
    # filesystem through resolve_weights_path.
    return {"roots": {"models_dir": "/nonexistent/models-root"}, "docker": {}, "network": {"bind_address": "127.0.0.1"}}


def _run(tmp_path, *, drv, seats, **up_kwargs):
    """Call the real launch.up with every external dependency faked.

    `seats` is what the fleet probe (all_seats) returns — empty in the probe-gap
    cases — and `drv` is the driver `up` would launch through.
    """
    C.write_yaml(C.get_paths().config_file, _cfg())  # so load_config() inside up() sees this box
    with mock.patch("johnny.registry.store.load", return_value=REG), \
         mock.patch("johnny.engine.launch.all_seats", return_value=seats), \
         mock.patch("johnny.engine.launch.free_gpus", return_value=[4]), \
         mock.patch("johnny.engine.launch.viable", return_value=(True, "ok")), \
         mock.patch("johnny.hardware.detect.detect", return_value=_HW()), \
         mock.patch("johnny.engine.launch.get_driver", return_value=drv):
        return launch_up(MODEL, placement_id=PLACEMENT_ID, port=PORT, **up_kwargs)


def _seat(name=CONTAINER, port=PORT, model=MODEL):
    return SeatInfo(backend="vllm", name=name, model=model, port=port, gpus=[4], state="ready")


def _env(tmp_path, monkeypatch):
    # All state inside tmp_path: the mutation lock and load_config would otherwise
    # read the real ~/.config/johnny.
    monkeypatch.setenv("JOHNNY_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("JOHNNY_STATE_DIR", str(tmp_path / "state"))


def test_probe_miss_but_container_running_does_not_relaunch(tmp_path, monkeypatch):
    """THE regression: probe returns nothing, the container is running → no launch."""
    _env(tmp_path, monkeypatch)
    drv = FakeDriver(running=True)
    res = _run(tmp_path, drv=drv, seats=[])
    assert res["action"] == "exists", f"probe miss on a running container must not launch, got: {res}"
    assert res["state"] == "running", f"a running container reports state running, got: {res}"
    assert res["port"] == PORT and res["model"] == MODEL, f"result must carry the seat/port/model, got: {res}"
    assert res["seat"] == CONTAINER, f"seat should be the container name, got: {res['seat']}"
    assert "note" in res, f"the result must say why the probe missed, got: {res}"
    assert drv.launched == [], f"the driver must NOT be launched, got {len(drv.launched)} launch(es): {drv.launched}"
    assert drv.alive_calls == [CONTAINER], f"alive() must be asked about this exact container, got {drv.alive_calls}"


def test_force_still_recreates_a_running_container(tmp_path, monkeypatch):
    """--force keeps today's behaviour: replace the seat."""
    _env(tmp_path, monkeypatch)
    drv = FakeDriver(running=True)
    res = _run(tmp_path, drv=drv, seats=[], force=True)
    assert res["action"] == "launched", f"--force must launch, got: {res}"
    assert len(drv.launched) == 1, f"--force must launch exactly once, got {drv.launched}"
    assert drv.alive_calls == [], f"--force must not consult alive(), got {drv.alive_calls}"


def test_swap_still_recreates_a_running_container(tmp_path, monkeypatch):
    """--swap keeps today's behaviour too: the guard is skipped and this launches."""
    _env(tmp_path, monkeypatch)
    other = _seat(name="johnny-other-9000", port=9000, model="other-model")
    drv = FakeDriver(running=True)
    res = _run(tmp_path, drv=drv, seats=[other], swap=other.name)
    assert res["action"] == "launched", f"--swap must launch, got: {res}"
    assert drv.alive_calls == [], f"--swap must not consult alive(), got {drv.alive_calls}"
    assert len(drv.launched) == 1, f"--swap must launch exactly once, got {drv.launched}"


def test_container_not_running_launches_as_today(tmp_path, monkeypatch):
    """Probe miss + genuinely no container → launch (no guard, no behaviour change)."""
    _env(tmp_path, monkeypatch)
    drv = FakeDriver(running=False)
    res = _run(tmp_path, drv=drv, seats=[])
    assert res["action"] == "launched", f"a seat that is really absent must launch, got: {res}"
    assert len(drv.launched) == 1, f"the driver must launch exactly once, got {drv.launched}"
    assert drv.alive_calls == [CONTAINER], f"alive() must have been consulted, got {drv.alive_calls}"


def test_probe_hit_short_circuits_without_alive(tmp_path, monkeypatch):
    """Today's healthy path: the probe sees the seat → exists, and alive() isn't needed."""
    _env(tmp_path, monkeypatch)
    drv = FakeDriver(running=True)
    live = _seat()
    res = _run(tmp_path, drv=drv, seats=[live])
    assert res["action"] == "exists", f"an already-up seat must short-circuit, got: {res}"
    assert res["seat"] == live.name and res["state"] == "ready", f"the probe's seat wins, got: {res}"
    assert drv.alive_calls == [], f"alive() must not be consulted when the probe found the seat, got {drv.alive_calls}"
    assert drv.launched == [], f"nothing must launch, got {drv.launched}"


def test_guard_uses_the_container_name_the_launch_would_use(tmp_path, monkeypatch):
    """The name alive() is asked about is build_spec's own expression, not a copy."""
    from johnny.engine.launch import build_spec

    _env(tmp_path, monkeypatch)
    drv = FakeDriver(running=True)
    _run(tmp_path, drv=drv, seats=[])
    spec = build_spec(MODEL, REG["models"][MODEL], REG["models"][MODEL]["placements"][0], [4], PORT, _cfg(), _HW())
    assert drv.alive_calls == [spec["container_name"]], (
        f"alive() must be asked about the container this launch would use "
        f"({spec['container_name']}), got {drv.alive_calls}"
    )


def test_launch_without_port_keeps_todays_behaviour(tmp_path, monkeypatch):
    """port=None → the guard cannot name a container, so today's path runs unchanged."""
    _env(tmp_path, monkeypatch)
    drv = FakeDriver(running=True)
    with mock.patch("johnny.registry.store.load", return_value=REG), \
         mock.patch("johnny.engine.launch.all_seats", return_value=[]), \
         mock.patch("johnny.engine.launch.free_gpus", return_value=[4]), \
         mock.patch("johnny.engine.launch.viable", return_value=(True, "ok")), \
         mock.patch("johnny.hardware.detect.detect", return_value=_HW()), \
         mock.patch("johnny.engine.launch.get_driver", return_value=drv):
        res = launch_up(MODEL, placement_id=PLACEMENT_ID)
    assert res["action"] == "launched", f"a port=None launch must go ahead, got: {res}"
    assert drv.alive_calls == [], f"no container name is known before port allocation, got {drv.alive_calls}"
    assert len(drv.launched) == 1, f"the driver must launch exactly once, got {drv.launched}"


def test_driver_without_alive_launches_as_today(tmp_path, monkeypatch):
    """A driver that cannot tell (no alive) keeps today's behaviour rather than failing."""
    _env(tmp_path, monkeypatch)

    class NoAliveDriver(FakeDriver):
        # The base Driver answers alive() unconditionally (True); a driver that
        # genuinely cannot tell must not have the attribute at all.
        alive = None

        def __init__(self):
            super().__init__(running=True)

    drv = NoAliveDriver()
    res = _run(tmp_path, drv=drv, seats=[])
    assert res["action"] == "launched", f"a driver without a usable alive() must launch, got: {res}"
    assert len(drv.launched) == 1, f"the driver must launch exactly once, got {drv.launched}"

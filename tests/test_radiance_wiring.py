"""Radiance *wiring*: the seams outside backends/radiance.py that make a
`backend: radiance` placement launchable like a vllm one.

Nothing here touches docker, the network or the real config/registry — the registry is
faked the way tests/test_systemd_backend.py does it, and the spec is built by the real
`engine.launch.build_spec` so the image/weights-path resolution is the production path,
not a hand-written dict (the driver's own argv contract lives in test_radiance_backend.py).
"""
from __future__ import annotations

from unittest import mock

import yaml

from johnny import config as C
from johnny import doctor as D
from johnny.backends import get_driver
from johnny.backends.radiance import RadianceDriver
from johnny.engine import drivers_from_config
from johnny.engine.launch import build_spec
from johnny.engine.launch import up as launch_up
from johnny.registry import normalize as N
from johnny.runtime import probe

MODEL_PATH = "/abs/dir/model.rad"

REG = {
    "models": {
        "rad-model": {
            "identity": {"local_path": MODEL_PATH},
            "capabilities": {"native_context": 200000},
            "placements": [
                {
                    "id": "rad-tp1-mml200000",
                    "backend": "radiance",
                    "use_case": "latency",
                    "knobs": {
                        "gpu_count": 1,
                        "tensor_parallel_size": 1,
                        "max_model_len": 200000,
                        "max_num_seqs": 8,
                        "kv_cache_dtype": "i8",
                        "mtp": {"enabled": True, "num_speculative_tokens": 2},
                    },
                    "extra": {},
                    "env": {},
                }
            ],
        }
    }
}

PLACEMENT = REG["models"]["rad-model"]["placements"][0]


def _flag(argv, flag):
    """Every value following `flag` in argv (same helper as test_radiance_backend.py)."""
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


class _HW:
    vendor = "amd"
    groups = []  # no homogeneous groups -> assign_gpus falls back to sorted(free)


def _cfg(**docker):
    """Minimal config: one models root + whatever `docker.*` keys the test names.
    roots.models_dir is a path that does NOT exist on this box, so nothing below can
    accidentally hit the filesystem via resolve_weights_path."""
    return {"roots": {"models_dir": "/nonexistent/models-root"}, "docker": dict(docker), "network": {"bind_address": "127.0.0.1"}}


# ---- (a) config.resolve_image -----------------------------------------------


def test_resolve_image_radiance_default_when_config_omits_it():
    # A config from before the key existed must still resolve an image, or build_spec
    # hands the driver image=None and compose launches a null image.
    assert C.DEFAULT_RADIANCE_IMAGE == "stilldeadcode/radiance:2.7.0"
    assert C.resolve_image(_cfg(), backend="radiance") == "stilldeadcode/radiance:2.7.0"
    assert C.resolve_image({}, backend="radiance") == "stilldeadcode/radiance:2.7.0"


def test_resolve_image_radiance_config_override():
    assert C.resolve_image(_cfg(radiance_image="stilldeadcode/radiance:3.0.0"), backend="radiance") == (
        "stilldeadcode/radiance:3.0.0"
    )


def test_resolve_image_radiance_placement_image_wins():
    # Per-placement pin beats the global default (config.resolve_image's model_id path),
    # and build_spec already prefers placement["image"] directly.
    assert C.resolve_image(_cfg(), backend="radiance", model_id="rad-model") == "stilldeadcode/radiance:2.7.0"
    reg = {"models": {"rad-model": {"placements": [{"backend": "radiance", "image": "stilldeadcode/radiance:2.5.0"}]}}}
    with mock.patch("johnny.registry.store.load", return_value=reg):
        assert C.resolve_image(_cfg(), backend="radiance", model_id="rad-model") == "stilldeadcode/radiance:2.5.0"
    # A pin carrying a *different* backend must not leak into the radiance answer.
    reg2 = {"models": {"rad-model": {"placements": [{"backend": "vllm", "image": "vllm/vllm-openai-rocm:v0.28.0"}]}}}
    with mock.patch("johnny.registry.store.load", return_value=reg2):
        assert C.resolve_image(_cfg(), backend="radiance", model_id="rad-model") == (
            "stilldeadcode/radiance:2.7.0"
        )


def test_resolve_image_other_backends_unchanged():
    # Guard the "change nothing for the other backends" rule.
    assert C.resolve_image(_cfg(), backend="vllm") is None
    assert C.resolve_image(_cfg(vllm_image="v:1"), backend="vllm") == "v:1"
    assert C.resolve_image(_cfg(llamacpp_image="l:1"), backend="llamacpp") == "l:1"
    assert C.resolve_image(_cfg(), backend="vllm", device="cpu") == C.DEFAULT_VLLM_CPU_IMAGE


def test_doctor_lists_radiance_among_the_docker_backends():
    # doctor hard-codes the backend list; radiance must appear wherever docker does.
    with mock.patch("johnny.doctor.which", return_value="/usr/bin/docker"):
        detail = next(c["detail"] for c in D.run_checks() if c["name"] == "backends")
    assert "radiance(docker)" in detail
    with mock.patch("johnny.doctor.which", return_value=None):
        detail = next(c["detail"] for c in D.run_checks() if c["name"] == "backends")
    assert "radiance" not in detail


def test_radiance_image_hint_is_in_the_infer_image_list():
    # A radiance container that lost its johnny.* labels should still show up on the
    # label-less fallback path (runtime/probe.INFER_IMAGE_HINTS).
    assert "radiance" in probe.INFER_IMAGE_HINTS


def test_autodiscover_lists_radiance_as_a_docker_backend():
    # `johnny init` writes backends.enabled from this dict; without the entry a fresh
    # box never gets a radiance driver built.
    with mock.patch("johnny.config.which", return_value="/usr/bin/docker"), mock.patch("johnny.config.os.name", "posix"):
        assert C.autodiscover()["backends"]["radiance"] is True
    with mock.patch("johnny.config.which", return_value=None), mock.patch("johnny.config.os.name", "posix"):
        assert C.autodiscover()["backends"]["radiance"] is False


# ---- (b) build_spec -> compose / render_config ------------------------------


def _spec_for(placement=None):
    """The production spec for the placement above: one GPU (4), host port 8061."""
    return build_spec("rad-model", REG["models"]["rad-model"], placement or PLACEMENT, [4], 8061, _cfg(), _HW())


def test_build_spec_resolves_a_radiance_image():
    spec = _spec_for()
    assert spec["image"] == "stilldeadcode/radiance:2.7.0"
    assert spec["model_path"] == "/weights/model.rad"  # absolute local_path → /weights/<name>
    assert spec["weights_dir"] == "/abs/dir"
    assert spec["labels"]["johnny.backend"] == "radiance"
    assert "radiance_image" in C.build_default_config()["docker"]


def test_build_spec_placement_image_pin_reaches_compose():
    p = dict(PLACEMENT)
    p["image"] = "stilldeadcode/radiance:2.5.0"
    argv = RadianceDriver().compose(_spec_for(p))
    assert argv[-3] == "stilldeadcode/radiance:2.5.0"


def test_compose_from_a_real_spec(tmp_path):
    argv = RadianceDriver(state_dir=tmp_path).compose(_spec_for())
    assert None not in argv and "" not in argv
    assert argv[-3] == "stilldeadcode/radiance:2.7.0"  # a real image, not null
    assert "ROCR_VISIBLE_DEVICES=4" in _flag(argv, "-e")
    assert "/abs/dir:/weights:ro" in _flag(argv, "-v")
    assert "127.0.0.1:8061:8000" in _flag(argv, "-p")
    assert f"{tmp_path}/johnny-rad-model-8061.yaml:/etc/radiance/radiance.yaml:ro" in argv


def test_render_config_from_a_real_spec(tmp_path):
    cfg = yaml.safe_load(RadianceDriver(state_dir=tmp_path).render_config(_spec_for()))
    model = cfg["models"]["rad-model"]
    assert model["model"] == "/weights/model.rad"
    assert model["max-num-seqs"] == 8
    assert model["tp"] == 1
    assert model["max-model-len"] == 200000
    assert model["kv-cache-dtype"] == "i8"
    assert model["num-speculative-tokens"] == 2
    assert cfg["server"] == {"host": "0.0.0.0", "port": 8000}


# ---- (c) driver construction from config ------------------------------------


def test_drivers_from_config_builds_radiance_with_models_dir_and_image():
    drivers = drivers_from_config(
        {
            "roots": {"models_dir": "/home/rick/models"},
            "docker": {"radiance_image": "stilldeadcode/radiance:3.1.0"},
            "backends": {"enabled": ["radiance"]},
        }
    )
    assert isinstance(drivers["radiance"], RadianceDriver)
    assert str(drivers["radiance"].models_dir) == "/home/rick/models"
    assert drivers["radiance"].image == "stilldeadcode/radiance:3.1.0"


def test_drivers_from_config_radiance_absent_when_not_enabled():
    assert "radiance" not in drivers_from_config({"backends": {"enabled": ["vllm"]}})


def test_get_driver_knows_radiance():
    assert isinstance(get_driver("radiance"), RadianceDriver)


def test_launch_up_reaches_the_radiance_driver(tmp_path, monkeypatch):
    # The end-to-end seam: engine.launch.up's get_driver(backend, …).launch(spec) line
    # must land on RadianceDriver with a real image, exactly as it does for vllm.
    calls = []

    def fake_run(argv, timeout=0):
        calls.append(argv)
        return 0, "", ""

    # Keep all state inside tmp_path: the mutation lock and load_config both read the
    # real ~/.config/johnny otherwise, and no docker is touched.
    monkeypatch.setenv("JOHNNY_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("JOHNNY_STATE_DIR", str(tmp_path / "state"))
    C.write_yaml(C.get_paths().config_file, _cfg())  # so load_config() inside up() sees this box
    # The driver's own state_dir is a plain instance attribute (no class default), so
    # the only way to redirect the rendered config is to build the driver ourselves.
    drv = RadianceDriver(models_dir="/nonexistent/models-root", image=None, state_dir=tmp_path / "rad")
    with mock.patch("johnny.registry.store.load", return_value=REG), \
         mock.patch("johnny.engine.launch.probe.docker_available", return_value=True), \
         mock.patch("johnny.engine.launch.probe.docker_ps", return_value=[]), \
         mock.patch("johnny.engine.launch.free_gpus", return_value=[4]), \
         mock.patch("johnny.engine.launch.viable", return_value=(True, "ok")), \
         mock.patch("johnny.hardware.detect.detect", return_value=_HW()), \
         mock.patch("johnny.backends.radiance.run", side_effect=fake_run), \
         mock.patch("johnny.engine.launch.get_driver", return_value=drv) as get_driver_calls:
        res = launch_up("rad-model", placement_id="rad-tp1-mml200000")
    assert res["action"] == "launched" and res["state"] == "loading"
    # port 8000 = the real allocate_port path (config network.ports.base, nothing running)
    assert res["gpus"] == [4] and res["port"] == 8000 and res["seat"] == "johnny-rad-model-8000"
    argv = calls[-1]
    assert argv[:2] == ["docker", "run"] and argv[-3] == "stilldeadcode/radiance:2.7.0"
    assert "ROCR_VISIBLE_DEVICES=4" in _flag(argv, "-e") and "--config" in argv
    assert "127.0.0.1:8000:8000" in _flag(argv, "-p")
    assert (tmp_path / "rad" / "johnny-rad-model-8000.yaml").exists()  # the rendered config was written
    # and it was built through the real factory, keyed on the placement's backend
    assert get_driver_calls.call_args.args == ("radiance",)
    assert get_driver_calls.call_args.kwargs["image"] == "stilldeadcode/radiance:2.7.0"


# ---- (d) normalize ----------------------------------------------------------


def test_tp_label_prints_tp_for_radiance_only():
    assert N.tp_label({"backend": "radiance", "knobs": {"tensor_parallel_size": 4, "gpu_count": 4}}) == "TP4"
    assert N.tp_label({"backend": "radiance", "knobs": {"tensor_parallel_size": 1}}) == "TP1"
    # unchanged for the others
    assert N.tp_label({"backend": "vllm", "knobs": {"tensor_parallel_size": 2}}) == "2"
    assert N.tp_label({"backend": "llamacpp", "knobs": {"gpu_count": 2}}) == "split"
    assert N.tp_label({"backend": "radiance", "knobs": {"gpu_count": 0}}) == "CPU"
    assert N.tp_label({"backend": "systemd", "knobs": {"gpu_count": 0}}) == "CPU"
    assert N.tp_label({"backend": "systemd", "knobs": {"gpu_count": 1}}) == "—"


def test_current_runtimes_knows_the_radiance_image():
    assert N.current_runtimes({})["radiance"] == "stilldeadcode/radiance:2.7.0"
    assert N.current_runtimes(_cfg(radiance_image="stilldeadcode/radiance:3.0.0"))["radiance"] == (
        "stilldeadcode/radiance:3.0.0"
    )
    # and staleness actually fires for a radiance placement on an old tag
    p = {"backend": "radiance", "image": "stilldeadcode/radiance:2.6.0", "perf": {"peak_tok_s": 10.0},
         "validation_key": {"hardware_fingerprint": "4xamd-gfx1201-32g"}}
    assert N.placement_status(p, N.current_runtimes({})) == "stale"
    p_same = dict(p, image="stilldeadcode/radiance:2.7.0")
    assert N.placement_status(p_same, N.current_runtimes({})) == "validated"

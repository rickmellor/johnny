"""RadianceDriver: the config-file-driven docker backend (render_config + compose, pure).

Radiance takes ONE YAML file (`--config`), so unlike vllm/llamacpp there are no server
flags to assert on — the contract is (a) what the rendered YAML says and (b) that the
docker argv mounts it, pins GPUs via ROCR_VISIBLE_DEVICES, and ends with the image then
`--config …`. Both are pure functions of a literal spec dict; no docker, no I/O.
"""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import yaml

from johnny.backends import get_driver
from johnny.backends.radiance import RadianceDriver


def _spec(**extra):
    return {
        "container_name": "johnny-rad-8002",
        "port": 8002,
        "image": "stilldeadcode/radiance:2.7.0",
        "model_path": "/models/qwen4-35b.rad",
        "served_model_name": "qwen4-rad",
        "gpus": [4, 5],
        "knobs": {"tensor_parallel_size": 2},
        "extra": extra,
        "models_dir": "/mnt/data/models",
        "labels": {"johnny.managed": "true", "johnny.backend": "radiance", "johnny.gpus": "4 5"},
    }


def _flag(argv, flag):
    """Every value following `flag` in argv."""
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


def _model(cfg, key="qwen4-rad"):
    return cfg["models"][key]


# ---- factory / capabilities -------------------------------------------------


def test_get_driver_knows_radiance():
    drv = get_driver("radiance")
    assert isinstance(drv, RadianceDriver) and drv.name == "radiance"


def test_get_driver_passes_models_dir_image_and_state_dir():
    drv = get_driver("radiance", models_dir="/mnt/data/models", image="rad:1", state_dir="/tmp/rsd")
    assert drv.models_dir == Path("/mnt/data/models") and drv.image == "rad:1"
    assert drv.state_dir == Path("/tmp/rsd")


def test_default_state_dir_is_under_user_state():
    assert RadianceDriver().state_dir == Path.home() / ".local" / "state" / "johnny" / "radiance"


def test_capabilities_are_docker_with_tunable_knobs():
    caps = RadianceDriver().capabilities()
    assert caps.kind == "docker" and caps.per_gpu_placement and caps.metrics and caps.logs
    assert caps.tunable_knobs and not caps.jit_native and not caps.ttl_native


# ---- render_config ----------------------------------------------------------


_EVERY_KNOB = {
    "tensor_parallel_size": 2,
    "max_model_len": 200000,
    "max_num_seqs": 8,
    "max_num_batched_tokens": 4096,
    "kv_cache_dtype": "i8",
    "mtp": {"enabled": True, "num_speculative_tokens": 3},
}


def test_render_config_maps_knobs_to_dashed_keys():
    spec = _spec()
    spec["knobs"] = dict(_EVERY_KNOB)
    cfg = yaml.safe_load(RadianceDriver().render_config(spec))
    assert cfg["server"] == {"host": "0.0.0.0", "port": 8000}
    assert _model(cfg) == {
        "model": "/models/qwen4-35b.rad",
        "tp": 2,
        "max-model-len": 200000,
        "max-num-seqs": 8,
        "max-num-batched-tokens": 4096,
        "kv-cache-dtype": "i8",
        "num-speculative-tokens": 3,
    }


def test_each_knob_maps_to_its_own_dashed_key():
    # One knob at a time: dropping any single mapping must fail here, not hide behind
    # the whole-dict equality check above.
    expect = {
        "max_model_len": ("max-model-len", 200000),
        "max_num_seqs": ("max-num-seqs", 8),
        "max_num_batched_tokens": ("max-num-batched-tokens", 4096),
        "kv_cache_dtype": ("kv-cache-dtype", "i8"),
    }
    for knob, (yaml_key, value) in expect.items():
        spec = _spec()
        spec["knobs"] = {knob: _EVERY_KNOB[knob]}
        assert _model(yaml.safe_load(RadianceDriver().render_config(spec))) == {"model": "/models/qwen4-35b.rad", "tp": 1, yaml_key: value}, knob
        spec2 = _spec()
        spec2["knobs"] = {k: v for k, v in _EVERY_KNOB.items() if k != knob}
        assert yaml_key not in _model(yaml.safe_load(RadianceDriver().render_config(spec2))), knob
    assert len(expect) == 4  # sanity: the sweep still covers every dashed knob


def test_render_config_omits_unset_knobs():
    spec = _spec()
    spec["knobs"] = {}
    cfg = yaml.safe_load(RadianceDriver().render_config(spec))
    assert _model(cfg) == {"model": "/models/qwen4-35b.rad", "tp": 1}
    assert "memory" not in cfg


def test_render_config_tp_defaults_to_one():
    spec = _spec()
    spec["knobs"] = {}
    assert _model(yaml.safe_load(RadianceDriver().render_config(spec)))["tp"] == 1


def test_render_config_mtp_disabled_emits_no_speculative_key():
    spec = _spec()
    spec["knobs"] = {"tensor_parallel_size": 1, "mtp": {"enabled": False, "num_speculative_tokens": 4}}
    assert "num-speculative-tokens" not in _model(yaml.safe_load(RadianceDriver().render_config(spec)))


def test_render_config_extra_radiance_overrides_knobs():
    spec = _spec(radiance={"tp": 4, "prefix-cache-mib": 2048})
    spec["knobs"] = {"tensor_parallel_size": 2, "max_num_seqs": 8}
    model = _model(yaml.safe_load(RadianceDriver().render_config(spec)))
    assert model["tp"] == 4  # extra wins
    assert model["prefix-cache-mib"] == 2048  # native key passed through
    assert model["max-num-seqs"] == 8  # untouched knob still mapped


def test_render_config_memory_only_when_extra_set():
    assert "memory" not in yaml.safe_load(RadianceDriver().render_config(_spec()))
    cfg = yaml.safe_load(RadianceDriver().render_config(_spec(radiance_memory={"gpu-headroom-mib": 768})))
    assert cfg["memory"] == {"gpu-headroom-mib": 768}


def test_render_config_is_valid_yaml_in_fixed_key_order():
    spec = _spec(radiance_memory={"gpu-headroom-mib": 768})
    text = RadianceDriver().render_config(spec)
    assert list(yaml.safe_load(text).keys()) == ["server", "memory", "models"]
    assert yaml.safe_load(text) == yaml.safe_load(yaml.safe_dump(yaml.safe_load(text)))  # round-trips


def test_config_path_is_state_dir_scoped_by_container_name(tmp_path):
    drv = RadianceDriver(state_dir=tmp_path)
    assert drv.config_path(_spec()) == tmp_path / "johnny-rad-8002.yaml"


# ---- compose ----------------------------------------------------------------


def test_compose_emits_rocr_visible_devices_only(tmp_path):
    spec = _spec()
    spec["env"] = {"HIP_VISIBLE_DEVICES": "0,1", "CUDA_VISIBLE_DEVICES": "0,1", "NCCL_PROTO": "Simple"}
    argv = RadianceDriver(state_dir=tmp_path).compose(spec)
    envs = _flag(argv, "-e")
    assert "ROCR_VISIBLE_DEVICES=4,5" in envs
    assert not [e for e in envs if e.startswith(("HIP_", "CUDA_"))]
    assert "NCCL_PROTO=Simple" in envs


def test_compose_never_emits_the_engines_visible_env(tmp_path):
    spec = _spec()
    spec["visible_env"] = "HIP_VISIBLE_DEVICES"
    spec["env"] = {"ROCR_VISIBLE_DEVICES": "9"}  # placement-set pin must not duplicate
    argv = RadianceDriver(state_dir=tmp_path).compose(spec)
    rocr = _flag(argv, "-e")
    assert [e for e in rocr if e.startswith("ROCR_")] == ["ROCR_VISIBLE_DEVICES=4,5"]
    assert "HIP_VISIBLE_DEVICES=4,5" not in rocr


def test_compose_ports_host_port_to_container_8000(tmp_path):
    argv = RadianceDriver(state_dir=tmp_path).compose(_spec())
    assert _flag(argv, "-p") == ["127.0.0.1:8002:8000"]
    spec = _spec()
    spec["bind_address"] = "0.0.0.0"
    assert _flag(RadianceDriver(state_dir=tmp_path).compose(spec), "-p") == ["0.0.0.0:8002:8000"]


def test_compose_mounts_the_rendered_config_read_only(tmp_path):
    drv = RadianceDriver(state_dir=tmp_path)
    argv = drv.compose(_spec())
    assert f"{tmp_path}/johnny-rad-8002.yaml:/etc/radiance/radiance.yaml:ro" in _flag(argv, "-v")


def test_compose_mounts_models_weights_nas_and_extra_mounts(tmp_path):
    spec = _spec(mounts=["~/scratch/patch.py:/opt/patch.py:ro"])
    spec["weights_dir"] = "/home/rick/models/tcclaviger"
    spec["nas_dir"] = "/mnt/nas"
    argv = RadianceDriver(state_dir=tmp_path).compose(spec)
    vols = _flag(argv, "-v")
    assert "/mnt/data/models:/models:ro" in vols  # read-only: radiance only mmaps weights
    assert "/mnt/data/models:/models" not in vols
    assert "/home/rick/models/tcclaviger:/weights:ro" in vols
    assert "/mnt/nas:/nas:ro" in vols
    assert f"{Path.home()}/scratch/patch.py:/opt/patch.py:ro" in vols


def test_compose_stamps_labels_before_the_image(tmp_path):
    argv = RadianceDriver(state_dir=tmp_path).compose(_spec())
    assert _flag(argv, "--label") == [
        "johnny.managed=true",
        "johnny.backend=radiance",
        "johnny.gpus=4 5",
    ]
    image_at = argv.index("stilldeadcode/radiance:2.7.0")
    assert all(i < image_at for i, a in enumerate(argv) if a == "--label")


def test_compose_ends_with_image_then_config(tmp_path):
    argv = RadianceDriver(state_dir=tmp_path).compose(_spec())
    assert argv[-3:] == ["stilldeadcode/radiance:2.7.0", "--config", "/etc/radiance/radiance.yaml"]
    # no vLLM-style server flags leaked in, and nothing after the image but --config
    assert "--max-model-len" not in argv and "--tensor-parallel-size" not in argv


def test_compose_extra_flags_are_not_appended(tmp_path):
    assert "--foo" not in RadianceDriver(state_dir=tmp_path).compose(_spec(extra_flags=["--foo"]))


def test_compose_docker_shape_user_init_ulimit_and_devices(tmp_path):
    argv = RadianceDriver(state_dir=tmp_path).compose(_spec())
    assert argv[:5] == ["docker", "run", "-d", "--name", "johnny-rad-8002"]
    assert "--init" in argv
    assert _flag(argv, "--ulimit") == ["memlock=-1"]
    assert _flag(argv, "--user") == [f"{os.getuid()}:{os.getgid()}"]
    assert "--device=/dev/kfd" in argv and "--device=/dev/dri" in argv
    assert any(a.startswith("--group-add=") for a in argv)


def test_compose_security_opt_defaults_and_override(tmp_path):
    drv = RadianceDriver(state_dir=tmp_path)
    assert _flag(drv.compose(_spec()), "--security-opt") == ["seccomp=unconfined"]
    assert _flag(drv.compose(_spec(security_opts=["seccomp=/x/prof.json"])), "--security-opt") == [
        "seccomp=/x/prof.json"
    ]


def test_compose_no_gpus_emits_no_visible_devices_env(tmp_path):
    spec = _spec()
    spec["gpus"] = []
    assert not [e for e in _flag(RadianceDriver(state_dir=tmp_path).compose(spec), "-e") if e.startswith("ROCR_")]


# ---- runtime_state ----------------------------------------------------------


def _container(labels: str, ports: str = "0.0.0.0:8002->8000/tcp") -> dict:
    return {"Names": "johnny-rad-8002", "Image": "stilldeadcode/radiance:2.7.0", "Labels": labels, "Ports": ports}


def test_runtime_state_claims_only_radiance_labelled_containers():
    drv = RadianceDriver()
    containers = [
        _container("johnny.managed=true,johnny.backend=radiance,johnny.gpus=4 5"),
        _container("johnny.managed=true,johnny.backend=vllm,johnny.gpus=0"),
        {"Names": "stray", "Image": "stilldeadcode/radiance:2.7.0", "Labels": "", "Ports": ""},
    ]
    with mock.patch("johnny.runtime.probe.docker_available", return_value=True), \
         mock.patch("johnny.runtime.probe.docker_ps", return_value=containers), \
         mock.patch("johnny.runtime.probe.host_ports", return_value=[8002]), \
         mock.patch("johnny.runtime.probe.probe_models", return_value="qwen4-rad"):
        seats = drv.runtime_state()
    assert len(seats) == 1
    s = seats[0]
    assert s.backend == "radiance" and s.name == "johnny-rad-8002"
    assert s.model == "qwen4-rad" and s.port == 8002 and s.gpus == [4, 5] and s.state == "ready"


def test_runtime_state_labelled_but_silent_is_loading():
    containers = [_container("johnny.managed=true,johnny.backend=radiance")]
    with mock.patch("johnny.runtime.probe.docker_available", return_value=True), \
         mock.patch("johnny.runtime.probe.docker_ps", return_value=containers), \
         mock.patch("johnny.runtime.probe.host_ports", return_value=[8002]), \
         mock.patch("johnny.runtime.probe.probe_models", return_value=None):
        seats = RadianceDriver().runtime_state()
    assert seats[0].state == "loading" and seats[0].gpus == []


# ---- discovery --------------------------------------------------------------


def test_list_local_finds_rad_files_only(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "model.rad").write_text("x")
    (tmp_path / "b.gguf").write_text("x")
    out = RadianceDriver(models_dir=tmp_path).list_local()
    assert [m.id for m in out] == [str(Path("a/model.rad"))]
    assert out[0].backend == "radiance" and out[0].path == str(tmp_path / "a" / "model.rad")


def test_list_local_without_models_dir_is_empty():
    assert RadianceDriver().list_local() == []


def test_probe_model_rad_vs_other():
    drv = RadianceDriver()
    assert drv.probe_model("/models/x.rad") == {"quant": "radiance"}
    assert drv.probe_model("/models/x.gguf") == {} and drv.probe_model("/models/x") == {}


# ---- wiring seams the driver alone can't cover ------------------------------


def test_models_dir_mount_is_read_only(tmp_path):
    # The mount flag itself, isolated: compose must never hand a seat a writable /models.
    vols = _flag(RadianceDriver(state_dir=tmp_path).compose(_spec()), "-v")
    assert [v for v in vols if v.endswith(":/models") or v.endswith(":/models:ro")] == ["/mnt/data/models:/models:ro"]

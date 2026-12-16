"""resolve's seat finder: a role that declares its own port must not resolve to a
sibling seat of the same model that belongs to another role.

Pure logic — seats are SimpleNamespaces, profiles.yaml is an in-memory doc (same
style as tests/test_profiles.py's role_to_models tests). No docker, no state.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from johnny.engine import profiles
from johnny.engine.service import _find


MODEL = "M"


def _seat(name, model, port, state="ready", label=None):
    return SimpleNamespace(
        name=name,
        model=model,
        port=port,
        state=state,
        extra={"labels": ({"johnny.model": label} if label else {})},
    )


def _doc(profiles_):
    return {"profiles": {name: {"seats": list(seats)} for name, seats in profiles_.items()}}


@pytest.fixture
def fleet(monkeypatch):
    """One profile, three seats of ONE model, one per role, each on its own port."""
    doc = _doc({"lite": [
        {"role": "lite-1", "model": MODEL, "port": 8061},
        {"role": "lite-2", "model": MODEL, "port": 8062},
        {"role": "lite-3", "model": MODEL, "port": 8063},
    ]})
    monkeypatch.setattr(profiles, "load", lambda: doc)
    return [
        _seat("johnny-lite-1", MODEL, 8061),
        _seat("johnny-lite-2", MODEL, 8062),
        _seat("johnny-lite-3", MODEL, 8063),
    ]


def test_role_with_own_port_never_lands_on_a_sibling_seat(fleet):
    """Only the 8061 seat is up: lite-1 gets it, lite-2/lite-3 are ABSENT — not the
    8061 seat answering for them with the wrong endpoint."""
    seats = [fleet[0]]
    seat, hint = _find(seats, "lite-1")
    assert seat is fleet[0] and hint == MODEL
    for role in ("lite-2", "lite-3"):
        seat, hint = _find(seats, role)
        assert seat is None, f"role {role} resolved to {seat and seat.name}"
        assert hint == MODEL


def test_each_role_gets_its_own_port(fleet):
    for role, port in (("lite-1", 8061), ("lite-2", 8062), ("lite-3", 8063)):
        seat, hint = _find(fleet, role)
        assert seat is not None and seat.port == port, role
        assert hint == MODEL


def test_role_alias_resolves_to_the_aliased_seat(monkeypatch):
    doc = _doc({"lite": [
        {"role": "lite-1", "model": MODEL, "port": 8061},
        {"role": "lite-2", "model": MODEL, "port": 8062},
    ]})
    doc["profiles"]["lite"]["role_aliases"] = {"worker": "lite-1"}
    monkeypatch.setattr(profiles, "load", lambda: doc)
    seats = [_seat("johnny-lite-1", MODEL, 8061), _seat("johnny-lite-2", MODEL, 8062)]
    seat, _hint = _find(seats, "worker")
    assert seat is seats[0]
    # ...and the aliased role still doesn't answer for lite-2.
    only_other = [seats[1]]
    assert _find(only_other, "worker") == (None, MODEL)


def test_bare_model_id_still_matches_by_model_alone(fleet):
    """Non-role target: pass 2 is unchanged — the model alone is the whole query."""
    seat, hint = _find([fleet[0]], MODEL)
    assert seat is fleet[0] and hint == MODEL


def test_hand_started_seat_on_an_undeclared_port_is_resolvable(monkeypatch):
    """X declares (M, 9001) but nothing runs there; a hand-started M on 9555 answers."""
    monkeypatch.setattr(profiles, "load", lambda: _doc({"p": [{"role": "X", "model": MODEL, "port": 9001}]}))
    seat, hint = _find([_seat("manual-m", MODEL, 9555)], "X")
    assert seat is not None and seat.port == 9555
    assert hint == MODEL


def test_exact_seat_name_wins_first(monkeypatch):
    monkeypatch.setattr(profiles, "load", lambda: _doc({"p": [{"role": "X", "model": "other", "port": 9001}]}))
    named = _seat("johnny-x", MODEL, 9555)
    seat, hint = _find([_seat("johnny-other", "other", 9001), named], "johnny-x")
    assert seat is named
    assert hint is None


def test_other_role_ports_skips_target_and_its_aliases(monkeypatch):
    doc = _doc({
        "a": [{"role": "chat", "model": "gemma", "port": 8000}, {"role": "embed", "model": "nomic", "port": 8001}],
        "b": [{"role": "coder", "model": "qwen", "port": 8003}],
        "c": [{"role": "chat", "model": "gemma", "port": 8010}],
    })
    doc["profiles"]["b"]["role_aliases"] = {"worker": "coder"}
    monkeypatch.setattr(profiles, "load", lambda: doc)
    assert profiles.other_role_ports("chat") == {("qwen", 8003), ("nomic", 8001)}
    # the alias and its target role are the same seat: neither claims the other's port
    assert profiles.other_role_ports("worker") == {("gemma", 8000), ("nomic", 8001), ("gemma", 8010)}
    assert profiles.other_role_ports("coder") == profiles.other_role_ports("worker")
    # every seat declared → nothing left to claim
    assert profiles.other_role_ports("embed") == {("gemma", 8000), ("qwen", 8003), ("gemma", 8010)}
    assert profiles.other_role_ports("nobody") == {("gemma", 8000), ("nomic", 8001), ("qwen", 8003), ("gemma", 8010)}

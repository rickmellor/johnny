"""Profiles — named fleets (human-authored, `profiles.yaml`).

A profile declares the seats that make up a working fleet (model + placement +
port + role), so the whole set can be brought up with one command and re-created
after a reboot. Roles are the contract SAINT resolves against (`johnny resolve
<role>` → live endpoint); explicit ports keep SAINT's static fallbacks valid.
"""

from __future__ import annotations

from .. import config as C

_HEADER = f"# johnny profiles — schema v{C.PROFILES_SCHEMA_VERSION} (human-authored fleets)"

# Seats a profile requires: model+placement say WHAT to run, port+role say WHERE
# and AS-WHOM (SAINT's johnny_role binding). GPUs are deliberately not stored —
# they're assigned at launch from what's free.
_REQUIRED = ("model", "placement", "port", "role")


def load() -> dict:
    return C.load_yaml(C.get_paths().profiles_file) or C.profiles_stub()


def get_profile(name: str) -> dict | None:
    return (load().get("profiles") or {}).get(name)


def role_to_model(role: str) -> str | None:
    models = role_to_models(role)
    return models[0] if models else None


def role_to_models(role: str) -> list[str]:
    """All models mapped to a role across profiles, file order, deduped. Resolve
    prefers whichever candidate has a live seat (profiles define the vocabulary;
    the running fleet decides the winner), so role lookups keep working across
    profile swaps without SAINT knowing profiles exist.

    A profile may also declare `role_aliases: {coder: chat}` — "this fleet has no
    dedicated coder seat; its chat seat serves that role too". The alias resolves
    within its own profile's seats only, one hop (aliases don't chain).

    A model hint is only a hint: when the role declares its own port(s), `resolve`
    narrows this fallback to seats not sitting on another role's declared port
    (`other_role_ports`) rather than answering from any same-model seat."""
    out: list[str] = []

    def _add(model: str | None) -> None:
        if model and model not in out:
            out.append(model)

    for prof in (load().get("profiles") or {}).values():
        seats = prof.get("seats") or []
        for seat in seats:
            if seat.get("role") == role:
                _add(seat.get("model"))
        aliased = (prof.get("role_aliases") or {}).get(role)
        if aliased:
            for seat in seats:
                if seat.get("role") == aliased:
                    _add(seat.get("model"))
    return out


def role_to_seats(role: str) -> list[tuple[str, int]]:
    """(model, port) pairs declared for a role across profiles (aliases included), file order,
    deduped. When several live seats run the SAME model (daily-q3: three INT4 TP2 seats as
    chat/coder/worker), the model alone cannot tell them apart — the port can."""
    out: list[tuple[str, int]] = []
    for prof in (load().get("profiles") or {}).values():
        seats = prof.get("seats") or []
        aliased = (prof.get("role_aliases") or {}).get(role)
        for seat in seats:
            if seat.get("role") == role or (aliased and seat.get("role") == aliased):
                m, p = seat.get("model"), seat.get("port")
                if m and p and (m, int(p)) not in out:
                    out.append((m, int(p)))
    return out


def other_role_ports(role: str) -> set[tuple[str, int]]:
    """(model, port) pairs declared for roles OTHER than `role` across all profiles.

    `resolve`'s model-only fallback uses this: a seat sitting on a port some other
    role declared belongs to that role, so it must not answer for `role`. Resolved
    through role_aliases in both directions — a role and the role it aliases to are
    the same seat, not someone else's.
    """
    keep: set[str] = {role}
    aliased: set[str] = set()
    for prof in (load().get("profiles") or {}).values():
        aliases = prof.get("role_aliases") or {}
        for name, dest in aliases.items():
            if role in (name, dest):
                aliased.add(dest if name == role else name)
    keep |= aliased
    out: set[tuple[str, int]] = set()
    for prof in (load().get("profiles") or {}).values():
        aliases = prof.get("role_aliases") or {}
        # A seat reached only via an alias of `role` belongs to `role` as well.
        mine = keep | {d for d in aliased if d in keep} | {k for k, v in aliases.items() if v in keep}
        for seat in prof.get("seats") or []:
            r = seat.get("role")
            m, p = seat.get("model"), seat.get("port")
            if r and r not in mine and m and p:
                out.add((m, int(p)))
    return out


def all_profiles() -> dict:
    return load().get("profiles") or {}


def save(name: str, profile: dict) -> None:
    doc = load()
    doc.setdefault("schema_version", C.PROFILES_SCHEMA_VERSION)
    doc.setdefault("profiles", {})[name] = profile
    C.write_yaml(C.get_paths().profiles_file, doc, header=_HEADER)


def remove(name: str) -> bool:
    doc = load()
    if name not in (doc.get("profiles") or {}):
        return False
    del doc["profiles"][name]
    C.write_yaml(C.get_paths().profiles_file, doc, header=_HEADER)
    return True


def _seat_labels(seat) -> dict:
    return (seat.extra or {}).get("labels") or {}


def _infer_role(model_id: str, placement_id: str | None, reg: dict) -> str | None:
    """Only pooling (embeddings) placements have a derivable role; chat/coder/etc.
    are user intent and must come from --role."""
    from ..registry import store

    m = store.get(reg, model_id) or {}
    for p in m.get("placements") or []:
        if placement_id and p.get("id") != placement_id:
            continue
        if (p.get("extra") or {}).get("runner") == "pooling":
            return "embed"
    return None


def capture(cfg: dict | None = None, roles: dict | None = None) -> dict:
    """Snapshot the live johnny-managed fleet into profile seats.

    Containers without `johnny.*` labels are invisible to johnny and are reported
    in `skipped` (e.g. a hand-started server that predates adoption). Seats whose
    role can't be inferred and isn't in `roles` come back without one — the caller
    decides whether that's an error (save requires roles).
    """
    from ..registry import store
    from ..telemetry import collect
    from . import all_seats, load_config

    cfg = cfg if cfg is not None else load_config()
    reg = store.load()
    roles = roles or {}
    seats, skipped = [], []
    for s in all_seats(cfg):
        labels = _seat_labels(s)
        model = labels.get("johnny.model") or s.model
        if not labels.get("johnny.managed") and not labels.get("johnny.model"):
            skipped.append(s.name)
            continue
        seat: dict = {"model": model}
        if labels.get("johnny.placement"):
            seat["placement"] = labels["johnny.placement"]
        if s.port:
            seat["port"] = s.port
        role = roles.get(model) or _infer_role(model, seat.get("placement"), reg)
        if role:
            seat["role"] = role
        if collect.is_pinned(s.name):
            seat["pinned"] = True
        seats.append(seat)
    return {"seats": seats, "skipped": skipped}


def validate(profile: dict, reg: dict, hardware=None, name: str | None = None) -> tuple[list[str], list[str]]:
    """Structural checks → (errors, warnings). Mirrors registry.schema style:
    errors block a save; warnings inform. `name` identifies this profile so the
    cross-profile role check skips its own saved copy (e.g. on a --force re-save)."""
    from ..registry import store

    errors: list[str] = []
    warnings: list[str] = []
    seats = profile.get("seats") or []
    if not seats:
        errors.append("profile has no seats")
        return errors, warnings

    seen_ports: set = set()
    seen_units: dict = {}          # port -> systemd unit, for shared-unit seats
    role_models: dict[str, set] = {}
    gpu_need = 0
    for i, seat in enumerate(seats):
        who = seat.get("model") or f"seat[{i}]"
        for field in _REQUIRED:
            if not seat.get(field):
                errors.append(f"{who}: missing required '{field}'")
        m = store.get(reg, seat.get("model") or "")
        placement = None
        if seat.get("model") and not m:
            errors.append(f"{who}: model not in the registry")
        elif m and seat.get("placement"):
            placement = next((p for p in m.get("placements") or []
                              if p.get("id") == seat["placement"]), None)
            if not placement:
                errors.append(f"{who}: placement '{seat['placement']}' not found on model")
        if placement:
            gpu_need += int((placement.get("knobs") or {}).get("gpu_count") or 0)
        pin = seat.get("gpus")
        if pin is not None:
            if not isinstance(pin, list) or not all(isinstance(g, int) for g in pin):
                errors.append(f"{who}: 'gpus' must be a list of GPU indices")
            elif placement and len(pin) != int((placement.get("knobs") or {}).get("gpu_count") or 0):
                errors.append(f"{who}: 'gpus' pins {len(pin)} GPU(s) but the placement needs "
                              f"{(placement.get('knobs') or {}).get('gpu_count')}")
            elif hardware is not None and (bad := [g for g in pin if g not in {x.index for x in hardware.gpus}]):
                errors.append(f"{who}: 'gpus' names GPU(s) this box does not have: {bad}")
        # A seat's identity is its port — duplicate ports are the only hard
        # collision. Repeating a model (scale-out fleets like N× one model,
        # one per GPU) is legitimate; launch.up's idempotency is port-aware.
        # Exception: several systemd seats may be ONE process (same unit) serving several
        # things on one port — that is the same seat identity, not a collision.
        port = seat.get("port")
        unit = ((placement or {}).get("extra") or {}).get("unit") if (placement or {}).get("backend") == "systemd" else None
        if port is not None:
            if port in seen_ports and not (unit and seen_units.get(port) == unit):
                errors.append(f"{who}: duplicate port '{port}' in profile")
            if unit:
                seen_units.setdefault(port, unit)
            seen_ports.add(port)
        role = seat.get("role")
        if role:
            models = role_models.setdefault(role, set())
            # Same role on several seats of ONE model is scale-out; on several
            # different models it makes within-profile resolve order-dependent.
            if models and seat.get("model") not in models:
                warnings.append(f"role '{role}' spans multiple models in this "
                                "profile (resolve prefers whichever is live)")
            models.add(seat.get("model"))

    if hardware is not None and gpu_need > len(getattr(hardware, "gpus", []) or []):
        warnings.append(f"placements want {gpu_need} GPUs but this box has "
                        f"{len(hardware.gpus)} — bring-up will be partial")
    # Roles shared with other profiles are NORMAL (every profile defines chat/embed/
    # classifier) and NOT ambiguous at runtime: role_to_models() collects candidates
    # across all profiles, and resolve prefers whichever has a LIVE seat — the running
    # fleet decides the winner, not file order. Only worth mentioning when *no* seat is
    # up, where the first candidate is what a caller would get. Report it once per role
    # with the profile list, rather than one line per duplicate seat (12b-quad's four
    # chat seats used to emit four identical warnings).
    my_roles = {s.get("role") for s in seats if s.get("role")}
    shared: dict[str, set] = {}
    for other_name, other in all_profiles().items():
        if other is profile or other_name == name:
            continue
        for s in other.get("seats") or []:
            if s.get("role") in my_roles:
                shared.setdefault(s["role"], set()).add(other_name)
    for role, names in sorted(shared.items()):
        warnings.append(f"role '{role}' is also defined in {', '.join(sorted(names))} — "
                        f"fine at runtime (resolve prefers the live seat); only the "
                        f"first candidate wins when nothing is up")
    return errors, warnings


def up_profile(name: str, wait: bool = False, cfg: dict | None = None, warmup: bool = True) -> dict:
    """Bring up every seat in a profile, best-effort: one seat's failure is
    recorded and the rest still launch. Idempotent per seat — a seat already
    running on its port returns action=exists (launch.up keys on model+port,
    so scale-out profiles launch every seat). Pinned seats get an indefinite
    pin so the reaper keeps them warm."""
    from ..telemetry import collect
    from . import all_seats, launch, load_config

    cfg = cfg if cfg is not None else load_config()
    prof = get_profile(name)
    if prof is None:
        raise launch.PlacementError(f"no profile '{name}' (see `johnny profile list`)")

    from ..registry import store as _store
    _reg = _store.load()
    results = []
    for seat in prof.get("seats") or []:
        model = seat.get("model")
        entry = {"model": model, "role": seat.get("role"), "port": seat.get("port")}
        # launch.up doesn't collision-check an explicit port (it only allocates
        # around live seats when port is None) — a taken port would surface as a
        # raw docker bind failure. Pre-check for a clear error instead.
        holder = next((s for s in all_seats(cfg)
                       if s.port == seat.get("port")
                       and (_seat_labels(s).get("johnny.model") or s.model) != model), None)
        if holder and getattr(holder, "backend", None) == "systemd":
            # same unit = same process: a shared-unit systemd seat is not a port holder
            _m = _store.get(_reg, model) or {}
            _pl = next((pp for pp in (_m.get("placements") or []) if pp.get("id") == seat.get("placement")), {})
            if _seat_labels(holder).get("johnny.unit") == ((_pl.get("extra") or {}).get("unit")):
                holder = None
        if holder:
            entry.update({"action": "error", "error": f"port {seat.get('port')} held by {holder.name}"})
            results.append(entry)
            continue
        # GDN-arch seats (Qwen3.5-family) decode at ~half speed until their first
        # deep prefill (engine/warmup.py) — for those, wait + warm by default even
        # when the profile itself is brought up async, so the fleet comes up at
        # rated speed. --no-warmup restores the old fire-and-forget behavior.
        from ..registry import store as _store
        _model = _store.get(_store.load(), model) or {}
        _needs_warm = warmup and launch.warmup_mod.needs_gdn_warmup(_model)
        try:
            r = launch.up(model, placement_id=seat.get("placement"),
                          port=seat.get("port"), wait=wait or _needs_warm,
                          warmup=warmup, gpus=seat.get("gpus"))
        except launch.PlacementError as e:
            entry.update({"action": "error", "error": str(e)})
            results.append(entry)
            continue
        if seat.get("pinned") and r.get("seat"):
            collect.add_pin(r["seat"])  # indefinite: profile seats stay warm
        entry.update(r)
        results.append(entry)
    return {"profile": name, "seats": results}


def down_profile(name: str, drain: bool = False, cfg: dict | None = None) -> dict:
    """Stop every running seat of a profile (launch.down also clears its pin)."""
    from . import all_seats, launch, load_config

    cfg = cfg if cfg is not None else load_config()
    prof = get_profile(name)
    if prof is None:
        raise launch.PlacementError(f"no profile '{name}' (see `johnny profile list`)")

    results = []
    for seat in prof.get("seats") or []:
        model = seat.get("model")
        entry = {"model": model, "role": seat.get("role")}
        # Port-scoped like up: each profile seat stops its own container, not
        # the first same-model sibling in the list.
        live = launch._find_seat(all_seats(cfg), model, port=seat.get("port"))
        if not live:
            entry["action"] = "absent"
            results.append(entry)
            continue
        try:
            r = launch.down(live.name, drain=drain)
            entry.update(r if isinstance(r, dict) else {})
            entry.setdefault("action", "stopped")
            entry["seat"] = live.name
        except launch.PlacementError as e:
            entry.update({"action": "error", "error": str(e)})
        results.append(entry)
    return {"profile": name, "seats": results}

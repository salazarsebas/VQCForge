"""PennyLane device factory with lightning.qubit fallback."""

from __future__ import annotations

import pennylane as qml

DEVICE_PRESETS: dict[str, dict] = {
    "fast_sim": {"backend": "lightning.qubit", "shots": None},
    "shot_sim": {"backend": "default.qubit", "shots": 1024},
    "noisy_sim": {"backend": "default.mixed", "shots": None},
    "default": {"backend": "default.qubit", "shots": None},
}


def make_device(
    backend: str = "lightning.qubit",
    n_qubits: int = 4,
    shots: int | None = None,
    seed: int = 42,
) -> qml.Device:
    """Creates a PennyLane device.

    Defaults to lightning.qubit (C++ accelerated simulator).
    Falls back to default.qubit automatically if lightning is unavailable.
    """
    try:
        if backend == "lightning.qubit":
            return qml.device(backend, wires=n_qubits, shots=shots)
    except Exception:
        backend = "default.qubit"

    kwargs: dict = {"wires": n_qubits, "shots": shots}
    if backend == "default.qubit":
        kwargs["seed"] = seed
    return qml.device(backend, **kwargs)


def make_device_from_preset(
    preset: str = "fast_sim",
    n_qubits: int = 4,
    seed: int = 42,
) -> qml.Device:
    cfg = DEVICE_PRESETS.get(preset, DEVICE_PRESETS["default"])
    return make_device(
        backend=cfg["backend"],
        n_qubits=n_qubits,
        shots=cfg["shots"],
        seed=seed,
    )

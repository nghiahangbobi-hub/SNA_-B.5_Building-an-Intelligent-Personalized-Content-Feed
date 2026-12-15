"""Versioned, fingerprint-checked model snapshots; no authentication or remote I/O."""

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

FORMAT_VERSION = 1


def json_fingerprint(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def file_fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def graph_fingerprint(snapshots):
    """Include ID order, both edge phases, static History and the information cutoff."""
    result = {
        "cutoff": snapshots.cutoff.isoformat() if snapshots.cutoff is not None else None,
        "nodes": snapshots.nodes,
        "history": snapshots.user_history,
    }
    for phase in ("train", "score"):
        result[phase] = {}
        for key, values in sorted(getattr(snapshots, phase).items()):
            array = np.ascontiguousarray(values, dtype="<i8")
            result[phase]["__".join(key)] = {
                "shape": list(array.shape), "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            }
    return json_fingerprint(result)


def _atomic_bytes(path, content):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(v) for v in value)
    return deepcopy(value)


def capture_random_state(rng, *, cuda=False):
    """Capture CUDA state only for a caller already training a CUDA model."""
    legacy = np.random.get_state()
    return {
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": torch.cuda.get_rng_state_all() if cuda else None,
        "generator": deepcopy(rng.bit_generator.state),
        "python": random.getstate(),
        "numpy_legacy": (legacy[0], legacy[1].tolist(), legacy[2], legacy[3], legacy[4]),
    }


def restore_random_state(state, rng):
    torch.set_rng_state(state["torch_cpu"].cpu())
    rng.bit_generator.state = state["generator"]
    random.setstate(state["python"])
    legacy = state["numpy_legacy"]
    np.random.set_state((legacy[0], np.array(legacy[1], dtype=np.uint32), *legacy[2:]))
    if state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


class CheckpointStore:
    """Own one experiment directory; reject accidental cross-run/contract replacement."""

    def __init__(self, directory, *, experiment_id, contract):
        self.directory = Path(directory)
        if not isinstance(experiment_id, str) or not experiment_id.strip():
            raise ValueError("checkpoint experiment_id must be nonempty")
        self.experiment_id = experiment_id
        self.contract = json.loads(json.dumps(contract, allow_nan=False))
        self.contract_hash = json_fingerprint(self.contract)
        owner = {"experiment_id": experiment_id, "contract_hash": self.contract_hash}
        self.directory.mkdir(parents=True, exist_ok=True)
        marker = self.directory / "experiment.json"
        if marker.exists():
            if json.loads(marker.read_text(encoding="utf-8")) != owner:
                raise ValueError("checkpoint directory belongs to a different experiment/contract")
        else:
            if any(self.directory.iterdir()):
                raise ValueError("checkpoint directory is not empty and has no ownership marker")
            # Exclusive creation also prevents two unrelated experiments claiming this directory.
            with marker.open("x", encoding="utf-8") as handle:
                json.dump(owner, handle, sort_keys=True, allow_nan=False)

    def save(self, kind, model, *, epoch, metric=None, optimizer=None, rng=None,
             scheduler=None, metadata=None):
        if kind not in ("best", "last") or type(epoch) is not int or epoch < 1:
            raise ValueError("checkpoint kind/epoch is invalid")
        if metric is not None and not math.isfinite(metric):
            raise ValueError("checkpoint metric must be finite")
        if kind == "last" and (optimizer is None or rng is None):
            raise ValueError("last checkpoint requires optimizer and random generator state")
        devices = {parameter.device.type for parameter in model.parameters()}
        if len(devices) != 1 or not devices.issubset({"cpu", "cuda"}):
            raise ValueError("checkpoint requires a single CPU or CUDA model device type")
        cuda = "cuda" in devices
        payload = {
            "format_version": FORMAT_VERSION, "kind": kind,
            "experiment_id": self.experiment_id, "epoch": epoch, "metric": metric,
            "contract": self.contract, "contract_hash": self.contract_hash,
            "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "model_training": model.training,
            "metadata": json.loads(json.dumps(metadata or {}, allow_nan=False)),
            "optimizer_state": _cpu_copy(optimizer.state_dict()) if optimizer is not None else None,
            "scheduler_state": _cpu_copy(scheduler.state_dict()) if scheduler is not None else None,
            "random_state": capture_random_state(rng, cuda=cuda) if rng is not None else None,
            "device_type": "cuda" if cuda else "cpu",
        }
        path = self.directory / f"{kind}.pt"
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.directory, prefix=".state-", delete=False) as handle:
                temporary = Path(handle.name)
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        # A crash between replacing these two files is rejected by the integrity check.
        _atomic_bytes(path.with_suffix(".pt.sha256"), (file_fingerprint(path) + "\n").encode())
        return path

    def load(self, path, model, *, resume=False, optimizer=None, rng=None, scheduler=None):
        path = Path(path)
        if path.suffix != ".pt":
            raise ValueError("expected a .pt checkpoint")
        checksum = path.with_suffix(".pt.sha256")
        if not checksum.is_file() or checksum.read_text(encoding="ascii").strip() != file_fingerprint(path):
            raise ValueError("checkpoint integrity checksum mismatch or missing")
        # Only tensors and primitive containers are accepted; never enable arbitrary pickle loading.
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format_version") != FORMAT_VERSION:
            raise ValueError("unsupported checkpoint format")
        if payload.get("experiment_id") != self.experiment_id:
            raise ValueError("checkpoint belongs to a different experiment")
        if payload.get("contract_hash") != self.contract_hash or payload.get("contract") != self.contract:
            raise ValueError("checkpoint fingerprint/contract mismatch")
        if json_fingerprint(payload["contract"]) != payload["contract_hash"]:
            raise ValueError("checkpoint contract hash is inconsistent")
        if payload.get("kind") not in ("best", "last") or type(payload.get("epoch")) is not int or payload["epoch"] < 1:
            raise ValueError("invalid checkpoint kind/epoch")
        if type(payload.get("model_training")) is not bool:
            raise ValueError("checkpoint has no model train/eval mode")
        if resume:
            if payload["kind"] != "last" or optimizer is None or rng is None:
                raise ValueError("resume requires last checkpoint, optimizer and random generator")
            if payload.get("optimizer_state") is None or payload.get("random_state") is None:
                raise ValueError("checkpoint has no resume state")
            if (scheduler is None) != (payload.get("scheduler_state") is None):
                raise ValueError("scheduler state/configuration mismatch")
            devices = {p.device.type for p in model.parameters()}
            if devices != {payload.get("device_type")}:
                raise ValueError("resume across device types is not supported")
        model.load_state_dict(payload["model_state"], strict=True)
        model.train(payload["model_training"])
        if resume:
            optimizer.load_state_dict(payload["optimizer_state"])
            if scheduler is not None:
                scheduler.load_state_dict(payload["scheduler_state"])
            restore_random_state(payload["random_state"], rng)
        return payload

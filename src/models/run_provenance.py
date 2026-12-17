"""Local model configuration and pinned precomputed-cache contracts."""

import json
from pathlib import Path

import yaml

from src.models.checkpoints import file_fingerprint, json_fingerprint
from src.models.fusion_context import CONTEXT_MODES

BASE_COMMIT = "7c4eb3f64e7c74417a6cb85be9313865dffccb96"
DEFAULT_TYPES = {
    "graph": str, "encoder": str, "fusion_context": str, "relation_attention": str, "graph_schedule": str, "protocol": str, "data_kind": str,
    "dimension": int, "heads": int, "layers": int, "history_size": int, "epochs": int,
    "seed": int, "batch_size": int, "negative_ratio": int, "r4_top_k": int,
    "learning_rate": (float, int), "dropout": (float, int), "min_entity_confidence": (float, int),
}


def read_model_config(path):
    path = Path(path)
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("format_version") != 1:
        raise ValueError("unsupported model configuration format")
    if set(value) - {"format_version", "configuration_id", "defaults", "cache_reference"}:
        raise ValueError("unknown model configuration fields")
    if not isinstance(value.get("configuration_id"), str) or not value["configuration_id"].strip():
        raise ValueError("model configuration needs configuration_id")
    defaults = value.get("defaults")
    if not isinstance(defaults, dict) or set(defaults) - set(DEFAULT_TYPES):
        raise ValueError("unknown model defaults")
    for key, setting in defaults.items():
        allowed = DEFAULT_TYPES[key]
        if isinstance(setting, bool) or not isinstance(setting, allowed):
            raise ValueError(f"invalid type for model default {key}")
    if defaults.get("fusion_context", "none") not in CONTEXT_MODES:
        raise ValueError("unsupported configured context mode")
    if defaults.get("protocol", "gts_clean") != "gts_clean" or defaults.get("graph", "G5") != "G5":
        raise ValueError("C01/G5 configuration files support clean P-T G5 only")
    if defaults.get("encoder", "plm") not in ("plm", "llm") or defaults.get("data_kind", "MIND-small") not in ("MIND-small", "synthetic"):
        raise ValueError("model configuration requires PLM cache and a supported data_kind")
    relation = defaults.get("relation_attention", "none")
    if relation not in ("none", "node", "global"):
        raise ValueError("unsupported relation attention mode")
    if relation != "none" and defaults.get("fusion_context", "none") != "none":
        raise ValueError("combined C01/C02 variants are outside the frozen method list")
    if defaults.get("encoder") == "llm" and (relation != "none" or defaults.get("fusion_context", "none") != "none"):
        raise ValueError("LLM variant uses baseline G5 relation/fusion settings")
    schedule = defaults.get("graph_schedule", "history")
    if schedule not in ("history", "history_hourly", "hourly"):
        raise ValueError("unsupported graph schedule")
    if schedule != "history" and (defaults.get("encoder", "plm") != "plm" or relation != "none"
                                    or defaults.get("fusion_context", "none") != "none"):
        raise ValueError("temporal experiment uses MiniLM and baseline G5 fusion/relations")
    reference = value.get("cache_reference")
    if reference is not None:
        if not isinstance(reference, str):
            raise ValueError("cache_reference must be a path string")
        reference = (path.parent / reference).resolve()
    return defaults, value["configuration_id"], reference


def verify_cache_reference(manifest, reference_path):
    """EmbeddingStore verifies file bytes/content/dimension; this pins the chosen cache identity."""
    if reference_path is None:
        return None
    path = Path(reference_path)
    expected = json.loads(path.read_text(encoding="utf-8"))
    keys = {"data_kind", "embedding_policy", "content_sha256", "files"}
    if not isinstance(expected, dict) or set(expected) != keys:
        raise ValueError("cache reference schema mismatch")
    actual = {key: manifest.get(key) for key in keys}
    if actual != expected:
        raise ValueError("selected cache does not match the pinned reference fingerprint")
    return {"reference_sha256": file_fingerprint(path), "identity": expected,
            "identity_hash": json_fingerprint(expected)}

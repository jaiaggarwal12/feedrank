"""A small filesystem-backed registry for locally trained model artifacts."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTRY_PATH = os.path.join(BASE_DIR, "data", "model_registry.json")


class ModelRegistry:
    def __init__(self, path: str = REGISTRY_PATH):
        self.path = path
        self._data = self._load()

    def _load(self) -> dict[str, Any]:
        if not os.path.exists(self.path):
            return {"active": None, "models": []}
        try:
            with open(self.path, encoding="utf-8") as handle:
                data = json.load(handle)
            return {"active": data.get("active"), "models": data.get("models", [])}
        except (OSError, ValueError):
            return {"active": None, "models": []}

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        temporary = self.path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(self._data, handle, indent=2)
        os.replace(temporary, self.path)

    def register(self, model_id: str, metadata: dict[str, Any], artifact_path: str) -> dict[str, Any]:
        record = {
            "model_id": model_id,
            "status": "candidate",
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "artifact_path": artifact_path,
            **metadata,
        }
        self._data["models"] = [m for m in self._data["models"] if m.get("model_id") != model_id]
        self._data["models"].append(record)
        if self._data["active"] is None:
            self.activate(model_id)
        else:
            self._save()
        return record

    def activate(self, model_id: str) -> dict[str, Any]:
        model = next((m for m in self._data["models"] if m.get("model_id") == model_id), None)
        if model is None:
            raise KeyError(model_id)
        for item in self._data["models"]:
            item["status"] = "production" if item.get("model_id") == model_id else "archived"
        self._data["active"] = model_id
        self._save()
        return model

    def active(self) -> dict[str, Any] | None:
        return next((m for m in self._data["models"] if m.get("model_id") == self._data["active"]), None)

    def list(self) -> list[dict[str, Any]]:
        return list(reversed(self._data["models"]))


_registry: ModelRegistry | None = None


def get_model_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry

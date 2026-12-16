"""Trace writer: one directory per task with task/plan/step JSONs, images and events.jsonl."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

from ..models import Observation, TaskResult


def _jsonable(obj: Any) -> Any:
    try:
        json.dumps(obj, ensure_ascii=False)
        return obj
    except TypeError:
        if isinstance(obj, dict):
            return {str(k): _jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_jsonable(v) for v in obj]
        return str(obj)[:500]


class TraceWriter:
    def __init__(self, runs_dir: str, task: str, cfg=None):
        base = Path(runs_dir)
        if not base.is_absolute():
            base = Path.cwd() / base
        ts = time.strftime("%Y%m%d_%H%M%S")
        slug = re.sub(r"[^\w\u4e00-\u9fff]+", "_", task).strip("_")[:28] or "task"
        path = base / f"{ts}_{slug}"
        n = 2
        while path.exists():
            path = base / f"{ts}_{slug}_{n}"
            n += 1
        path.mkdir(parents=True, exist_ok=True)
        self.dir = path
        self.task = task
        self._events = self.dir / "events.jsonl"
        self._started = time.time()
        meta = {"task": task, "started_at": self._started, "cwd": os.getcwd()}
        if cfg is not None and hasattr(cfg, "public_dict"):
            meta["config"] = cfg.public_dict()
        self.save_json("task.json", meta)
        self.event("start", task=task)

    # ------------------------------------------------------------------ write
    def save_json(self, name: str, obj: Any) -> str:
        p = self.dir / name
        p.write_text(json.dumps(_jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8")
        return str(p)

    def save_image(self, name: str, image) -> Optional[str]:
        if image is None:
            return None
        try:
            p = self.dir / name
            image.save(p, format="PNG")
            return str(p)
        except Exception:
            return None

    def save_obs(self, name: str, obs: Observation, image_name: Optional[str] = None, include_nodes: bool = True) -> str:
        d = obs.to_dict(include_nodes=include_nodes)
        if image_name:
            d["screenshot_path"] = image_name
        return self.save_json(name, d)

    def event(self, type_: str, **data: Any) -> None:
        rec = {"ts": time.time(), "type": type_}
        rec.update(data)
        try:
            with open(self._events, "a", encoding="utf-8") as f:
                f.write(json.dumps(_jsonable(rec), ensure_ascii=False) + "\n")
        except Exception:
            pass

    def finish(self, result: TaskResult) -> None:
        self.save_json("final.json", result.to_dict())
        self.event("finish", status=result.status, reason=result.reason, attribution=result.attribution,
                   steps_used=result.steps_used, fallback_used=result.fallback_used, elapsed_ms=result.elapsed_ms)

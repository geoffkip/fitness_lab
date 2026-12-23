"""Structured output storage and manifest management for health analytics runs."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fitness_health.config import Settings, get_settings

_MANIFEST_LOCK = threading.Lock()

METRIC_PATTERNS = re.compile(
    r"(R2|R²|RMSE|MAE|AUC|F1|p=|p <|ATE|CATE|ATT|HR=|CI|VO2|HRV|RHR|mg/dL|TIR|GMI|CV|"
    r"Recovery|Strain|Sleep|Cadence|Optimal|Effect|Delta|Slope|Correlation|r=|ρ=|Lift|Qini|"
    r"Accuracy|Sharpe|Hazard|Adstock|Saturation|ROI|Summary|==|->|✓|★|Top )",
    re.IGNORECASE,
)


@dataclass
class RunRecord:
    """Metadata and captured artifacts for a single analysis execution."""

    analysis_id: str
    domain: str
    name: str
    module: str
    title: str
    description: str
    tier: str
    status: str  # success | failed | skipped | timeout
    ran_at: str
    duration_sec: float
    exit_code: int
    figures: list[str] = field(default_factory=list)
    highlights: list[str] = field(default_factory=list)
    stdout_path: str = ""
    stderr_tail: str = ""
    extra_artifacts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunRecord":
        return cls(**data)


def _summarize_json_obj(obj: Any, prefix: str = "", out: list[str] | None = None, limit: int = 24) -> list[str]:
    if out is None:
        out = []
    if len(out) >= limit:
        return out
    if isinstance(obj, dict):
        # If leaf dict of scalars, format on one crisp line
        scalars = {k: v for k, v in obj.items() if isinstance(v, (int, float, str, bool)) and v is not None}
        nested = {k: v for k, v in obj.items() if isinstance(v, (dict, list))}
        if scalars and prefix:
            parts = []
            for k, v in list(scalars.items())[:7]:
                if isinstance(v, float):
                    parts.append(f"{k}={v:.3g}")
                else:
                    parts.append(f"{k}={str(v)[:50]}")
            line = f"{prefix}: " + ", ".join(parts)
            out.append(line[:220])
        elif scalars and not nested:
            for k, v in list(scalars.items())[:limit]:
                val = f"{v:.3g}" if isinstance(v, float) else str(v)[:80]
                out.append(f"{k}: {val}"[:220])
        for k, v in nested.items():
            if len(out) >= limit:
                break
            nxt = f"{prefix} · {k}" if prefix else str(k)
            _summarize_json_obj(v, nxt, out, limit)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj[:12]):
            if len(out) >= limit:
                break
            if isinstance(item, dict):
                label = item.get("question") or item.get("name") or item.get("model") or item.get("date") or f"#{idx + 1}"
                nxt = f"{prefix} [{label}]" if prefix else str(label)
                _summarize_json_obj(item, nxt, out, limit)
    return out


def extract_highlights(stdout: str, max_lines: int = 24) -> list[str]:
    """Extract the most informative quantitative / summary lines from script stdout (JSON-aware)."""
    stripped = stdout.strip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
            summarized = _summarize_json_obj(parsed, limit=max_lines)
            if summarized:
                return summarized
        except json.JSONDecodeError:
            pass

    # Check if stdout has a trailing JSON payload after prose
    lines: list[str] = []
    seen: set[str] = set()
    for raw in stdout.splitlines():
        s = raw.strip()
        if not s or len(s) < 6:
            continue
        if set(s) <= {"=", "-", "*", "#", "_", " ", "{", "}", "[", "]", ","}:
            continue
        if s.endswith(("{", "[")) and s.startswith('"'):
            continue
        if s.startswith(("Saved ", "Wrote ", "Figure saved", "Plot saved", "[warn", "UserWarning")):
            continue
        if METRIC_PATTERNS.search(s) or re.search(r"\d+\.\d+", s):
            norm = re.sub(r"\s+", " ", s)
            if norm not in seen:
                seen.add(norm)
                lines.append(norm[:220])
            if len(lines) >= max_lines:
                break
    if not lines:
        for raw in stdout.splitlines():
            s = raw.strip()
            if s and not set(s) <= {"=", "-", "*"}:
                lines.append(s[:220])
            if len(lines) >= min(10, max_lines):
                break
    return lines


class OutputStore:
    """Manages structured analysis outputs under outputs/runs/<domain>/<name>/ and outputs/manifest.json."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        self.manifest_path = self.settings.output_dir / "manifest.json"

    def _rel(self, path: Path) -> str:
        try:
            return str(path.resolve().relative_to(self.settings.repo_root.resolve()))
        except ValueError:
            return str(path)

    def load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {
                "schema_version": "1.0",
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "runs": {},
            }
        return json.loads(self.manifest_path.read_text())

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    def save_run(self, record: RunRecord, stdout: str = "", stderr: str = "") -> RunRecord:
        run_dir = self.settings.run_dir(record.domain, record.name)
        stdout_file = run_dir / "stdout.txt"
        stdout_file.write_text(stdout)
        record.stdout_path = self._rel(stdout_file)

        if stderr.strip():
            (run_dir / "stderr.txt").write_text(stderr)

        meta_file = run_dir / "metadata.json"
        meta_file.write_text(json.dumps(record.to_dict(), indent=2) + "\n")

        with _MANIFEST_LOCK:
            manifest = self.load_manifest()
            manifest.setdefault("runs", {})[record.analysis_id] = record.to_dict()
            self._save_manifest(manifest)
        return record

    def list_runs(self, domain: str | None = None) -> list[RunRecord]:
        manifest = self.load_manifest()
        records = [RunRecord.from_dict(v) for v in manifest.get("runs", {}).values()]
        if domain:
            records = [r for r in records if r.domain == domain]
        return sorted(records, key=lambda r: (r.domain, r.name))

    def summary_stats(self) -> dict[str, Any]:
        runs = self.list_runs()
        by_status: dict[str, int] = {}
        by_domain: dict[str, dict[str, int]] = {}
        total_figures = 0
        total_duration = 0.0
        for r in runs:
            by_status[r.status] = by_status.get(r.status, 0) + 1
            dom = by_domain.setdefault(r.domain, {"total": 0, "success": 0, "failed": 0, "skipped": 0, "figures": 0})
            dom["total"] += 1
            if r.status in dom:
                dom[r.status] += 1
            dom["figures"] += len(r.figures)
            total_figures += len(r.figures)
            total_duration += r.duration_sec
        return {
            "total_runs": len(runs),
            "by_status": by_status,
            "by_domain": by_domain,
            "total_figures": total_figures,
            "total_duration_sec": round(total_duration, 2),
        }

# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""156-Matrix SuiteSparse Corpus Aggregator & Gen 2 Triage Engine (Agent C15).

Reads:
  - `benches/corpus_150/index_156.json` (and `shard_01..shard_12.json` for shard mapping)
  - All available `experiments/gen1/pod_c/c01..c12/shard_results.json`
  - Optional `experiments/gen1/pod_c/c14_singular/singular_results.json`
  - Downloaded `.mtx` files under `benches/matrices_150/`

Builds:
  - `benches/manifest_150.json` (unified manifest of verified `.mtx` files: path, SHA-256,
    n, nnz, posdef, kind, size_mb, header metadata)
  - `benches/results_150_v02.csv` (flat per-matrix head-to-head table for native-hsl v0.2 vs HSL MA27)

Computes and prints:
  - Total disk footprint of `benches/matrices_150/` (per-shard & hygiene checks)
  - Pass / fail / timeout / inertia-mismatch breakdown of `native-hsl v0.2` vs `HSL MA27`
  - Head-to-head geomean speedup across all commonly solved matrices (plus breakdowns
    by verified-both, size tier, and definiteness)
  - Prioritized Gen 2 Hardening Hit-List (every matrix where `native-hsl` failed,
    timed out, mismatched inertia, or trailed `MA27` by `> 1.5x`)
  - Singular / rank-deficient battery summary from `c14_singular` if present

Usage:
    uv run --no-project python benches/corpus_150/aggregate_150.py
    uv run --no-project python benches/corpus_150/aggregate_150.py --dry-run
    uv run --no-project python benches/corpus_150/aggregate_150.py --verify-sha
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any


BWD_GOLD_TOL_DEFAULT = 1e-12
BWD_PASS_TOL_DEFAULT = 1e-10
TRAIL_RATIO_DEFAULT = 1.5
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

CSV_COLUMNS: list[str] = [
    "index",
    "shard",
    "id",
    "group",
    "name",
    "n",
    "nnz",
    "posdef",
    "kind",
    "size_tier",
    "mtx_verified",
    "mtx_path",
    "size_mb",
    "sha256",
    "native_status",
    "native_symbolic_ms",
    "native_factor_ms",
    "native_solve_ms",
    "native_total_ms",
    "native_nnz_l",
    "native_max_front",
    "native_num_2x2",
    "native_num_delayed",
    "native_num_zero",
    "native_ir_steps",
    "native_ordering",
    "native_inertia_pos",
    "native_inertia_neg",
    "native_inertia_zero",
    "native_bwd",
    "native_rel_err",
    "native_bwd_grade",
    "native_error",
    "ma27_status",
    "ma27_symbolic_ms",
    "ma27_factor_ms",
    "ma27_solve_ms",
    "ma27_total_ms",
    "ma27_nnz_l",
    "ma27_max_front",
    "ma27_num_2x2",
    "ma27_info1",
    "ma27_inertia_pos",
    "ma27_inertia_neg",
    "ma27_inertia_zero",
    "ma27_bwd",
    "ma27_rel_err",
    "ma27_bwd_grade",
    "ma27_error",
    "inertia_match",
    "speedup_total_vs_ma27",
    "speedup_factor_vs_ma27",
    "slowdown_total_vs_ma27",
    "verdict",
    "hitlist_priority",
    "hitlist_reasons",
]


def clean_kind(raw_kind: str) -> str:
    """Strip trailing SuiteSparse CSV ',<nnz>' suffix from kind strings."""
    return re.sub(r",\s*\d+\s*$", "", str(raw_kind or "")).strip()


def size_tier(n: int) -> str:
    if n < 5_000:
        return "small"
    if n < 50_000:
        return "medium"
    return "large"


def parse_float(val: Any) -> float | None:
    """Safely parse numeric or stringified float (including 'NaN'/'Inf')."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return None
    return None


def is_finite_float(val: Any) -> bool:
    f = parse_float(val)
    return f is not None and math.isfinite(f)


def parse_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and math.isfinite(val):
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return int(s)
        except ValueError:
            try:
                f = float(s)
                return int(f) if math.isfinite(f) else None
            except ValueError:
                return None
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_mtx_header(path: Path) -> dict[str, Any]:
    """Read Matrix Market banner and dimensions line without loading matrix body."""
    header = ""
    dims_line = ""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                if not header:
                    header = s
                    continue
                if s.startswith("%"):
                    continue
                dims_line = s
                break
    except OSError as exc:
        return {"header_valid": False, "header": "", "error": str(exc)}

    tokens = header.lower().split()
    valid = (
        len(tokens) >= 5
        and tokens[0] == "%%matrixmarket"
        and tokens[1] == "matrix"
        and tokens[2] == "coordinate"
        and tokens[3] in ("real", "integer")
        and tokens[4] == "symmetric"
    )
    info: dict[str, Any] = {
        "header_valid": valid,
        "header": header,
        "format": tokens[2] if len(tokens) >= 3 else "",
        "field": tokens[3] if len(tokens) >= 4 else "",
        "symmetry": tokens[4] if len(tokens) >= 5 else "",
    }
    if dims_line:
        parts = dims_line.split()
        if len(parts) >= 3:
            rows = parse_int(parts[0])
            cols = parse_int(parts[1])
            entries = parse_int(parts[2])
            if rows is not None:
                info["mtx_rows"] = rows
            if cols is not None:
                info["mtx_cols"] = cols
            if entries is not None:
                info["mtx_entries"] = entries
    return info


def normalize_inertia(obj: Any) -> tuple[int, int, int] | None:
    """Extract (n_pos, n_neg, n_zero) from varied solver / shard JSON shapes."""
    if obj is None:
        return None
    if isinstance(obj, (list, tuple)) and len(obj) == 3:
        vals = [parse_int(x) for x in obj]
        if all(v is not None for v in vals):
            return (vals[0], vals[1], vals[2])  # type: ignore[return-value]
        return None
    if isinstance(obj, dict):
        if all(k in obj for k in ("positive", "negative", "zero")):
            vals = [parse_int(obj[k]) for k in ("positive", "negative", "zero")]
            if all(v is not None for v in vals):
                return (vals[0], vals[1], vals[2])  # type: ignore[return-value]
        if all(k in obj for k in ("pos", "neg", "zero")):
            vals = [parse_int(obj[k]) for k in ("pos", "neg", "zero")]
            if all(v is not None for v in vals):
                return (vals[0], vals[1], vals[2])  # type: ignore[return-value]
        for key in ("inertia", "inertia_tuple", "inertia_list"):
            if key in obj and obj[key] is not None:
                got = normalize_inertia(obj[key])
                if got is not None:
                    return got
        if all(k in obj for k in ("inertia_pos", "inertia_neg", "inertia_zero")):
            vals = [parse_int(obj[k]) for k in ("inertia_pos", "inertia_neg", "inertia_zero")]
            if all(v is not None for v in vals):
                return (vals[0], vals[1], vals[2])  # type: ignore[return-value]
    return None


def extract_record_list(payload: Any) -> list[dict[str, Any]]:
    """Extract the list of per-matrix result records from list- or dict-rooted shard JSON."""
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        for key in ("results", "matrices", "records", "entries", "cases", "tests", "benchmarks"):
            val = payload.get(key)
            if isinstance(val, list):
                return [r for r in val if isinstance(r, dict)]
    return []


def extract_identity(rec: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    """Return (id, group, name) from flat or nested shard record."""
    sources: list[dict[str, Any]] = [rec]
    for subkey in ("spec", "manifest", "entry", "matrix"):
        sub = rec.get(subkey)
        if isinstance(sub, dict):
            sources.append(sub)

    mid: str | None = None
    group: str | None = None
    name: str | None = None
    for src in sources:
        if not mid and isinstance(src.get("id"), str) and src["id"].strip():
            mid = src["id"].strip()
        if not group and isinstance(src.get("group"), str) and src["group"].strip():
            group = src["group"].strip()
        if not name and isinstance(src.get("name"), str) and src["name"].strip():
            name = src["name"].strip()

    if not mid and group and name:
        mid = f"{group}/{name}"
    if mid and "/" in mid:
        g, n = mid.split("/", 1)
        group = group or g
        name = name or n
    return mid, group, name


def extract_file_meta_from_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Extract path, sha256, size_bytes, and download error from varied shard record layouts."""
    out: dict[str, Any] = {
        "path": None,
        "sha256": None,
        "size_bytes": None,
        "download_error": None,
    }
    if isinstance(rec.get("download_error"), str) and rec["download_error"].strip():
        out["download_error"] = rec["download_error"].strip()

    containers: list[dict[str, Any]] = [rec]
    for k in ("file", "file_info", "fetch", "download"):
        sub = rec.get(k)
        if isinstance(sub, dict):
            containers.append(sub)
            for nk in ("meta", "mtx_meta", "header"):
                nsub = sub.get(nk)
                if isinstance(nsub, dict):
                    containers.append(nsub)

    for c in containers:
        if out["path"] is None:
            for pk in ("mtx_path", "path"):
                v = c.get(pk)
                if isinstance(v, str) and v.strip():
                    out["path"] = v.strip()
                    break
        if out["sha256"] is None:
            v = c.get("sha256")
            if isinstance(v, str) and SHA256_RE.match(v.strip()):
                out["sha256"] = v.strip().lower()
        if out["size_bytes"] is None:
            sb = parse_int(c.get("size_bytes"))
            if sb is not None and sb > 0:
                out["size_bytes"] = sb
        if out["download_error"] is None:
            if c.get("status") in ("error", "fail", "failed", "download_fail") or c.get("ok") is False:
                err = c.get("error") or c.get("message") or f"fetch_status={c.get('status')}"
                out["download_error"] = str(err)
            elif isinstance(c.get("error"), str) and c["error"].strip() and c is not rec:
                out["download_error"] = c["error"].strip()
    return out


def extract_solver_metrics(
    rec: dict[str, Any],
    candidate_keys: tuple[str, ...],
    bwd_pass_tol: float,
    bwd_gold_tol: float,
) -> dict[str, Any] | None:
    """Normalize a native-hsl or hsl_ma27 solver block across all Pod C shard schemas."""
    blk: dict[str, Any] | None = None
    for k in candidate_keys:
        v = rec.get(k)
        if isinstance(v, dict):
            blk = v
            break
    if blk is None:
        return None

    # Merge nested payload dict (c08 uses 'raw', c12 uses 'data', others use 'parsed'/'metrics')
    inner: dict[str, Any] = {}
    for nk in ("raw", "data", "parsed", "metrics"):
        sub = blk.get(nk)
        if isinstance(sub, dict):
            inner.update(sub)

    merged: dict[str, Any] = {}
    merged.update(inner)
    merged.update(blk)

    outer_status = str(blk.get("status") or blk.get("run_status") or "").strip().lower()
    inner_status = str(inner.get("status") or inner.get("run_status") or "").strip().lower()
    timed_out_flag = bool(blk.get("timed_out") or inner.get("timed_out"))
    parse_err_flag = bool(blk.get("parse_error") or inner.get("parse_error"))
    returncode = parse_int(blk.get("returncode"))

    hard_fail_statuses = {
        "timeout",
        "crash",
        "error",
        "exec_error",
        "parse_error",
        "skipped",
        "nonfinite_bwd",
        "oom",
        "numeric_failure",
        "failed",
        "fail",
    }
    if timed_out_flag:
        raw_status = "timeout"
    elif outer_status in hard_fail_statuses:
        raw_status = outer_status
    elif parse_err_flag:
        raw_status = "parse_error"
    elif inner_status:
        raw_status = inner_status
    elif outer_status:
        raw_status = outer_status
    elif returncode is not None and returncode != 0:
        raw_status = "crash"
    elif returncode == 0 and (inner or merged.get("total_ms") is not None or merged.get("backward_error") is not None):
        raw_status = "ok"
    else:
        raw_status = "unknown"

    symbolic_ms = parse_float(
        merged.get("symbolic_ms") if merged.get("symbolic_ms") is not None else merged.get("analyze_ms")
    )
    factor_ms = parse_float(
        merged.get("factor_ms") if merged.get("factor_ms") is not None else merged.get("factorize_ms")
    )
    solve_ms = parse_float(merged.get("solve_ms"))
    total_ms = parse_float(merged.get("total_ms"))
    if total_ms is None and symbolic_ms is not None and factor_ms is not None and solve_ms is not None:
        if all(math.isfinite(x) for x in (symbolic_ms, factor_ms, solve_ms)):
            total_ms = symbolic_ms + factor_ms + solve_ms
    wall_ms = parse_float(merged.get("wall_ms"))

    bwd = parse_float(
        merged.get("backward_error")
        if merged.get("backward_error") is not None
        else merged.get("bwd_err")
    )
    rel_err = parse_float(
        merged.get("rel_err") if merged.get("rel_err") is not None else merged.get("rel_err_x")
    )
    inertia = normalize_inertia(blk) or normalize_inertia(inner)

    err_parts: list[str] = []
    for ek in ("error", "parse_error", "stderr", "stderr_tail"):
        ev = blk.get(ek) or inner.get(ek)
        if isinstance(ev, str) and ev.strip():
            txt = ev.strip().replace("\r", " ").replace("\n", " | ")
            if ek in ("stderr", "stderr_tail") and "DeprecationWarning" in txt and "Error" not in txt and "Traceback" not in txt:
                continue
            if ek in ("error", "parse_error") or raw_status not in ("ok", "singular", "timeout"):
                err_parts.append(txt[:240])
                break
    if raw_status == "timeout" and not err_parts:
        err_parts.append("timeout")
    error_msg = "; ".join(err_parts)

    # Canonicalize status
    if raw_status == "timeout" or "timed out" in error_msg.lower():
        canon_status = "timeout"
    elif raw_status == "skipped":
        canon_status = "skipped"
    elif raw_status in ("ok", "singular"):
        if bwd is None or not math.isfinite(bwd):
            canon_status = "nonfinite_bwd"
        else:
            canon_status = raw_status
    elif raw_status in ("nonfinite_bwd", "numeric_failure"):
        canon_status = raw_status
    else:
        canon_status = raw_status or "error"

    if canon_status == "timeout":
        bwd_grade = "TIMEOUT"
    elif canon_status == "skipped":
        bwd_grade = "SKIP"
    elif canon_status not in ("ok", "singular") or bwd is None or not math.isfinite(bwd):
        bwd_grade = "FAIL"
    elif bwd <= bwd_gold_tol:
        bwd_grade = "GOLD"
    elif bwd <= bwd_pass_tol:
        bwd_grade = "PASS"
    else:
        bwd_grade = "FAIL"

    num_2x2 = parse_int(
        merged.get("num_2x2") if merged.get("num_2x2") is not None else merged.get("num_2x2_pivots")
    )

    return {
        "status": canon_status,
        "raw_status": raw_status,
        "returncode": returncode,
        "symbolic_ms": symbolic_ms if (symbolic_ms is not None and math.isfinite(symbolic_ms)) else None,
        "factor_ms": factor_ms if (factor_ms is not None and math.isfinite(factor_ms)) else None,
        "solve_ms": solve_ms if (solve_ms is not None and math.isfinite(solve_ms)) else None,
        "total_ms": total_ms if (total_ms is not None and math.isfinite(total_ms)) else None,
        "wall_ms": wall_ms if (wall_ms is not None and math.isfinite(wall_ms)) else None,
        "nnz_l": parse_int(merged.get("nnz_l")),
        "num_supernodes": parse_int(merged.get("num_supernodes")),
        "max_front_size": parse_int(merged.get("max_front_size")),
        "num_2x2": num_2x2,
        "num_delayed": parse_int(merged.get("num_delayed")),
        "num_zero": parse_int(merged.get("num_zero")),
        "ir_steps": parse_int(merged.get("ir_steps")),
        "ordering": str(merged.get("ordering") or ""),
        "pivot": str(merged.get("pivot") or ""),
        "info1": parse_int(merged.get("info1")),
        "inertia": inertia,
        "backward_error": bwd if (bwd is not None and math.isfinite(bwd)) else None,
        "backward_error_nonfinite": (bwd is not None and not math.isfinite(bwd)),
        "rel_err": rel_err if (rel_err is not None and math.isfinite(rel_err)) else None,
        "bwd_grade": bwd_grade,
        "error": error_msg,
    }


def load_shard_assignments(corpus_dir: Path) -> dict[str, int]:
    """Map matrix id -> shard number (1..12) from benches/corpus_150/shard_XX.json."""
    mapping: dict[str, int] = {}
    for p in sorted(corpus_dir.glob("shard_*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        shard_num = parse_int(obj.get("shard"))
        if shard_num is None:
            m = re.search(r"(\d+)", p.stem)
            shard_num = int(m.group(1)) if m else 0
        for entry in obj.get("matrices", []):
            mid = entry.get("id")
            if isinstance(mid, str):
                mapping[mid] = shard_num
    return mapping


def scan_matrices_150_disk(matrices_dir: Path) -> dict[str, Any]:
    """Compute exact disk footprint of benches/matrices_150/ and index all .mtx files."""
    result: dict[str, Any] = {
        "exists": matrices_dir.exists(),
        "total_bytes": 0,
        "total_mb": 0.0,
        "total_gb": 0.0,
        "total_files": 0,
        "mtx_count": 0,
        "mtx_bytes": 0,
        "mtx_mb": 0.0,
        "corpus_mtx_count": 0,
        "corpus_mtx_bytes": 0,
        "corpus_mtx_mb": 0.0,
        "singular_mtx_count": 0,
        "singular_mtx_bytes": 0,
        "singular_mtx_mb": 0.0,
        "leftover_archives_or_tmp": [],
        "other_non_mtx_files": [],
        "per_subdir_bytes": {},
        "mtx_by_name": {},
        "mtx_by_rel": {},
    }
    if not matrices_dir.exists():
        return result

    for p in sorted(matrices_dir.rglob("*")):
        if not p.is_file():
            continue
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        rel = p.relative_to(matrices_dir)
        top_dir = rel.parts[0] if len(rel.parts) > 1 else "."
        result["total_bytes"] += sz
        result["total_files"] += 1
        result["per_subdir_bytes"][top_dir] = result["per_subdir_bytes"].get(top_dir, 0) + sz

        if p.suffix.lower() == ".mtx":
            result["mtx_count"] += 1
            result["mtx_bytes"] += sz
            if top_dir == "singular":
                result["singular_mtx_count"] += 1
                result["singular_mtx_bytes"] += sz
            else:
                result["corpus_mtx_count"] += 1
                result["corpus_mtx_bytes"] += sz
                result["mtx_by_name"][p.stem] = p
            result["mtx_by_rel"][rel.as_posix()] = p
        else:
            entry_info = {"path": rel.as_posix(), "size_bytes": sz, "size_mb": round(sz / (1024 * 1024), 4)}
            low = p.name.lower()
            if low.endswith((".tar.gz", ".tgz", ".gz", ".zip", ".tmp", ".part")):
                result["leftover_archives_or_tmp"].append(entry_info)
            else:
                result["other_non_mtx_files"].append(entry_info)

    result["total_mb"] = round(result["total_bytes"] / (1024 * 1024), 3)
    result["total_gb"] = round(result["total_bytes"] / (1024 * 1024 * 1024), 4)
    result["mtx_mb"] = round(result["mtx_bytes"] / (1024 * 1024), 3)
    result["corpus_mtx_mb"] = round(result["corpus_mtx_bytes"] / (1024 * 1024), 3)
    result["singular_mtx_mb"] = round(result["singular_mtx_bytes"] / (1024 * 1024), 3)
    return result


def load_shard_results(
    pod_c_dir: Path,
    bwd_pass_tol: float,
    bwd_gold_tol: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Load c01..c12 shard_results.json; return (by_id, by_name, shard_statuses, warnings)."""
    by_id: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    shard_statuses: list[dict[str, Any]] = []
    warnings: list[str] = []

    for shard_idx in range(1, 13):
        cname = f"c{shard_idx:02d}"
        jf = pod_c_dir / cname / "shard_results.json"
        if not jf.exists():
            shard_statuses.append({"shard": shard_idx, "agent": cname, "status": "missing", "records": 0})
            continue
        try:
            raw_text = jf.read_text(encoding="utf-8")
            payload = json.loads(raw_text)
        except Exception as exc:
            warnings.append(f"{cname}/shard_results.json unreadable/incomplete JSON: {exc}")
            shard_statuses.append(
                {"shard": shard_idx, "agent": cname, "status": "parse_error", "records": 0, "error": str(exc)}
            )
            continue

        records = extract_record_list(payload)
        shard_statuses.append(
            {
                "shard": shard_idx,
                "agent": cname,
                "status": "complete" if len(records) >= 13 else "partial",
                "records": len(records),
                "path": str(jf),
            }
        )

        for rec in records:
            mid, group, name = extract_identity(rec)
            file_meta = extract_file_meta_from_record(rec)
            native_m = extract_solver_metrics(
                rec, ("native_hsl", "native", "native_hsl_8t", "native_v02"), bwd_pass_tol, bwd_gold_tol
            )
            ma27_m = extract_solver_metrics(
                rec, ("hsl_ma27", "ma27", "hsl"), bwd_pass_tol, bwd_gold_tol
            )
            norm = {
                "source_shard": shard_idx,
                "source_agent": cname,
                "id": mid,
                "group": group,
                "name": name,
                "file_meta": file_meta,
                "native": native_m,
                "ma27": ma27_m,
            }
            if mid:
                by_id[mid] = norm
            if name:
                by_name[name] = norm

    return by_id, by_name, shard_statuses, warnings


def load_singular_results(
    pod_c_dir: Path,
    bwd_pass_tol: float,
    bwd_gold_tol: float,
) -> dict[str, Any]:
    """Load experiments/gen1/pod_c/c14_singular/singular_results.json if present."""
    candidates = [pod_c_dir / "c14_singular" / "singular_results.json"]
    if not candidates[0].exists() and pod_c_dir.exists():
        candidates.extend(sorted(pod_c_dir.glob("c14*/singular_results.json")))
    target = next((p for p in candidates if p.exists()), None)
    if target is None:
        return {"present": False, "path": str(pod_c_dir / "c14_singular" / "singular_results.json"), "cases": []}

    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"present": True, "path": str(target), "error": str(exc), "cases": []}

    raw_cases = extract_record_list(payload)
    cases: list[dict[str, Any]] = []
    for idx, c in enumerate(raw_cases, 1):
        cname = str(
            c.get("name")
            or c.get("id")
            or c.get("case")
            or c.get("test")
            or c.get("matrix")
            or f"case_{idx:02d}"
        )
        native_m = extract_solver_metrics(
            c, ("native_hsl", "native", "native_v02"), bwd_pass_tol, bwd_gold_tol
        )
        ma27_m = extract_solver_metrics(c, ("hsl_ma27", "ma27", "hsl"), bwd_pass_tol, bwd_gold_tol)

        # Fallback if case itself is flat
        passed = c.get("passed") if isinstance(c.get("passed"), bool) else c.get("pass")
        verdict = str(c.get("verdict") or c.get("status") or "").upper()
        n_in = native_m["inertia"] if native_m else normalize_inertia(c.get("native_inertia") or c)
        m_in = ma27_m["inertia"] if ma27_m else normalize_inertia(c.get("ma27_inertia") or c.get("expected_inertia"))
        inert_match = (n_in == m_in) if (n_in is not None and m_in is not None) else None

        if passed is None:
            if verdict in ("PASS", "OK", "GOLD", "PASS_SINGULAR"):
                passed = True
            elif verdict in ("FAIL", "ERROR", "CRASH", "TIMEOUT", "PANIC"):
                passed = False
            elif native_m is not None:
                passed = native_m["status"] in ("ok", "singular") and (inert_match is not False)
            else:
                passed = True

        cases.append(
            {
                "name": cname,
                "n": parse_int(c.get("n")),
                "expected_rank": parse_int(c.get("expected_rank") or c.get("rank")),
                "expected_zero": parse_int(c.get("expected_zero") or c.get("nullity")),
                "native_status": native_m["status"] if native_m else str(c.get("native_status") or c.get("status") or ""),
                "ma27_status": ma27_m["status"] if ma27_m else str(c.get("ma27_status") or ""),
                "native_inertia": list(n_in) if n_in else None,
                "ref_inertia": list(m_in) if m_in else None,
                "inertia_match": inert_match,
                "native_bwd": native_m["backward_error"] if native_m else parse_float(c.get("backward_error")),
                "passed": bool(passed),
                "verdict": verdict or ("PASS" if passed else "FAIL"),
                "error": (native_m["error"] if native_m and native_m["error"] else str(c.get("error") or "")),
            }
        )

    passed_count = sum(1 for c in cases if c["passed"])
    failed_cases = [c for c in cases if not c["passed"]]
    return {
        "present": True,
        "path": str(target),
        "total": len(cases),
        "passed": passed_count,
        "failed": len(failed_cases),
        "cases": cases,
        "failed_cases": failed_cases,
    }


def geomean(values: list[float]) -> float | None:
    pos = [v for v in values if math.isfinite(v) and v > 0.0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def summarize_speedups(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tot_ratios: list[float] = []
    fac_ratios: list[float] = []
    sym_ratios: list[float] = []
    wins_total = 0
    wins_factor = 0
    for r in rows:
        sp_tot = r.get("speedup_total_vs_ma27")
        sp_fac = r.get("speedup_factor_vs_ma27")
        sp_sym = r.get("speedup_symbolic_vs_ma27")
        if sp_tot is not None and math.isfinite(sp_tot) and sp_tot > 0:
            tot_ratios.append(sp_tot)
            if sp_tot >= 1.0:
                wins_total += 1
        if sp_fac is not None and math.isfinite(sp_fac) and sp_fac > 0:
            fac_ratios.append(sp_fac)
            if sp_fac >= 1.0:
                wins_factor += 1
        if sp_sym is not None and math.isfinite(sp_sym) and sp_sym > 0:
            sym_ratios.append(sp_sym)

    return {
        "count": len(tot_ratios),
        "wins_total": wins_total,
        "wins_factor": wins_factor,
        "geomean_total": geomean(tot_ratios),
        "median_total": statistics.median(tot_ratios) if tot_ratios else None,
        "min_total": min(tot_ratios) if tot_ratios else None,
        "max_total": max(tot_ratios) if tot_ratios else None,
        "geomean_factor": geomean(fac_ratios),
        "median_factor": statistics.median(fac_ratios) if fac_ratios else None,
        "geomean_symbolic": geomean(sym_ratios),
    }


def diagnose_hint(row: dict[str, Any]) -> str:
    """Emit a concise, evidence-based root-cause hint for a Gen 2 hit-list item."""
    reasons = set(row["hitlist_reasons"])
    n_tot = row.get("native_total_ms")
    n_sym = row.get("native_symbolic_ms")
    n_fac = row.get("native_factor_ms")
    m_tot = row.get("ma27_total_ms")
    n_del = row.get("native_num_delayed") or 0
    n_dim = row["n"]

    if "native_crash_or_error" in reasons:
        return f"crash/error ({row.get('native_status')})"
    if "native_timeout" in reasons:
        if m_tot is not None:
            return f"timeout while MA27 solved in {m_tot:.1f}ms"
        return "timeout (both solvers timed out)" if row.get("ma27_status") == "timeout" else "timeout"
    if "inertia_mismatch" in reasons:
        ni = row.get("native_inertia")
        mi = row.get("ma27_inertia")
        if ni and mi and ni[2] != mi[2]:
            return f"zero-pivot threshold drift (nh_z={ni[2]} vs ma27_z={mi[2]})"
        return f"inertia mismatch (nh={ni} vs ma27={mi})"
    if "bwd_fail" in reasons:
        return f"high/non-finite bwd ({row.get('native_bwd')})"
    if "trailed_ma27" in reasons and n_tot and n_tot > 0:
        if n_dim < 5_000 and n_tot < 50.0:
            return "small-matrix / 8T startup overhead"
        if n_sym is not None and n_sym / n_tot >= 0.60:
            return f"symbolic-dominated ({100.0 * n_sym / n_tot:.0f}% sym)"
        if n_del > max(500, n_dim // 5):
            return f"delayed-pivot cascade ({n_del:,} delayed)"
        if n_fac is not None and n_fac / n_tot >= 0.60:
            return f"factor-dominated ({100.0 * n_fac / n_tot:.0f}% fac, front={row.get('native_max_front')})"
        return "mixed sym/fac slowdown"
    return "triage"


def fmt_ms(v: float | None) -> str:
    if v is None or not math.isfinite(v):
        return "-"
    if v >= 1000.0:
        return f"{v:,.0f}"
    if v >= 10.0:
        return f"{v:.1f}"
    return f"{v:.2f}"


def fmt_sci(v: float | None) -> str:
    if v is None or not math.isfinite(v):
        return "-"
    return f"{v:.2e}"


def fmt_ratio(v: float | None) -> str:
    if v is None or not math.isfinite(v):
        return "-"
    return f"{v:.2f}x"


def fmt_inertia(t: tuple[int, int, int] | None) -> str:
    if t is None:
        return "-"
    return f"({t[0]},{t[1]},{t[2]})"


def render_text_report(summary: dict[str, Any], hitlist: list[dict[str, Any]], singular: dict[str, Any]) -> str:
    lines: list[str] = []
    disk = summary["disk"]
    counts = summary["counts"]
    h2h = summary["head_to_head"]

    lines.append("=" * 88)
    lines.append("156-MATRIX SUITESPARSE CORPUS AGGREGATION & GEN 2 HARDENING TRIAGE (v0.2 vs MA27)")
    lines.append("=" * 88)
    lines.append(
        f"Index matrices: {counts['index_total']} | "
        f"Shards loaded: {counts['shards_loaded']}/12 "
        f"(complete={counts['shards_complete']}, partial={counts['shards_partial']}, missing={counts['shards_missing']}) | "
        f"Evaluated: {counts['evaluated']}/{counts['index_total']}"
    )
    lines.append(
        f"Verified .mtx on disk: {counts['mtx_verified']}/{counts['index_total']} | "
        f"matrices_150 footprint: {disk['total_mb']:.2f} MiB ({disk['total_gb']:.3f} GiB) "
        f"[corpus_156={disk['corpus_mtx_count']} .mtx / {disk['corpus_mtx_mb']:.2f} MiB, "
        f"singular={disk['singular_mtx_count']} .mtx / {disk['singular_mtx_mb']:.2f} MiB]"
        + (
            f" (+{len(disk['leftover_archives_or_tmp'])} leftover archives/tmp!)"
            if disk["leftover_archives_or_tmp"]
            else " (0 leftover tarballs)"
        )
    )
    lines.append("")

    lines.append("--- PASS / FAIL / TIMEOUT / INERTIA BREAKDOWN ---")
    lines.append(
        f"native-hsl v0.2 (evaluated={counts['evaluated']}): "
        f"PASS={counts['native_pass']} (GOLD={counts['native_gold']}, PASS_1e10={counts['native_pass_only']}), "
        f"FAIL_BWD={counts['native_fail_bwd']}, "
        f"FAIL_INERTIA={counts['native_fail_inertia']}, "
        f"FAIL_BWD+INERTIA={counts['native_fail_bwd_and_inertia']}, "
        f"CRASH/ERR={counts['native_crash_or_error']}, "
        f"TIMEOUT={counts['native_timeout']}, "
        f"DL_FAIL={counts['download_fail']}, "
        f"PENDING={counts['pending']}"
    )
    lines.append(
        f"HSL MA27        (evaluated={counts['evaluated']}): "
        f"PASS={counts['ma27_pass']} (ok={counts['ma27_ok']}, singular={counts['ma27_singular']}), "
        f"FAIL_BWD={counts['ma27_fail_bwd']}, "
        f"CRASH/ERR={counts['ma27_crash_or_error']}, "
        f"TIMEOUT={counts['ma27_timeout']}"
    )
    lines.append(
        f"Inertia vs MA27 (both reported={counts['inertia_comparable']}): "
        f"EXACT={counts['inertia_exact']}, MISMATCH={counts['inertia_mismatch']}"
    )
    lines.append(
        f"Asymmetric wins: native PASS where MA27 failed/timed out = {counts['native_pass_ma27_fail']} | "
        f"MA27 PASS where native failed/timed out = {counts['ma27_pass_native_fail']}"
    )
    lines.append("")

    lines.append("--- HEAD-TO-HEAD SPEEDUP (MA27 / native-hsl v0.2; >1.0x = native faster) ---")
    for label, key in (
        ("All commonly solved", "all_common"),
        ("Both verified PASS ", "both_verified"),
        ("Tier: small (<5k)  ", "tier_small"),
        ("Tier: medium (5-50k)", "tier_medium"),
        ("Tier: large (>=50k)", "tier_large"),
        ("SPD (posdef=1)     ", "posdef_spd"),
        ("Indefinite (pd=0)  ", "posdef_indef"),
    ):
        s = h2h[key]
        if s["count"] == 0:
            lines.append(f"  {label}: n=0")
        else:
            lines.append(
                f"  {label}: n={s['count']:3d} | wins={s['wins_total']:3d}/{s['count']:<3d} | "
                f"geomean_total={fmt_ratio(s['geomean_total']):>7s} (med={fmt_ratio(s['median_total']):>7s}) | "
                f"geomean_factor={fmt_ratio(s['geomean_factor']):>7s} | "
                f"geomean_sym={fmt_ratio(s['geomean_symbolic']):>7s}"
            )
    lines.append("")

    lines.append(f"--- PRIORITIZED GEN 2 HARDENING HIT-LIST ({len(hitlist)} matrices) ---")
    tier_counts = {}
    for item in hitlist:
        p = item["hitlist_priority"]
        tier_counts[p] = tier_counts.get(p, 0) + 1
    lines.append(
        "  Tiers: "
        + ", ".join(f"{t}={tier_counts.get(t, 0)}" for t in ("P0", "P1", "P2", "P3"))
        + f" (trail threshold: native_total_ms > {summary['config']['trail_ratio']:.2f}x ma27_total_ms)"
    )
    if not hitlist:
        lines.append("  (none)")
    else:
        hdr = (
            f"{'Pri':<3} {'Sh':<3} {'Matrix ID':<30} {'n':>7} {'PD':>2} "
            f"{'nh_ms':>8} {'ma27_ms':>8} {'Slow':>7} {'nh_bwd':>9} {'Inertia':<10} {'Hint'}"
        )
        lines.append(hdr)
        lines.append("-" * len(hdr))
        for item in hitlist:
            inert_tag = item["inertia_match"]
            lines.append(
                f"{item['hitlist_priority']:<3} "
                f"c{item['shard']:02d} "
                f"{item['id'][:30]:<30} "
                f"{item['n']:>7d} "
                f"{item['posdef']:>2d} "
                f"{fmt_ms(item['native_total_ms']):>8} "
                f"{fmt_ms(item['ma27_total_ms']):>8} "
                f"{fmt_ratio(item['slowdown_total_vs_ma27']):>7} "
                f"{fmt_sci(item['native_bwd']):>9} "
                f"{inert_tag:<10} "
                f"{item['hint']}"
            )

    lines.append("")
    if singular["present"]:
        if "error" in singular:
            lines.append(f"--- SINGULAR BATTERY (c14_singular): PARSE ERROR: {singular['error']} ---")
        else:
            lines.append(
                f"--- SINGULAR BATTERY (c14_singular): "
                f"{singular['passed']}/{singular['total']} PASS, {singular['failed']} FAIL ---"
            )
            for fc in singular["failed_cases"]:
                lines.append(
                    f"  [FAIL] {fc['name']} status={fc['native_status']} "
                    f"nh_in={fc['native_inertia']} ref_in={fc['ref_inertia']} err={fc['error']}"
                )
    else:
        lines.append("--- SINGULAR BATTERY (c14_singular): not yet present ---")

    if summary["warnings"]:
        lines.append("")
        lines.append("--- WARNINGS ---")
        for w in summary["warnings"]:
            lines.append(f"  ! {w}")

    return "\n".join(lines)


def render_hitlist_markdown(summary: dict[str, Any], hitlist: list[dict[str, Any]], singular: dict[str, Any]) -> str:
    """Render a standalone Markdown Gen 2 Hardening Hit-List."""
    lines: list[str] = [
        "# Gen 2 Hardening Hit-List (`native-hsl v0.2` vs `HSL MA27`)",
        "",
        f"Generated UTC: `{summary['generated_at_utc']}`  ",
        f"Corpus evaluated: **{summary['counts']['evaluated']} / {summary['counts']['index_total']}** "
        f"(shards loaded: **{summary['counts']['shards_loaded']} / 12**)",
        "",
        "| Priority | Shard | Matrix | `n` | `nnz` | PD | Verdict | `nh_ms` (sym/fac) | `ma27_ms` | Slowdown | `nh_bwd` | Inertia | Diagnostic Hint |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|",
    ]
    for item in hitlist:
        sym_fac = (
            f"{fmt_ms(item['native_total_ms'])} ({fmt_ms(item['native_symbolic_ms'])}/{fmt_ms(item['native_factor_ms'])})"
            if item["native_total_ms"] is not None
            else item["native_status"]
        )
        lines.append(
            f"| **{item['hitlist_priority']}** | `c{item['shard']:02d}` | `{item['id']}` | "
            f"{item['n']:,} | {item['nnz']:,} | {item['posdef']} | `{item['verdict']}` | "
            f"{sym_fac} | {fmt_ms(item['ma27_total_ms'])} | {fmt_ratio(item['slowdown_total_vs_ma27'])} | "
            f"{fmt_sci(item['native_bwd'])} | `{item['inertia_match']}` | {item['hint']} |"
        )
    if singular["present"] and singular.get("failed_cases"):
        lines += [
            "",
            "## Singular Suite Failures (`c14_singular`)",
            "",
            "| Case | Status | `nh_inertia` | `ref_inertia` | `bwd` | Error |",
            "|---|---|---|---|---:|---|",
        ]
        for fc in singular["failed_cases"]:
            lines.append(
                f"| `{fc['name']}` | `{fc['native_status']}` | `{fc['native_inertia']}` | "
                f"`{fc['ref_inertia']}` | {fmt_sci(fc['native_bwd'])} | {fc['error']} |"
            )
    return "\n".join(lines) + "\n"


def aggregate(
    *,
    root: Path,
    index_path: Path,
    matrices_dir: Path,
    pod_c_dir: Path,
    manifest_out: Path,
    csv_out: Path,
    hitlist_md: Path | None,
    verify_sha: bool,
    bwd_pass_tol: float,
    bwd_gold_tol: float,
    trail_ratio: float,
    dry_run: bool,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    index_obj = json.loads(index_path.read_text(encoding="utf-8"))
    index_entries: list[dict[str, Any]] = index_obj["matrices"]
    shard_map = load_shard_assignments(index_path.parent)
    disk_info = scan_matrices_150_disk(matrices_dir)
    by_id, by_name, shard_statuses, warnings = load_shard_results(pod_c_dir, bwd_pass_tol, bwd_gold_tol)
    singular_info = load_singular_results(pod_c_dir, bwd_pass_tol, bwd_gold_tol)

    benches_dir = root / "benches"
    manifest_matrices: list[dict[str, Any]] = []
    missing_or_unverified: list[dict[str, Any]] = []
    unified_rows: list[dict[str, Any]] = []

    for idx, entry in enumerate(index_entries, 1):
        mid = entry["id"]
        group = entry["group"]
        name = entry["name"]
        n_val = int(entry["n"])
        nnz_val = int(entry["nnz"])
        posdef_val = int(entry["posdef"])
        kind_clean = clean_kind(entry.get("kind", ""))
        tier = size_tier(n_val)
        shard_num = shard_map.get(mid, 0)

        shard_rec = by_id.get(mid) or by_name.get(name)
        if shard_rec and shard_num == 0:
            shard_num = shard_rec["source_shard"]

        # Resolve .mtx file on disk (prefer shard_rec path inside matrices_150, else disk scan)
        file_meta = shard_rec["file_meta"] if shard_rec else {}
        cand_path: Path | None = None
        raw_p = file_meta.get("path")
        if isinstance(raw_p, str) and raw_p:
            p = Path(raw_p)
            if p.is_file():
                cand_path = p
        if cand_path is None:
            # Prefer shard_XX/<name>.mtx if it exists, then any disk match in matrices_150
            expected_p = matrices_dir / f"shard_{shard_num:02d}" / f"{name}.mtx"
            if shard_num > 0 and expected_p.is_file():
                cand_path = expected_p
            elif name in disk_info["mtx_by_name"]:
                cand_path = disk_info["mtx_by_name"][name]

        mtx_verified = False
        sha256_hex = file_meta.get("sha256")
        size_bytes: int | None = None
        size_mb: float | None = None
        rel_benches_path = ""
        rel_repo_path = ""
        hdr_info: dict[str, Any] = {}

        if cand_path is not None and cand_path.is_file():
            try:
                size_bytes = cand_path.stat().st_size
            except OSError:
                size_bytes = None

        if cand_path is not None and size_bytes is not None and size_bytes > 0:
            size_mb = round(size_bytes / (1024 * 1024), 4)
            hdr_info = inspect_mtx_header(cand_path)
            if verify_sha or not sha256_hex:
                disk_sha = sha256_file(cand_path)
                if verify_sha and sha256_hex and disk_sha != sha256_hex:
                    warnings.append(
                        f"SHA-256 mismatch for {mid}: shard={sha256_hex[:12]} disk={disk_sha[:12]}"
                    )
                sha256_hex = disk_sha

            try:
                rel_benches_path = cand_path.resolve().relative_to(benches_dir.resolve()).as_posix()
            except ValueError:
                rel_benches_path = cand_path.as_posix()
            try:
                rel_repo_path = cand_path.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                rel_repo_path = cand_path.as_posix()

            mtx_verified = bool(hdr_info.get("header_valid")) and bool(sha256_hex)
            if mtx_verified:
                manifest_matrices.append(
                    {
                        "id": mid,
                        "group": group,
                        "name": name,
                        "shard": shard_num,
                        "path": rel_repo_path,
                        "file": rel_benches_path,
                        "sha256": sha256_hex,
                        "n": hdr_info.get("mtx_rows", n_val),
                        "nnz": nnz_val,
                        "nnz_stored": hdr_info.get("mtx_entries"),
                        "posdef": posdef_val,
                        "kind": kind_clean,
                        "size_tier": tier,
                        "size_bytes": size_bytes,
                        "size_mb": size_mb,
                        "header": hdr_info.get("header", ""),
                        "url": entry.get("url", ""),
                    }
                )
            else:
                missing_or_unverified.append(
                    {
                        "id": mid,
                        "shard": shard_num,
                        "reason": "invalid_mtx_header" if not hdr_info.get("header_valid") else "missing_sha256",
                        "header": hdr_info.get("header", ""),
                        "path": rel_repo_path,
                    }
                )
        else:
            missing_or_unverified.append(
                {
                    "id": mid,
                    "shard": shard_num,
                    "reason": file_meta.get("download_error") or "not_downloaded_yet",
                }
            )

        native = shard_rec["native"] if shard_rec else None
        ma27 = shard_rec["ma27"] if shard_rec else None

        n_status = native["status"] if native else "pending"
        m_status = ma27["status"] if ma27 else "pending"
        n_inert = native["inertia"] if native else None
        m_inert = ma27["inertia"] if ma27 else None

        if n_inert is not None and m_inert is not None:
            inertia_match = "EXACT" if n_inert == m_inert else "MISMATCH"
        else:
            inertia_match = "N/A"

        n_tot = native["total_ms"] if native else None
        m_tot = ma27["total_ms"] if ma27 else None
        n_fac = native["factor_ms"] if native else None
        m_fac = ma27["factor_ms"] if ma27 else None
        n_sym = native["symbolic_ms"] if native else None
        m_sym = ma27["symbolic_ms"] if ma27 else None

        both_solved = (
            native is not None
            and ma27 is not None
            and n_status in ("ok", "singular")
            and m_status in ("ok", "singular")
        )
        speedup_total = (m_tot / n_tot) if (both_solved and n_tot and m_tot and n_tot > 0 and m_tot > 0) else None
        slowdown_total = (n_tot / m_tot) if (both_solved and n_tot and m_tot and n_tot > 0 and m_tot > 0) else None
        speedup_factor = (m_fac / n_fac) if (both_solved and n_fac and m_fac and n_fac > 0 and m_fac > 0) else None
        speedup_symbolic = (m_sym / n_sym) if (both_solved and n_sym and m_sym and n_sym > 0 and m_sym > 0) else None

        # Verdict classification
        if shard_rec is None:
            verdict = "PENDING"
        elif file_meta.get("download_error") or (n_status == "skipped" and m_status == "skipped"):
            verdict = "DOWNLOAD_FAIL"
        elif n_status == "timeout":
            verdict = "TIMEOUT"
        elif n_status not in ("ok", "singular"):
            verdict = "FAIL_CRASH"
        else:
            bwd_ok = native["bwd_grade"] in ("GOLD", "PASS")
            inert_bad = inertia_match == "MISMATCH"
            if not bwd_ok and inert_bad:
                verdict = "FAIL_BWD_AND_INERTIA"
            elif not bwd_ok:
                verdict = "FAIL_BWD"
            elif inert_bad:
                verdict = "FAIL_INERTIA"
            elif native["bwd_grade"] == "GOLD":
                verdict = "PASS_GOLD"
            else:
                verdict = "PASS"

        # Gen 2 Hardening Hit-List triage
        hitlist_reasons: list[str] = []
        if verdict == "FAIL_CRASH":
            hitlist_reasons.append("native_crash_or_error")
        if verdict in ("FAIL_BWD", "FAIL_BWD_AND_INERTIA"):
            hitlist_reasons.append("bwd_fail")
        if verdict in ("FAIL_INERTIA", "FAIL_BWD_AND_INERTIA"):
            hitlist_reasons.append("inertia_mismatch")
        if verdict == "TIMEOUT":
            hitlist_reasons.append("native_timeout")
        if slowdown_total is not None and slowdown_total > trail_ratio:
            hitlist_reasons.append("trailed_ma27")

        if any(r in hitlist_reasons for r in ("native_crash_or_error", "bwd_fail", "inertia_mismatch")):
            priority = "P0"
        elif "native_timeout" in hitlist_reasons:
            priority = "P1"
        elif "trailed_ma27" in hitlist_reasons:
            if (n_tot is not None and n_tot >= 50.0) or n_val >= 5_000:
                priority = "P2"
            else:
                priority = "P3"
        else:
            priority = ""

        row: dict[str, Any] = {
            "index": idx,
            "shard": shard_num,
            "id": mid,
            "group": group,
            "name": name,
            "n": n_val,
            "nnz": nnz_val,
            "posdef": posdef_val,
            "kind": kind_clean,
            "size_tier": tier,
            "mtx_verified": mtx_verified,
            "mtx_path": rel_benches_path,
            "size_mb": size_mb,
            "sha256": sha256_hex or "",
            "native_status": n_status,
            "native_symbolic_ms": n_sym,
            "native_factor_ms": n_fac,
            "native_solve_ms": native["solve_ms"] if native else None,
            "native_total_ms": n_tot,
            "native_nnz_l": native["nnz_l"] if native else None,
            "native_max_front": native["max_front_size"] if native else None,
            "native_num_2x2": native["num_2x2"] if native else None,
            "native_num_delayed": native["num_delayed"] if native else None,
            "native_num_zero": native["num_zero"] if native else None,
            "native_ir_steps": native["ir_steps"] if native else None,
            "native_ordering": native["ordering"] if native else "",
            "native_inertia": n_inert,
            "native_bwd": native["backward_error"] if native else None,
            "native_rel_err": native["rel_err"] if native else None,
            "native_bwd_grade": native["bwd_grade"] if native else "PENDING",
            "native_error": native["error"] if native else "",
            "ma27_status": m_status,
            "ma27_symbolic_ms": m_sym,
            "ma27_factor_ms": m_fac,
            "ma27_solve_ms": ma27["solve_ms"] if ma27 else None,
            "ma27_total_ms": m_tot,
            "ma27_nnz_l": ma27["nnz_l"] if ma27 else None,
            "ma27_max_front": ma27["max_front_size"] if ma27 else None,
            "ma27_num_2x2": ma27["num_2x2"] if ma27 else None,
            "ma27_info1": ma27["info1"] if ma27 else None,
            "ma27_inertia": m_inert,
            "ma27_bwd": ma27["backward_error"] if ma27 else None,
            "ma27_rel_err": ma27["rel_err"] if ma27 else None,
            "ma27_bwd_grade": ma27["bwd_grade"] if ma27 else "PENDING",
            "ma27_error": ma27["error"] if ma27 else "",
            "inertia_match": inertia_match,
            "speedup_total_vs_ma27": speedup_total,
            "speedup_factor_vs_ma27": speedup_factor,
            "speedup_symbolic_vs_ma27": speedup_symbolic,
            "slowdown_total_vs_ma27": slowdown_total,
            "both_solved": both_solved,
            "verdict": verdict,
            "hitlist_priority": priority,
            "hitlist_reasons": hitlist_reasons,
        }
        row["hint"] = diagnose_hint(row) if priority else ""
        unified_rows.append(row)

    # Counts & breakdowns
    evaluated_rows = [r for r in unified_rows if r["verdict"] != "PENDING"]
    common_rows = [r for r in evaluated_rows if r["both_solved"] and r["speedup_total_vs_ma27"] is not None]
    both_verified_rows = [
        r
        for r in common_rows
        if r["verdict"] in ("PASS_GOLD", "PASS") and r["ma27_bwd_grade"] in ("GOLD", "PASS")
    ]

    ma27_pass_rows = [
        r for r in evaluated_rows if r["ma27_status"] in ("ok", "singular") and r["ma27_bwd_grade"] in ("GOLD", "PASS")
    ]
    native_pass_rows = [r for r in evaluated_rows if r["verdict"] in ("PASS_GOLD", "PASS")]

    counts = {
        "index_total": len(index_entries),
        "shards_loaded": sum(1 for s in shard_statuses if s["status"] in ("complete", "partial")),
        "shards_complete": sum(1 for s in shard_statuses if s["status"] == "complete"),
        "shards_partial": sum(1 for s in shard_statuses if s["status"] == "partial"),
        "shards_missing": sum(1 for s in shard_statuses if s["status"] == "missing"),
        "mtx_verified": len(manifest_matrices),
        "evaluated": len(evaluated_rows),
        "pending": sum(1 for r in unified_rows if r["verdict"] == "PENDING"),
        "download_fail": sum(1 for r in evaluated_rows if r["verdict"] == "DOWNLOAD_FAIL"),
        "native_pass": len(native_pass_rows),
        "native_gold": sum(1 for r in evaluated_rows if r["verdict"] == "PASS_GOLD"),
        "native_pass_only": sum(1 for r in evaluated_rows if r["verdict"] == "PASS"),
        "native_fail_bwd": sum(1 for r in evaluated_rows if r["verdict"] == "FAIL_BWD"),
        "native_fail_inertia": sum(1 for r in evaluated_rows if r["verdict"] == "FAIL_INERTIA"),
        "native_fail_bwd_and_inertia": sum(1 for r in evaluated_rows if r["verdict"] == "FAIL_BWD_AND_INERTIA"),
        "native_crash_or_error": sum(1 for r in evaluated_rows if r["verdict"] == "FAIL_CRASH"),
        "native_timeout": sum(1 for r in evaluated_rows if r["verdict"] == "TIMEOUT"),
        "ma27_pass": len(ma27_pass_rows),
        "ma27_ok": sum(1 for r in ma27_pass_rows if r["ma27_status"] == "ok"),
        "ma27_singular": sum(1 for r in ma27_pass_rows if r["ma27_status"] == "singular"),
        "ma27_fail_bwd": sum(
            1
            for r in evaluated_rows
            if r["ma27_status"] in ("ok", "singular") and r["ma27_bwd_grade"] == "FAIL"
        ),
        "ma27_timeout": sum(1 for r in evaluated_rows if r["ma27_status"] == "timeout"),
        "ma27_crash_or_error": sum(
            1
            for r in evaluated_rows
            if r["verdict"] != "DOWNLOAD_FAIL"
            and r["ma27_status"] not in ("ok", "singular", "timeout", "skipped", "pending")
        ),
        "inertia_comparable": sum(1 for r in evaluated_rows if r["inertia_match"] in ("EXACT", "MISMATCH")),
        "inertia_exact": sum(1 for r in evaluated_rows if r["inertia_match"] == "EXACT"),
        "inertia_mismatch": sum(1 for r in evaluated_rows if r["inertia_match"] == "MISMATCH"),
        "native_pass_ma27_fail": sum(
            1
            for r in evaluated_rows
            if r["verdict"] in ("PASS_GOLD", "PASS")
            and not (r["ma27_status"] in ("ok", "singular") and r["ma27_bwd_grade"] in ("GOLD", "PASS"))
        ),
        "ma27_pass_native_fail": sum(
            1
            for r in evaluated_rows
            if r["ma27_status"] in ("ok", "singular")
            and r["ma27_bwd_grade"] in ("GOLD", "PASS")
            and r["verdict"] not in ("PASS_GOLD", "PASS")
        ),
    }

    head_to_head = {
        "all_common": summarize_speedups(common_rows),
        "both_verified": summarize_speedups(both_verified_rows),
        "tier_small": summarize_speedups([r for r in common_rows if r["size_tier"] == "small"]),
        "tier_medium": summarize_speedups([r for r in common_rows if r["size_tier"] == "medium"]),
        "tier_large": summarize_speedups([r for r in common_rows if r["size_tier"] == "large"]),
        "posdef_spd": summarize_speedups([r for r in common_rows if r["posdef"] == 1]),
        "posdef_indef": summarize_speedups([r for r in common_rows if r["posdef"] == 0]),
    }

    # Prioritized hit-list ordering
    pri_rank = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}
    verdict_rank = {
        "FAIL_CRASH": 0,
        "FAIL_BWD_AND_INERTIA": 1,
        "FAIL_INERTIA": 2,
        "FAIL_BWD": 3,
        "TIMEOUT": 4,
    }

    def hitlist_sort_key(r: dict[str, Any]) -> tuple[Any, ...]:
        p = pri_rank[r["hitlist_priority"]]
        if p == 0:
            return (p, verdict_rank.get(r["verdict"], 9), -r["n"])
        if p == 1:
            # Timeouts where MA27 succeeded come before mutual timeouts
            ma27_ok = 0 if r["ma27_status"] in ("ok", "singular") else 1
            return (p, ma27_ok, r["ma27_total_ms"] if r["ma27_total_ms"] is not None else 1e18, -r["n"])
        if p == 2:
            # High-impact perf regressions: largest absolute excess time, then slowdown ratio
            excess = (r["native_total_ms"] or 0.0) - (r["ma27_total_ms"] or 0.0)
            return (p, -excess, -(r["slowdown_total_vs_ma27"] or 0.0))
        return (p, -(r["slowdown_total_vs_ma27"] or 0.0), -r["n"])

    hitlist = sorted([r for r in evaluated_rows if r["hitlist_priority"]], key=hitlist_sort_key)

    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    manifest_payload: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": now_utc,
        "source": "SuiteSparse Matrix Collection (156-Matrix Corpus)",
        "index_count": len(index_entries),
        "verified_count": len(manifest_matrices),
        "missing_or_unverified_count": len(missing_or_unverified),
        "total_size_bytes": sum(m["size_bytes"] for m in manifest_matrices),
        "total_size_mb": round(sum(m["size_bytes"] for m in manifest_matrices) / (1024 * 1024), 3),
        "matrices_150_disk_mb": disk_info["total_mb"],
        "matrices": manifest_matrices,
        "missing_or_unverified": missing_or_unverified,
    }

    summary: dict[str, Any] = {
        "generated_at_utc": now_utc,
        "dry_run": dry_run,
        "config": {
            "bwd_pass_tol": bwd_pass_tol,
            "bwd_gold_tol": bwd_gold_tol,
            "trail_ratio": trail_ratio,
            "verify_sha": verify_sha,
        },
        "shards": shard_statuses,
        "disk": {k: v for k, v in disk_info.items() if k not in ("mtx_by_name", "mtx_by_rel")},
        "counts": counts,
        "head_to_head": head_to_head,
        "hitlist_count": len(hitlist),
        "singular": {k: v for k, v in singular_info.items() if k != "cases"},
        "warnings": warnings,
    }

    if not dry_run:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

        csv_out.parent.mkdir(parents=True, exist_ok=True)
        with csv_out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for r in unified_rows:
                n_in = r["native_inertia"]
                m_in = r["ma27_inertia"]
                writer.writerow(
                    {
                        "index": r["index"],
                        "shard": r["shard"],
                        "id": r["id"],
                        "group": r["group"],
                        "name": r["name"],
                        "n": r["n"],
                        "nnz": r["nnz"],
                        "posdef": r["posdef"],
                        "kind": r["kind"],
                        "size_tier": r["size_tier"],
                        "mtx_verified": r["mtx_verified"],
                        "mtx_path": r["mtx_path"],
                        "size_mb": f"{r['size_mb']:.4f}" if r["size_mb"] is not None else "",
                        "sha256": r["sha256"],
                        "native_status": r["native_status"],
                        "native_symbolic_ms": f"{r['native_symbolic_ms']:.3f}" if r["native_symbolic_ms"] is not None else "",
                        "native_factor_ms": f"{r['native_factor_ms']:.3f}" if r["native_factor_ms"] is not None else "",
                        "native_solve_ms": f"{r['native_solve_ms']:.3f}" if r["native_solve_ms"] is not None else "",
                        "native_total_ms": f"{r['native_total_ms']:.3f}" if r["native_total_ms"] is not None else "",
                        "native_nnz_l": r["native_nnz_l"] if r["native_nnz_l"] is not None else "",
                        "native_max_front": r["native_max_front"] if r["native_max_front"] is not None else "",
                        "native_num_2x2": r["native_num_2x2"] if r["native_num_2x2"] is not None else "",
                        "native_num_delayed": r["native_num_delayed"] if r["native_num_delayed"] is not None else "",
                        "native_num_zero": r["native_num_zero"] if r["native_num_zero"] is not None else "",
                        "native_ir_steps": r["native_ir_steps"] if r["native_ir_steps"] is not None else "",
                        "native_ordering": r["native_ordering"],
                        "native_inertia_pos": n_in[0] if n_in else "",
                        "native_inertia_neg": n_in[1] if n_in else "",
                        "native_inertia_zero": n_in[2] if n_in else "",
                        "native_bwd": f"{r['native_bwd']:.3e}" if r["native_bwd"] is not None else "",
                        "native_rel_err": f"{r['native_rel_err']:.3e}" if r["native_rel_err"] is not None else "",
                        "native_bwd_grade": r["native_bwd_grade"],
                        "native_error": r["native_error"],
                        "ma27_status": r["ma27_status"],
                        "ma27_symbolic_ms": f"{r['ma27_symbolic_ms']:.3f}" if r["ma27_symbolic_ms"] is not None else "",
                        "ma27_factor_ms": f"{r['ma27_factor_ms']:.3f}" if r["ma27_factor_ms"] is not None else "",
                        "ma27_solve_ms": f"{r['ma27_solve_ms']:.3f}" if r["ma27_solve_ms"] is not None else "",
                        "ma27_total_ms": f"{r['ma27_total_ms']:.3f}" if r["ma27_total_ms"] is not None else "",
                        "ma27_nnz_l": r["ma27_nnz_l"] if r["ma27_nnz_l"] is not None else "",
                        "ma27_max_front": r["ma27_max_front"] if r["ma27_max_front"] is not None else "",
                        "ma27_num_2x2": r["ma27_num_2x2"] if r["ma27_num_2x2"] is not None else "",
                        "ma27_info1": r["ma27_info1"] if r["ma27_info1"] is not None else "",
                        "ma27_inertia_pos": m_in[0] if m_in else "",
                        "ma27_inertia_neg": m_in[1] if m_in else "",
                        "ma27_inertia_zero": m_in[2] if m_in else "",
                        "ma27_bwd": f"{r['ma27_bwd']:.3e}" if r["ma27_bwd"] is not None else "",
                        "ma27_rel_err": f"{r['ma27_rel_err']:.3e}" if r["ma27_rel_err"] is not None else "",
                        "ma27_bwd_grade": r["ma27_bwd_grade"],
                        "ma27_error": r["ma27_error"],
                        "inertia_match": r["inertia_match"],
                        "speedup_total_vs_ma27": (
                            f"{r['speedup_total_vs_ma27']:.4f}" if r["speedup_total_vs_ma27"] is not None else ""
                        ),
                        "speedup_factor_vs_ma27": (
                            f"{r['speedup_factor_vs_ma27']:.4f}" if r["speedup_factor_vs_ma27"] is not None else ""
                        ),
                        "slowdown_total_vs_ma27": (
                            f"{r['slowdown_total_vs_ma27']:.4f}" if r["slowdown_total_vs_ma27"] is not None else ""
                        ),
                        "verdict": r["verdict"],
                        "hitlist_priority": r["hitlist_priority"],
                        "hitlist_reasons": ";".join(r["hitlist_reasons"]),
                    }
                )

        if hitlist_md is not None:
            hitlist_md.parent.mkdir(parents=True, exist_ok=True)
            hitlist_md.write_text(render_hitlist_markdown(summary, hitlist, singular_info), encoding="utf-8")

    return summary, manifest_payload, unified_rows, hitlist, singular_info


def build_arg_parser() -> argparse.ArgumentParser:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Aggregate 156-matrix SuiteSparse corpus shards and emit Gen 2 Hardening Hit-List."
    )
    parser.add_argument("--root", type=Path, default=default_root, help="Repository root directory")
    parser.add_argument(
        "--index",
        type=Path,
        default=None,
        help="Path to index_156.json (default: <root>/benches/corpus_150/index_156.json)",
    )
    parser.add_argument(
        "--matrices-dir",
        type=Path,
        default=None,
        help="Path to matrices_150 directory (default: <root>/benches/matrices_150)",
    )
    parser.add_argument(
        "--pod-c-dir",
        type=Path,
        default=None,
        help="Path to pod_c directory (default: <root>/experiments/gen1/pod_c)",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=None,
        help="Output manifest JSON path (default: <root>/benches/manifest_150.json)",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=None,
        help="Output CSV path (default: <root>/benches/results_150_v02.csv)",
    )
    parser.add_argument(
        "--hitlist-md",
        type=Path,
        default=None,
        help="Optional Markdown file path for the prioritized Gen 2 Hardening Hit-List",
    )
    parser.add_argument(
        "--verify-sha",
        action="store_true",
        help="Recompute SHA-256 from disk for every .mtx file and cross-check against shard JSONs",
    )
    parser.add_argument("--bwd-pass-tol", type=float, default=BWD_PASS_TOL_DEFAULT)
    parser.add_argument("--bwd-gold-tol", type=float, default=BWD_GOLD_TOL_DEFAULT)
    parser.add_argument(
        "--trail-ratio",
        type=float,
        default=TRAIL_RATIO_DEFAULT,
        help="Flag matrix on hit-list if native_total_ms / ma27_total_ms > trail_ratio (default: 1.5)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full aggregation and print summary/hit-list without writing output files",
    )
    parser.add_argument(
        "--json-summary",
        action="store_true",
        help="Print machine-readable JSON summary instead of formatted text report",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    root: Path = args.root.resolve()
    index_path = args.index or (root / "benches" / "corpus_150" / "index_156.json")
    matrices_dir = args.matrices_dir or (root / "benches" / "matrices_150")
    pod_c_dir = args.pod_c_dir or (root / "experiments" / "gen1" / "pod_c")
    manifest_out = args.manifest_out or (root / "benches" / "manifest_150.json")
    csv_out = args.csv_out or (root / "benches" / "results_150_v02.csv")

    if not index_path.exists():
        print(f"ERROR: index file not found: {index_path}", file=sys.stderr)
        return 2

    summary, _manifest, _rows, hitlist, singular = aggregate(
        root=root,
        index_path=index_path,
        matrices_dir=matrices_dir,
        pod_c_dir=pod_c_dir,
        manifest_out=manifest_out,
        csv_out=csv_out,
        hitlist_md=args.hitlist_md,
        verify_sha=args.verify_sha,
        bwd_pass_tol=args.bwd_pass_tol,
        bwd_gold_tol=args.bwd_gold_tol,
        trail_ratio=args.trail_ratio,
        dry_run=args.dry_run,
    )

    if args.json_summary:
        print(json.dumps(summary, indent=2))
    else:
        print(render_text_report(summary, hitlist, singular))
        if args.dry_run:
            print(f"\n[dry-run] Validated manifest ({summary['counts']['mtx_verified']} entries) "
                  f"and CSV ({summary['counts']['index_total']} rows); no files written.")
        else:
            print(f"\nWrote manifest: {manifest_out} ({summary['counts']['mtx_verified']} verified entries)")
            print(f"Wrote CSV:      {csv_out} ({summary['counts']['index_total']} rows)")
            if args.hitlist_md:
                print(f"Wrote hit-list: {args.hitlist_md} ({len(hitlist)} items)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

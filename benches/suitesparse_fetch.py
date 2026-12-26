# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Fetch and verify a curated SuiteSparse symmetric indefinite & KKT matrix corpus.

Downloads real symmetric Matrix Market (.mtx) benchmarks from the official
SuiteSparse Matrix Collection into `benches/matrices/`, validates that every
file has a `coordinate real symmetric` header and finite entries, computes
SHA-256 checksums and structural statistics, enforces a strict disk budget,
deletes temporary tarballs immediately, and writes `benches/manifest.json`.

Usage:
    uv run --script benches/suitesparse_fetch.py
    uv run --no-project python benches/suitesparse_fetch.py --verify-only
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


MIRRORS: tuple[str, ...] = (
    "https://suitesparse-collection-website.herokuapp.com/MM/{group}/{name}.tar.gz",
    "https://sparse.tamu.edu/MM/{group}/{name}.tar.gz",
)


@dataclass(frozen=True)
class MatrixSpec:
    group: str
    name: str
    domain: str
    kind: str
    description: str

    @property
    def suite_id(self) -> str:
        return f"{self.group}/{self.name}"


# Curated corpus of 24 real symmetric matrices spanning small (~1.1K) -> medium
# (~17K-52K) -> large (~75K-150K) across KKT / interior-point optimization,
# optimal control, power grids, circuits, electromagnetics, CFD saddle-point,
# PDE / geomechanics, and structural FEM references.
CORPUS: tuple[MatrixSpec, ...] = (
    # --- Small (n ~ 1,100 - 15,000) ---
    MatrixSpec(
        "HB",
        "1138_bus",
        "power_grid",
        "symmetric_spd",
        "IEEE 1138-bus power network admittance matrix (Harwell-Boeing)",
    ),
    MatrixSpec(
        "Bates",
        "Chem97ZtZ",
        "statistics_reference",
        "symmetric_spd",
        "Small symmetric positive definite reference (statistical design)",
    ),
    MatrixSpec(
        "Oberwolfach",
        "t2dal_a",
        "circuits_microsystems",
        "symmetric_indefinite",
        "Microsystem / circuit model order reduction stiffness matrix",
    ),
    MatrixSpec(
        "HB",
        "bcsstk17",
        "structural_fem",
        "symmetric_spd",
        "Elevated pressure vessel structural FEM SPD reference",
    ),
    MatrixSpec(
        "GHS_indef",
        "ncvxqp1",
        "optimization_kkt",
        "symmetric_indefinite",
        "Nonconvex quadratic programming KKT system (small)",
    ),
    MatrixSpec(
        "GHS_indef",
        "tuma2",
        "geomechanics_saddle_point",
        "symmetric_indefinite",
        "Mine modeling symmetric indefinite saddle-point system (small)",
    ),
    # --- Medium (n ~ 17,500 - 55,000) ---
    MatrixSpec(
        "GHS_indef",
        "cvxqp3",
        "optimization_kkt",
        "symmetric_indefinite",
        "Convex quadratic programming KKT system (classic MA27/MA57 benchmark)",
    ),
    MatrixSpec(
        "Pothen",
        "bodyy6",
        "structural_fem",
        "symmetric_spd",
        "NASA structural analysis symmetric reference",
    ),
    MatrixSpec(
        "GHS_indef",
        "tuma1",
        "geomechanics_saddle_point",
        "symmetric_indefinite",
        "Mine modeling symmetric indefinite saddle-point system",
    ),
    MatrixSpec(
        "GHS_indef",
        "brainpc2",
        "optimal_control_kkt",
        "symmetric_indefinite",
        "Biological optimal control KKT system",
    ),
    MatrixSpec(
        "GHS_indef",
        "bratu3d",
        "pde_saddle_point",
        "symmetric_indefinite",
        "3D Bratu nonlinear PDE optimization saddle-point system",
    ),
    MatrixSpec(
        "GHS_indef",
        "aug3dcqp",
        "optimization_kkt",
        "symmetric_indefinite",
        "3D expanded QP augmented KKT system",
    ),
    MatrixSpec(
        "GHS_indef",
        "mario001",
        "cfd_saddle_point",
        "symmetric_indefinite",
        "2D Stokes CFD mixed FEM saddle-point system",
    ),
    MatrixSpec(
        "GHS_indef",
        "c-59",
        "optimization_kkt",
        "symmetric_indefinite",
        "Nonlinear interior-point optimization KKT system (c-59)",
    ),
    MatrixSpec(
        "GHS_indef",
        "stokes128",
        "cfd_saddle_point",
        "symmetric_indefinite",
        "2D Stokes flow 128x128 CFD saddle-point system",
    ),
    MatrixSpec(
        "GHS_indef",
        "sparsine",
        "structural_optimization",
        "symmetric_indefinite",
        "Indefinite structural/optimization Hessian benchmark (high fill-in)",
    ),
    MatrixSpec(
        "Schenk_IBMNA",
        "c-64",
        "optimization_kkt",
        "symmetric_indefinite",
        "Nonlinear interior-point optimization KKT system (c-64)",
    ),
    MatrixSpec(
        "GHS_indef",
        "dawson5",
        "structural_fem_indef",
        "symmetric_indefinite",
        "Actuator structural FEM symmetric indefinite system",
    ),
    # --- Large (n ~ 75,000 - 150,000) ---
    MatrixSpec(
        "GHS_indef",
        "ncvxqp3",
        "optimization_kkt",
        "symmetric_indefinite",
        "Large nonconvex quadratic programming KKT system",
    ),
    MatrixSpec(
        "GHS_indef",
        "c-71",
        "optimization_kkt",
        "symmetric_indefinite",
        "Large nonlinear interior-point optimization KKT system (c-71)",
    ),
    MatrixSpec(
        "GHS_indef",
        "cont-201",
        "optimal_control_kkt",
        "symmetric_indefinite",
        "Large convex QP optimal control KKT system",
    ),
    MatrixSpec(
        "GHS_indef",
        "boyd1",
        "optimization_kkt",
        "symmetric_indefinite",
        "Large convex optimization KKT system with dense border rows",
    ),
    MatrixSpec(
        "Oberwolfach",
        "filter3D",
        "electromagnetics",
        "symmetric_indefinite",
        "3D electromagnetic filter model order reduction symmetric system",
    ),
    MatrixSpec(
        "AMD",
        "G2_circuit",
        "circuits_simulation",
        "symmetric_spd",
        "Large circuit simulation symmetric reference (AMD benchmark)",
    ),
)


def size_tier(n: int) -> str:
    if n < 15_000:
        return "small"
    if n < 60_000:
        return "medium"
    return "large"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def inspect_and_validate_mtx(path: Path) -> dict[str, Any]:
    """Validate Matrix Market header (`coordinate real symmetric`) and scan stats."""
    with path.open("r", encoding="utf-8", errors="replace") as f:
        header_line = f.readline()
        if not header_line:
            raise ValueError(f"{path.name}: empty file")
        tokens = header_line.strip().lower().split()
        expected = ["%%matrixmarket", "matrix", "coordinate", "real", "symmetric"]
        if tokens[:5] != expected:
            raise ValueError(
                f"{path.name}: invalid header {header_line.strip()!r}; "
                "required '%%MatrixMarket matrix coordinate real symmetric'"
            )

        dim_line = ""
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            dim_line = stripped
            break

        if not dim_line:
            raise ValueError(f"{path.name}: missing dimension header")

        dim_parts = dim_line.split()
        if len(dim_parts) < 3:
            raise ValueError(f"{path.name}: malformed dimension line {dim_line!r}")

        nrows, ncols, nnz_stored = int(dim_parts[0]), int(dim_parts[1]), int(dim_parts[2])
        if nrows != ncols or nrows <= 0:
            raise ValueError(f"{path.name}: non-square or empty dimensions {nrows}x{ncols}")
        if nnz_stored <= 0:
            raise ValueError(f"{path.name}: non-positive nnz_stored={nnz_stored}")

        diag_pos = 0
        diag_neg = 0
        diag_explicit_zero = 0
        off_diag = 0
        entries_seen = 0

        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            parts = stripped.split()
            if len(parts) < 3:
                raise ValueError(f"{path.name}: malformed entry {stripped!r}")
            r = int(parts[0])
            c = int(parts[1])
            v = float(parts[2])
            if not (1 <= r <= nrows and 1 <= c <= ncols):
                raise ValueError(f"{path.name}: out-of-range index ({r}, {c}) for n={nrows}")
            if not math.isfinite(v):
                raise ValueError(f"{path.name}: non-finite value {v} at ({r}, {c})")
            entries_seen += 1
            if r == c:
                if v > 0.0:
                    diag_pos += 1
                elif v < 0.0:
                    diag_neg += 1
                else:
                    diag_explicit_zero += 1
            else:
                off_diag += 1

        if entries_seen != nnz_stored:
            raise ValueError(
                f"{path.name}: header nnz_stored={nnz_stored} != actual entries={entries_seen}"
            )

        diag_present = diag_pos + diag_neg + diag_explicit_zero
        diag_zero_total = (nrows - diag_present) + diag_explicit_zero
        nnz_full = diag_present + 2 * off_diag

        return {
            "n": nrows,
            "nnz": nnz_full,
            "nnz_stored": nnz_stored,
            "format": "coordinate real symmetric",
            "diag_positive": diag_pos,
            "diag_negative": diag_neg,
            "diag_zero": diag_zero_total,
        }


def download_and_extract(spec: MatrixSpec, out_dir: Path, timeout: int = 120) -> tuple[Path, str]:
    """Download tarball from SuiteSparse mirrors, extract primary .mtx, delete tarball."""
    dest_path = out_dir / f"{spec.name}.mtx"
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"ss_{spec.name}_", dir=str(out_dir)))
    tar_path = tmp_dir / f"{spec.name}.tar.gz"
    last_err: Exception | None = None
    used_url = ""

    try:
        for template in MIRRORS:
            url = template.format(group=spec.group, name=spec.name)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "native-hsl-suitesparse-fetch/1.0"},
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp, tar_path.open("wb") as out:
                    shutil.copyfileobj(resp, out, length=1 << 20)
                used_url = url
                break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if tar_path.exists():
                    tar_path.unlink()
        else:
            raise RuntimeError(f"All mirrors failed for {spec.suite_id}: {last_err}")

        primary_candidates = (f"{spec.name}/{spec.name}.mtx", f"{spec.name}.mtx")
        extracted_tmp = tmp_dir / f"{spec.name}.mtx"

        with tarfile.open(tar_path, "r:gz") as tf:
            members = tf.getmembers()
            chosen = None
            for cand in primary_candidates:
                for m in members:
                    if m.isfile() and m.name.lstrip("./") == cand:
                        chosen = m
                        break
                if chosen is not None:
                    break
            if chosen is None:
                # Fallback: pick shortest .mtx path that isn't an auxiliary vector/coord file
                mtx_members = [
                    m for m in members
                    if m.isfile() and m.name.lower().endswith(".mtx")
                    and not m.name.lower().endswith(("_b.mtx", "_x.mtx", "_coord.mtx", "_aux.mtx"))
                ]
                if not mtx_members:
                    raise RuntimeError(f"No primary .mtx found inside {spec.suite_id} tarball")
                mtx_members.sort(key=lambda m: len(m.name))
                chosen = mtx_members[0]

            src = tf.extractfile(chosen)
            if src is None:
                raise RuntimeError(f"Could not extract {chosen.name} from {spec.suite_id}")
            with src, extracted_tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)

        # Delete tarball immediately before validation to minimize peak disk usage
        if tar_path.exists():
            tar_path.unlink()

        # Atomically move into final location only after header+body validation passes
        _ = inspect_and_validate_mtx(extracted_tmp)
        os.replace(extracted_tmp, dest_path)
        return dest_path, used_url
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def process_one(
    spec: MatrixSpec,
    out_dir: Path,
    force: bool,
) -> dict[str, Any]:
    dest_path = out_dir / f"{spec.name}.mtx"
    used_url = MIRRORS[0].format(group=spec.group, name=spec.name)

    if dest_path.exists() and not force:
        try:
            stats = inspect_and_validate_mtx(dest_path)
            action = "cached"
        except Exception:
            dest_path.unlink(missing_ok=True)
            dest_path, used_url = download_and_extract(spec, out_dir)
            stats = inspect_and_validate_mtx(dest_path)
            action = "redownloaded"
    else:
        dest_path, used_url = download_and_extract(spec, out_dir)
        stats = inspect_and_validate_mtx(dest_path)
        action = "downloaded"

    size_bytes = dest_path.stat().st_size
    digest = sha256_file(dest_path)

    # Infer empirical definiteness hint from diagonal entries
    has_indef_diag = stats["diag_negative"] > 0 or stats["diag_zero"] > 0
    return {
        "name": spec.name,
        "group": spec.group,
        "id": spec.suite_id,
        "domain": spec.domain,
        "kind": spec.kind,
        "description": spec.description,
        "size_tier": size_tier(stats["n"]),
        "n": stats["n"],
        "nnz": stats["nnz"],
        "nnz_stored": stats["nnz_stored"],
        "format": stats["format"],
        "diag_positive": stats["diag_positive"],
        "diag_negative": stats["diag_negative"],
        "diag_zero": stats["diag_zero"],
        "provably_indefinite_by_diag": has_indef_diag,
        "file": f"matrices/{spec.name}.mtx",
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "sha256": digest,
        "source_url": used_url,
        "_action": action,
    }


def verify_manifest(manifest_path: Path, benches_dir: Path) -> int:
    if not manifest_path.exists():
        print(f"ERROR: manifest not found at {manifest_path}", file=sys.stderr)
        return 1
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures = 0
    total_bytes = 0
    for entry in data.get("matrices", []):
        p = benches_dir / entry["file"]
        if not p.exists():
            print(f"FAIL {entry['id']}: missing file {p}", file=sys.stderr)
            failures += 1
            continue
        actual_sha = sha256_file(p)
        if actual_sha != entry["sha256"]:
            print(f"FAIL {entry['id']}: sha256 mismatch", file=sys.stderr)
            failures += 1
            continue
        try:
            stats = inspect_and_validate_mtx(p)
        except Exception as exc:
            print(f"FAIL {entry['id']}: {exc}", file=sys.stderr)
            failures += 1
            continue
        if stats["n"] != entry["n"] or stats["nnz"] != entry["nnz"]:
            print(f"FAIL {entry['id']}: dims/nnz mismatch", file=sys.stderr)
            failures += 1
            continue
        total_bytes += p.stat().st_size
        print(f"OK   {entry['id']:28s} n={entry['n']:7d} nnz={entry['nnz']:9d} {entry['size_mb']:6.2f} MB")

    print(
        f"\nVerified {len(data.get('matrices', [])) - failures}/{len(data.get('matrices', []))} "
        f"matrices ({total_bytes / (1024 * 1024):.2f} MB total)."
    )
    return 0 if failures == 0 else 1


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Fetch and verify curated SuiteSparse real symmetric benchmarks."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir / "matrices",
        help="Directory for extracted .mtx files (default: benches/matrices)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=script_dir / "manifest.json",
        help="Path to write manifest.json (default: benches/manifest.json)",
    )
    parser.add_argument(
        "--max-mb",
        type=float,
        default=350.0,
        help="Maximum total extracted corpus size in MiB (default: 350.0)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent download workers (default: 4)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if valid .mtx already exists",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing files against manifest.json",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Optional comma-separated matrix names to fetch",
    )
    args = parser.parse_args()

    if args.verify_only:
        return verify_manifest(args.manifest, args.manifest.parent)

    out_dir: Path = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = list(CORPUS)
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        selected = [s for s in CORPUS if s.name in wanted or s.suite_id in wanted]
        if not selected:
            print(f"ERROR: no matrices matched --only={args.only!r}", file=sys.stderr)
            return 1

    print(f"Fetching {len(selected)} curated SuiteSparse real symmetric matrices into {out_dir}")
    print(f"Disk budget: <= {args.max_mb:.1f} MiB (tarballs deleted immediately after extraction)\n")

    entries: list[dict[str, Any]] = []
    errors: list[tuple[str, str]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        future_map = {
            pool.submit(process_one, spec, out_dir, args.force): spec
            for spec in selected
        }
        for fut in concurrent.futures.as_completed(future_map):
            spec = future_map[fut]
            try:
                rec = fut.result()
                action = rec.pop("_action")
                entries.append(rec)
                print(
                    f"[{action:10s}] {rec['id']:28s} "
                    f"n={rec['n']:7d}  nnz={rec['nnz']:9d}  "
                    f"size={rec['size_mb']:6.2f} MiB  domain={rec['domain']}"
                )
            except Exception as exc:
                errors.append((spec.suite_id, str(exc)))
                print(f"[FAILED    ] {spec.suite_id:28s} -> {exc}", file=sys.stderr)

    # Remove stale .mtx files not in the full corpus when running a full sync
    if not args.only:
        expected_files = {f"{s.name}.mtx" for s in selected}
        for existing in out_dir.glob("*.mtx"):
            if existing.name not in expected_files:
                existing.unlink(missing_ok=True)

    # Sort deterministically by (n, name)
    entries.sort(key=lambda r: (r["n"], r["name"]))

    # Enforce strict disk budget (drop largest matrices first if somehow exceeded)
    max_bytes = int(args.max_mb * 1024 * 1024)
    total_bytes = sum(r["size_bytes"] for r in entries)
    if total_bytes > max_bytes:
        print(
            f"\nWARNING: total size {total_bytes / (1024 * 1024):.2f} MiB exceeds "
            f"{args.max_mb:.1f} MiB budget; trimming largest files...",
            file=sys.stderr,
        )
        by_size = sorted(entries, key=lambda r: r["size_bytes"], reverse=True)
        removed_ids: set[str] = set()
        for r in by_size:
            if total_bytes <= max_bytes:
                break
            p = out_dir / f"{r['name']}.mtx"
            p.unlink(missing_ok=True)
            total_bytes -= r["size_bytes"]
            removed_ids.add(r["id"])
            print(f"  removed {r['id']} ({r['size_mb']:.2f} MiB)", file=sys.stderr)
        entries = [r for r in entries if r["id"] not in removed_ids]

    total_bytes = sum(r["size_bytes"] for r in entries)
    manifest = {
        "schema_version": 1,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "SuiteSparse Matrix Collection",
        "max_budget_mb": args.max_mb,
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / (1024 * 1024), 3),
        "matrix_count": len(entries),
        "matrices": entries,
    }

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"\nDone: {len(entries)} valid real symmetric matrices "
        f"({manifest['total_size_mb']:.2f} MiB / {args.max_mb:.1f} MiB budget). "
        f"Manifest written to {args.manifest}"
    )
    if errors:
        print(f"Skipped/failed ({len(errors)}):", file=sys.stderr)
        for sid, msg in errors:
            print(f"  - {sid}: {msg}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

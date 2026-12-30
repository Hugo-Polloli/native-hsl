#!/usr/bin/env python3
"""Deterministic release packager and offline isolated-environment verifier for `native-hsl`.

Builds `<output-dir>/native-hsl-<version>.zip` (top-level prefix `native-hsl-<version>/`)
and `<output-dir>/SHA256SUMS` using only the Python 3 standard library.

Packaged contents:
- Root crate: `Cargo.toml`, `Cargo.lock`, `src/**`, `tests/**`, `examples/**`, `include/native_hsl.h`
- Alpha report and data: `docs/ALPHA.md`, `benches/paired*.py`, `benches/*_alpha.csv`
- CoinHSL ABI crate: `crates/native-hsl-coinhsl/Cargo.toml`, `Cargo.lock` (if present),
  `crates/native-hsl-coinhsl/src/**`
- Adapters & bindings: `adapters/**`, `python/**`
- Docs, licensing, packaging & CI: `LICENSE`, `THIRD_PARTY_NOTICES.md`, `README.md`, `CHANGELOG.md`,
  `scripts/build_release_zip.py`, `.github/workflows/ci.yml`
- Paper, showcase, quickstart sample & sealed benchmark artifacts: `paper/main.tex`,
  `paper/references.bib`, `paper/main.pdf`, `docs/SHOWCASE_v1.0.html`,
  `benches/sample_kkt_6x6.mtx`, `benches/manifest_150.json`,
  `benches/results_suitesparse_v20.csv`, `benches/results_150_v20.csv`,
  `benches/results_ipm_50iter_v20.csv`, `benches/results_fp32_v2.csv`,
  `benches/results_mkl_pardiso_24.csv`, `benches/results_mkl_pardiso_24_kkt.csv`,
  `benches/results_mkl_pardiso_156.csv`, `benches/mkl_pardiso_baseline.py`,
  `benches/bench_ipm_50iter.py`, `benches/bench_fp32_v2.py`
- Internal `SHA256SUMS` manifest covering every packaged file

Strictly excludes `target/`, `crates/*/target/`, `.git/`, `benches/matrices*/`,
`experiments/`, `__pycache__/`, and build/LaTeX/matrix binaries and intermediates
(`*.exe`, `*.dll`, `*.pdb`, `*.aux`, `*.log`, `*.out`, `*.bbl`, `*.blg`, `*.mtx`
except `benches/sample_kkt_6x6.mtx`, `*.tar.gz`, etc.).

By default, performs an offline isolated-environment verification:
1. Checks `<output-dir>/SHA256SUMS` against the zip file.
2. Extracts the zip into a fresh temporary directory.
3. Verifies every extracted file against internal `SHA256SUMS` and exclusion rules.
4. Audits root and `native-hsl-coinhsl` manifests for zero third-party crate dependencies.
5. Sets `CARGO_HOME` to a completely empty temp directory (`CARGO_NET_OFFLINE=true`) and runs:
   - `cargo test --release --offline`
   - `cargo test --release --offline --manifest-path crates/native-hsl-coinhsl/Cargo.toml`
   requiring zero failures and zero compiler warnings.
6. Cleans up all temporary directories.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

FIXED_ZIP_DATE_TIME = (2026, 12, 26, 0, 0, 0)

SKIP_DIR_NAMES = {
    ".git",
    "target",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    "node_modules",
    "experiments",
}

FORBIDDEN_SUFFIXES = (
    ".exe",
    ".dll",
    ".pdb",
    ".so",
    ".dylib",
    ".lib",
    ".exp",
    ".o",
    ".obj",
    ".pyc",
    ".pyo",
    ".aux",
    ".log",
    ".out",
    ".bbl",
    ".blg",
    ".mtx",
    ".tar.gz",
    ".swp",
    ".swo",
    ".tmp",
    ".bak",
)

ALLOWED_EXACT_FILES = {
    "benches/sample_kkt_6x6.mtx",
}

EXECUTABLE_SUFFIXES = {".sh", ".py"}

REQUIRED_EXACT_FILES = [
    ".gitattributes",
    ".gitignore",
    "Cargo.toml",
    "Cargo.lock",
    "include/native_hsl.h",
    "crates/native-hsl-coinhsl/Cargo.toml",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "README.md",
    "CHANGELOG.md",
    "scripts/build_release_zip.py",
    ".github/workflows/ci.yml",
    "paper/main.tex",
    "paper/references.bib",
    "paper/main.pdf",
    "docs/SHOWCASE_v1.0.html",
    "docs/ALPHA.md",
    "benches/sample_kkt_6x6.mtx",
    "benches/manifest_150.json",
    "benches/results_suitesparse_v20.csv",
    "benches/results_150_v20.csv",
    "benches/results_ipm_50iter_v20.csv",
    "benches/results_fp32_v2.csv",
    "benches/results_mkl_pardiso_24.csv",
    "benches/results_mkl_pardiso_24_kkt.csv",
    "benches/results_mkl_pardiso_156.csv",
    "benches/mkl_pardiso_baseline.py",
    "benches/bench_ipm_50iter.py",
    "benches/bench_fp32_v2.py",
    "benches/README.md",
    "benches/paired.py",
    "benches/paired_ipopt.py",
    "benches/paired_examples.py",
    "benches/summarize_alpha.py",
    "benches/paired_24_alpha.csv",
    "benches/paired_refactor_alpha.csv",
    "benches/selected_inverse_alpha.csv",
    "benches/selected_checks_alpha.csv",
    "benches/rank_checks_alpha.csv",
    "benches/flagship_checks_alpha.csv",
    "benches/scaling_checks_alpha.csv",
    "benches/check_selected.py",
    "benches/check_rank.py",
    "benches/check_kkt.py",
    "benches/check_rank.rs",
    "benches/check_scaling.rs",
    "benches/manifest.json",
    "benches/verify_and_bench.py",
    "benches/hsl_baseline.py",
    "benches/julia_baselines.jl",
    "benches/suitesparse_fetch.py",
    "benches/run_v11_benchmarks.py",
    "benches/results_suitesparse_v10.csv",
    "benches/results_150_v10.csv",
    "benches/faer_bench/Cargo.toml",
    "benches/faer_bench/Cargo.lock",
    "benches/faer_bench/src/main.rs",
]

OPTIONAL_EXACT_FILES = [
    "crates/native-hsl-coinhsl/Cargo.lock",
]

REQUIRED_TREES = [
    "src",
    "tests",
    "examples",
    "crates/native-hsl-coinhsl/src",
    "adapters",
    "python",
    "benches/corpus_150",
    "benches/intel_xeon_8581c",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_repo_root(start: Path) -> Path:
    cur = start.resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "Cargo.toml").is_file() and (candidate / "src" / "lib.rs").is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate native-hsl repo root (Cargo.toml + src/lib.rs) upward from {start}"
    )


def is_forbidden_relpath(rel_posix: str) -> Optional[str]:
    """Return a reason string if `rel_posix` violates any exclusion rule, else None."""
    if rel_posix in ALLOWED_EXACT_FILES:
        return None
    parts = rel_posix.split("/")
    for part in parts[:-1]:
        if part in SKIP_DIR_NAMES:
            return f"forbidden directory component '{part}'"
    if len(parts) >= 2 and parts[0] == "benches" and parts[1].startswith("matrices"):
        return f"forbidden matrices directory '{parts[1]}'"
    lower = rel_posix.lower()
    for suf in FORBIDDEN_SUFFIXES:
        if lower.endswith(suf):
            return f"forbidden file suffix '{suf}'"
    return None


def audit_zero_external_dependencies(
    cargo_toml_text: str,
    allowed_path_deps: Optional[set[str]] = None,
    label: str = "Cargo.toml",
) -> None:
    """Ensure Cargo.toml declares zero third-party crates."""
    allowed = allowed_path_deps or set()
    in_deps = False
    for raw_line in cargo_toml_text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            in_deps = (
                line in {"[dependencies]", "[dev-dependencies]", "[build-dependencies]"}
                or (line.startswith("[target.") and "dependencies]" in line)
            )
            continue
        if in_deps and "=" in line:
            dep_name, dep_val = [p.strip() for p in line.split("=", 1)]
            if dep_name in allowed and "path" in dep_val and "version" not in dep_val:
                continue
            raise ValueError(
                f"Zero-dependency policy violated in {label}: {raw_line.strip()}"
            )


def collect_tree(repo_root: Path, subdir: str) -> List[Tuple[str, bytes]]:
    base = repo_root / subdir
    if not base.is_dir():
        raise FileNotFoundError(f"Required directory missing: {base}")
    collected: List[Tuple[str, bytes]] = []
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIR_NAMES)
        for fname in sorted(files):
            fpath = Path(root) / fname
            rel = fpath.relative_to(repo_root).as_posix()
            if is_forbidden_relpath(rel) is not None:
                continue
            collected.append((rel, fpath.read_bytes()))
    if not collected:
        raise RuntimeError(f"Required directory '{subdir}' yielded zero files")
    return collected


def build_package_manifest(repo_root: Path) -> Dict[str, bytes]:
    """Collect all release archive entries as `{relative_posix_path: raw_bytes}`."""
    entries: Dict[str, bytes] = {}

    for rel in REQUIRED_EXACT_FILES:
        src = repo_root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Required release file missing: {src}")
        entries[rel] = src.read_bytes()

    for rel in OPTIONAL_EXACT_FILES:
        src = repo_root / rel
        if src.is_file():
            entries[rel] = src.read_bytes()

    for subdir in REQUIRED_TREES:
        for rel, data in collect_tree(repo_root, subdir):
            entries[rel] = data

    # Audit zero external dependencies in both manifests
    audit_zero_external_dependencies(
        entries["Cargo.toml"].decode("utf-8"),
        allowed_path_deps=set(),
        label="Cargo.toml",
    )
    audit_zero_external_dependencies(
        entries["crates/native-hsl-coinhsl/Cargo.toml"].decode("utf-8"),
        allowed_path_deps={"native-hsl"},
        label="crates/native-hsl-coinhsl/Cargo.toml",
    )

    # Verify exclusion guard on every collected entry
    for rel in sorted(entries.keys()):
        reason = is_forbidden_relpath(rel)
        if reason is not None:
            raise RuntimeError(f"Exclusion rule violated for '{rel}': {reason}")

    # Internal SHA256SUMS manifest covering every packaged file
    checksum_lines = [
        f"{sha256_bytes(entries[rel])}  {rel}"
        for rel in sorted(entries.keys())
    ]
    entries["SHA256SUMS"] = ("\n".join(checksum_lines) + "\n").encode("utf-8")

    return entries


def write_deterministic_zip(
    zip_path: Path,
    top_prefix: str,
    entries: Dict[str, bytes],
) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zf:
        for rel in sorted(entries.keys()):
            arcname = f"{top_prefix}/{rel}"
            zi = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_DATE_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 3  # Unix permissions metadata
            mode = 0o755 if Path(rel).suffix.lower() in EXECUTABLE_SUFFIXES else 0o644
            zi.external_attr = (0o100000 | mode) << 16
            zf.writestr(zi, entries[rel])


def verify_checksums_file(root_dir: Path, sums_path: Path) -> int:
    expected: Dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS line: {line!r}")
        digest, rel = parts
        expected[rel] = digest

    actual_files = set()
    for cur_root, _, files in os.walk(root_dir):
        for fname in files:
            fpath = Path(cur_root) / fname
            rel = fpath.relative_to(root_dir).as_posix()
            if rel == "SHA256SUMS":
                continue
            actual_files.add(rel)

    missing = sorted(set(expected.keys()) - actual_files)
    extra = sorted(actual_files - set(expected.keys()))
    if missing or extra:
        raise RuntimeError(f"Checksum manifest mismatch: missing={missing}, extra={extra}")

    for rel, expected_hex in sorted(expected.items()):
        actual_hex = sha256_file(root_dir / rel)
        if actual_hex != expected_hex:
            raise RuntimeError(
                f"SHA-256 mismatch for {rel}: expected {expected_hex}, got {actual_hex}"
            )
    return len(expected)


def run_cargo_offline_suite(
    cargo_exe: str,
    cwd: Path,
    env: Dict[str, str],
    extra_args: List[str],
    label: str,
) -> dict:
    cmd = [cargo_exe, "test", "--release", "--offline", *extra_args]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Offline `{label}` failed (exit {proc.returncode}):\n{proc.stdout}"
        )

    warnings = [
        line for line in proc.stdout.splitlines()
        if re.match(r"^\s*warning(\[.*\])?:", line)
    ]
    if warnings:
        raise RuntimeError(
            f"Compiler warnings detected during offline `{label}`:\n"
            + "\n".join(warnings)
        )

    suite_counts: List[int] = []
    passed_total = 0
    failed_total = 0
    for m in re.finditer(
        r"test result:\s+ok\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;", proc.stdout
    ):
        p = int(m.group(1))
        f = int(m.group(2))
        passed_total += p
        failed_total += f
        if p > 0 or f > 0:
            suite_counts.append(p)

    if failed_total != 0 or passed_total == 0:
        raise RuntimeError(
            f"Unexpected cargo test summary for `{label}` "
            f"(passed={passed_total}, failed={failed_total}):\n{proc.stdout}"
        )

    return {
        "passed": passed_total,
        "failed": failed_total,
        "warnings": len(warnings),
        "suites": suite_counts,
        "elapsed_s": elapsed_s,
    }


def verify_release_offline(
    zip_path: Path,
    external_sums_path: Path,
    top_prefix: str,
    keep_temp: bool = False,
) -> dict:
    """Extract archive into clean temp dir, verify checksums, run offline cargo tests."""
    # 1. Verify external zip checksum
    ext_line = external_sums_path.read_text(encoding="utf-8").strip().splitlines()[0]
    ext_digest, ext_name = ext_line.split("  ", 1)
    if ext_name != zip_path.name:
        raise RuntimeError(
            f"External SHA256SUMS filename {ext_name!r} != {zip_path.name!r}"
        )
    actual_zip_digest = sha256_file(zip_path)
    if actual_zip_digest != ext_digest:
        raise RuntimeError(
            f"External zip SHA-256 mismatch: expected {ext_digest}, got {actual_zip_digest}"
        )

    # 2. Verify archive member paths against prefix and exclusion rules
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        names = zf.namelist()
        prefix_slash = f"{top_prefix}/"
        for name in names:
            if not name.startswith(prefix_slash):
                raise RuntimeError(f"Zip entry outside {prefix_slash}: {name}")
            rel = name[len(prefix_slash):]
            reason = is_forbidden_relpath(rel)
            if reason is not None:
                raise RuntimeError(f"Zip entry violates exclusion ({reason}): {name}")

    cargo_exe = shutil.which("cargo")
    if cargo_exe is None:
        raise RuntimeError("`cargo` not found on PATH for offline release verification")

    tmp_obj = tempfile.TemporaryDirectory(prefix="native_hsl_verify_")
    tmp_dir = Path(tmp_obj.name)
    try:
        extract_dir = tmp_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, mode="r") as zf:
            zf.extractall(extract_dir)

        pkg_root = extract_dir / top_prefix
        if not pkg_root.is_dir():
            raise RuntimeError(f"Expected top-level directory {top_prefix}/ inside zip")

        # 3. Verify internal SHA256SUMS
        verified_count = verify_checksums_file(pkg_root, pkg_root / "SHA256SUMS")

        # 4. Verify license, notices, and zero external dependencies
        lic_text = (pkg_root / "LICENSE").read_text(encoding="utf-8")
        if "PolyForm Noncommercial License 1.0.0" not in lic_text:
            raise RuntimeError(
                "Packaged LICENSE does not contain PolyForm Noncommercial License 1.0.0"
            )
        if not (pkg_root / "THIRD_PARTY_NOTICES.md").is_file():
            raise RuntimeError("Packaged THIRD_PARTY_NOTICES.md missing")
        audit_zero_external_dependencies(
            (pkg_root / "Cargo.toml").read_text(encoding="utf-8"),
            allowed_path_deps=set(),
            label="Cargo.toml",
        )
        audit_zero_external_dependencies(
            (pkg_root / "crates" / "native-hsl-coinhsl" / "Cargo.toml").read_text(
                encoding="utf-8"
            ),
            allowed_path_deps={"native-hsl"},
            label="crates/native-hsl-coinhsl/Cargo.toml",
        )

        # 5. Run offline test suites with an isolated empty CARGO_HOME
        isolated_cargo_home = tmp_dir / "empty_cargo_home"
        isolated_cargo_home.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        if "RUSTUP_HOME" not in env:
            default_rustup = Path.home() / ".rustup"
            if default_rustup.is_dir():
                env["RUSTUP_HOME"] = str(default_rustup)
        env["CARGO_HOME"] = str(isolated_cargo_home)
        env["CARGO_NET_OFFLINE"] = "true"
        env["CARGO_TERM_COLOR"] = "never"
        # A caller's persistent target directory must not mask a missing source file.
        env["CARGO_TARGET_DIR"] = str(tmp_dir / "target")

        root_res = run_cargo_offline_suite(
            cargo_exe=cargo_exe,
            cwd=pkg_root,
            env=env,
            extra_args=[],
            label="cargo test --release --offline (root)",
        )
        coinhsl_res = run_cargo_offline_suite(
            cargo_exe=cargo_exe,
            cwd=pkg_root,
            env=env,
            extra_args=["--manifest-path", "crates/native-hsl-coinhsl/Cargo.toml"],
            label="cargo test --release --offline (native-hsl-coinhsl)",
        )

        return {
            "zip_sha256": actual_zip_digest,
            "verified_files": verified_count,
            "root": root_res,
            "coinhsl": coinhsl_res,
            "temp_dir": str(tmp_dir) if keep_temp else None,
        }
    finally:
        if keep_temp:
            tmp_obj._finalizer.detach()  # type: ignore[attr-defined]
        else:
            tmp_obj.cleanup()


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package native-hsl release zip, generate SHA256SUMS, and verify offline."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Path to native-hsl repository root (auto-detected if omitted).",
    )
    parser.add_argument(
        "--version",
        help="Release version string (defaults to the root Cargo.toml version).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for native-hsl-<version>.zip and SHA256SUMS (default: <repo-root>/dist).",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip offline clean-temp-dir extraction and cargo test verification.",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep the temporary verification directory after completion.",
    )
    return parser.parse_args(argv)


def main(argv: List[str]) -> int:
    args = parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    repo_root = args.repo_root.resolve() if args.repo_root else detect_repo_root(script_dir)
    out_dir = args.output_dir.resolve() if args.output_dir else (repo_root / "dist")

    if args.version is None:
        manifest = (repo_root / "Cargo.toml").read_text(encoding="utf-8")
        version = re.search(r'^version\s*=\s*"([^"]+)"', manifest, re.MULTILINE)
        if not version:
            raise ValueError("Missing version in Cargo.toml")
        args.version = version.group(1)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.+-]*", args.version):
        raise ValueError(f"Invalid release version {args.version!r}")
    top_prefix = f"native-hsl-{args.version}"
    zip_path = out_dir / f"{top_prefix}.zip"
    external_sums_path = out_dir / "SHA256SUMS"

    entries = build_package_manifest(repo_root=repo_root)
    write_deterministic_zip(zip_path, top_prefix, entries)

    zip_digest = sha256_file(zip_path)
    external_sums_path.write_bytes(f"{zip_digest}  {zip_path.name}\n".encode("utf-8"))

    print(f"Packaged: {zip_path} ({zip_path.stat().st_size} bytes, {len(entries)} entries)")
    print(f"SHA256SUMS: {external_sums_path}")
    print(f"  {zip_digest}  {zip_path.name}")

    if not args.skip_verify:
        print("Running offline isolated-environment verification (empty CARGO_HOME)...")
        info = verify_release_offline(
            zip_path=zip_path,
            external_sums_path=external_sums_path,
            top_prefix=top_prefix,
            keep_temp=args.keep_temp,
        )
        root_r = info["root"]
        coin_r = info["coinhsl"]
        print(
            f"VERIFIED: {info['verified_files']} files matched internal SHA256SUMS; "
            f"root={root_r['passed']} passed (suites={root_r['suites']}, 0 failed, 0 warnings, {root_r['elapsed_s']:.2f}s); "
            f"coinhsl={coin_r['passed']} passed (0 failed, 0 warnings, {coin_r['elapsed_s']:.2f}s)."
        )
        if info["temp_dir"]:
            print(f"Temp directory retained at: {info['temp_dir']}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

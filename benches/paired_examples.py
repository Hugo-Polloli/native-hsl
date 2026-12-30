"""Run identical KKT drivers against two rlibs and check the new inverse APIs."""

import argparse
import csv
import io
import subprocess
import sys
import tempfile
from pathlib import Path

from paired import digest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def compile_driver(source, lib, target):
    binary = target.with_suffix(".exe" if sys.platform == "win32" else "")
    if lib.suffix != ".rlib" or not lib.is_file():
        raise ValueError(f"{lib}: expected a release Rust .rlib built with the same rustc")
    subprocess.run(
        [
            "rustc",
            "--edition",
            "2024",
            "-D",
            "warnings",
            "-C",
            "opt-level=3",
            "-C",
            "codegen-units=1",
            "-C",
            "lto=thin",
            source,
            "--extern",
            f"native_hsl={lib.resolve()}",
            "-o",
            binary,
        ],
        check=True,
    )
    return binary


def run(binary, *args):
    output = subprocess.run(
        [binary, *map(str, args)], check=True, stdout=subprocess.PIPE, text=True, timeout=600
    ).stdout
    return list(csv.DictReader(io.StringIO(output)))


def write(path, records):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("directory", type=Path, help="directory for the three output CSV files")
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        libs = {"before": args.before, "after": args.after}
        hashes = {k: digest(lib) for k, lib in libs.items()}
        drivers = {
            k: compile_driver(EXAMPLES / "refactor_kkt.rs", lib, target / k)
            for k, lib in libs.items()
        }
        inverse = compile_driver(EXAMPLES / "selected_inverse.rs", args.after, target / "inverse")

        records = []
        for rep in range(1, 6):
            order = tuple(libs) if rep % 2 else tuple(reversed(libs))
            for key in order:
                rows = run(drivers[key], 1, 50, 16, 32, 64)
                if len(rows) != 9 or not all(
                    0 <= float(r["backward_error"]) <= 1e-10 for r in rows
                ):
                    raise ValueError(f"invalid KKT results for {key} {rep}")
                records.extend(
                    dict(build=key, rep=rep, library_sha256=hashes[key], **r) for r in rows
                )
                print("refactors", rep, key, flush=True)
        write(args.directory / "paired_refactor_alpha.csv", records)

        records = []
        for threads in (1, 2):
            rows = run(inverse, threads, 5, 16, 32, 48)
            if len(rows) != 3 or not all(
                0 <= float(r[k]) < 1e-12
                for r in rows
                for k in ("diag_l2", "entry_max", "az_diag_max")
            ):
                raise ValueError(f"invalid inverse results with {threads} threads")
            records.extend(dict(library_sha256=hashes["after"], **r) for r in rows)
            print("inverse", threads, flush=True)
        write(args.directory / "selected_inverse_alpha.csv", records)

        records = []
        for key, lib in libs.items():
            source = Path(__file__).with_name("check_scaling.rs")
            driver = compile_driver(source, lib, target / f"scaling_{key}")
            rows = run(driver)
            hits = sum(int(r["ok"]) for r in rows)
            print("scaling", key, hits, "of 27900", flush=True)
            if len(rows) != 6 or (key == "after" and hits != 27900):
                raise ValueError(f"invalid scaling results for {key}")
            records.extend(dict(build=key, library_sha256=hashes[key], **r) for r in rows)
        write(args.directory / "scaling_checks_alpha.csv", records)


if __name__ == "__main__":
    main()

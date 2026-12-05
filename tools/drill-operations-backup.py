"""Back up and restore operations.sqlite, then verify every operational row exactly."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from paper_lens.operational_gates import run_restore_drill, write_receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--backup", required=True, type=Path)
    parser.add_argument("--restored", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing backup and isolated restore-drill files",
    )
    options = parser.parse_args()
    protected = {
        options.database.resolve(),
        options.backup.resolve(),
        options.restored.resolve(),
    }
    if options.output.resolve() in protected:
        parser.error("--output must be distinct from --database, --backup, and --restored")
    if options.output.exists() and not options.overwrite:
        parser.error("Receipt already exists; pass --overwrite to replace it")
    receipt = run_restore_drill(
        options.database,
        options.backup,
        options.restored,
        overwrite=options.overwrite,
    )
    write_receipt(options.output, receipt)
    print(json.dumps({"status": receipt["status"], "artifact": str(options.output)}))
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

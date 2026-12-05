"""Back up and restore operations.sqlite, then verify every operational row exactly."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from paper_lens.operational_gates import (
    SourceControlError,
    operational_gate_provenance,
    run_restore_drill,
    write_receipt,
)

ROOT = Path(__file__).resolve().parents[1]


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
    parser.add_argument(
        "--allow-dirty-non-release",
        action="store_true",
        help="Allow a dirty tree and mark the receipt ineligible for release",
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
    try:
        provenance = operational_gate_provenance(
            ROOT,
            "drill-operations-backup",
            allow_dirty_non_release=options.allow_dirty_non_release,
        )
    except SourceControlError as error:
        parser.error(str(error))
    receipt = run_restore_drill(
        options.database,
        options.backup,
        options.restored,
        overwrite=options.overwrite,
    )
    receipt.update(provenance)
    write_receipt(options.output, receipt)
    print(json.dumps({"status": receipt["status"], "artifact": str(options.output)}))
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Install and exercise pinned English OCR data locally, without installing Tesseract.

Usage: .venv\\Scripts\\python.exe tools\\setup-ocr.py
Then set PAPER_LENS_TESSDATA in the invoking process, not the machine environment.
Official data/license: https://github.com/tesseract-ocr/tessdata_fast
Official guidance: https://tesseract-ocr.github.io/tessdoc/Data-Files.html
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from paper_lens.extraction import OCR_ASSETS, OCR_REPOSITORY, OCR_REVISION, ocr_capability


def _validate(data: bytes, expected: dict[str, Any], name: str) -> None:
    if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError(f"OCR artifact checksum mismatch: {name}; refusing to use or overwrite it")


def setup(tessdata: Path, *, download: bool = True) -> dict[str, Any]:
    """Validate cached artifacts or download exact official bytes; never overwrite files."""
    tessdata = tessdata.resolve()
    tessdata.mkdir(parents=True, exist_ok=True)
    for name, expected in OCR_ASSETS.items():
        target = tessdata / name
        if target.exists():
            _validate(target.read_bytes(), expected, name)
            continue
        if not download:
            raise FileNotFoundError(
                f"Missing pinned OCR artifact: {target}; rerun without --verify-only"
            )
        url = f"https://raw.githubusercontent.com/{OCR_REPOSITORY}/{OCR_REVISION}/{name}"
        with urlopen(url, timeout=60) as response:
            data = response.read(expected["bytes"] + 1)
        _validate(data, expected, name)
        try:
            stream = target.open("xb")
        except FileExistsError:
            _validate(target.read_bytes(), expected, name)
            continue
        try:
            with stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    manifest = {
        "repository": OCR_REPOSITORY,
        "revision": OCR_REVISION,
        "license": "Apache-2.0",
        "artifacts": OCR_ASSETS,
    }
    manifest_path = tessdata / "ocr-model.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(
                "Existing OCR manifest differs from the pinned definition; not overwritten"
            )
    else:
        with manifest_path.open("x", encoding="utf-8") as manifest_stream:
            json.dump(manifest, manifest_stream, indent=2, sort_keys=True)
            manifest_stream.write("\n")
    return manifest


def smoke_test(tessdata: Path) -> dict[str, Any]:
    """Perform real OCR on a generated raster-only PDF; no document files are written."""
    import pymupdf

    expected = [
        "Controlled scientific OCR validation.",
        "Retrieval precision is 92 percent.",
        "Table results remain attributed to page 1.",
        "No hidden abstract fallback is permitted.",
    ]
    with pymupdf.open() as source:
        page = source.new_page()
        page.insert_textbox(pymupdf.Rect(60, 80, 540, 700), "\n".join(expected), fontsize=18)
        image = page.get_pixmap(dpi=200).tobytes("png")
        with pymupdf.open() as scanned:
            page = scanned.new_page()
            page.insert_image(page.rect, stream=image)
            if page.get_text().strip():
                raise RuntimeError("OCR test input unexpectedly contains native text")
            textpage = page.get_textpage_ocr(
                language="eng", dpi=300, full=True, tessdata=str(tessdata.resolve())
            )
            text = page.get_text(textpage=textpage).strip()
    if any(line not in text for line in expected):
        raise RuntimeError(f"OCR smoke test did not recover expected text: {text!r}")
    return {"passed": True, "native_text_empty": True, "recognized_text": text}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tessdata", type=Path, default=Path("runtime") / "ocr" / "tessdata")
    parser.add_argument("--verify-only", action="store_true", help="Never access the network")
    args = parser.parse_args()
    manifest = setup(args.tessdata, download=not args.verify_only)
    check = smoke_test(args.tessdata)
    print(
        json.dumps(
            {
                **manifest,
                "capability": ocr_capability(args.tessdata),
                "ocr_smoke_test": check,
                "powershell_process_env": f"$env:PAPER_LENS_TESSDATA='{args.tessdata.resolve()}'",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

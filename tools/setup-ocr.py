"""Install and exercise pinned English OCR data in the project runtime directory.

Usage: uv run --no-sync python tools/setup-ocr.py
Then set PAPER_LENS_TESSDATA in the invoking process, not the machine environment.
Official data/license: https://github.com/tesseract-ocr/tessdata_fast
Official guidance: https://tesseract-ocr.github.io/tessdoc/Data-Files.html
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from paper_lens.extraction import OCR_ASSETS, OCR_REPOSITORY, OCR_REVISION, ocr_capability


def _asset_definitions() -> dict[str, dict[str, Any]]:
    if not OCR_ASSETS:
        raise ValueError("No pinned OCR artifacts are configured")
    for name, expected in OCR_ASSETS.items():
        if (
            not name
            or Path(name).name != name
            or "/" in name
            or "\\" in name
            or not isinstance(expected, dict)
        ):
            raise ValueError(f"Invalid pinned OCR artifact definition: {name!r}")
        size = expected.get("bytes")
        checksum = expected.get("sha256")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError(f"Missing or invalid byte count for pinned OCR artifact: {name}")
        if not isinstance(checksum, str) or re.fullmatch(r"[0-9a-f]{64}", checksum) is None:
            raise ValueError(f"Missing or invalid SHA-256 for pinned OCR artifact: {name}")
    return OCR_ASSETS


def _validate(data: bytes, expected: dict[str, Any], name: str) -> None:
    if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError(f"OCR artifact checksum mismatch: {name}; refusing to use or overwrite it")


def _read_artifact(path: Path, expected: dict[str, Any], name: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"OCR artifact must be a regular file: {path}")
    data = path.read_bytes()
    _validate(data, expected, name)
    return data


def _manifest() -> dict[str, Any]:
    return {
        "repository": OCR_REPOSITORY,
        "revision": OCR_REVISION,
        "license": "Apache-2.0",
        "artifacts": _asset_definitions(),
    }


def _read_manifest(path: Path, expected: dict[str, Any]) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"OCR manifest must be a regular file: {path}")
    try:
        installed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid OCR manifest: {path}") from error
    if installed != expected:
        raise ValueError("Existing OCR manifest differs from the pinned definition")


def verify_installation(tessdata: Path) -> dict[str, Any]:
    """Verify every pinned artifact and the installation manifest without network access."""
    tessdata = Path(os.path.abspath(tessdata))
    if tessdata.is_symlink():
        raise ValueError(f"OCR data directory must not be a symbolic link: {tessdata}")
    if not tessdata.is_dir():
        raise FileNotFoundError(f"Pinned OCR data directory not found: {tessdata}")
    manifest = _manifest()
    for name, expected in manifest["artifacts"].items():
        target = tessdata / name
        if not target.exists() and not target.is_symlink():
            raise FileNotFoundError(f"Missing pinned OCR artifact: {target}")
        _read_artifact(target, expected, name)
    manifest_path = tessdata / "ocr-model.json"
    if not manifest_path.exists() and not manifest_path.is_symlink():
        raise FileNotFoundError(f"Missing pinned OCR manifest: {manifest_path}")
    _read_manifest(manifest_path, manifest)
    return manifest


def setup(tessdata: Path, *, download: bool = True) -> dict[str, Any]:
    """Validate cached artifacts or download exact official bytes; never overwrite files."""
    assets = _asset_definitions()
    tessdata = Path(os.path.abspath(tessdata))
    if not download:
        return verify_installation(tessdata)
    tessdata.mkdir(parents=True, exist_ok=True)
    if tessdata.is_symlink() or not tessdata.is_dir():
        raise ValueError(f"OCR data directory must be a regular directory: {tessdata}")
    for name, expected in assets.items():
        target = tessdata / name
        if target.exists() or target.is_symlink():
            _read_artifact(target, expected, name)
            continue
        url = f"https://raw.githubusercontent.com/{OCR_REPOSITORY}/{OCR_REVISION}/{name}"
        with urlopen(url, timeout=60) as response:
            data = response.read(expected["bytes"] + 1)
        _validate(data, expected, name)
        try:
            stream = target.open("xb")
        except FileExistsError:
            _read_artifact(target, expected, name)
            continue
        try:
            with stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    manifest = _manifest()
    manifest_path = tessdata / "ocr-model.json"
    if manifest_path.exists() or manifest_path.is_symlink():
        _read_manifest(manifest_path, manifest)
    else:
        try:
            manifest_stream = manifest_path.open("x", encoding="utf-8")
        except FileExistsError:
            _read_manifest(manifest_path, manifest)
        else:
            try:
                with manifest_stream:
                    json.dump(manifest, manifest_stream, indent=2, sort_keys=True)
                    manifest_stream.write("\n")
                    manifest_stream.flush()
                    os.fsync(manifest_stream.fileno())
            except BaseException:
                manifest_path.unlink(missing_ok=True)
                raise
    return verify_installation(tessdata)


def smoke_test(tessdata: Path) -> dict[str, Any]:
    """Perform real OCR on a generated raster-only PDF; no document files are written."""
    import pymupdf

    verify_installation(tessdata)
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
    resolved = str(args.tessdata.resolve())
    print(
        json.dumps(
            {
                **manifest,
                "capability": ocr_capability(args.tessdata),
                "ocr_smoke_test": check,
                "powershell_process_env": (
                    f"$env:PAPER_LENS_TESSDATA='{resolved.replace(chr(39), chr(39) * 2)}'"
                ),
                "posix_process_env": f"export PAPER_LENS_TESSDATA={shlex.quote(resolved)}",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

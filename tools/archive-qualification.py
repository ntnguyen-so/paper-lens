"""Create and verify self-contained qualification evidence archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

TOOL_NAME = "paper-lens-qualification-archive"
TOOL_VERSION = "2"
SCHEMA = "paper-lens.qualification-archive/v2"
MANIFEST = "manifest.json"
MANIFEST_DIGEST = "manifest.sha256"
ROLES = ("run", "judge", "gate")
REQUIRED_ROLE_FILES = {
    "run": ("manifest.json", "results.jsonl", "calls.jsonl", "summary.json"),
    "judge": ("manifest.json", "results.jsonl", "summary.json"),
    "gate": ("qualification.json",),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=repository,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip() or "unknown git error"
        raise RuntimeError(f"Git inspection failed: {detail}")
    return result.stdout.rstrip("\r\n")


def git_identity(repository: Path) -> dict[str, Any]:
    root = Path(_git(repository, "rev-parse", "--show-toplevel")).resolve()
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=all").splitlines()
    return {
        "root": str(root),
        "commit": _git(root, "rev-parse", "HEAD"),
        "tree": _git(root, "rev-parse", "HEAD^{tree}"),
        "clean": not status,
        "status": status,
    }


def _source_files(path: Path) -> tuple[str, list[tuple[Path, Path]]]:
    if path.is_symlink():
        raise ValueError(f"Artifact input cannot be a symlink: {path}")
    if path.is_file():
        return "file", [(path, Path(path.name))]
    if not path.is_dir():
        raise FileNotFoundError(f"Required artifact input is absent: {path}")
    files: list[tuple[Path, Path]] = []
    for candidate in sorted(path.rglob("*")):
        if candidate.is_symlink():
            raise ValueError(f"Artifact input cannot contain symlinks: {candidate}")
        if candidate.is_file():
            files.append((candidate, candidate.relative_to(path)))
        elif not candidate.is_dir():
            raise ValueError(f"Unsupported artifact input: {candidate}")
    if not files:
        raise ValueError(f"Required artifact directory contains no files: {path}")
    return "directory", files


def _load_configuration(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Candidate configuration must be a regular file: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Candidate configuration must be a JSON object")
    if "candidate_config" in value:
        candidate = value["candidate_config"]
        if not isinstance(candidate, dict):
            raise ValueError("candidate_config must be a JSON object")
        return candidate
    return value


def _qualification_identity(candidate_config: Path, gate: Path) -> dict[str, Any]:
    protocol = json.loads(candidate_config.read_text(encoding="utf-8"))
    qualification = json.loads(gate.read_text(encoding="utf-8"))
    if not isinstance(protocol, dict) or not isinstance(qualification, dict):
        raise ValueError("Qualification protocol and gate output must be JSON objects")
    protocol_mode = protocol.get("qualification_mode")
    gate_mode = qualification.get("qualification_mode")
    protocol_eligible = protocol.get("release_eligible")
    gate_eligible = qualification.get("release_eligible")
    gate_qualified = qualification.get("qualified")
    return {
        "protocol_mode": protocol_mode,
        "protocol_release_eligible": protocol_eligible,
        "gate_mode": gate_mode,
        "gate_release_eligible": gate_eligible,
        "gate_qualified": gate_qualified,
        "release_eligible": (
            protocol_mode == "human_release"
            and protocol_eligible is True
            and gate_mode == "human_release"
            and gate_eligible is True
            and gate_qualified is True
        ),
    }


def _qualification_output(role: str, path: Path) -> tuple[str, list[tuple[Path, Path]]]:
    if path.is_symlink() or not path.is_dir():
        raise FileNotFoundError(f"Required {role} output directory is absent: {path}")
    kind, files = _source_files(path)
    for name in REQUIRED_ROLE_FILES[role]:
        required = path / name
        if required.is_symlink() or not required.is_file():
            raise FileNotFoundError(f"Required {role} artifact is absent: {required}")
    return kind, files


def _write_exclusive(path: Path, content: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def create_archive(
    *,
    repository: Path,
    output: Path,
    run: Path,
    judge: Path,
    gate: Path,
    candidate_config: Path,
    allow_dirty_non_release: bool = False,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[str, Any]:
    sources: dict[str, tuple[Path, str, list[tuple[Path, Path]]]] = {}
    for role, source in zip(ROLES, (run, judge, gate), strict=True):
        source = source.resolve()
        kind, files = _qualification_output(role, source)
        sources[role] = (source, kind, files)

    candidate_config = candidate_config.resolve()
    _load_configuration(candidate_config)
    config_kind, config_files = _source_files(candidate_config)
    sources["candidate_config"] = (candidate_config, config_kind, config_files)

    repository_state = git_identity(repository.resolve())
    if not repository_state["clean"] and not allow_dirty_non_release:
        raise RuntimeError(
            "Repository tree is dirty; use --allow-dirty-non-release only for a non-release archive"
        )

    created_at = now()
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise ValueError("Archive timestamp must be timezone-qualified")
    created_at = created_at.astimezone(UTC)

    output = output.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Archive output already exists: {output}")

    artifact_records: list[dict[str, Any]] = []
    input_records: dict[str, Any] = {}
    created = False
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.mkdir()
        created = True
        for role, (source, kind, files) in sources.items():
            retained: list[str] = []
            for source_file, relative in files:
                destination = output / "artifacts" / role / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                source_digest = sha256(source_file)
                source_bytes = source_file.stat().st_size
                shutil.copyfile(source_file, destination)
                retained_digest = sha256(destination)
                retained_bytes = destination.stat().st_size
                if (retained_digest, retained_bytes) != (source_digest, source_bytes):
                    raise RuntimeError(f"Artifact changed while being archived: {source_file}")
                archived_path = destination.relative_to(output).as_posix()
                retained.append(archived_path)
                artifact_records.append(
                    {
                        "path": archived_path,
                        "role": role,
                        "bytes": retained_bytes,
                        "sha256": retained_digest,
                    }
                )
            input_records[role] = {
                "source": str(source),
                "kind": kind,
                "retained_files": retained,
            }

        final_repository_state = git_identity(repository.resolve())
        if (
            final_repository_state["commit"],
            final_repository_state["tree"],
        ) != (repository_state["commit"], repository_state["tree"]):
            raise RuntimeError("Repository commit or tree changed while creating the archive")
        if not final_repository_state["clean"] and not allow_dirty_non_release:
            raise RuntimeError("Repository tree became dirty while creating the archive")
        repository_state = final_repository_state
        repository_state["non_release_override"] = allow_dirty_non_release
        retained_config = output.joinpath(
            *PurePosixPath(input_records["candidate_config"]["retained_files"][0]).parts
        )
        configuration = _load_configuration(retained_config)
        retained_gate = output / "artifacts" / "gate" / "qualification.json"
        qualification = _qualification_identity(retained_config, retained_gate)
        manifest = {
            "schema": SCHEMA,
            "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
            "created_at": created_at.isoformat().replace("+00:00", "Z"),
            "release_eligible": (
                repository_state["clean"]
                and not allow_dirty_non_release
                and qualification["release_eligible"]
            ),
            "repository": repository_state,
            "candidate_configuration": configuration,
            "qualification": qualification,
            "inputs": input_records,
            "artifacts": artifact_records,
        }
        manifest_bytes = (
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode("utf-8")
        _write_exclusive(output / MANIFEST, manifest_bytes)
        manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
        _write_exclusive(
            output / MANIFEST_DIGEST,
            f"{manifest_hash}  {MANIFEST}\n".encode("ascii"),
        )
    except Exception:
        if created:
            shutil.rmtree(output)
        raise
    return manifest


def _safe_artifact_path(value: object) -> PurePosixPath:
    if not isinstance(value, str):
        raise ValueError("Manifest artifact path must be a string")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Unsafe manifest artifact path: {value}")
    if path.parts[0] != "artifacts":
        raise ValueError(f"Artifact is outside the retained artifact directory: {value}")
    return path


def verify_archive(archive: Path) -> dict[str, Any]:
    archive = archive.resolve()
    if archive.is_symlink() or not archive.is_dir():
        raise FileNotFoundError(f"Qualification archive is absent: {archive}")
    manifest_path = archive / MANIFEST
    digest_path = archive / MANIFEST_DIGEST
    if (
        manifest_path.is_symlink()
        or digest_path.is_symlink()
        or not manifest_path.is_file()
        or not digest_path.is_file()
    ):
        raise FileNotFoundError("Archive manifest or detached manifest checksum is absent")

    digest_text = digest_path.read_text(encoding="ascii")
    match = re.fullmatch(r"([0-9a-f]{64})  manifest\.json\n?", digest_text)
    if not match:
        raise ValueError("Malformed detached manifest checksum")
    manifest_digest = sha256(manifest_path)
    if manifest_digest != match.group(1):
        raise ValueError("Manifest SHA-256 mismatch")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError("Unsupported qualification archive manifest")
    tool = manifest.get("tool")
    if tool != {"name": TOOL_NAME, "version": TOOL_VERSION}:
        raise ValueError("Unsupported qualification archive tool version")
    if not isinstance(manifest.get("candidate_configuration"), dict):
        raise ValueError("Manifest candidate configuration is absent")
    repository = manifest.get("repository")
    if not isinstance(repository, dict) or not all(
        repository.get(key) for key in ("root", "commit", "tree")
    ):
        raise ValueError("Manifest repository identity is incomplete")
    status = repository.get("status")
    clean = repository.get("clean")
    override = repository.get("non_release_override")
    qualification = manifest.get("qualification")
    if (
        not isinstance(status, list)
        or not all(isinstance(line, str) for line in status)
        or not isinstance(clean, bool)
        or not isinstance(override, bool)
        or clean != (not status)
        or not isinstance(qualification, dict)
    ):
        raise ValueError("Manifest repository cleanliness is inconsistent")

    inputs = manifest.get("inputs")
    expected_roles = {*ROLES, "candidate_config"}
    if not isinstance(inputs, dict) or set(inputs) != expected_roles:
        raise ValueError("Manifest qualification inputs are incomplete")

    records = manifest.get("artifacts")
    if not isinstance(records, list) or not records:
        raise ValueError("Manifest contains no retained artifacts")
    expected = {MANIFEST, MANIFEST_DIGEST}
    seen: set[str] = set()
    retained_by_role: dict[str, set[str]] = {role: set() for role in expected_roles}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Malformed artifact record")
        role = record.get("role")
        if role not in retained_by_role:
            raise ValueError(f"Unknown artifact role: {role}")
        relative = _safe_artifact_path(record.get("path"))
        relative_text = relative.as_posix()
        if relative_text in seen:
            raise ValueError(f"Duplicate artifact record: {relative_text}")
        seen.add(relative_text)
        retained_by_role[role].add(relative_text)
        expected.add(relative_text)
        path = archive.joinpath(*relative.parts)
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Retained artifact is absent: {relative_text}")
        if path.stat().st_size != record.get("bytes"):
            raise ValueError(f"Artifact size mismatch: {relative_text}")
        if sha256(path) != record.get("sha256"):
            raise ValueError(f"Artifact SHA-256 mismatch: {relative_text}")

    for role, retained in retained_by_role.items():
        input_record = inputs[role]
        if (
            not isinstance(input_record, dict)
            or input_record.get("kind") not in {"file", "directory"}
            or input_record.get("retained_files") != sorted(retained)
        ):
            raise ValueError(f"Manifest {role} input record is inconsistent")
    for role, names in REQUIRED_ROLE_FILES.items():
        for name in names:
            if f"artifacts/{role}/{name}" not in retained_by_role[role]:
                raise ValueError(f"Manifest is missing required {role} artifact: {name}")
    retained_config = archive.joinpath(
        *PurePosixPath(inputs["candidate_config"]["retained_files"][0]).parts
    )
    retained_gate = archive / "artifacts" / "gate" / "qualification.json"
    expected_qualification = _qualification_identity(retained_config, retained_gate)
    if qualification != expected_qualification or manifest.get("release_eligible") != (
        clean and not override and expected_qualification["release_eligible"]
    ):
        raise ValueError("Manifest qualification eligibility is inconsistent")

    actual = set()
    for path in archive.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Archive cannot contain symlinks: {path}")
        if path.is_file():
            actual.add(path.relative_to(archive).as_posix())
        elif not path.is_dir():
            raise ValueError(f"Archive contains an unsupported entry: {path}")
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"Archive file set mismatch; missing={missing}, extra={extra}")
    return {
        "status": "verified",
        "archive": str(archive),
        "manifest_sha256": manifest_digest,
        "artifacts": len(records),
        "release_eligible": manifest.get("release_eligible"),
    }


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--version", action="version", version=TOOL_VERSION)
    commands = root.add_subparsers(dest="command", required=True)

    create = commands.add_parser("create", help="create a qualification evidence archive")
    create.add_argument("--repository", type=Path, default=Path("."))
    create.add_argument("--run", type=Path, required=True)
    create.add_argument("--judge", type=Path, required=True)
    create.add_argument("--gate", type=Path, required=True)
    create.add_argument("--candidate-config", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)
    create.add_argument(
        "--allow-dirty-non-release",
        action="store_true",
        help="permit a dirty tree while marking the archive ineligible for release",
    )

    verify = commands.add_parser("verify", help="rehash a retained qualification archive")
    verify.add_argument("--archive", type=Path, required=True)
    return root


def main(arguments: list[str] | None = None) -> int:
    options = parser().parse_args(arguments)
    try:
        if options.command == "create":
            manifest = create_archive(
                repository=options.repository,
                output=options.output,
                run=options.run,
                judge=options.judge,
                gate=options.gate,
                candidate_config=options.candidate_config,
                allow_dirty_non_release=options.allow_dirty_non_release,
            )
            result = {
                "status": "archived",
                "archive": str(options.output.resolve()),
                "artifacts": len(manifest["artifacts"]),
                "release_eligible": manifest["release_eligible"],
            }
        else:
            result = verify_archive(options.archive)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"{TOOL_NAME}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

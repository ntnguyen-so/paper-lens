import importlib.util
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "tools" / "archive-qualification.py"
SPEC = importlib.util.spec_from_file_location("archive_qualification", SCRIPT)
assert SPEC and SPEC.loader
archive = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(archive)


def git(repository, *arguments):
    return subprocess.run(
        ["git", *arguments],
        cwd=repository,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.fixture
def qualification_inputs(tmp_path):
    repository = tmp_path / "repository"
    repository.mkdir()
    git(repository, "init", "--quiet")
    git(repository, "config", "user.email", "archive@example.test")
    git(repository, "config", "user.name", "Archive Test")

    run = repository / "run"
    judge = repository / "judge"
    gate = repository / "gate"
    config = repository / "candidate.json"
    run.mkdir()
    judge.mkdir()
    gate.mkdir()
    (run / "manifest.json").write_text('{"run": 1}\n', encoding="utf-8")
    (run / "results.jsonl").write_text('{"case_id": "one"}\n', encoding="utf-8")
    (run / "calls.jsonl").write_text('{"case_id": "one", "calls": 1}\n', encoding="utf-8")
    (run / "summary.json").write_text('{"completed": 1}\n', encoding="utf-8")
    (judge / "manifest.json").write_text('{"judge": 1}\n', encoding="utf-8")
    (judge / "results.jsonl").write_text('{"case_id": "one", "score": 1}\n', encoding="utf-8")
    (judge / "summary.json").write_text('{"judged": 1}\n', encoding="utf-8")
    (gate / "qualification.json").write_text(
        json.dumps(
            {
                "qualified": True,
                "qualification_mode": "human_release",
                "release_eligible": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    config.write_text(
        json.dumps(
            {
                "qualification_mode": "human_release",
                "release_eligible": True,
                "candidate_config": {
                    "model": "candidate-model",
                    "pipeline": "adaptive",
                },
                "criteria": {"supported_positive_count_min": 15},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    git(repository, "add", ".")
    git(repository, "commit", "--quiet", "-m", "qualification fixtures")
    return repository, run, judge, gate, config


def create(qualification_inputs, output, **overrides):
    repository, run, judge, gate, config = qualification_inputs
    arguments = {
        "repository": repository,
        "output": output,
        "run": run,
        "judge": judge,
        "gate": gate,
        "candidate_config": config,
        "now": lambda: datetime(2026, 12, 5, 8, 0, tzinfo=UTC),
    }
    arguments.update(overrides)
    return archive.create_archive(**arguments)


def test_archive_records_git_configuration_and_hashes_every_retained_file(
    qualification_inputs, tmp_path
):
    repository, *_ = qualification_inputs
    output = tmp_path / "qualification-archive"

    manifest = create(qualification_inputs, output)

    assert manifest["created_at"] == "2026-12-05T08:00:00Z"
    assert manifest["release_eligible"] is True
    assert manifest["repository"] == {
        "root": str(repository.resolve()),
        "commit": git(repository, "rev-parse", "HEAD"),
        "tree": git(repository, "rev-parse", "HEAD^{tree}"),
        "clean": True,
        "status": [],
        "non_release_override": False,
    }
    assert manifest["candidate_configuration"] == {
        "model": "candidate-model",
        "pipeline": "adaptive",
    }
    assert manifest["qualification"] == {
        "protocol_mode": "human_release",
        "protocol_release_eligible": True,
        "gate_mode": "human_release",
        "gate_release_eligible": True,
        "gate_qualified": True,
        "release_eligible": True,
    }
    assert {record["role"] for record in manifest["artifacts"]} == {
        "run",
        "judge",
        "gate",
        "candidate_config",
    }
    for record in manifest["artifacts"]:
        retained = output.joinpath(*record["path"].split("/"))
        assert record["bytes"] == retained.stat().st_size
        assert record["sha256"] == archive.sha256(retained)

    result = archive.verify_archive(output)
    assert result["status"] == "verified"
    assert result["artifacts"] == 9
    assert result["release_eligible"] is True


def test_archive_fails_closed_for_missing_input(qualification_inputs, tmp_path):
    output = tmp_path / "qualification-archive"
    missing = tmp_path / "missing-gate"

    with pytest.raises(FileNotFoundError, match="Required gate output directory is absent"):
        create(qualification_inputs, output, gate=missing)

    assert not output.exists()


def test_archive_rejects_aggregate_only_run(qualification_inputs, tmp_path):
    aggregate = tmp_path / "aggregate"
    aggregate.mkdir()
    (aggregate / "summary.json").write_text('{"passed": true}\n', encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="Required run artifact is absent"):
        create(qualification_inputs, tmp_path / "qualification-archive", run=aggregate)


def test_dirty_tree_requires_explicit_non_release_override(qualification_inputs, tmp_path):
    repository, run, *_ = qualification_inputs
    (run / "results.jsonl").write_text('{"case_id": "changed"}\n', encoding="utf-8")
    rejected = tmp_path / "rejected"

    with pytest.raises(RuntimeError, match="tree is dirty"):
        create(qualification_inputs, rejected)

    assert not rejected.exists()
    output = tmp_path / "non-release"
    manifest = create(
        qualification_inputs,
        output,
        allow_dirty_non_release=True,
    )
    assert manifest["release_eligible"] is False
    assert manifest["repository"]["clean"] is False
    assert manifest["repository"]["non_release_override"] is True
    assert manifest["repository"]["status"] == [" M run/results.jsonl"]
    assert archive.verify_archive(output)["release_eligible"] is False
    assert git(repository, "status", "--porcelain=v1") == "M run/results.jsonl"


def test_ai_rehearsal_archive_is_non_release_even_with_clean_tree(
    qualification_inputs, tmp_path
):
    repository, _, _, gate, config = qualification_inputs
    protocol = json.loads(config.read_text(encoding="utf-8"))
    protocol.update({"qualification_mode": "ai_rehearsal", "release_eligible": False})
    config.write_text(json.dumps(protocol) + "\n", encoding="utf-8")
    (gate / "qualification.json").write_text(
        json.dumps(
            {
                "qualified": False,
                "qualification_mode": "ai_rehearsal",
                "release_eligible": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    git(repository, "add", ".")
    git(repository, "commit", "--quiet", "-m", "AI rehearsal evidence")

    output = tmp_path / "ai-rehearsal"
    manifest = create(qualification_inputs, output)

    assert manifest["repository"]["clean"] is True
    assert manifest["qualification"]["release_eligible"] is False
    assert manifest["release_eligible"] is False
    assert archive.verify_archive(output)["release_eligible"] is False


def test_verification_rejects_artifact_and_manifest_tampering(qualification_inputs, tmp_path):
    artifact_archive = tmp_path / "artifact-tamper"
    artifact_manifest = create(qualification_inputs, artifact_archive)
    artifact = artifact_archive.joinpath(*artifact_manifest["artifacts"][0]["path"].split("/"))
    artifact.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        archive.verify_archive(artifact_archive)

    manifest_archive = tmp_path / "manifest-tamper"
    create(qualification_inputs, manifest_archive)
    manifest_path = manifest_archive / "manifest.json"
    manifest_path.write_text(manifest_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        archive.verify_archive(manifest_archive)


def test_verification_rejects_unmanifested_files(qualification_inputs, tmp_path):
    output = tmp_path / "qualification-archive"
    create(qualification_inputs, output)
    (output / "artifacts" / "extra.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Archive file set mismatch"):
        archive.verify_archive(output)

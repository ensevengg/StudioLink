import os
from dataclasses import replace
from pathlib import Path

from conftest import DIGEST_A, DIGEST_B, make_ollama_model, make_sync_record

from studiolink.files import is_synced
from studiolink.models import (
    ArtifactRole,
    LinkMode,
    OllamaArtifact,
    PruneReport,
    PruneResult,
    SyncedArtifact,
)


class TestImportFilename:
    def test_contains_hash_portion_of_digest(self):
        digest = "sha256:" + "abc123def456" + "0" * 52
        model = make_ollama_model(canonical_name="llama3.2:1b", digest=digest)
        assert model.import_filename == "llama3.2-1b-abc123def456.gguf"

    def test_unknown_digest_marker(self):
        model = make_ollama_model(canonical_name="mymodel:latest", digest=None)
        assert model.import_filename == "mymodel-latest-unknown.gguf"

    def test_sanitizes_unsafe_characters(self):
        model = make_ollama_model(
            canonical_name="we ird$model:x", digest="sha256:" + "c" * 64
        )
        name = model.import_filename
        assert name == "we-ird-model-x-" + "c" * 12 + ".gguf"
        for ch in name:
            assert ch.isalnum() or ch in ("-", "_", ".")

    def test_collapses_repeated_dashes(self):
        model = make_ollama_model(
            canonical_name="a$$b:latest", digest="sha256:" + "d" * 64
        )
        assert "--" not in model.import_filename


class TestUserRepo:
    def test_namespaced_repository(self):
        model = make_ollama_model("gemma:2b", namespace="marella", repository="gemma")
        assert model.user_repo == "ollama/marella-gemma"

    def test_custom_registry_dots_replaced(self):
        model = make_ollama_model(
            "gemma:2b",
            registry="ghcr.io",
            namespace="team",
            repository="gemma",
        )
        assert model.user_repo == "ollama/ghcr-io-team-gemma"


class TestImportRepository:
    def test_projector_bundles_use_digest_isolated_repository(self):
        model = make_ollama_model("llava:latest", DIGEST_A)
        projector = OllamaArtifact(
            role=ArtifactRole.PROJECTOR,
            media_type="application/vnd.ollama.image.projector",
            digest=DIGEST_B,
            blob_path=Path("projector"),
            gguf_valid=True,
        )
        primary = OllamaArtifact(
            role=ArtifactRole.MODEL,
            media_type="application/vnd.ollama.image.model",
            digest=DIGEST_A,
            blob_path=Path("model"),
            gguf_valid=True,
        )
        model = replace(model, artifacts=(primary, projector))

        assert model.import_user_repo == (
            "ollama/llava--bundle-aaaaaaaaaaaa-bbbbbbbbbbbb"
        )
        changed = replace(
            model,
            artifacts=(primary, replace(projector, digest="sha256:" + "c" * 64)),
        )
        assert changed.import_user_repo != model.import_user_repo


class TestIsSynced:
    def test_no_record(self, tmp_path):
        assert is_synced(make_ollama_model(), None, tmp_path) is False

    def test_matching_digest_and_live_destination(self, tmp_path):
        blob = tmp_path / "blob"
        blob.write_bytes(b"GGUF00000000")
        target = tmp_path / "model.gguf"
        os.link(blob, target)
        model = make_ollama_model("llama3:1b", DIGEST_A, blob_path=blob)
        record = make_sync_record()
        record = replace(
            record,
            artifacts=(replace(record.primary_artifact, imported_model_path=target),),
        )
        assert is_synced(model, record, tmp_path) is True


class TestSyncRecordRoundtrip:
    def test_to_from_json(self):
        record = make_sync_record("llama3:1b", DIGEST_A)
        restored = type(record).from_json(record.to_json())
        assert restored == record

    def test_import_command_defaults_empty(self):
        restored = make_sync_record().to_json()
        assert restored["import_command"] == []

    def test_projector_artifact_roundtrip(self):
        record = make_sync_record()
        projector = SyncedArtifact(
            role=ArtifactRole.PROJECTOR,
            digest=DIGEST_B,
            blob_path=Path("projector-blob"),
            import_alias_path=Path("mmproj-model.gguf"),
            imported_model_path=Path("models/ollama/model/mmproj-model.gguf"),
            import_command=("lms", "import"),
        )
        record = replace(
            record,
            artifacts=(*record.artifacts, projector),
            vision_confirmed=True,
        )

        restored = type(record).from_json(record.to_json())

        assert restored == record


class TestPruneTypes:
    def test_prune_result_json(self):
        result = PruneResult(
            path=Path("alias.gguf"),
            size=10,
            would_free=True,
            reason="gone",
            removed=True,
        )
        assert result.to_json() == {
            "path": str(Path("alias.gguf")),
            "size": 10,
            "would_free": True,
            "reason": "gone",
            "removed": True,
        }

    def test_prune_report_json(self):
        report = PruneReport(
            dry_run=True,
            aliases=(PruneResult(Path("a"), 1, True, "r", False),),
            records_removed=("old:model",),
        )
        payload = report.to_json()
        assert payload["dry_run"] is True
        assert payload["records_removed"] == ["old:model"]
        assert payload["aliases"][0]["removed"] is False


class TestLinkModeFlag:
    def test_lms_flags(self):
        assert LinkMode.HARD_LINK.lms_flag == "--hard-link"
        assert LinkMode.COPY.lms_flag == "--copy"
        assert LinkMode.SYMBOLIC_LINK.lms_flag == "--symbolic-link"

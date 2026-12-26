import json

import pytest
from conftest import DIGEST_A, make_sync_record, upsert

from studiolink.models import ArtifactRole, SyncRecord
from studiolink.state import StateStore


def write_raw_state(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


class TestRoundtrip:
    def test_missing_file_returns_empty(self, tmp_path):
        store = StateStore(tmp_path / "state.json")
        assert store.get_all_records() == {}
        assert store.get_all_records().get("llama3:1b") is None

    def test_upsert_and_get(self, tmp_path):
        store = StateStore(tmp_path / "state.json")
        record = make_sync_record("llama3:1b", DIGEST_A)
        upsert(store, record)

        restored = store.get_all_records().get("llama3:1b")
        assert restored == record
        assert store.get_all_records() == {"llama3:1b": record}

    def test_bulk_save(self, tmp_path):
        path = tmp_path / "state.json"
        store = StateStore(path)
        first = make_sync_record("a:1", DIGEST_A)
        second = make_sync_record("b:1", DIGEST_A)
        store.save({"a:1": first, "b:1": second})
        assert set(store.get_all_records()) == {"a:1", "b:1"}


class TestCorruptionTolerance:
    @pytest.mark.parametrize(
        "damage",
        [
            # Regression: one bad record used to raise ValueError and break
            # status/sync for every model.
            lambda record: {**record, "link_mode": "nonsense-mode"},
            lambda record: 42,
            lambda record: {
                **record,
                "artifacts": [{**record["artifacts"][0], "role": "projector"}],
            },
        ],
        ids=["unknown-link-mode", "not-a-dict", "no-model-artifact"],
    )
    def test_bad_record_is_skipped(self, tmp_path, damage):
        path = tmp_path / "state.json"
        good = make_sync_record("good:1", DIGEST_A).to_json()
        bad = damage(make_sync_record("bad:1", DIGEST_A).to_json())
        write_raw_state(
            path, {"schema_version": 2, "sync_records": {"bad:1": bad, "good:1": good}}
        )
        assert set(StateStore(path).get_all_records()) == {"good:1"}

    def test_missing_sync_records_key(self, tmp_path):
        path = tmp_path / "state.json"
        write_raw_state(path, {"schema_version": 1})
        assert StateStore(path).get_all_records() == {}


class TestSchemaMigration:
    def test_legacy_record_becomes_one_model_artifact(self, tmp_path):
        path = tmp_path / "state.json"
        legacy = {
            "canonical_name": "m:1",
            "digest": DIGEST_A,
            "blob_path": "blob",
            "import_alias_path": "alias.gguf",
            "user_repo": "ollama/m",
            "link_mode": "hard-link",
            "imported_at": "2026-01-01T00:00:00+00:00",
            "imported_model_path": "models/ollama/m/alias.gguf",
            "import_command": ["lms", "import"],
        }
        write_raw_state(path, {"schema_version": 1, "sync_records": {"m:1": legacy}})

        record = StateStore(path).get_all_records().get("m:1")

        assert record is not None
        assert len(record.artifacts) == 1
        assert record.artifacts[0].role is ArtifactRole.MODEL
        assert record.artifacts[0].digest == DIGEST_A

    def test_writes_schema_version_two(self, tmp_path):
        path = tmp_path / "state.json"
        upsert(StateStore(path), make_sync_record("m:1", DIGEST_A))

        payload = json.loads(path.read_text(encoding="utf-8"))

        assert payload["schema_version"] == 2
        assert payload["sync_records"]["m:1"]["artifacts"][0]["role"] == "model"
        assert payload["sync_records"]["m:1"]["link_mode"] == "hard-link"


class TestRecordSchema:
    def test_record_from_json_requires_fields(self):
        with pytest.raises(KeyError):
            SyncRecord.from_json({"canonical_name": "m:1"})


class TestStateDurability:
    def test_loads_state_saved_with_utf8_bom(self, tmp_path):
        # Regression: an editor that saves state.json with a BOM used to make
        # every record disappear ("Starting fresh") and re-import everything.
        path = tmp_path / "state.json"
        record = make_sync_record("llama3:1b", DIGEST_A)
        upsert(StateStore(path), record)
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf")
        path.write_bytes(b"\xef\xbb\xbf" + raw)

        restored = StateStore(path).get_all_records().get("llama3:1b")

        assert restored is not None
        assert restored.canonical_name == "llama3:1b"
        assert restored.primary_artifact.digest == DIGEST_A

    def test_save_leaves_no_temp_files_behind(self, tmp_path):
        path = tmp_path / "state.json"
        store = StateStore(path)

        upsert(store, make_sync_record("llama3:1b", DIGEST_A))
        upsert(store, make_sync_record("llama3:2b", DIGEST_A))

        assert [item.name for item in path.parent.iterdir()] == [path.name]
        assert len(store.get_all_records()) == 2

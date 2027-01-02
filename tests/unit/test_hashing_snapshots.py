"""Unit tests for stable canonical hashes and immutable source snapshots."""

import gzip
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from data_pipeline.ingestion.snapshots import SnapshotStore, snapshot_reference
from data_pipeline.schema import SnapshotReference
from data_pipeline.schema.hashing import (
    canonical_json_bytes,
    normalized_batch_sha256,
    sha256_bytes,
)
from tests.factories import canonical_bar, source_batch, source_row


def test_snapshot_is_content_addressed_and_idempotent(tmp_path: object) -> None:
    from pathlib import Path

    root = Path(str(tmp_path))
    batch = source_batch((source_row(date(2024, 1, 2)),))
    store = SnapshotStore(root)

    first = store.write(batch)
    second = store.write(batch)
    payload = gzip.decompress((root / first.relative_path).read_bytes())

    assert first == second
    assert sha256_bytes(payload) == first.sha256
    assert store.read(first)["source_symbol"] == "SPY"


@pytest.mark.parametrize("other_writer", [True, False])
def test_only_another_writer_of_the_same_file_excuses_a_refused_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other_writer: bool
) -> None:
    """Windows refuses the second of two loads that write the same file at the same moment."""

    batch = source_batch((source_row(date(2024, 1, 2)),))
    replace = Path.replace

    def refuse(self: Path, target: Path) -> None:
        if other_writer:
            replace(self, target)
        raise PermissionError("Access is denied")

    monkeypatch.setattr(Path, "replace", refuse)
    store = SnapshotStore(tmp_path)
    if other_writer:
        assert store.read_batch(store.write(batch)) == batch
    else:
        with pytest.raises(PermissionError):
            store.write(batch)
    assert len([path for path in tmp_path.rglob("*") if path.is_file()]) == other_writer


def test_snapshot_read_rejects_corrupted_content(tmp_path: object) -> None:
    from pathlib import Path

    root = Path(str(tmp_path))
    reference = SnapshotReference(relative_path="bad.json.gz", sha256="0" * 64)
    (root / reference.relative_path).write_bytes(gzip.compress(b"[]", mtime=0))

    with pytest.raises(OSError, match="checksum verification failed"):
        SnapshotStore(root).read(reference)


def test_normalized_hash_tracks_economic_content_not_quality_metadata() -> None:
    baseline = canonical_bar()
    baseline_hash = normalized_batch_sha256((baseline,), ())

    assert normalized_batch_sha256((baseline,), ()) == baseline_hash
    assert normalized_batch_sha256((canonical_bar(close="100"),), ()) != baseline_hash
    assert (
        normalized_batch_sha256((canonical_bar(quality_flags=("price_jump",)),), ())
        == baseline_hash
    )
    assert normalized_batch_sha256((canonical_bar(contract_version=2),), ()) == baseline_hash
    assert (
        normalized_batch_sha256(
            (canonical_bar().model_copy(update={"open": Decimal("100.0000")}),), ()
        )
        == baseline_hash
    )


def test_a_stored_batch_can_be_read_back_unchanged(tmp_path: Path) -> None:
    batch = source_batch((source_row(date(2024, 1, 2), dividend="0.5"),))
    store = SnapshotStore(tmp_path)

    reference = store.write(batch)

    assert store.read_batch(reference) == batch
    assert store.write(store.read_batch(reference)) == reference


def test_a_batch_of_another_format_is_refused(tmp_path: Path) -> None:
    payload = canonical_json_bytes({"format_version": 2, "rows": []})
    reference = snapshot_reference("yahoo_finance", sha256_bytes(payload))
    path = tmp_path / reference.relative_path
    path.parent.mkdir(parents=True)
    path.write_bytes(gzip.compress(payload, mtime=0))

    with pytest.raises(ValueError, match="Unsupported snapshot format: 2"):
        SnapshotStore(tmp_path).read_batch(reference)

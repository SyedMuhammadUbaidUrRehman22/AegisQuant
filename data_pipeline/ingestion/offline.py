"""Ingest stored raw files again, without a network."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from data_pipeline.ingestion.errors import NonRetryableProviderError
from data_pipeline.ingestion.normalization import session_date
from data_pipeline.ingestion.snapshots import SnapshotStore, snapshot_reference
from data_pipeline.schema import IngestionRequest, Instrument, SnapshotReference, SourceBatch


class OfflineProvider(SnapshotStore):
    """Serves raw files that were fetched before; ``files`` holds the SHA-256 of one per symbol.

    ``IngestionService`` takes it both as provider and as snapshot store. What it serves is stored
    already, so it writes nothing, and every run names the file that its rows came from.
    """

    adapter_version = "offline-1"
    library_version = "none"

    def __init__(self, root: Path, source_name: str, files: Mapping[str, str]) -> None:
        super().__init__(root)
        self.digests = frozenset(files.values())
        self._references = {
            symbol: snapshot_reference(source_name, digest) for symbol, digest in files.items()
        }
        missing = [
            symbol
            for symbol, reference in self._references.items()
            if not (root / reference.relative_path).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} of {len(files)} raw files are missing under {root.resolve()}: "
                f"{', '.join(missing)}"
            )

    def fetch(self, instrument: Instrument, request: IngestionRequest) -> SourceBatch:
        """The rows of ``request``, exactly as they were fetched."""

        batch = self.read_batch(self._references[instrument.source_symbol])
        if request.start_date < batch.requested_start or request.end_date > batch.requested_end:
            raise NonRetryableProviderError(
                f"The raw file of {instrument.source_symbol} covers {batch.requested_start} to "
                f"{batch.requested_end} only"
            )
        rows = tuple(
            row
            for row in batch.rows
            if request.start_date
            <= session_date(row["timestamp"], instrument.timezone)
            < request.end_date
        )
        return batch.model_copy(
            update={
                "requested_start": request.start_date,
                "requested_end": request.end_date,
                "rows": rows,
            }
        )

    def write(self, batch: SourceBatch) -> SnapshotReference:
        """Store nothing, and return the file that ``batch`` came from."""

        return self._references[batch.source_symbol]

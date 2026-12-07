"""Offline point-in-time reader. Verification is attested by the input provider, not fetched here."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import stat

SCHEMA = "vista.release-evidence.v1"
_FIELDS = {"headline": "Headline", "core": "Core", "jobs": "Jobs", "wages": "Wages"}
_SLOTS = frozenset("ABCD")
_VALUE = re.compile(r"[+-][0-9]{1,5}\.[0-9]{1,4}%")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}")
_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:Z|[+-][0-9]{2}:[0-9]{2})")
_MAX_BYTES = 8192
_DEMO_CUTOFF = "2025-01-15T13:31:00Z"


@dataclass(frozen=True)
class ReleaseEvidence:
    status: str = "not_loaded"
    field: str | None = None
    value: str | None = None
    slot: str | None = None
    source_id: str | None = None
    as_of: str | None = None
    available_at: str | None = None
    example: bool = False

    def summary(self) -> str:
        if self.status == "not_loaded":
            return "No release evidence selected. Open a trusted snapshot in Release evidence."
        title = _FIELDS[self.field] if self.field is not None else "Release"
        prefix = "Synthetic example. " if self.example else ""
        if self.status == "conflict":
            return f"{prefix}Conflicting verified rows for {title.lower()}. No figure was reported. Cutoff: {self.as_of}."
        if self.status == "unavailable":
            return f"{prefix}No verified current {title.lower()} figure was available by {self.as_of}."
        basis = "example record" if self.example else "source snapshot attestation"
        return (f"{prefix}{title} figure: {self.value} ({basis}). "
                f"Source {self.source_id}, row {self.slot}; available {self.available_at}; cutoff {self.as_of}.")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Evidence JSON contains a duplicate key.")
        result[key] = value
    return result


def _instant(value: object) -> datetime:
    if not isinstance(value, str) or not _TIME.fullmatch(value):
        raise ValueError("Use ISO 8601 timestamps with seconds and a UTC offset.")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise ValueError("Invalid evidence timestamp.") from exc


def _utc(value: datetime) -> str:
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def _field(value: object) -> bool:
    return isinstance(value, str) and value in _FIELDS


def resolve(payload: object, *, example: bool = False) -> ReleaseEvidence:
    if type(payload) is not dict or set(payload) != {"schema", "field", "as_of", "records"} or payload["schema"] != SCHEMA:
        raise ValueError("Expected a Vista release evidence v1 snapshot.")
    field, cutoff, records = payload["field"], _instant(payload["as_of"]), payload["records"]
    if not _field(field) or type(records) is not dict or not set(records) <= _SLOTS:
        raise ValueError("Invalid release field or evidence row identifier.")
    hits = []
    for slot, record in records.items():
        if type(record) is not dict or set(record) != {"field", "status", "value", "verified", "source_id", "available_at"}:
            raise ValueError("Invalid evidence record schema.")
        f, s, v = record["field"], record["status"], record["value"]
        verified, source = record["verified"], record["source_id"]
        published = _instant(record["available_at"])
        if (not _field(f) or not isinstance(s, str) or s not in ("live", "prior")
                or not isinstance(v, str) or not _VALUE.fullmatch(v) or type(verified) is not bool
                or not isinstance(source, str) or not _ID.fullmatch(source)):
            raise ValueError("Invalid field, status, signed percentage, attestation or source identifier.")
        if f == field and s == "live" and verified and published <= cutoff:
            hits.append((slot, v, source, published))
    if len(hits) != 1:
        return ReleaseEvidence(status="unavailable" if not hits else "conflict", field=field,
                               as_of=_utc(cutoff), example=example)
    slot, value, source, published = hits[0]
    return ReleaseEvidence(status="ready", field=field, value=value, slot=slot, source_id=source,
                           as_of=_utc(cutoff), available_at=_utc(published), example=example)


def from_file(filename: str) -> ReleaseEvidence:
    path = Path(filename)
    if path.suffix.casefold() != ".json" or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("Choose a regular local JSON snapshot.")
    with path.open("rb") as stream:
        raw = stream.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        raise ValueError("A release snapshot cannot exceed 8 KiB.")
    try:
        content = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("The release snapshot is not a valid UTF-8 JSON object.") from exc
    return resolve(content)


def demo() -> ReleaseEvidence:
    return resolve({"schema": SCHEMA, "field": "headline", "as_of": _DEMO_CUTOFF, "records": {
        "A": {"field": "headline", "value": "+0.2%", "status": "prior", "verified": True,
              "source_id": "SYNTHETIC-original", "available_at": "2025-01-15T13:29:00Z"},
        "B": {"field": "headline", "value": "+0.4%", "status": "live", "verified": True,
              "source_id": "SYNTHETIC-correction", "available_at": "2025-01-15T13:30:00Z"},
        "C": {"field": "headline", "value": "+0.7%", "status": "live", "verified": True,
              "source_id": "SYNTHETIC-later", "available_at": "2025-01-15T13:35:00Z"},
    }}, example=True)

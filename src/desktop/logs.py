"""Bounded, read-only inspection of a log explicitly chosen on this computer."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import re
import stat

_MAX_BYTES = 192 * 1024
_MAX_LINES = 800
_MAX_VISIBLE = 200
_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL", "OTHER")
_LINE = re.compile(r"^(?:(?P<time>\d{4}[-.]\d{2}[-.]\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?)\s+)?(?:\[?(?P<level>DEBUG|INFO|WARN(?:ING)?|ERROR|CRITICAL|FATAL)\]?\s*[:| -]?\s+)?(?P<message>.*)$", re.I)
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_SECRET = re.compile(r"""(?ix)(\b(?:password|passwd|pwd|api[_ -]?key|token|secret|authorization|cookie|account(?:_id|_number)?|login)\b["']?\s*[:=]\s*)(?:"[^"]*"|'[^']*'|(?:bearer\s+)?[^\s,;}]+)""")
_URL_AUTH = re.compile(r"(?i)(://)[^/\s@]{1,300}@")
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]{6,})?")
_GROUPS = (
    ("Broker connection or permissions", re.compile(r"not (?:connected|ready)|trade.allowed|initialize.*fail|autotrading|bridge.+(?:stale|unavailable|not ready)|linux standby", re.I)),
    ("Order rejected", re.compile(r"(?:order|execution|open trade|close trade).*reject|retcode[=: ]", re.I)),
    ("Risk or strategy blocked entry", re.compile(r"risk_siz|risk_size|no trade|quick hold|loss limit|shadow.only|edge block", re.I)),
    ("Data or history missing", re.compile(r"data wait|stale (?:quote|tick)|no tick|history_unavailable|history unavailable|feature log error", re.I)),
    ("Model or workflow issue", re.compile(r"traceback|kernel.*restart|out of memory|no module named|eval.*error|exception", re.I)),
)


def redact(text: str) -> str:
    value = _CONTROL.sub("", text)
    value = _SECRET.sub(r"\1[redacted]", value)
    value = _URL_AUTH.sub(r"\1[redacted]@", value)
    return _JWT.sub("[redacted token]", value)


class LogLab:
    def __init__(self) -> None:
        self._path: Path | None = None

    def select(self, path: str) -> dict:
        candidate = Path(path).expanduser()
        if path.startswith(("//", "\\")) or not candidate.is_file() or candidate.is_symlink():
            raise ValueError("Choose an existing regular local text log.")
        # Critical: only this user-driven method can choose a source.
        self._path = candidate.absolute()
        return self.inspect()

    def _read_tail(self) -> tuple[list[str], bool]:
        path = self._path
        if path is None:
            return [], False
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("The selected log is no longer a regular file.")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(path, flags), "rb") as fh:
            info = os.fstat(fh.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("The selected log is no longer a regular file.")
            size = info.st_size
            first = fh.read(2)
            encoding = "utf-16-le" if first == b"\xff\xfe" else "utf-16-be" if first == b"\xfe\xff" else "utf-8-sig"
            offset = max(0, size - _MAX_BYTES)
            if encoding.startswith("utf-16"):
                offset += offset % 2
            fh.seek(offset)
            payload = fh.read(_MAX_BYTES)
        if encoding == "utf-8-sig" and b"\x00" in payload[:4096]:
            raise ValueError("Choose a UTF-8 or UTF-16 text log.")
        decoded = payload.decode(encoding, errors="replace").lstrip("\ufeff")
        if offset:
            decoded = decoded.partition("\n")[2]  # Start at a whole decoded line.
        lines = decoded.splitlines()
        return lines[-_MAX_LINES:], bool(offset or len(lines) > _MAX_LINES)

    def inspect(self, query: str = "", level: str = "ALL") -> dict:
        level = level.upper()
        if level not in ("ALL", *_LEVELS):
            raise ValueError("Unknown log severity filter.")
        folded = query[:180].casefold()
        if self._path is None:
            return {"ready": False, "source": "", "rows": [], "summary": "Open a local log to inspect it.", "counts": {}, "findings": []}
        try:
            lines, truncated = self._read_tail()
        except (OSError, ValueError) as exc:
            return {"ready": False, "source": self._path.name, "rows": [], "summary": f"Could not read selected log: {type(exc).__name__}.", "counts": {}, "findings": []}
        rows, groups = [], Counter()
        severities = Counter()
        for seq, raw in enumerate(lines, 1):
            matched = _LINE.match(redact(raw[:6000]))
            if not matched:
                continue
            row = matched.groupdict()
            if raw.lstrip().startswith("{"):
                try:
                    candidate = json.loads(raw) if len(raw) <= 6000 else None
                except (ValueError, RecursionError):
                    candidate = None
                if isinstance(candidate, dict):
                    msg = next((candidate[k] for k in ("message", "reason", "event")
                                if isinstance(candidate.get(k), str)), "")
                    row = {"time": redact(str(candidate.get("timestamp") or candidate.get("time") or ""))[:42],
                           "level": str(candidate.get("level") or candidate.get("severity") or "OTHER"),
                           "message": redact(msg)} if msg else row
            severity = (row["level"] or "OTHER").upper()
            severity = {"WARN": "WARNING", "FATAL": "CRITICAL"}.get(severity, severity)
            severity = severity if severity in _LEVELS else "OTHER"
            msg = row["message"][:480]
            if level != "ALL" and severity != level:
                continue
            row_time = row["time"] or ""
            if folded and folded not in f"{row_time} {severity} {msg}".casefold():
                continue
            severities[severity] += 1
            for name, pattern in _GROUPS:
                if pattern.search(msg):
                    groups[name] += 1
            rows.append({"sequence": f"L{seq:04d}", "time": row_time, "level": severity, "message": msg})
        noun = "recent matching log lines" if truncated else "matching log lines"
        errors, warnings = severities['ERROR'] + severities['CRITICAL'], severities['WARNING']
        summary = f"{len(rows)} {noun}; {errors} {'error' if errors == 1 else 'errors'}, {warnings} {'warning' if warnings == 1 else 'warnings'}."
        if len(rows) > _MAX_VISIBLE:
            summary += f" Showing latest {_MAX_VISIBLE}."
        return {"ready": True, "source": self._path.name, "rows": rows[-_MAX_VISIBLE:], "summary": summary,
                "counts": dict(severities), "findings": [{"category": name, "count": count} for name, count in groups.most_common()],
                "truncated": truncated, "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

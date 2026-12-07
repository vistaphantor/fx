import json

import pytest

from src.desktop.controller import DesktopController, parse_tool_plan
from src.desktop.logs import LogLab, redact


class FakeModel:
    def __init__(self, responses=()):
        self.responses = iter(responses)
        self.requests = []

    def load(self, path):
        return {"loaded": True, "training_stage": "unit test"}

    def generate(self, turns):
        self.requests.append(turns)
        return next(self.responses)


def write_log(tmp_path):
    log = tmp_path / "fx.log"
    log.write_text(
        "2026-12-07 10:00:00 INFO dashboard starting\n"
        "2026-12-07 10:02:00,001 WARNING bridge not ready login=12345\n"
        "2026-12-07T10:03:01Z ERROR LIVE ORDER REJECTED retcode=10027 token=abc123\n",
        encoding="utf-8",
    )
    return log


def test_log_workspace_filters_and_redacts(tmp_path):
    logs = LogLab()
    assert not logs.inspect()["ready"]
    summary = logs.select(str(write_log(tmp_path)))
    assert summary["counts"] == {"INFO": 1, "WARNING": 1, "ERROR": 1}
    match = logs.inspect(query="retcode", level="ERROR")
    assert [r["sequence"] for r in match["rows"]] == ["L0003"]
    assert "10027" in match["rows"][0]["message"]
    assert "abc123" not in json.dumps(summary)
    assert "12345" not in json.dumps(summary)
    assert "https://user:secret@example.com" not in redact("https://user:secret@example.com")
    assert "[redacted]" in redact('Authorization: Bearer my_auth_token')


def test_explicit_logs_work_before_model_is_loaded(tmp_path):
    model = FakeModel()
    controller = DesktopController(tmp_path, model=model)
    controller.set_log(str(write_log(tmp_path)))
    events = []
    answer = controller.ask("/logs Explain", tools=False, emit=events.append)
    assert "1 error" in answer and "10027" in answer and "abc123" not in answer
    assert "Next check" in answer and not model.requests
    assert [e["phase"] for e in events] == [
        "Request", "Routing", "Tool request", "Validation", "Execution", "Result", "Answer"
    ]
    file = tmp_path / "trace.json"
    controller.export_trace(str(file))
    exported = json.loads(file.read_text(encoding="utf-8"))
    assert len({v["turn_id"] for v in exported["events"]}) == 1
    assert "abc123" not in file.read_text(encoding="utf-8")


def test_model_proposed_tool_runs_once_and_answer_is_labelled(tmp_path):
    model = FakeModel(['{"tool":"inspect_logs"}', "Looks like an automated-trading restriction."])
    controller = DesktopController(tmp_path, model=model)
    controller.set_log(str(write_log(tmp_path)))
    assert controller.set_bundle("unit-mock")["ok"]
    events = []
    answer = controller.ask("Why is the bot blocked?", tools=True, emit=events.append)
    assert "VistaAI interpretation (unverified)" in answer
    assert [e["phase"] for e in events].count("Execution") == 1
    assert "abc123" not in repr(model.requests) and "10027" in repr(model.requests)


@pytest.mark.parametrize("bad", [
    '{"tool":"powershell"}', '{"tool":"inspect_logs","path":"C:/outside.txt"}',
    '{"tool":"bot_status","tool":"inspect_logs"}', '{"tool":[]}', "JSON: {}",
])
def test_unlisted_tools_and_arguments_never_execute(tmp_path, bad):
    with pytest.raises(ValueError):
        parse_tool_plan(bad)
    controller = DesktopController(tmp_path, model=FakeModel([bad]))
    controller.set_bundle("unit-mock")
    events = []
    assert "No tool ran" in controller.ask("Bad request", tools=True, emit=events.append)
    assert not any(e["phase"] == "Execution" for e in events)


def test_plain_chat_keeps_complete_role_pairs(tmp_path):
    model = FakeModel([f"answer {i}" for i in range(8)])
    controller = DesktopController(tmp_path, model=model)
    controller.set_bundle("unit-mock")
    for i in range(8):
        controller.ask(f"message {i}", tools=False, emit=lambda e: None)
    assert model.requests[-1][0][0] == "user"
    assert model.requests[-1][-1] == ("user", "message 7")


def test_log_tail_supports_utf16_and_structured_json_without_leaking(tmp_path):
    log = tmp_path / "broker.log"
    rows = "2026-12-07 10:03:01 ERROR order rejected token=hidden\n" * 7000
    log.write_text(rows, encoding="utf-16")
    lab = LogLab()
    result = lab.select(str(log))
    assert result["ready"] and result["truncated"]
    assert len(result["rows"]) == 200
    assert all(x["level"] == "ERROR" and "hidden" not in x["message"] for x in result["rows"])
    log.write_text('{"timestamp":"2026-12-07T10:00:00Z","level":"ERROR","event":"order reject","secret":"hidden"}', encoding="utf-8")
    result = lab.inspect()
    assert result["rows"][0]["message"] == "order reject"
    assert "hidden" not in json.dumps(result)


def _release_record(value="+0.4%", *, at="2025-01-15T08:30:00-05:00", status="live", verified=True):
    return {"field": "headline", "value": value, "status": status, "verified": verified,
            "source_id": "release-508", "available_at": at}


def _snapshot(**records):
    return {"schema": "vista.release-evidence.v1", "field": "headline",
            "as_of": "2025-01-15T13:31:00Z", "records": records}


def test_release_reader_as_of_correction_and_no_model(tmp_path):
    model = FakeModel()
    controller = DesktopController(tmp_path, model=model)
    assert "No release evidence selected" in controller.ask("/figures", tools=False, emit=lambda e: None)
    assert controller.set_bundle("unit-mock")["ok"]
    snapshot = _snapshot(A=_release_record("+0.2%", status="prior"),
                         B=_release_record(),
                         C=_release_record("+0.7%", at="2025-01-15T13:31:01Z"),
                         D=_release_record("+0.8%", verified=False))
    source = tmp_path / "release.json"
    source.write_text(json.dumps(snapshot), encoding="utf-8")
    evidence = controller.select_release(str(source))
    assert evidence.value == "+0.4%" and evidence.slot == "B"
    assert evidence.available_at == "2025-01-15T13:30:00Z"
    phases = []
    result = controller.ask("/figures", tools=True, emit=phases.append)
    assert "source snapshot attestation" in result
    assert "+0.4%" in result and "+0.7%" not in result and "+0.8%" not in result
    assert not model.requests and not any(p["phase"] == "Generation" for p in phases)


def test_release_reader_missing_conflicting_and_cutoff_rules():
    from src.desktop import evidence
    before = _snapshot(A=_release_record(at="2025-01-15T13:31:01Z"))
    assert evidence.resolve(before).status == "unavailable"
    at_cutoff = _snapshot(A=_release_record(at="2025-01-15T13:31:00Z"))
    assert evidence.resolve(at_cutoff).status == "ready"
    conflict = _snapshot(A=_release_record(), B=_release_record("+0.5%"))
    result = evidence.resolve(conflict)
    assert result.value is None and result.status == "conflict" and "+0.5%" not in result.summary()
    assert evidence.demo().example and "Synthetic example" in evidence.demo().summary()


@pytest.mark.parametrize("invalid", [
    {"value": "+0.4"}, {"verified": 1}, {"field": ["headline"]},
    {"available_at": "2025-01-15T13:30:00"}, {"source_id": "file:///etc/passwd"},
])
def test_release_reader_rejects_unbounded_or_wrong_fields(invalid):
    from src.desktop import evidence
    with pytest.raises(ValueError):
        evidence.resolve(_snapshot(A={**_release_record(), **invalid}))


def test_release_replaces_state_even_when_invalid(tmp_path):
    model = FakeModel()
    controller = DesktopController(tmp_path, model=model)
    controller.release_demo()
    bad = tmp_path / "bad.json"
    bad.write_text('{"schema":"vista.release-evidence.v1","schema":"duplicate"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        controller.select_release(str(bad))
    assert "No release evidence selected" in controller.ask("/figures", tools=False, emit=lambda e: None)
    bad.write_bytes(b" " * 8193)
    with pytest.raises(ValueError, match="8 KiB"):
        controller.select_release(str(bad))


def test_model_may_request_evidence_but_cannot_change_it_or_choose_file(tmp_path):
    model = FakeModel(['{"tool":"release_evidence"}'])
    controller = DesktopController(tmp_path, model=model)
    controller.release_demo()
    controller.set_bundle("unit-mock")
    assert "+0.4%" in controller.ask("What is the figure?", tools=True, emit=lambda e: None)
    assert len(model.requests) == 1  # Routing only, no generation over values.
    with pytest.raises(ValueError):
        parse_tool_plan('{"tool":"release_evidence","path":"outside.json"}')

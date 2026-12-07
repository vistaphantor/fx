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

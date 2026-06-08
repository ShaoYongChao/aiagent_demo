from app.schemas.agent import StepRecord


def test_step_record_as_log_line():
    record = StepRecord(thought="t", action="a", observation="o", status="success")
    assert record.as_log_line() == "Thought: t | Action: a | Observation: o"


def test_step_record_supports_copy_with_update():
    record = StepRecord(thought="t", action="a", observation="o", status="success")
    updated = record.model_copy(update={"status": "failure"})
    assert updated.status == "failure"
    assert record.status == "success"

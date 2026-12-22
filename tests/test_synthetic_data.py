import json
from pathlib import Path

def test_synthetic_fixtures_are_valid_jsonl_and_use_test_domains():
    path = Path(__file__).resolve().parents[1] / "data" / "synthetic_test_data.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(records) >= 4
    assert all(record["ticket_id"].startswith("SYN-") for record in records)
    combined = " ".join(record["message"] for record in records)
    assert "example.test" in combined
    assert "ORD-TEST-" in combined

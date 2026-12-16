import importlib
import json
from uuid import uuid4

from fastapi.testclient import TestClient


def test_chat_billing_is_local_opt_in_and_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: False)
    api = importlib.import_module("api.main")
    client = TestClient(api.app)  # do not run the paid service lifespan
    payload = {"user_id": "demo-user", "conv_id": "one", "rail_task_id": str(uuid4()),
               "message": "订单号 DEMO1001，支付日期2026-11-01"}
    monkeypatch.delenv("ECHORAIL_DIR", raising=False)
    assert client.post("/chat", json=payload).status_code == 503
    monkeypatch.setenv("ECHORAIL_DIR", str(tmp_path))
    assert client.post("/chat", json={**payload, "user_id": "other"}).status_code == 422
    first = client.post("/chat", json=payload)
    assert first.status_code == 200
    result = first.json()
    assert result["agent_types"] == ["fields", "billing_lookup"]
    assert result["tools_used"] == ["lookup_order", "lookup_transactions"]
    assert result["workflow"]["answer"]["review_required"] and not result["escalated"]
    assert "未执行退款" in result["response"] and "2026-11-01" not in json.dumps(result)
    db = tmp_path / "rail-support.sqlite3"
    before = db.read_bytes()
    assert client.post("/chat", json=payload).json()["workflow"] == result["workflow"]
    assert client.post("/chat", json={**payload, "message": "订单号 DEMO2001"}).status_code == 409
    assert before == db.read_bytes()

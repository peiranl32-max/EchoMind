"""Offline CLI. The web command also uses a fresh inventory and journal."""
import argparse
import json
import os
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from .replay import compare, replay


def demo(directory, config=None):
    from workflows.hospital_booking import HospitalBooking
    from .applications import hospital, prepare_reschedule, support
    from .runtime import Runtime

    directory.mkdir(parents=True, exist_ok=False)
    config = config or {}
    inventory = HospitalBooking(today=date(2026, 12, 11))
    db = directory / "tasks.sqlite3"
    app = hospital(inventory).configured(config.get("hospital", {}))
    facts = prepare_reschedule(inventory)
    move = Runtime(db, app).start("move", facts)
    if move["status"] != "approval" or move["approval"]["arguments"] != facts:
        raise RuntimeError("Expected approval of the simulated move")
    # This isolated fixture deliberately simulates a human clicking confirm.
    moved = Runtime(db, app).resume("move", approve=True, approval_key=move["approval"]["key"])
    billing = Runtime(db, support().configured(config.get("support", {}))).start("bill", {
        "user_id": "demo-user", "message": "订单号 DEMO1001，支付金额99元，支付宝，支付日期2026-11-01",
    })
    if not all(row["status"] == "completed" and row["answer"].get("ok") for row in (moved, billing)):
        raise RuntimeError("A demo task did not finish, inspect its saved journal")
    return {"simulation": True, "paid_calls": 0, "db": str(db), "move": moved, "bill": billing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("demo")
    run.add_argument("directory", type=Path)
    run.add_argument("--config", type=Path)
    view = commands.add_parser("replay")
    view.add_argument("db", type=Path)
    view.add_argument("task_id")
    view.add_argument("--compare-db", type=Path)
    web = commands.add_parser("web")
    web.add_argument("--port", type=int, default=8012)
    args = parser.parse_args()
    if args.command == "demo":
        config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
        if not isinstance(config, dict) or config.keys() - {"support", "hospital"}:
            parser.error("Expected policies for support or hospital")
        result = demo(args.directory, config)
    elif args.command == "replay":
        result = replay(args.db, args.task_id)
        if args.compare_db:
            result = compare(result, replay(args.compare_db, args.task_id))
    else:
        os.environ["ECHOMIND_HOSPITAL_PUBLIC_SCHEDULE_ENABLED"] = "false"
        import uvicorn
        from api.hospital_demo import create_app
        with TemporaryDirectory(prefix="rail-offline-") as root:
            uvicorn.run(create_app(rail_directory=root), host="127.0.0.1", port=args.port, access_log=False)
        return
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

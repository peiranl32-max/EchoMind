"""Replay hospital routing decisions using only allowlisted policy inputs."""

import argparse
import json
import logging
import os
from pathlib import Path
from uuid import UUID

from evaluation.routing_policy.journal import Journal, fingerprint, now, number


INTENT_ROLES = {
    "navigation": "navigation", "availability": "availability", "booking": "booking",
    "cancel": "booking", "reschedule": "booking", "visit": "navigation",
}
ROLES = frozenset(INTENT_ROLES.values())
_FINGERPRINT_FILES = (
    "evaluation/routing_policy/hospital.py", "workflows/hospital_agents.py", "workflows/hospital_language.py",
)
_LOG = logging.getLogger(__name__)


def select_route(intent, supporting_intents, eligible, penalties, *, threshold=0.5):
    primary = INTENT_ROLES[intent]
    confidence = 1.0
    if eligible and not supporting_intents:
        if penalties.get("navigation", 0) >= threshold > penalties.get("availability", 0):
            primary = "availability"
        confidence -= penalties.get(primary, 0)
    supporting = list(dict.fromkeys(INTENT_ROLES[item] for item in supporting_intents
                                    if INTENT_ROLES[item] != primary))
    return {"primary": primary, "supporting": supporting, "confidence": confidence}


def open_hospital_journal():
    directory = os.getenv("ECHOMIND_HOSPITAL_ROUTING_LOG_DIR", "").strip()
    if directory and directory.lower() != "off":
        try:
            return Journal(directory, code_hash=fingerprint(_FINGERPRINT_FILES))
        except OSError:
            _LOG.warning("Hospital route journal unavailable")
    return None


def record_route(journal, request_id, features, route, *, complete, truncated):
    """Persist the selection and outcome together. All fields are constructed by the application."""
    if journal is None:
        return
    try:
        journal.append({
            "schema_version": 1, "kind": "hospital_route", "timestamp": now(),
            "request_id": request_id, "routing_code_sha256": journal.code_hash,
            "features": features,
            "selected": {"primary": route["primary_agent"], "supporting": route["supporting_agents"],
                         "confidence": route["routing_confidence"]},
            "outcome": {"actual": [item for item in route["actual_agents"] if item in ROLES],
                        "complete": complete, "truncated": truncated},
        })
    except (OSError, ValueError):
        journal.failed()


def replay(path, *, threshold=0.5):
    results = {"matched": 0, "changed": 0, "invalid_rows": 0, "changes": []}
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            try:
                row = json.loads(line)
                if row["schema_version"] != 1 or row["kind"] != "hospital_route":
                    raise ValueError("Unknown event format")
                features = row["features"]
                request_id = str(UUID(row["request_id"]))
                if (type(features["eligible"]) is not bool or not isinstance(features["supporting_intents"], list)
                        or any(role not in ROLES or number(score, maximum=1) is None
                               for role, score in features["penalties"].items())):
                    raise ValueError("Invalid routing features")
                predicted = select_route(**features, threshold=threshold)
                if predicted == row["selected"]:
                    results["matched"] += 1
                else:
                    results["changed"] += 1
                    if len(results["changes"]) < 50:
                        results["changes"].append({"request_id": request_id, "replayed": predicted})
            except (KeyError, TypeError, ValueError, AttributeError):
                results["invalid_rows"] += 1
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if number(args.threshold, minimum=0.01, maximum=1) is None:
        parser.error("--threshold must be between 0.01 and 1")
    output = replay(args.journal, threshold=args.threshold)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return int(output["invalid_rows"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())

"""Optional source-backed τ² Retail check. No downloads, external LLMs or credentials.

Only the exact pinned public checkout can be used. Load the retail schema and
business methods independently of the upstream LLM, voice and web packages.
"""
import ast
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from echorail.journal import digest

REVISION = "c93a1616fa14a7a9fb1a4ff61bb426ba116b4199"
DATA = "data/tau2/domains/retail/"
SRC = "src/tau2/domains/retail/"
HASHES = {
    DATA + "db.json": "413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765",
    DATA + "split_tasks.json": "ed0580ec52575b63fbf76568af42490da6ee7783ecb4aa81af46961291358f20",
    DATA + "tasks.json": "8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8",
    SRC + "data_model.py": "f5ad09590953855cc49d2ab2ad5c0594be408cae74d1500fb278e5a6bf2c50d6",
    SRC + "tools.py": "d0a9afdd44dbb1e7b1b4d19e0acf8ba9e3c99db78f775383a4b63fe5b0ccf52a",
    "src/tau2/utils/text_match.py": "7580b760a4dd88d986e720f45df33b0fc1fafaa44a780d41ce0b6e108f38065a",
}


def verified(root):
    result = {}
    for name, expected in HASHES.items():
        raw = (Path(root) / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Wrong upstream file " + name)
        result[name] = raw
    return result


def load(root):
    """Isolate pinned retail method bodies. No model text is interpreted as code."""
    files = verified(root)
    from pydantic import BaseModel

    # Bypass only toolkit registration, regional UI descriptions and global data paths.
    class Toolkit:
        def __init__(self, db):
            self.db = db

    env = {"__name__": __name__, "DB": BaseModel, "ToolKitBase": Toolkit, "Tool": object,
           "DomainRegionalSettings": object}
    writes = set()
    for name in ("src/tau2/utils/text_match.py", SRC + "data_model.py", SRC + "tools.py"):
        tree = ast.parse(files[name], filename=name)
        tree.body = [n for n in tree.body if not isinstance(n, ast.If) and
                     not (isinstance(n, ast.ImportFrom) and (n.module or "").startswith("tau2."))]
        for cls in tree.body:
            if isinstance(cls, ast.ClassDef) and cls.name == "RetailTools":
                for method in cls.body:
                    if isinstance(method, ast.FunctionDef) and method.decorator_list:
                        if ast.unparse(method.decorator_list[0]) == "is_tool(ToolType.WRITE)":
                            writes.add(method.name)
                        method.decorator_list.clear()
        exec(compile(tree, name, "exec", dont_inherit=True), env)
    db = env["RetailDB"].model_validate_json(files[DATA + "db.json"])
    tasks = {r["id"]: r for r in json.loads(files[DATA + "tasks.json"])}
    test = json.loads(files[DATA + "split_tasks.json"])["test"]

    class Session:
        def __init__(self, actions):
            self.tools = env["RetailTools"](db.model_copy(deep=True))
            self.actions = actions

        def call(self, index):
            # Actions and arguments always come from the hash-checked test file.
            action = self.actions[index]
            try:
                value = getattr(self.tools, action["name"])(**deepcopy(action["arguments"]))
            except ValueError as exc:
                # These references contain failed attempts followed by a different action.
                misses = {"38_0", "39_0", "55_0", "68_0"}
                if not ((action["action_id"] in misses and str(exc) == "User not found")
                        or (action["action_id"] == "64_6" and
                            str(exc) == "Non-delivered order cannot be exchanged")):
                    raise
                return {"error": str(exc)}
            return {"hash": digest(value.model_dump(mode="json") if isinstance(value, BaseModel) else value)}

        def state(self):
            return digest(self.tools.db.model_dump(mode="json"))

    def factory(task):
        return Session(tasks[task]["evaluation_criteria"]["actions"])

    records = []
    for task in test:
        if tasks[task]["initial_state"] is not None:
            raise ValueError("Task needs additional initialization")
        session = factory(task)
        steps = []
        for index, action in enumerate(session.actions):
            steps.append({"name": action["name"], "arguments_hash": digest(action["arguments"]),
                          "write": action["name"] in writes, "result": session.call(index)})
        records.append({"id": task, "steps": steps, "final_state": session.state()})
    return {"revision": REVISION, "split": "retail/test", "records": records}, factory

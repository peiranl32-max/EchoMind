"""Business-independent contracts. Only the host registers tools or grants permissions."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from typing import Callable


@dataclass(frozen=True)
class Decision:
    tool: str | None = None
    arguments: dict = field(default_factory=dict)
    answer: dict | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    delegate: str | None = None
    handoff: dict = field(default_factory=dict)

    def validate(self):
        if sum(x is not None for x in (self.answer, self.tool, self.delegate)) != 1:
            raise ValueError("Expected exactly one action")
        for name in (self.tool, self.delegate):
            if name is not None and (not isinstance(name, str) or not name):
                raise ValueError("Invalid action")
        if self.answer is not None and not isinstance(self.answer, dict):
            raise ValueError("Expected a structured answer")
        for payload, action in ((self.arguments, self.tool), (self.handoff, self.delegate)):
            if not isinstance(payload, dict) or (payload and not action):
                raise ValueError("Unexpected action payload")
        for count in (self.input_tokens, self.output_tokens):
            if count is not None and (type(count) is not int or count < 0):
                raise ValueError("Invalid token count")


@dataclass(frozen=True)
class Tool:
    call: Callable[[dict, str], dict]
    write: bool = False
    # Return a receipt, or None only if re-dispatch is safe. Raise on ambiguity.
    reconcile: Callable[[dict, str], dict | None] | None = None
    schema: dict[str, type] = field(default_factory=dict)
    bind: Callable[[dict, dict], bool] | None = None

    def accepts(self, args, facts):
        try:
            return (self.schema.keys() == args.keys()
                    and all(type(args[k]) is t for k, t in self.schema.items())
                    and (self.bind is None or self.bind(args, facts) is True))
        except Exception:
            return False  # fail closed on missing facts or a failed scope check


@dataclass(frozen=True)
class Policy:
    allowed_tools: tuple[str, ...]
    approval_required: tuple[str, ...] = ()
    max_steps: int = 15
    max_tool_calls: int = 20
    timeout_seconds: float = 60
    max_retries: int = 2
    duplicate_detection: bool = True
    context_budget: int = 2048

    def __post_init__(self):
        for key in ("allowed_tools", "approval_required"):
            names = getattr(self, key)
            if not isinstance(names, (tuple, list)) or not all(isinstance(n, str) and n for n in names):
                raise ValueError("Expected tool names")
            object.__setattr__(self, key, tuple(names))
        if not set(self.approval_required) <= set(self.allowed_tools):
            raise ValueError("Approval list must be a subset of allowed tools")
        for n, lower in ((self.max_steps, 1), (self.max_tool_calls, 0),
                         (self.max_retries, 0), (self.context_budget, 1)):
            if type(n) is not int or n < lower:
                raise ValueError("Invalid budget")
        if (type(self.timeout_seconds) not in (int, float) or not isfinite(self.timeout_seconds)
                or self.timeout_seconds <= 0 or type(self.duplicate_detection) is not bool):
            raise ValueError("Invalid execution policy")


@dataclass(frozen=True)
class Role:
    model: Callable[[dict], Decision]
    policy: Policy
    fact_keys: tuple[str, ...]


@dataclass(frozen=True)
class Application:
    name: str
    role: str
    model: Callable[[dict], Decision]
    tools: dict[str, Tool]
    policy: Policy
    version: str = "1"
    delegates: dict[str, Role] = field(default_factory=dict)

    def __post_init__(self):
        if not self.name or not self.role or not self.version or self.role in self.delegates:
            raise ValueError("Invalid application or role")
        for policy in [self.policy, *(role.policy for role in self.delegates.values())]:
            if not set(policy.allowed_tools) <= self.tools.keys():
                raise ValueError("Unregistered tool in policy")

    def configured(self, overrides: dict) -> Application:
        """Trusted host configuration by role. Cannot add grants or drop write approvals."""
        values = {}
        for name, patch in overrides.items():
            old = self.policy if name == self.role else self.delegates[name].policy
            new = replace(old, **patch)
            if (not set(new.allowed_tools) <= set(old.allowed_tools)
                    or (set(old.approval_required) & set(new.allowed_tools)) - set(new.approval_required)):
                raise ValueError("Configuration cannot weaken access controls")
            values[name] = new
        return replace(self, policy=values.get(self.role, self.policy),
                       delegates={k: replace(r, policy=values.get(k, r.policy)) for k, r in self.delegates.items()})

    def manifest(self):
        """The host must bump version when an implementation or model changes."""
        return {
            "name": self.name, "version": self.version, "role": self.role, "policy": asdict(self.policy),
            "delegates": {k: {"policy": asdict(r.policy), "facts": r.fact_keys} for k, r in self.delegates.items()},
            "tools": {k: {"write": t.write, "reconcile": t.reconcile is not None, "bind": t.bind is not None,
                          "schema": {arg: typ.__name__ for arg, typ in t.schema.items()}}
                      for k, t in self.tools.items()},
        }

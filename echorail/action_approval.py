"""Single-dialogue approval for one concrete proposed tool call."""
from dataclasses import dataclass
from .journal import digest


def call_key(identity, call):
    return digest([identity, call.id, call.name, call.arguments])


@dataclass(frozen=True)
class PendingAction:
    key: str
    prompt: str
    call: object

    @classmethod
    def freeze(cls, identity, call, prompt):
        if not identity or not prompt:
            raise ValueError("missing approval context")
        return cls(call_key(identity, call), prompt, call.model_copy(deep=True))

    def matches(self, identity, previous):
        return (getattr(previous, "role", None) == "assistant"
                and not getattr(previous, "tool_calls", None)
                and previous.content == self.prompt and self.key == call_key(identity, self.call))


class DispatchPermit:
    """Bind one authorized dispatch to its actor, call ID, name and complete arguments."""
    def __init__(self):
        self.key = None

    def issue(self, identity, call):
        if self.key is not None:
            raise ValueError("previous dispatch outstanding")
        self.key = call_key(identity, call)

    def consume(self, identity, call):
        key, self.key = self.key, None
        if key is None or key != call_key(identity, call):
            raise ValueError("stale or modified dispatch")

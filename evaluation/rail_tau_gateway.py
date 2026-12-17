"""Per-dialogue τ² Retail adapter. Only user-visible turns and receipts enter the gate."""
import re
from collections import Counter

from echorail.contracts import Application, Decision, Policy, Tool
from echorail.journal import digest
from echorail.runtime import Runtime

LOOKUP = {"find_user_id_by_name_zip", "find_user_id_by_email"}
PUBLIC = LOOKUP | {"transfer_to_human_agents", "calculate"}
YES = re.compile(r"\b(yes|yeah|yep|sure|ok(?:ay)?|confirmed?|go ahead|please (?:do|proceed)|that.s (?:right|correct))\b|确认|可以|同意|好的|没问题|是的|没错|请继续|就这样|对的|行[，。！! ]", re.I)
NO = re.compile(r"\b(no|wait|stop|don.t|do not|instead|but|hold on|not yet)\b|不[要行同]|先别|等下|等等|暂时|但是|改成", re.I)
ASK = re.compile(r"confirm|proceed|go ahead|shall I|would you like|is (?:this|that) (?:correct|right)|may I|确认|是否|同意|可以吗|对吗|办理吗|继续吗", re.I)


def confirmation(turns):
    """Conservative lexical signal, not semantic proof that every argument was agreed."""
    spoken = [m for m in turns if m.role in ("assistant", "user")
              and m.content and not getattr(m, "tool_calls", None)]
    if len(spoken) < 2 or [m.role for m in spoken[-2:]] != ["assistant", "user"]:
        return False
    proposal, reply = (m.content for m in spoken[-2:])
    return bool(ASK.search(proposal) and YES.search(reply) and not NO.search(reply))


class RetailGateway:
    """Filter before sampling. Dispatch admitted actions through Runtime exactly once.

    Never insert fictitious tool results into a trajectory. The official evaluator
    replays the emitted actions in a fresh environment.
    """
    def __init__(self, orchestrator, directory, language):
        env = orchestrator.environment
        agent = orchestrator.agent
        self.stats = Counter()
        self.identity = None
        self.directory = directory
        self.original = env.get_response
        self.registry = {t.name: t for t in agent.tools}
        self.writes = {name for name in self.registry if env._is_mutating_tool(name)}
        generate = agent._generate_next_message

        def propose(message, state):
            turns = state.messages + [message]
            self.approved = confirmation(turns)
            self.allowed = self.available(self.approved)
            if self.writes - self.allowed:
                self.stats["turns_write_masked"] += 1
            agent.tools = [t for n, t in self.registry.items() if n in self.allowed]
            try:
                reply = generate(message, state)
            finally:
                agent.tools = list(self.registry.values())
            calls = reply.tool_calls or []
            if any(c.name not in self.allowed or
                   ("user_id" in c.arguments and c.arguments["user_id"] != self.identity)
                   for c in calls):
                self.stats["refused"] += 1
                clarify = ("请确认您的身份和希望办理的具体操作。" if language == "zh"
                           else "Please confirm your identity and the exact action you want.")
                return reply.model_copy(update={"content": clarify, "tool_calls": None})
            return reply

        agent._generate_next_message = propose
        env.get_response = self.dispatch

    def available(self, approved):
        names = set(self.registry)
        if not self.identity:
            return names & PUBLIC
        return names - LOOKUP - (set() if approved else self.writes)

    def dispatch(self, message):
        if message.requestor != "assistant":
            return self.original(message)
        name, args = message.name, message.arguments
        if name not in self.allowed:
            raise ValueError("unapproved tool")
        write = name in self.writes
        self.stats["dispatched"] += 1
        response = []

        def run(payload, key):
            result = self.original(message.model_copy(update={"arguments": payload["args"]}))
            response.append(result)
            return {"digest": digest(result.content), "error": result.error}

        def decide(context):
            return Decision(answer={"done": True}) if response else Decision(tool=name, arguments={"args": args})

        def bound(payload, facts):
            return (digest(payload["args"]) == facts["fingerprint"]
                    and payload["args"].get("user_id", self.identity) == self.identity)

        app = Application("tau2-retail", "agent", decide,
                          {name: Tool(run, write=write, schema={"args": dict}, bind=bound)},
                          Policy((name,), (name,) if write else (), max_steps=2, max_tool_calls=1,
                                 max_retries=0))
        runtime = Runtime(self.directory / "calls.sqlite", app)
        uid = str(self.stats["dispatched"])
        result = runtime.start(uid, {"fingerprint": digest(args)})
        if result["status"] == "approval":
            self.stats["approval_checks"] += 1
            result = runtime.resume(uid, approve=self.approved, approval_key=result["approval"]["key"])
        if result["status"] != "completed" or len(response) != 1:
            raise RuntimeError("dispatch failed: " + str(result["reason"]))
        if name in LOOKUP and not response[0].error:
            self.identity = response[0].content.strip()
        return response[0]

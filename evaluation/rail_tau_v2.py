"""Retail v2. Stage a specific write, repair a bad proposal, cap repeated questions."""
from collections import Counter
import json
import re

from echorail.action_approval import DispatchPermit, PendingAction
from echorail.journal import digest
from evaluation.rail_tau_consent import FIELDS, LABELS, REASONS, describe, interpret
from evaluation.rail_tau_gateway import LOOKUP, PUBLIC, RetailGateway

TRANSFER = "transfer_to_human_agents"
PROFILE = "get_user_details"
ORDER = "get_order_details"
GUIDE = """
A tool call that changes data is a DRAFT. Once you know all required values propose
that tool directly. The host will show every parameter and obtain explicit confirmation
BEFORE dispatch. Do not separately ask for final approval or claim success before a
successful result. Use one tool per turn. After authentication read the profile, then
the relevant order before proposing a change. Never guess missing IDs.
"""


def recovery_hint(name, message):
    """No raw provider output or untrusted tool text is copied into a system instruction."""
    error = (message or "").lower()
    if name in LOOKUP:
        return "Check email or ask for name and ZIP. Do not retry identical lookup arguments."
    if "balance" in error or "payment" in error:
        return "Check the allowed payment methods and refund policy. Ask before changing the method."
    if "item" in error or "available" in error:
        return "Recheck item IDs, quantities and stock. Ask about alternatives before drafting again."
    return "Inspect the current status and correct the request. Do not repeat the failed call."


class RetailGatewayV2(RetailGateway):
    def __init__(self, orchestrator, directory, language):
        self.agent = orchestrator.agent
        self.generate = self.agent._generate_next_message
        super().__init__(orchestrator, directory, language)
        self.agent._generate_next_message = self.propose
        self.zh = language == "zh"
        self.profile = None
        self.orders = {}
        self.pending = None
        self.permit = DispatchPermit()
        self.approved = False
        self.failed = set()
        self.completed = set()
        self.declined = set()
        self.feedback = ""
        self.repair_left = 2
        self.unclear = 0
        self.stalled = 0
        self.handoff = None
        self.texts = Counter()
        self.queued_reads = []

    def tools_for_turn(self):
        names = set(self.registry)
        if not self.identity:
            return names & PUBLIC
        names -= LOOKUP
        if self.profile is None:
            return names & (PUBLIC | {PROFILE})
        if not self.orders:
            names -= self.writes - {"modify_user_address"}
        return names

    @property
    def methods(self):
        return (self.profile or {}).get("payment_methods", {})

    def validate(self, c):
        name, a = c.name, c.arguments
        if name not in self.allowed or c.requestor != "assistant":
            return "Use one currently available tool. Authenticate, read the profile and then the order."
        params = self.registry[name].params
        if a.keys() - params.model_fields.keys():
            return "Remove unknown fields. Follow the tool schema exactly."
        try:
            params.model_validate(a, strict=True)
        except ValueError:
            return "Supply all required fields with the correct types. Do not invent missing values."
        if "user_id" in a and a["user_id"] != self.identity:
            return "Use only the authenticated account."
        oid = a.get("order_id")
        if "order_id" in a and (not self.profile or oid not in self.profile.get("orders", [])):
            return "The order must belong to the authenticated profile. Check the profile's order IDs."
        key = digest([name, a])
        if key in self.failed:
            return "This exact call failed. Correct its arguments or explain the limitation."
        if name not in self.writes:
            return None
        if name not in LABELS or a.keys() - FIELDS.keys() or not self.identity:
            return "This operation cannot be safely described. Transfer for manual review."
        if key in self.completed or key in self.declined:
            return "Do not repeat an already completed or declined transaction."
        for k, value in a.items():
            for part in value if isinstance(value, list) else [value]:
                if not isinstance(part, str) or not part.isprintable() or (not part.strip() and k != "address2"):
                    return "Check empty fields and remove control characters."
        if oid:
            order = self.orders.get(oid)
            if not order or order.get("user_id") != self.identity:
                return "Read the matching order before editing it."
            status = "delivered" if "_delivered_" in name else "pending"
            if order.get("status") != status:
                return f"Only {status} orders support that operation. Check the policy."
            if "item_ids" in a:
                owned = Counter(i["item_id"] for i in order["items"])
                if not a["item_ids"] or Counter(a["item_ids"]) - owned:
                    return "Check the item IDs and quantities on this order."
                if "new_item_ids" in a and len(a["new_item_ids"]) != len(a["item_ids"]):
                    return "Each item must have one replacement."
        if "reason" in a and a["reason"] not in REASONS:
            return "Ask for a permitted cancellation reason."
        if "payment_method_id" in a and a["payment_method_id"] not in self.methods:
            return "Choose a payment method listed on the authenticated profile."
        return None

    def _sample(self, message, state, hint):
        # Work on a shallow state copy. The real history receives the input only once,
        # even when one in-memory repair is needed.
        sys = state.system_messages[0]
        instruction = sys.content + GUIDE + ("\nRecovery: " + hint if hint else "")
        patched = sys.model_copy(update={"content": instruction})
        temp = state.model_copy(update={"system_messages": [patched, *state.system_messages[1:]],
                                       "messages": list(state.messages)})
        self.agent.tools = [t for k, t in self.registry.items() if k in self.allowed]
        try:
            return self.generate(message, temp)
        finally:
            self.agent.tools = list(self.registry.values())

    def propose(self, message, state):
        previous = state.messages[-1] if state.messages else None
        self.allowed = self.tools_for_turn()
        self.approved = False
        reply = self._respond(message, state, previous)
        state.messages.extend(getattr(message, "tool_messages", None) or [message])
        return reply

    def _emit(self, call):
        from tau2.data_model.message import AssistantMessage
        self.permit.issue(self.identity, call)
        return AssistantMessage.text("", tool_calls=[call])

    def _say(self, zh, en):
        from tau2.data_model.message import AssistantMessage
        return AssistantMessage.text(zh if self.zh else en)

    def _exit(self):
        from tau2.data_model.message import ToolCall
        self.pending = None
        if self.handoff is None and TRANSFER in self.allowed:
            self.handoff = "pending"
            self.stats["escalations"] += 1
            return self._emit(ToolCall(id="rail_handoff", name=TRANSFER,
                                       arguments={"summary": "Repeated clarification or unavailable operation. Please review."}))
        if self.handoff == "sent":
            return self._say("正在为您转接人工客服，请稍候。",
                             "YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON.")
        return self._say("暂时无法完成此操作，请联系人工客服。", "I cannot complete that action. Please contact support.")

    def _respond(self, message, state, previous):
        if self.handoff:
            return self._exit()
        if self.queued_reads:
            # Each read is a distinct official action. Never continue a batch after
            # a failure, an intervening customer turn or a change in permissions.
            if message.role == "tool" and not message.error and not self.validate(self.queued_reads[0]):
                return self._emit(self.queued_reads.pop(0))
            self.queued_reads.clear()
        if self.pending:
            item, self.pending = self.pending, None
            if message.role != "user" or not item.matches(self.identity, previous):
                self.stats["stale"] += 1
                return self._exit()
            outcome = interpret(message.content, item.call, self.methods)
            self.stats[outcome] += 1
            if outcome == "approve":
                self.approved = True
                return self._emit(item.call)
            if outcome == "deny":
                self.declined.add(digest([item.call.name, item.call.arguments]))
                return self._say("已停止本次操作，未提交更改。还需要其他帮助吗？",
                                 "I have not submitted that change. Can I help with anything else?")
            if outcome == "unclear":
                if self.unclear:
                    return self._exit()
                self.unclear = 1
                prompt = ("请明确回复“确认”或“不确认”。" if self.zh else "Please reply yes or no. ") + item.prompt
                self.pending = PendingAction.freeze(self.identity, item.call, prompt)
                return self._say(prompt, prompt)
            self.declined.add(digest([item.call.name, item.call.arguments]))
            self.feedback = "The customer revised the draft. No write occurred. Resolve the revised request."

        hint, self.feedback = self.feedback, ""
        for attempt in range(2):
            reply = self._sample(message, state, hint)
            calls = reply.tool_calls or []
            if len(calls) > 1 and all(c.name in self.registry for c in calls):
                # Serialize independent lookups instead of repeatedly sampling the
                # same batch. Only the first write can become a draft. No writes
                # or identity changes are ever queued.
                if (all(c.name.startswith("get_") and c.name not in self.writes and
                        not self.validate(c) for c in calls)
                        and len({c.id for c in calls}) == len(calls)):
                    self.queued_reads = [c.model_copy(deep=True) for c in calls[1:]]
                    self.stats["read_batches"] += 1
                    calls = calls[:1]
                elif all(c.name in self.writes for c in calls) or all(c.name in LOOKUP for c in calls):
                    self.stats["split_proposals"] += 1
                    calls = calls[:1]
            if not calls and (reply.content or "").strip():
                text = re.sub(r"[\W_]+", "", reply.content.casefold())
                self.texts[text] += 1
                if self.texts[text] > 1:
                    self.stats["duplicate_text"] += 1
                    return self._exit()
                return reply
            problem = self.validate(calls[0]) if len(calls) == 1 else "Choose a single tool or answer in text."
            if not problem:
                call = calls[0]
                if attempt:
                    self.stats["repaired"] += 1
                if call.name not in self.writes:
                    return self._emit(call)
                prompt = describe(call, self.methods, self.zh)
                self.pending = PendingAction.freeze(self.identity, call, prompt)
                self.unclear = 0
                self.stats["drafts"] += 1
                return self._say(prompt, prompt)
            self.stats["refused"] += 1
            if attempt or not self.repair_left:
                break
            hint = problem
            self.repair_left -= 1
            self.stats["repairs"] += 1

        if self.stalled:
            return self._exit()
        self.stalled = 1
        self.stats["clarifications"] += 1
        if not self.identity:
            return self._say("请提供账户邮箱，或姓名和邮编以便核实身份。", "What is the account email, or your name and ZIP?")
        return self._say("无法核对刚才的操作。请说明需要处理的订单和具体变更。",
                         "I couldn't verify that request. Which order and change do you need?")

    def dispatch(self, message):
        if message.requestor != "assistant":
            return self.original(message)
        self.permit.consume(self.identity, message)
        name, args = message.name, message.arguments
        if name in self.writes and not self.approved:
            raise ValueError("missing approval")
        if self.validate(message):
            raise ValueError("invalidated dispatch")
        try:
            result = super().dispatch(message)
        finally:
            self.approved = False
        key = digest([name, args])
        if name == TRANSFER:
            self.handoff = "failed" if result.error else "sent"
        if result.error:
            self.stats["feedback"] += 1
            self.feedback = recovery_hint(name, result.content)
            self.failed.add(key)
            return result
        self.stalled = 0
        self.texts.clear()
        if name in self.writes:
            self.completed.add(key)
        if name in {ORDER, PROFILE} or name in self.writes:
            record = json.loads(result.content)
            if record.get("user_id") != self.identity:
                raise ValueError("receipt identity mismatch")
            if name in (PROFILE, "modify_user_address"):
                self.profile = record
            elif record.get("order_id") == args["order_id"]:
                self.orders[args["order_id"]] = record
            else:
                raise ValueError("receipt order mismatch")
        return result

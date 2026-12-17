"""Bilingual, deterministic prompts and deliberately narrow transaction confirmations."""
import re
import unicodedata

LABELS = {
    "modify_pending_order_payment": ("更换付款方式", "Change payment method"),
    "modify_pending_order_items": ("修改商品选项", "Change ordered items"),
    "modify_pending_order_address": ("修改收货地址", "Change shipping address"),
    "modify_user_address": ("修改账户默认地址", "Change profile address"),
    "cancel_pending_order": ("取消订单", "Cancel order"),
    "return_delivered_order_items": ("办理退货", "Return items"),
    "exchange_delivered_order_items": ("办理换货", "Exchange items"),
}
FIELDS = {
    "order_id": ("订单", "order"), "user_id": ("账户", "account"),
    "reason": ("原因", "reason"), "item_ids": ("商品", "items"),
    "new_item_ids": ("换为", "replacements"), "payment_method_id": ("支付或退款方式", "payment/refund method"),
    "address1": ("地址", "address"), "address2": ("补充地址", "address line 2"),
    "city": ("城市", "city"), "state": ("州或省", "state"),
    "country": ("国家", "country"), "zip": ("邮编", "zip"),
}
REASONS = {"no longer needed": "不再需要", "ordered by mistake": "误下单"}
AFFIRM = re.compile(
    r"(?:yes|yeah|yep|yup|ok(?:ay)?|sure|alright|right|correct|absolutely|i confirm|confirmed?|"
    r"that(?:'s| is) (?:right|correct|fine)|that works|sounds good|go ahead|"
    r"(?:please )?(?:go ahead and )?(?:do it|do so|proceed|go ahead|do|process it|submit it|confirm it)|please|thanks?|thank you|"
    r"确认(?:无误|办理|提交)?|我确认|是的?|对[的啊]?|没错|没有问题|没问题|好的?|可以(?:的)?|行[的啊]?|"
    r"同意|没错|就这样(?:办)?|(?:请|那就|直接)?(?:继续|办理|提交|执行|按这个办|帮我办吧)|谢谢)")
DENY = re.compile(r"\b(no|nope|don't|stop|wait|hold on|not yet|never mind|nevermind)\b|不要|不同意|不确认|先别|别办|等等|算了|暂时不|不对|取消操作")
EDIT = re.compile(r"\b(instead|change|switch|actually|different|rather|except|but|use)\b|换成|改成|改为|改用|改一下|但是|不过|另外|换一|不是|只退|只换")


def normalize(text):
    return unicodedata.normalize("NFKC", text).lower().replace("’", "'").strip()


def payment_label(pid, methods):
    method = methods[pid]
    if method.get("brand") and method.get("last_four"):
        # Avoid ambiguity when two cards have the same displayed digits.
        card = (method["brand"], method["last_four"])
        if sum((m.get("brand"), m.get("last_four")) == card for m in methods.values()) == 1:
            return f"{card[0]} ••••{card[1]}"
    return pid


def describe(call, methods, zh):
    lang = 0 if zh else 1
    parts = [LABELS[call.name][lang]]
    for key, labels in FIELDS.items():
        if key not in call.arguments:
            continue
        value = call.arguments[key]
        if key == "payment_method_id":
            value = payment_label(value, methods)
        elif key == "reason" and zh:
            value = REASONS[value]
        elif isinstance(value, list):
            value = ", ".join(value)
        if value:
            parts.append(f"{labels[lang]} {value}")
    if zh:
        return "，".join(parts) + "。以上操作尚未提交，确认办理吗？"
    return ". ".join(parts) + ". Nothing has been submitted yet. Do you confirm?"


def same_payment(text, call, methods):
    if call.name != "modify_pending_order_payment":
        return False
    method = methods[call.arguments["payment_method_id"]]
    brand = normalize(method.get("brand", ""))
    tail = method.get("last_four", "")
    if not brand or not tail:
        return False
    # Compare a complete restatement, not the presence of an affirmative substring.
    match = re.fullmatch(
        r"(?:(?:就)?(?:改成|改用|换成|改为)|(?:switch|change)(?: it)? to |use ) *"
        r"([a-z]+) *(?:(?:尾号(?:为)?|ending in) *(\d{4}))? *(?:那张|这张|卡|card)?", text)
    if not match or match[1] != brand or (match[2] and match[2] != tail):
        return False
    return sum(normalize(m.get("brand", "")) == brand and
               (not match[2] or m.get("last_four") == match[2]) for m in methods.values()) == 1


def interpret(text, call, methods):
    text = normalize(text or "")
    if not text or "?" in text or len(text) > 200:
        return "unclear"
    parts = [p.strip() for p in re.split(r"[,.!。；;、\n]+", text) if p.strip()]
    # A literal cancellation reason can contain "no" without negating the action.
    reason = call.arguments.get("reason") if call.name == "cancel_pending_order" else None
    if reason in REASONS:
        parts = [p for p in parts if p not in (reason, REASONS[reason])]
    if any(DENY.search(p) for p in parts):
        return "deny"
    # Acknowledging receipt or thanking the assistant alone cannot authorize a write.
    yes = any(AFFIRM.fullmatch(p) and p not in {"thanks", "thank", "thank you", "please", "谢谢"}
              for p in parts)
    if yes and all(AFFIRM.fullmatch(p) or same_payment(p, call, methods) for p in parts):
        return "approve"
    if EDIT.search(text):
        return "edit"
    return "unclear"

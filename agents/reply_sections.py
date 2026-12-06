"""Source-bound output sections. No original-answer rewrites or semantic oracle.

Only the explicit protocol sections are deterministically validated. Legacy
text and the short summary remain unvalidated natural language, recorded as such.
"""
import copy
import hashlib
import json
import re
from agents.billing_fields import billing_fields_for_request
from agents.request_scope import routing_scope

PROTOCOL = 'echomind.reply.v1'
OUTPUT_CONTRACT = '''[来源分区输出]
最终答复必须仅输出一个简短JSON对象，不要前置或追加正文、多个对象或Markdown代码围栏：{"format":"echomind.reply.v1","summary":"直接回应所问的简短概述/未知说明","policy_refs":[],"action_refs":[],"case_refs":[],"date_refs":[]}。
policy_refs/action_refs仅选reply_materials中的来源编号，由程序保留完整原句、条件和来源；不要另写政策规则、唯一性、因果链或页面路径。
case_refs只选order_anomaly/refund_window；date_refs只选当前任务必要的用途，由程序读取来源与事件标签。个案状态不从摘要或文档条件推导。
summary不重述来源分区内容，不补业务状态/执行承诺；技术经验只能作为明确的待检验假设，不能证明平台规则或根因。没有必要的分区用空列表，不展开完整流程目录。
发票准备参考信息由最终回复层补充，不要把参考字段说成平台已确认必填政策。只处理本角色负责的子问题，避免多角色重复背景/全套政策。
'''


def invoice_reference(req):
    scope=routing_scope(req.message,('发票','开票','退款','邮箱','账户'))
    active=scope.active_text
    intent=getattr(req.intent,'value',req.intent)
    excluded_invoice=any(re.search(r'发票|开票',text) for text,state in scope.excluded)
    mentioned=bool(re.search(r'发票|开票',active)) or (intent=='invoice' and not excluded_invoice)
    needed=mentioned and bool(re.search(r'信息|材料|字段|提供|准备|还缺|申请|如何|怎么办|(?:要|想|请|帮).{0,6}(?:开票|开发票)',active))
    if not needed:return ''
    view=billing_fields_for_request(req);order=view['fields']['order_id']
    order_text='订单范围/订单号（已提供，无需重复）' if order['status']=='provided' else '订单范围/订单号'
    return ('可先准备的开票参考信息（流程参考，具体必填项与办理要求需业务确认）：'
            '发票类型、抬头、税号（企业适用）、接收邮箱、'+order_text+'、开票金额。'
            '这不表示已提交或已开票。')


def materials(inputs):
    catalog={}
    for doc in inputs.get('policy_evidence',[]):
        content=doc.get('content');source=doc.get('id') or doc.get('source') or doc.get('title')
        if not isinstance(content,str) or not source:continue
        for part in re.finditer(r'[^。！？\n]+[。！？]?',content):
            quote=part.group().strip()
            if not quote:continue
            ident='p'+hashlib.sha256((str(source)+'\0'+quote).encode()).hexdigest()[:12]
            catalog[ident]={'source_id':str(source),'quote':quote,'kind':'policy',
                            'scope':'source_sentence_only; not exhaustive; no case verification'}
    for action in inputs.get('available_operations',{}).get('documented_instructions',[]):
        quote=action['source_quote'];source=str(action['source_id'])
        ident='a'+hashlib.sha256((source+'\0'+quote).encode()).hexdigest()[:12]
        catalog[ident]={'source_id':source,'quote':quote,'kind':'action',
                        'case_condition_status':action.get('case_condition_status','unverified')}
    return {'catalog':catalog,'assessment_basis':inputs.get('assessment_basis',{}),
            'date_purposes':inputs.get('date_purposes',{}),
            'registered_capabilities':inputs.get('available_operations',{}).get('registered_tools',[])}


def merge_materials(base,candidates):
    result=copy.deepcopy(base)
    for candidate in candidates:
        for ident,source in candidate.get('catalog',{}).items():
            if ident in result['catalog'] and result['catalog'][ident]!=source:continue
            result['catalog'][ident]=source
    # Request-level dates are authoritative; only structured backend anomaly
    # evidence may add a candidate-specific verified observation.
    observations=[c.get('assessment_basis',{}).get('order_anomaly',{}) for c in candidates]
    current=result.get('assessment_basis',{}).get('order_anomaly',{})
    valid=[x for x in observations if x.get('evidence') and x.get('order_id')==current.get('order_id')]
    statuses={x.get('business_status') for x in valid}
    if len(statuses)==1 and statuses <= {'verified_abnormal','verified_not_abnormal'}:
        result['assessment_basis']['order_anomaly']=copy.deepcopy(valid[0])
    elif len(statuses)>1:
        current.update(business_status='conflicting_business_evidence',can_assert_order_anomaly=False,
                       can_assert_anomaly_condition_met=False,evidence=[])
    return result


def _render_sections(obj,source):
    validation={'protocol_used':False,'unvalidated_summary':True,'rejected_sections':[],
                'validation_scope':'source references and deterministic sections only; not whole-answer semantics'}
    validation['protocol_used']=True
    allowed={'format','summary','policy_refs','action_refs','case_refs','date_refs'}
    validation['rejected_sections'].extend(sorted(set(obj)-allowed))
    summary=obj.get('summary','')
    parts=[summary.strip()] if isinstance(summary,str) and summary.strip() else []
    seen=set()
    for field,kind in [('policy_refs','policy'),('action_refs','action')]:
        refs=obj.get(field,[])
        if not isinstance(refs,list):validation['rejected_sections'].append(field);continue
        for ident in refs:
            item=source.get('catalog',{}).get(ident) if isinstance(ident,str) else None
            if not item or item.get('kind')!=kind:
                validation['rejected_sections'].append(field+':invalid_ref');continue
            if item['quote'] in seen:continue
            seen.add(item['quote'])
            prefix='资料原文：' if kind=='policy' else '资料中的操作指引（个案适用条件尚需核实）：'
            parts.append(prefix+item['quote'])
    refs=obj.get('case_refs',[])
    if not isinstance(refs,list):validation['rejected_sections'].append('case_refs');refs=[]
    for key in dict.fromkeys(x for x in refs if isinstance(x,str)):
        basis=source.get('assessment_basis',{}).get(key,{})
        if key=='order_anomaly':
            if basis.get('can_assert_order_anomaly') and basis.get('evidence'):
                parts.append('业务查询证据显示当前订单异常，依据：'+', '.join(e['evidence_id'] for e in basis['evidence']))
            elif basis.get('business_status')=='verified_not_abnormal' and basis.get('evidence'):
                parts.append('当前业务查询未显示订单异常，依据：'+', '.join(e['evidence_id'] for e in basis['evidence']))
            else:parts.append('当前没有可确认订单异常条件成立的业务证据；用户报告仍待核实。')
        elif key=='refund_window':
            parts.append('个案期限需使用明确且可追溯的购买日期；当前不能确认本订单资格。')
        else:validation['rejected_sections'].append('case_refs:invalid_ref')
    refs=obj.get('date_refs',[])
    if not isinstance(refs,list):validation['rejected_sections'].append('date_refs');refs=[]
    for key in dict.fromkeys(x for x in refs if isinstance(x,str)):
        date=source.get('date_purposes',{}).get(key)
        if not date:validation['rejected_sections'].append('date_refs:invalid_ref');continue
        if date['status'] in ('provided','user_asserted_basis'):
            parts.append(date['label']+'（用户提供，未业务核验）：'+'、'.join(date['values']))
        else:parts.append('如需核对该个案，还需补充或澄清'+date['label']+'；其他事件日期不能替代。')
    if validation['rejected_sections']:
        parts.append('部分内容缺少可核对依据，暂不能作为结论。')
    return '\n\n'.join(parts) or '当前没有足够的可核验回答片段。',validation


PROTOCOL_FAILURE = '回答格式校验未通过，本次未能提供完整答复；原始输出已保留供诊断。'


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError('duplicate JSON key')
        obj[key] = value
    return obj


def render_reply(text, source, truncated=False, *, protocol_required=False):
    """Legacy is an explicit caller mode; protocol-bearing text never passes through.

    A single full JSON fence is accepted as a lossless transport wrapper. Mixed
    prose/objects are rejected as a whole, never repaired by dropping prose.
    """
    raw = text if isinstance(text, str) else ''
    candidate = raw.strip()
    wrapped = re.fullmatch(r'```(?:json)?\s*\n([\s\S]*?)\n```', candidate, re.IGNORECASE)
    if wrapped:
        candidate = wrapped.group(1).strip()
    marked = PROTOCOL in raw or bool(re.search(r'"(?:format|policy_refs|action_refs|case_refs|date_refs)"\s*:', raw))
    status = {'protocol_used': False, 'protocol_status': 'legacy_plain',
              'protocol_valid': True, 'unvalidated_summary': True,
              'rejected_sections': [], 'validation_scope':
              'source references and deterministic sections only; not whole-answer semantics'}
    try:
        obj = json.loads(candidate, object_pairs_hook=_unique_object)
    except (ValueError, TypeError):
        obj = None
    structured = isinstance(obj, dict) and obj.get('format') == PROTOCOL
    if not structured:
        if not protocol_required and not marked:
            return raw, status
        # Find a complete object only to classify, never to render its tail.
        embedded = False
        decoder = json.JSONDecoder()
        for match in re.finditer(r'\{', raw):
            try:
                part, _ = decoder.raw_decode(raw[match.start():])
            except ValueError:
                continue
            if isinstance(part, dict) and part.get('format') == PROTOCOL:
                embedded = True
                break
        state = 'mixed_format' if embedded else ('damaged_protocol' if marked or candidate.startswith(('{', '[', '```')) else 'missing_protocol')
        if truncated and not embedded:
            state = 'truncated_protocol' if marked or candidate.startswith(('{', '[', '```')) else 'truncated_text'
        status.update(protocol_used=marked or embedded, protocol_status=state,
                      protocol_valid=False, invalid_protocol=True,
                      partial_protocol=bool(truncated))
        return ('回答生成未完成，暂不能据此给出完整结论。' if truncated else PROTOCOL_FAILURE), status
    rendered, checks = _render_sections(obj, source)
    status.update(checks, protocol_used=True, protocol_status='structured_valid', protocol_valid=True)
    if not isinstance(obj.get('summary'), str):
        status['rejected_sections'].append('summary:invalid_type')
    for field in ('policy_refs', 'action_refs', 'case_refs', 'date_refs'):
        refs = obj.get(field, [])
        if not isinstance(refs, list) or any(not isinstance(item, str) for item in refs):
            status['rejected_sections'].append(field+':invalid_type')
    # Internal envelopes must never be smuggled into the user-facing summary.
    if PROTOCOL in rendered or re.search(r'"(?:policy_refs|action_refs|case_refs|date_refs)"\s*:', rendered):
        status['rejected_sections'].append('internal_protocol_in_text')
    if status['rejected_sections']:
        status.update(protocol_status='validation_failed', protocol_valid=False, invalid_protocol=True)
        return PROTOCOL_FAILURE, status
    return rendered, status


def protocol_status(details):
    states = [d.get('output_validation', {}).get('protocol_status') for d in details]
    states = [s for s in states if s and s != 'tool_pending']
    for state in ('mixed_format', 'damaged_protocol', 'validation_failed', 'missing_protocol'):
        if state in states:
            return state
    return states[-1] if states else 'legacy_plain'


def public_generation_details(details):
    # Raw provider text is retained in internal trace, not the /chat payload.
    return [{k: copy.deepcopy(v) for k, v in d.items() if k != 'raw_response_text'} for d in details]


def finalize_answer(text,req,complete=True):
    reference=invoice_reference(req) if complete else ''
    return text+'\n\n'+reference if reference else text

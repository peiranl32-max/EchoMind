"""One response input interface for General/Billing; no policy inference or I/O."""
import copy
import re
from agents.billing_fields import billing_fields_for_request
from agents.reply_sections import materials, invoice_reference
from agents.assessment_basis import assessment_basis, purchase_window_basis, date_purposes


def followup_contract(req):
    """v1 field names retained for existing consumers; not event-date semantics."""
    view=billing_fields_for_request(req)
    return {'request_missing_fields':list(view['missing_fields']),
        'clarify_conflict_fields':list(view['conflict_fields']),
        'do_not_request_provided_fields':[key for key,d in view['fields'].items() if d['status']=='provided'],
        'clarify_order_scope':view['scope_status'] in ('ambiguous','awaiting_order'),
        'business_verified':False,'can_confirm_refund':False,
        'purpose_requirements':{'refund_window':purchase_window_basis(view)}}


def _date_fields(view):
    missing={'status':'missing','values':[],'business_verified':False}
    # Legacy date has no event label. Never guess a purchase or payment event.
    return view.get('date_fields') or {'purchase_date':copy.deepcopy(missing),
        'payment_date':copy.deepcopy(missing),'unknown_date':copy.deepcopy(view['fields'].get('date',missing))}


def documented_actions(documents):
    """Only quote complete source sentences; never synthesize an entry path.

    This is a conservative display extractor, not source/semantic verification.
    Original conditions are retained, including if/after clauses.
    """
    actions=[];seen=set()
    for doc in documents:
        if not isinstance(doc,dict) or not isinstance(doc.get('content'),str):continue
        source=doc.get('id') or doc.get('source') or doc.get('title')
        if not source:continue
        for match in re.finditer(r'[^。！？\n]+[。！？]?',doc['content']):
            quote=match.group().strip()
            if re.search(r'禁止|不支持|不可以|不可|不能|未提供|未知|不确定|是否|不开放',quote):
                continue  # Mixed/negative/uncertain instructions are not positive actions.
            marker=re.search(r'(?:入口|路径)\s*[：:]|(?:可以|可|请|建议|需要).*(?:查询|申请|联系|查看|点击|进入|提交|打开|重置|切换|开启|设置|退货)',quote)
            if not marker:continue
            key=(str(source),quote)
            if key in seen:continue
            seen.add(key)
            actions.append({'source_id':source,'title':doc.get('title',''),
                'source_quote':quote,'representation':'verbatim_source_only',
                'evidence_type':'policy_instruction',
                'case_condition_status':'unverified' if re.search(r'如果|若|当|只有|除非|前提|条件',quote) else 'not_a_business_verification'})
    return actions


def response_inputs(req, tools=None, documents=None, business_observations=()):
    view=copy.deepcopy(billing_fields_for_request(req));typed=copy.deepcopy(_date_fields(view))
    fields=copy.deepcopy({k:v for k,v in view['fields'].items() if k!='date'})
    fields.update(typed)
    known=[{'field':key,'values':d['values'],'sources':[record for record in view.get('fact_sources',{}).get('date' if key.endswith('_date') else key,[]) if not key.endswith('_date') or record.get('date_kind')==key.removesuffix('_date')],
            'business_verified':False} for key,d in fields.items() if d['status']=='provided']
    task_purchase=bool(re.search(r'资格|期限|时限|窗口|档位|天内|天外|购买后|买了多久|购买日期|还能退|能退吗',req.message))
    # State what is unknown, not a claim that all fields are required for every
    # policy question. The selected task, not legacy date presence, drives dates.
    missing=[k for k,d in fields.items() if d['status']=='missing' and k!='unknown_date']
    if not task_purchase:
        missing=[k for k in missing if k!='purchase_date']
    else:
        missing=[k for k in missing if k!='payment_date']
    collect=bool(re.search(r'核验|核实|还缺|补充|提供什么|总结|检查|这笔|这单|我的|判断.*(?:资格|时限|窗口)',req.message))
    output = {'schema_version':1,'known_facts':known,
        'assessment_basis':assessment_basis(req,view,business_observations,tools),
        'date_purposes':date_purposes(view),
        'field_availability':fields,
        'missing_or_conflicting':{'missing':missing if collect else [],'conflicting':[k for k,d in fields.items() if d['status']=='conflict'] if collect else [],'transaction_collection_needed':collect,
            'order_scope_requires_clarification':view['scope_status'] in ('ambiguous','awaiting_order'),
            'collection_mode':'only_if_needed_for_current_transaction; never_gate_general_policy_answers'},
        'date_fields':typed,'temporal_relationships':copy.deepcopy(view.get('temporal_relationships',{'status':'unknown','values':[]})),
        'available_operations':{'registered_tools':[{'name':t.name,'description':t.description,'source':'actual_tool_registry'} for t in (tools or {}).values()],
            'documented_instructions':documented_actions(documents or []),
            'undocumented_entry':'unknown; not an approved UI path or operation'},
        'policy_evidence':[{'id':d.get('id'),'title':d.get('title'),'source':d.get('source'),'content':d.get('content')} for d in (documents or []) if isinstance(d,dict)],
        'business_verified':False,'can_confirm_refund':False,
        'legacy_date_projection':{'kind':view.get('legacy_date_kind','unknown'),'note':'presence only; do not use for eligibility'}}
    output['reply_materials']=materials(output)
    output['invoice_reference']=invoice_reference(req)
    return output


def role_fact_packet(req,tools=None):
    return {'verification_fields':billing_fields_for_request(req),
        'followup_contract':followup_contract(req),'response_inputs':response_inputs(req,tools),
        'field_semantics':'provided仅为用户陈述；missing需按任务补充，conflict需澄清；日期按事件类型区分；未业务核验不等于缺失。'}


def shared_fact_prompt(req):
    import json
    # Keep the existing marker and legacy contract for compatibility, but a
    # single renderer now serves both roles instead of divergent role templates.
    return ('[账单补充信息约束]\n'+json.dumps(followup_contract(req),ensure_ascii=False)+'\n'
        '先简洁直接回答用户所问，保留必要条件和未知说明；response_inputs用于核对事实与依据，不强制逐区输出、四段结构、完整字段目录或无关政策。正文、可选补充、下一步和结尾如有出现均沿用同一事实与补充清单；仅当前任务必要时补充字段或有据操作；没有操作依据时不补造办理步骤。'
        '旧date只表示有日期，具体日期以date_fields及来源为准；temporal_relationships为unknown时不生成事件时序事实。'
        '个案判断读取assessment_basis：refund_window只提供可追溯购买日期的条件性依据，blocked时仅说明通用政策及所缺依据；后续可选资格判断也使用同一purpose_requirements。order_anomaly把用户报告与业务证据分开，文档条件状态不是个案条件结论。'
        '操作使用实际工具能力或documented_instructions的完整原文，不扩写入口路径；后续工具消息中的共享回答输入更新政策/操作依据。'
        '未业务核验不等于缺失；安全提醒只说明不要发送敏感信息。字段清单不是每轮必问清单，仍须直接回答已覆盖政策和单独说明未知子项。')

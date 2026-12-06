"""Purpose-bound dates and business facts. Pure data gates; no policy/date arithmetic.

BusinessObservation is produced only by trusted server tool handlers, never from
user/LLM arguments, retrieved documents or generic dictionary flags. It is not a
new live connector. Existing tools cannot establish verified order anomalies.
"""
import copy
import re
from dataclasses import dataclass, asdict
from datetime import date


@dataclass(frozen=True)
class BusinessObservation:
    tool_name: str
    source_system: str
    evidence_id: str
    request_id: str
    order_id: str
    fact: str
    value: bool

    def tool_result(self):
        return {'success': True, 'business_observation': asdict(self)}


def purchase_window_basis(view):
    """Accept one absolute, explicitly typed purchase date with matching provenance.

    A usable user assertion supports conditional discussion only. It does not
    establish business verification, current/reference time, or eligibility.
    """
    field=view.get('date_fields',{}).get('purchase_date',{})
    status=field.get('status','missing');values=field.get('values',[])
    basis={'basis_field':'purchase_date','status':'blocked','reason':status,
           'usable_for_conditional_assessment':False,'purchase_date':None,'sources':[],
           'followup_if_case_assessment_needed':['purchase_date'],
           'business_verified':False,'eligibility_conclusion':'unknown',
           'general_policy_answer_allowed':True}
    if status!='provided' or len(values)!=1 or not isinstance(values[0],dict):
        return basis
    value=values[0].get('value');turns=values[0].get('source_turns',[])
    sources=[s for s in view.get('fact_sources',{}).get('date',[])
             if isinstance(s,dict) and isinstance(s.get('text'),str)
             and s.get('date_kind')=='purchase' and s.get('value')==value
             and type(s.get('source_turn')) is int and s['source_turn']>0 and s['source_turn'] in turns
             and isinstance(s.get('raw'),str) and s['raw'] and s['raw'] in s.get('text','')
             and re.search(r'购买|购入|购于|买于|买的',s.get('text',''))]
    if not sources:
        basis['reason']='purchase_type_or_provenance_unconfirmed';return basis
    match=re.fullmatch(r'(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})日?',str(value))
    try:
        absolute=date(*map(int,match.groups())).isoformat() if match else None
    except ValueError:
        absolute=None
    if not absolute:
        basis['reason']='absolute_calendar_date_required';return basis
    if view.get('scope_status') in ('ambiguous','awaiting_order'):
        basis['reason']='order_scope_unresolved';return basis
    basis.update(status='user_asserted_basis',reason=None,usable_for_conditional_assessment=True,
                 purchase_date=absolute,sources=copy.deepcopy(sources),followup_if_case_assessment_needed=[])
    return basis


def anomaly_basis(req, view, observations=(), tools=None):
    """A reported problem is not a verified business predicate, even if quoted."""
    users=[m.get('content','') for m in (req.history or []) if m.get('role')=='user']+[req.message]
    reported=[{'source_turn':i,'text':text,'source_type':'user_report','business_verified':False}
              for i,text in enumerate(users,1) if re.search(r'异常|重复|两笔|两次|多扣|多次|扣了.*又扣|扣了两回',text)]
    field=view.get('fields',{}).get('order_id',{});values=field.get('values',[])
    selected=values[0].get('value') if field.get('status')=='provided' and len(values)==1 and view.get('scope_status') not in ('ambiguous','awaiting_order') else None
    accepted=[o for o in observations if isinstance(o,BusinessObservation)
              and o.tool_name in (tools or {}) and o.request_id==req.request_id and o.order_id==selected
              and o.fact=='order_anomaly' and type(o.value) is bool
              and isinstance(o.source_system,str) and o.source_system.strip()
              and isinstance(o.evidence_id,str) and o.evidence_id.strip()]
    values={o.value for o in accepted}
    status='conflicting_business_evidence' if len(values)>1 else 'verified_abnormal' if values=={True} else 'verified_not_abnormal' if values=={False} else 'unverified'
    return {'reported_issues':reported,'order_id':selected,'business_status':status,
            'can_assert_order_anomaly':status=='verified_abnormal',
            'can_assert_anomaly_condition_met':status=='verified_abnormal',
            'evidence':[asdict(o) for o in accepted],
            'unknown_business_conditions_remain_conditional':True}


def assessment_basis(req,view,observations=(),tools=None):
    return {'refund_window':purchase_window_basis(view),
            'order_anomaly':anomaly_basis(req,view,observations,tools)}


DATE_LABELS = {'purchase_date':'购买日期','payment_date':'支付日期',
               'order_date':'下单日期','refund_approval_date':'审核通过日期'}


def date_purposes(view):
    """Purpose labels are separate even where old schema projects a bare date.

    Extra event dates only reuse accepted source records, not raw assistant
    history or re-parsed questions. No change to legacy date fields/storage.
    """
    def event(field,pattern):
        typed=view.get('date_fields',{}).get(field,{})
        sources=[s for s in view.get('fact_sources',{}).get('date',[])
                 if isinstance(s,dict) and isinstance(s.get('text'),str)
                 and type(s.get('source_turn')) is int and s['source_turn']>0
                 and isinstance(s.get('raw'),str) and s['raw'] and s['raw'] in s['text']
                 and re.search(pattern,s['text'])
                 and (field not in ('payment_date','purchase_date') or s.get('date_kind')==field.removesuffix('_date'))]
        values=list(dict.fromkeys(s.get('value') for s in sources if isinstance(s.get('value'),str)))
        status='conflict' if len(values)>1 or typed.get('status')=='conflict' else 'provided' if values else 'missing'
        return {'field':field,'label':DATE_LABELS[field],'status':status,'values':values,
                'sources':copy.deepcopy(sources),'business_verified':False}
    purchase=purchase_window_basis(view)
    return {'refund_window':{'field':'purchase_date','label':DATE_LABELS['purchase_date'],
                            'status':purchase['status'],'values':[purchase['purchase_date']] if purchase['purchase_date'] else [],
                            'sources':purchase['sources'],'business_verified':False},
            'refund_arrival':event('refund_approval_date',r'审核通过|退款获批'),
            'payment_record':event('payment_date',r'支付|付款|扣款'),
            'order_created':event('order_date',r'下单')}

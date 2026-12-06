"""Bounded user-assertion parsing; no models/storage. Legacy fields remain v1.

Source turns are relative to the supplied recent USER message window. Typed dates
are separate from the legacy date projection and never fill one another.
"""
import re
from decimal import Decimal
from typing import Any, Dict, List

FIELDS = ('order_id', 'amount', 'date', 'payment_channel')
ORDER = r'(?:订单号?|order(?:_id)?|#)\s*[:：#]?\s*([A-Za-z0-9_-]{4,32})'
CORRECTION = r'更正(?:为|成)?|改为|改成|应为|实际是|正确(?:是|为)|而是'
SWITCH = r'切换|换(?:一|个|到|成)|改查|只(?:处理|查|看)|现在处理|另一(?:笔|个)订单'
DATE = r'今天|昨天|\d{4}[-/.年]\d{1,2}[-/.月]\d{1,2}日?'
CHANNEL = r'支付宝|微信(?:支付)?|企业转账|银行转账|银行卡|余额'
REPORT = r'你(?:前面|之前|刚才)?说|客服说|回复说|政策(?:说|写)|文档(?:说|写)|听说|有人说|引用|转述'
NONASSERT = r'如果|假如|假设|倘若|要是|例如|比如|不确定|不记得|不知道|可能|也许'
NEGATIVE = r'不是|并非|没有|没付|未支付|没用|未用|不用|不想|不打算'
QUESTION = r'是否|是不是|能否|有没有|会不会|怎么|如何|多少|何时|哪里|吗|么|确认了吗'
ACTUAL = r'^(?:但|不过|而)?\s*(?:我(?:这笔|实际|确实|已经)?|这笔实际|实际|订单号是|支付金额是|支付渠道是|购买日期是|支付日期是)'


def _detail(entries):
    return {'status': 'conflict' if len(entries)>1 else 'provided' if entries else 'missing',
            'values': entries, 'business_verified': False}


def _records(text, origin=None, date_context=None):
    """Return accepted scalar evidence plus excluded clauses for audit.

    Quoted scalar values after explicit field assignments are accepted; quoted
    statements, questions and reported policy language are not user assertions.
    """
    output = {key: [] for key in FIELDS}
    output['_relations'] = []
    excluded = []
    context = date_context or ""
    for sentence in re.split(r'[。！？?\n]', text):
        reported = hypothetical = False
        for original in re.split(r'[，,；;]', sentence):
            clause = original.strip()
            if not clause:
                continue
            # Retain scalar quoting (订单号是“...”); quarantine quoted prose.
            def quote(match):
                prefix = clause[:match.start()]
                inner = match.group()[1:-1]
                scalar = bool(re.fullmatch(r'[A-Za-z0-9_#:/ .年月日元块美￥¥-]+|支付宝|微信(?:支付)?|银行卡|余额', inner))
                assigned = bool(re.search(r'(?:订单号|金额|渠道|日期|时间)(?:是|为|更正为|改为|改成|[:：])\s*$|(?:用|通过)\s*$', prefix))
                assigned = assigned or bool(origin is not None and clause==match.group())
                return inner if scalar and assigned else ''
            cleaned = re.sub(r'“[^”]*”|「[^」]*」|"[^"\n]*"|‘[^’]*’', quote, clause)
            if re.search(ACTUAL, cleaned) and not re.search(REPORT, cleaned):
                reported = hypothetical = False
            reported = reported or bool(re.search(REPORT, cleaned))
            hypothetical = hypothetical or bool(re.search(NONASSERT, cleaned))
            reason = ('reported' if reported else 'hypothetical_or_unknown' if hypothetical else
                      'negated' if re.search(NEGATIVE, cleaned) else
                      'question' if re.search(QUESTION, cleaned) else None)
            if reason:
                excluded.append({'text': original, 'reason': reason})
                # An explicit order reference in a status question is not an
                # assertion about payment/status. Uncertain IDs remain excluded.
                if reason=='question' and not re.search(r'是不是|是否为|有没有', cleaned):
                    for m in re.finditer(ORDER, cleaned, re.I):
                        output['order_id'].append({'value':m.group(1),'raw':m.group(0),'text':origin or original})
                continue
            if not cleaned.strip():
                excluded.append({'text':original,'reason':'quoted'});continue
            policy_language=bool(re.search(r'政策|规则|通常|返还|退回|退款|现金',cleaned))
            actual_trade=bool(re.search(r'我.*(?:用|付|支付|付款)|这笔.*(?:用|付|渠道)|(?:支付渠道|付款渠道)(?:是|为|[:：])|实际.*(?:用|付)',cleaned))
            if policy_language and not actual_trade:
                excluded.append({'text':original,'reason':'policy_not_transaction'})
                continue
            context += ' '+cleaned
            def add(key,value,raw,**extra):
                output[key].append({'value':value,'raw':raw,'text':origin or original,**extra})
            for m in re.finditer(ORDER, cleaned, re.I):
                add('order_id',m.group(1),m.group(0))
            for m in re.finditer(r'(?:(¥|￥)\s*(\d+(?:\.\d{1,2})?)|(\d+(?:\.\d{1,2})?)\s*(元|块|rmb|cny|usd|美元))',cleaned,re.I):
                if re.search(r'优惠|抵扣|券',cleaned) and not re.search(r'实付|支付金额|付款金额|支付了|付了|扣款金额',cleaned):
                    continue
                number=Decimal(m.group(2) or m.group(3))
                currency='USD' if (m.group(4) or '').lower() in ('usd','美元') else 'CNY'
                add('amount',f'{number.normalize():f} {currency}',m.group())
            policy_language=bool(re.search(r'政策|规则|通常|返还|退回|退款|现金',cleaned))
            actual_trade=bool(re.search(r'我.*(?:用|付|支付|付款)|这笔.*(?:用|付|渠道)|(?:支付渠道|付款渠道)(?:是|为|[:：])|实际.*(?:用|付)',cleaned))
            for m in re.finditer(CHANNEL,cleaned):
                if policy_language and not actual_trade:
                    continue
                add('payment_channel','微信' if m.group().startswith('微信') else m.group(),m.group())
            if re.search(r'两笔|两次|两个交易', cleaned):
                for m in re.finditer(r'同一天|同日|同一周期|同周期|同期|同时|同一时间|不同日期|不同天',cleaned):
                    kind='different_dates' if m.group().startswith('不同') else 'same_day' if m.group() in ('同一天','同日') else 'same_time' if m.group() in ('同时','同一时间') else 'same_period'
                    add('_relations',kind,m.group())
            for m in re.finditer(DATE,cleaned):
                preceding=cleaned[:m.start()]
                cues=list(re.finditer(r'购买|购入|购于|买于|买的|支付|付款|扣款|下单',preceding))
                if not cues:
                    # A lone payment event in this same user statement may
                    # label a following bare date; never use assistant context.
                    cues=list(re.finditer(r'购买|购入|购于|买于|买的|支付|付款|扣款|下单',context))
                    kinds={'purchase' if c.group() in ('购买','购入','购于','买于','买的') else
                           'unknown' if c.group()=='下单' else 'payment' for c in cues}
                    kind=next(iter(kinds)) if len(kinds)==1 else 'unknown'
                else:
                    cue=cues[-1].group();kind='purchase' if cue in ('购买','购入','购于','买于','买的') else 'unknown' if cue=='下单' else 'payment'
                same=bool(re.search(r'购买.*(?:支付|付款)|(?:支付|付款).*购买',context) and re.search(r'相同|同一天|一致|都是',context) and not re.search(r'不同|不在同一天|不一致|并非|不是',context) and len(set(re.findall(DATE,context)))==1)
                for target in ('purchase','payment') if same else (kind,):
                    add('date',m.group(),m.group(),date_kind=target,explicit_same_date=same)
    return output,excluded


def _extract(text):
    records,_=_records(text)
    return {key:list(dict.fromkeys(r['value'] for r in records[key])) for key in FIELDS}


def resolve_billing_fields(history: List[Dict[str,str]], message: str) -> Dict[str,Any]:
    facts={key:[] for key in FIELDS};dates={kind:[] for kind in ('purchase','payment','unknown')}
    sources={key:[] for key in FIELDS};excluded=[];superseded=[];scope='unspecified';relations=[]
    users=[m.get('content','') for m in (history or []) if m.get('role')=='user']+[message]
    def add_to(entries,value,turn):
        existing=next((e for e in entries if e['value']==value),None)
        if existing is None:entries.append({'value':value,'source_turns':[turn]})
        elif turn not in existing['source_turns']:existing['source_turns'].append(turn)
    def project_date():
        kind=next((k for k in ('payment','purchase','unknown') if dates[k]),'unknown')
        facts['date']=dates[kind]
        return kind
    def discard(keys,turn,reason):
        if 'order_id' in keys or reason=='ambiguous_order':relations.clear()
        for key in keys:
            if facts[key]:superseded.append({'field':key,'previous':facts[key],'at_turn':turn,'reason':reason})
            facts[key]=[];sources[key]=[]
            if key=='date':
                for kind in dates:dates[kind]=[]
    for turn,text in enumerate(users,1):
        records,rejected=_records(text)
        excluded.extend({'source_turn':turn,**r} for r in rejected)
        candidate=re.search(CORRECTION,text)
        negative_correction=bool(candidate and any(r['reason']=='negated' and re.search(r'不是.+而是',r['text']) and not re.search(REPORT+'|'+NONASSERT+'|'+QUESTION,r['text']) for r in rejected))
        correction=candidate if any(records[k] for k in FIELDS) or negative_correction else None
        event_context=' '.join('购买日期' if r['date_kind']=='purchase' else '支付日期' if r['date_kind']=='payment' else '' for r in records['date'])
        if negative_correction and not event_context:event_context=text[:candidate.start()]
        replacement,_=_records(text[correction.end():],origin=text,date_context=event_context) if correction else ({},[])
        ids=list(dict.fromkeys(r['value'] for r in (replacement.get('order_id') or records['order_id'])))
        # A bare order switch is an explicit directive, not a transaction value.
        directive=re.sub(r'“[^”]*”|「[^」]*」|"[^"\n]*"|‘[^’]*’','',text)
        switch=bool(re.search(SWITCH,directive) and not re.search(REPORT+'|'+NONASSERT+'|'+NEGATIVE+'|'+QUESTION,directive))
        if not ids and '订单' in text and switch:
            discard(FIELDS,turn,'switch_without_order_id');scope='awaiting_order'
        if len(ids)>1:
            discard(FIELDS,turn,'multiple_orders')
            for value in ids:add_to(facts['order_id'],value,turn)
            scope='ambiguous';continue
        if ids:
            selected=ids[0];previous=[e['value'] for e in facts['order_id']]
            explicit=switch or bool(correction and replacement.get('order_id'))
            if previous and previous!=[selected]:
                if explicit:discard(FIELDS,turn,'explicit_order_selection');scope='selected'
                else:
                    add_to(facts['order_id'],selected,turn);discard(FIELDS[1:],turn,'ambiguous_order');scope='ambiguous';continue
            add_to(facts['order_id'],selected,turn)
            for record in replacement.get('order_id') or records['order_id']:
                sources['order_id'].append({'source_turn':turn,**record})
            if scope!='ambiguous':scope='selected'
        if scope=='ambiguous':continue
        for record in records['_relations']:
            relations.append({'source_turn':turn,**record})
        for key in FIELDS[1:]:
            current=replacement.get(key) or records[key]
            if correction and replacement.get(key):
                if key=='date':
                    for kind in {r['date_kind'] for r in current}:
                        if dates[kind]:superseded.append({'field':kind+'_date','previous':dates[kind],'at_turn':turn,'reason':'explicit_correction'})
                        dates[kind]=[]
                    sources[key]=[s for s in sources[key] if s.get('date_kind') not in {r['date_kind'] for r in current}]
                else:discard([key],turn,'explicit_correction')
            for record in current:
                target=dates[record['date_kind']] if key=='date' else facts[key]
                add_to(target,record['value'],turn);sources[key].append({'source_turn':turn,**record})
        project_date()
    legacy_kind=project_date();details={key:_detail(values) for key,values in facts.items()}
    missing=[k for k in FIELDS if details[k]['status']=='missing'];conflicts=[k for k in FIELDS if details[k]['status']=='conflict']
    typed={kind+'_date':_detail(values) for kind,values in dates.items()}
    date_conflicts=[key for key,value in typed.items() if value['status']=='conflict']
    return {'schema_version':2,'scope_status':scope,'fields':details,'missing_fields':missing,'conflict_fields':conflicts,
        'requires_clarification':bool(conflicts or date_conflicts or scope in ('ambiguous','awaiting_order')),
        'business_verified':False,'can_confirm_refund':False,'source_turn_basis':'user_turn_within_recent_message_window',
        'superseded':superseded,'date_fields':typed,'date_conflict_fields':date_conflicts,
        'legacy_date_kind':legacy_kind,'legacy_date_semantics':'date presence only; not purchase/payment equivalence or eligibility',
        'fact_sources':sources,'excluded_clauses':excluded,
        'temporal_relationships':{'status':'unknown' if not relations else 'conflict' if len({r['value'] for r in relations})>1 else 'provided','values':relations}}


def billing_fields_for_request(req):
    view=getattr(req,'billing_fields',None)
    return view if view is not None else resolve_billing_fields(getattr(req,'history',None) or [],req.message)

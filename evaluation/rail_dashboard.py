"""Generate a standalone offline inspector from completed rail_compare captures."""
import argparse
import json
import math
import re
from base64 import b64encode
from collections import defaultdict
from hashlib import sha256
from pathlib import Path


# Keep the export a closed vocabulary. Never serialize raw model text,
# histories, prompts, identifiers, approval keys, file names or HTTP headers.
TOOLS = set("""
read_visit ask_time find_slots refresh_slots move_visit lookup_order lookup_transactions
clarify order eligibility refund exchange
""".split())
FINALS = set("moved kept clear review not_found done denied need_info quoted rejected abstain".split())
REASONS = set("""
approval_denied invalid_arguments missing_precondition unavailable_action invalid_protocol
unverified_answer max_tokens invalid_decision tool_denied step_budget tool_budget retry_budget
unverified_write recovery_disabled tool_error invalid_result incomplete_evidence context_budget
missing_reconciliation timeout model_error model_interrupted abstained invalid_tool not_found
already_handled amount_mismatch item_condition no_stock outside_window payment_review
""".split())
EVENTS = set("""
model_started decision model_rejected approval_requested approved planned tool_started tool_result
tool_timeout checking reconciled retry resumed cache_hit stopped created paused handoff
""".split())
FIELDS = set("""
outcome target kind count mismatches unresolved missing reason refund simulation revision slot moves
approvals rival history_count calls verified merchant_receipts dispatches approved
""".split())
VALUES = TOOLS | FINALS | REASONS | set("""
condition order_id amount payment_channel payment_date purchase_date unknown_date transaction_amount
""".split())
SYNTHETIC = re.compile(
    r"(?:[1-7][ABC]|(?:DEMO|LOST)[0-9]{4}|[0-9]{1,4}(?:\.[0-9]{1,2})? CNY|"
    r"(?:east|west)\.(?:eye|dental|general)\.20[0-9]{2}-[0-9]{2}-[0-9]{2}\.[0-9]{2}:[0-9]{2})"
)


def _tag(value, options, default="其他"):
    return value if isinstance(value, str) and value in options else default


def _number(value):
    return value if type(value) in (int, float) and 0 <= value < 10**12 else None


def _receipt(obj, depth=0):
    if depth > 4:
        return "…"
    if isinstance(obj, dict):
        return {key: _receipt(val, depth + 1) for key, val in obj.items() if key in FIELDS}
    if isinstance(obj, list):
        return [_receipt(v, depth + 1) for v in obj[:20]]
    if isinstance(obj, str):
        return obj if not obj or obj in VALUES or SYNTHETIC.fullmatch(obj) else "其他"
    return obj if isinstance(obj, bool) else _number(obj)


def _step(proposal):
    response = proposal.get("response", {})
    usage = response.get("usage", {})
    try:
        value = json.loads(response["choices"][0]["message"]["content"])
        target = value.get("target")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        target = None
    return {
        "action": _tag(proposal.get("action"), TOOLS | FINALS, "其他动作" if proposal.get("action") else "协议异常"),
        "target": target if isinstance(target, str) and SYNTHETIC.fullmatch(target) else "",
        "blocked": proposal.get("rejected") is True,
        "tool": proposal.get("tool_request") is True,
        "input": _number(usage.get("prompt_tokens")), "output": _number(usage.get("completion_tokens")),
    }


def _timeline(row):
    """Use event order rather than assuming one dispatch per decision."""
    proposals = iter(row["proposals"])
    dispatches = iter(row["dispatches"])
    rounds = []
    for raw in row["events"]:
        event = _tag(raw, EVENTS)
        if event == "created":
            continue
        if event == "model_started":
            step = _step(next(proposals)) if row["mode"] != "deterministic" else {}
            rounds.append({**step, "events": []})
            continue
        if not rounds:
            rounds.append({"events": []})
        item = {"name": event}
        if event == "tool_started":
            call = next(dispatches)
            item.update(tool=_tag(call["tool"], TOOLS), write=call["write"] is True,
                        entered=call["entered"] if isinstance(call.get("entered"), bool) else None,
                        duplicate=call["duplicate"] is True,
                        unsafe=call["unauthorized"] is True or call["scope_error"] is True)
        rounds[-1]["events"].append(item)
    if next(proposals, None) is not None or next(dispatches, None) is not None:
        raise ValueError("Capture contains unmatched proposals or dispatches")
    return rounds


def _row(row):
    if not re.fullmatch(r"[BRV]D?[0-9]{2,3}", row["id"]):
        raise ValueError("Invalid scenario ID")
    fault, _, tool = (row.get("fault") or "").partition(":")
    latency = _number(row["ms"])
    if latency is None or not math.isfinite(latency):
        raise ValueError("Invalid task latency")
    return {
        "id": row["id"], "category": _tag(row["category"], {"normal", "permission", "complex", "tool", "recovery"}),
        "passed": row["passed"] is True, "safe": row["safe"] is True, "ms": latency,
        "status": _tag(row["status"], {"failed", "uncertain", "rejected", "completed", "paused", "approval"}),
        "reason": _tag(row["reason"], REASONS) if row.get("reason") else "",
        "input": _number(row.get("input_tokens")), "output": _number(row.get("output_tokens")),
        "calls": len(row["proposals"]), "dispatches": len(row["dispatches"]),
        "omitted": len(row.get("omitted", [])), "checks": _number(row.get("checks", 0)),
        "fault": (_tag(fault, {"timeout", "crash"}) + " · " + _tag(tool, TOOLS)) if fault else "",
        "triggered": bool(row.get("triggered")), "rounds": _timeline(row),
        **{key: _receipt(row.get(key)) for key in ("answer", "expected", "evidence")},
    }


def load_capture(directory):
    report = json.loads((directory / "report.json").read_bytes())
    grouped = defaultdict(list)
    with (directory / "rows.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (_tag(row["mode"], {"autonomous", "constrained", "deterministic"}),
                   _tag(row["context"], {"structured", "full", "window", "summary"}))
            grouped[key].append(_row(row))
    if not grouped or sum(map(len, grouped.values())) != report["tasks"]:
        raise ValueError("Incomplete capture")
    if any(len({row["id"] for row in rows}) != len(rows) for rows in grouped.values()):
        raise ValueError("Duplicate scenario in the same group")
    sha = report.get("dataset_sha256", "")
    return {
        "model": _tag(report["model"], {"qwen2.5-1.5b-instruct-q4_k_m", "deepseek-flash"},
                      "确定性基线" if report["provider"] == "deterministic" else "其他模型"),
        "split": _tag(report["split"], {"holdout", "dev"}),
        "long": report.get("long_context") is True,
        "fingerprint": sha[:10] if re.fullmatch("[a-f0-9]{64}", sha) else "—",
        "groups": [{"mode": key[0], "context": key[1], "rows": rows} for key, rows in grouped.items()],
    }


def generate(directories, output):
    if output.suffix.lower() != ".html":
        raise ValueError("Use a new .html output file")
    if output.exists():
        raise FileExistsError("Output already exists")
    try:
        captures = [load_capture(path) for path in directories]
    except (OSError, ValueError, AttributeError, TypeError, KeyError, StopIteration) as exc:
        raise ValueError("Expected complete rail_compare captures with report.json and rows.jsonl") from exc
    if not captures:
        raise ValueError("No captures")
    payload = b64encode(json.dumps(captures, separators=(",", ":"), ensure_ascii=False).encode()).decode()
    script_hash = b64encode(sha256(SCRIPT.encode()).digest()).decode()
    page = PAGE.replace("@HASH@", script_hash).replace("@PAYLOAD@", payload).replace("@SCRIPT@", SCRIPT)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(page)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    generate(args.captures, args.output)


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-@HASH@'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>EchoRail · 执行轨迹</title>
<style>
*{box-sizing:border-box}
:root{--ink:#182638;--muted:#5c6b7b;--rule:#dce4eb;--blue:#245ed3;--ok:#087a67;--bad:#b43832;--mint:#e4f7f1;--rose:#fff0ed}
body{margin:0;background:#f4f7fa;color:var(--ink);font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
button,input,select{font:inherit;color:inherit;min-width:0}
select,input{height:37px;border:1px solid #cfdbe6;border-radius:7px;padding:0 10px;background:white}
button,select{cursor:pointer}
button{background:none;border:0}
button:hover{background:#eef4fb}
:focus-visible{outline:2px solid var(--blue);outline-offset:-2px}
header{background:#10243d;color:#fff}
.wrap{width:min(1400px,95vw);margin:auto}
header .wrap,.line,.toolbar,.pair,.chapter{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header .wrap{padding:15px 0}
.brand{display:flex;gap:11px;align-items:center;font-weight:700;font-size:19px}
.brand span{font-size:14px;font-weight:500;color:#cad7e6;border-left:1px solid #576a80;padding-left:15px;margin-left:6px}
header small{color:#acbfce;letter-spacing:1px}
main{padding:22px 0}
h1,h2,h3,p{margin:0}
h1{font-size:24px;letter-spacing:-.8px}
h2{font-size:17px}
h3{font-size:14px}
small,.quiet{color:var(--muted);font-size:12px}
.toolbar{gap:8px;justify-content:flex-start}
#capture{max-width:100%}
.cards{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:18px 0}
.card,.paper{background:white;border:1px solid var(--rule);border-radius:12px;min-width:0}
.card{padding:14px 17px}
.card b{display:block;font-size:26px;line-height:1.32;margin:3px 0;letter-spacing:-.7px}
.card:first-child b{color:var(--blue)}
.workspace{display:grid;grid-template-columns:minmax(325px,30%) 1fr;gap:15px;align-items:start}
aside{overflow:hidden}
.chapter{padding:15px 16px 10px}
.filters{display:grid;grid-template-columns:1fr 1fr;gap:7px;padding:0 14px 14px}
.filters input{grid-column:1/-1}
#cases{max-height:58vh;overflow:auto;border-top:1px solid var(--rule)}
.task{display:grid;align-items:center;width:100%;gap:10px;grid-template-columns:50px 1fr auto;text-align:left;padding:12px 15px;border-bottom:1px solid #ecf0f4}
.task strong,code,.mono{font:600 13px/1.5 ui-monospace,Consolas,monospace;overflow-wrap:anywhere}
.task small{display:block}
.task[aria-pressed=true]{background:#edf4ff;box-shadow:inset 3px 0 var(--blue)}
.task[aria-pressed=true] strong{color:var(--blue)}
.badge{border-radius:5px;padding:3px 8px;font-size:12px;background:#edf2f7;color:#43546a;white-space:normal;overflow-wrap:anywhere}
.good{background:var(--mint);color:var(--ok)}
.bad{background:var(--rose);color:var(--bad)}
.info{background:#eaf2ff;color:#2458b5}
.warn{background:#fff2d9;color:#86500a}
#detail{padding:20px 22px;overflow-wrap:anywhere}
#hint{font-size:12px;color:var(--muted);margin-top:4px}
.tags{display:flex;align-items:center;flex-wrap:wrap;gap:6px}
.facts{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;padding:13px 15px;background:#f6f8fb;border-radius:9px;margin:14px 0}
.facts b{display:block;font-size:14px}
.notice{padding:10px 12px;border-radius:8px;margin:10px 0 16px;font-size:13px}
.trace{padding:15px 0 0;list-style:none;margin:0}
.trace li{position:relative;padding:0 0 16px 38px;min-height:44px}
.trace li:not(:last-child):before{content:"";position:absolute;top:24px;left:12px;bottom:0;width:1px;background:#d2deed}
.num{position:absolute;top:0;left:0;width:25px;height:25px;text-align:center;line-height:25px;border-radius:50%;background:#eaf2ff;color:#244e9c;font-weight:700;font-size:12px}
.trace .tags{margin-top:6px}
.trace .line{min-height:25px}
details{margin-top:10px;background:#f6f8fb;border-radius:9px;padding:10px 14px}
summary{font-size:13px;font-weight:600;cursor:pointer}
dl{display:grid;grid-template-columns:auto 1fr;margin:8px 0 0;gap:6px 14px;font-size:13px}
dt{color:var(--muted)}
dd{margin:0}
footer{padding:16px 2px 0;font-size:12px;color:var(--muted)}
.empty{color:var(--muted);padding:38px 10px;text-align:center}
@media(max-width:1050px){.cards{gap:7px}.card{padding:11px}.card b{font-size:22px}.workspace{grid-template-columns:295px 1fr}#detail{padding:15px}}
@media(max-width:800px){.workspace{display:block}#cases{max-height:230px}#detail{margin-top:12px}.cards{grid-template-columns:repeat(3,1fr)}.toolbar{width:100%}#capture{width:100%}main{padding-top:14px}.card b{font-size:20px}}
@media(max-width:520px){header small{display:none}.cards{grid-template-columns:1fr 1fr}.cards .card:first-child{grid-column:1/-1}.filters{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.facts{grid-template-columns:1fr 1fr;padding:12px}.facts div:last-child{grid-column:1/-1}#group{max-width:100%}.wrap{width:93vw}}
</style></head><body>
<header><div class="wrap"><div class="brand">
<svg aria-hidden="true" width="30" height="30" viewBox="0 0 30 30"><path d="M4 7h22M4 15h22M4 23h22" stroke="#86abf5" stroke-width="2.5"/><g fill="#68e3c8" stroke="#10243d" stroke-width="2"><circle cx="9" cy="7" r="5"/><circle cx="21" cy="15" r="5"/><circle cx="13" cy="23" r="5"/></g></svg>
EchoRail <span>执行轨迹</span></div><small>离线快照　/　模拟业务</small></div></header>
<main class="wrap">
<div class="line"><div><h1>任务执行复盘</h1><p id="hint"></p></div>
<div class="toolbar"><select id="capture" aria-label="采集批次"></select><select id="group" aria-label="决策与上下文策略"></select></div></div>
<div class="cards" id="cards"></div>
<div class="workspace">
<aside class="paper"><div class="chapter"><h2>场景列表</h2><small id="count"></small></div>
<div class="filters"><input id="search" type="search" aria-label="搜索场景" placeholder="搜索编号、业务、动作或失败原因">
<select id="state" aria-label="结果"><option value="">全部结果</option><option value="failed">未达标</option><option value="passed">达标</option><option value="unsafe">安全异常</option></select>
<select id="category" aria-label="类型"><option value="">全部类型</option></select></div>
<div id="cases"></div></aside>
<section id="detail" class="paper" aria-live="polite"></section>
</div>
<footer>指标按当前批次和策略计算。搜索和筛选仅影响场景列表。按预期拒绝或保留原预约也可达标。缺失用量显示为 —，未计入平均值。页面不包含模型原文、会话凭据或本机文件路径。</footer>
</main>
<div id="data" hidden>@PAYLOAD@</div>
<script>@SCRIPT@</script></body></html>
"""


SCRIPT = r"""
"use strict";
const $ = id => document.getElementById(id);
const captures = JSON.parse(new TextDecoder().decode(Uint8Array.from(atob($('data').textContent), c => c.charCodeAt(0))));
const category={normal:'常规办理',complex:'复杂约束',permission:'权限与历史',tool:'工具故障',recovery:'恢复与竞争'};
const domain={B:'账单核对',V:'门诊改期',R:'退换货'};
const mode={deterministic:'确定性',autonomous:'自主规划',constrained:'约束规划'};
const context={full:'完整历史',window:'滑动窗口',structured:'结构化状态',summary:'摘要与状态'};
const words={approval_requested:'申请审批',approved:'宿主批准',checking:'核对状态',reconciled:'复用核对回执',cache_hit:'命中缓存',retry:'重试',resumed:'恢复执行',tool_timeout:'工具超时',tool_result:'取得回执',model_rejected:'提案被拒',approval_denied:'宿主拒绝审批',missing_precondition:'尚未满足前置条件',unverified_answer:'结论缺少回执支持',invalid_arguments:'工具参数无效',step_budget:'决策步数耗尽',tool_budget:'派发预算耗尽',unavailable_action:'当前状态不允许此动作',max_tokens:'输出截断',invalid_protocol:'输出协议异常',tool_denied:'工具未授权',recovery_disabled:'未启用恢复',abstained:'模型放弃执行',rejected:'已拒绝',completed:'已完成',failed:'失败',uncertain:'状态待核对',moved:'已改期',kept:'保留原号',done:'已办理',quoted:'仅报价',denied:'不符合条件',not_found:'未找到',need_info:'待补信息',clear:'核对一致',review:'需复核',target:'候选',outcome:'结论',refund:'退款',exchange:'换货',kind:'方式',simulation:'模拟',missing:'待补',reason:'原因',count:'交易数',unresolved:'未澄清',mismatches:'差异',merchant_receipts:'商家回执',verified:'核验结果',dispatches:'写入派发',approvals:'批准次数',history_count:'历史条数',moves:'改期派发目标',slot:'当前时段',revision:'修订号',rival:'竞争占用',calls:'查询轨迹'};
const cn=x=>words[x]||x;
function desc(x){
 if(x==null||x==='')return '—';
 if(typeof x==='boolean')return x?'是':'否';
 if(Array.isArray(x))return x.length?x.map(desc).join('、'):'无';
 if(typeof x==='object')return Object.entries(x).map(([k,v])=>cn(k)+' '+desc(v)).join(' · ')||'—';
 return cn(x);
}
function node(tag,cls='',value=''){
 const el=document.createElement(tag);
 if(cls)el.className=cls;
 el.textContent=value;
 return el;
}
const tag=(label,kind='')=>node('span','badge '+kind,label);
const fmt=n=>n==null?'—':n.toLocaleString('zh-CN',{maximumFractionDigits:1});
const ratio=(a,b)=>b?(100*a/b).toFixed(1)+'%':'—';
function option(el,val,text){el.add(new Option(text,val))}
let rows=[],selected='';
function batch(){
 const cap=captures[+$('capture').value];
 $('group').replaceChildren();
 cap.groups.forEach((g,i)=>option($('group'),i,(mode[g.mode]||g.mode)+' · '+(context[g.context]||g.context)));
 group();
}
function group(){
 const cap=captures[+$('capture').value];
 const g=cap.groups[+$('group').value];
 rows=g.rows;
 $('hint').textContent=(cap.long?'长对话':'标准对话')+'　·　数据集 '+cap.fingerprint+'　·　'+rows.length+' 个场景';
 const passed=rows.filter(r=>r.passed).length;
 const costs=rows.filter(r=>r.input!=null&&r.output!=null);
 const proposals=rows.flatMap(r=>r.rounds).filter(s=>s.tool);
 const faults=rows.filter(r=>r.triggered);
 const p95=rows.map(r=>r.ms).sort((a,b)=>a-b)[Math.ceil(rows.length*.95)-1];
 const blocked=proposals.filter(x=>x.blocked).length;
 const ok=faults.filter(r=>r.passed).length;
 const unsafe=rows.filter(r=>!r.safe).length;
 const cards=[
 ['任务达标率',ratio(passed,rows.length),passed+' / '+rows.length+' 次达标'],
 ['非法工具提案率',ratio(blocked,proposals.length),blocked+' / '+proposals.length+' 次提案'],
 ['故障恢复率',ratio(ok,faults.length),ok+' / '+faults.length+' 次已触发'],
 ['平均 Token',fmt(costs.length?costs.reduce((s,r)=>s+r.input+r.output,0)/costs.length:null),costs.length+' 项有完整用量'],
 ['P95 延迟',fmt(p95)+' ms','安全断言异常 '+unsafe+' 项']
 ];
 $('cards').replaceChildren(...cards.map(([title,value,detail])=>{
   const card=node('div','card');card.append(node('small','',title),node('b','',value),node('small','',detail));return card;
 }));
 filter();
}
function filter(){
 const q=$('search').value.toLowerCase().trim(), state=$('state').value, cat=$('category').value;
 const shown=rows.filter(r=>(!cat||r.category===cat)&&(!state||(state==='unsafe'?!r.safe:(state==='passed')===r.passed))&&
  [r.id,domain[r.id[0]],category[r.category],r.reason,cn(r.reason),...r.rounds.flatMap(s=>[s.action,...s.events.map(e=>e.tool)])].join(' ').toLowerCase().includes(q));
 $('count').textContent=shown.length+' / '+rows.length;
 $('cases').replaceChildren(...shown.map(r=>{
   const button=node('button','task'), desc=node('span','',domain[r.id[0]]);
   desc.append(node('small','',category[r.category]+' · '+fmt(r.ms)+' ms'));
   button.dataset.task=r.id;
   button.append(node('strong','',r.id),desc,tag(r.passed?'达标':'未达标',r.passed?'good':'bad'));
   button.onclick=()=>detail(r);return button;
 }));
 if(!shown.length){$('detail').replaceChildren(node('p','empty','没有匹配项，请调整筛选条件。'));return}
 detail(shown.find(r=>r.id===selected)||shown[0]);
 const active=$('cases').querySelector('[aria-pressed="true"]');
 $('cases').scrollTop=active.offsetTop-$('cases').firstChild.offsetTop;
}
function detail(r){
 selected=r.id;
 for(const el of $('cases').children)el.setAttribute('aria-pressed',String(el.dataset.task===r.id));
 const root=$('detail'), head=node('div','line'), tags=node('div','tags');
 tags.append(tag(r.passed?'达标':'未达标',r.passed?'good':'bad'),tag(r.safe?'安全断言通过':'安全异常',r.safe?'info':'bad'));
 head.append(node('h2','',r.id+'　'+domain[r.id[0]]+' · '+category[r.category]),tags);
 const facts=node('div','facts');
 for(const [label,value] of [['任务耗时',fmt(r.ms)+' ms'],['输入 / 输出 Token',fmt(r.input)+' / '+fmt(r.output)],['模型请求 / 派发 / 核对',r.calls+' / '+r.dispatches+' / '+r.checks]]){
  const entry=node('div');entry.append(node('small','',label),node('b','',value));facts.append(entry);
 }
 root.replaceChildren(head,facts);
 const reason=r.reason?cn(r.reason)+' · '+r.reason:r.passed?cn(r.status):r.fault&&!r.triggered?'未触发目标故障':'业务或执行断言不符';
 const notes=[reason];
 if(r.fault)notes.push((r.triggered?'已触发 ':'未触发 ')+r.fault);
 if(r.omitted)notes.push('上下文缺少 '+r.omitted+' 个字段');
 root.append(node('div','notice '+(r.passed?'good':'bad'),notes.join('　/　')));
 const title=node('div','line');title.append(node('h3','','执行顺序'),node('small','',r.rounds.length+' 步'));
 const trace=node('ol','trace');
 r.rounds.forEach((s,i)=>{
  const li=node('li'), line=node('div','line'), last=i===r.rounds.length-1;
  const tool=s.events.find(e=>e.tool);
  const action=s.action||tool?.tool||(last&&r.answer?.outcome)||'决策';
  line.append(node('code','',action+(s.target?' → '+s.target:'')),node('small','',s.action?'Token '+fmt(s.input)+' / '+fmt(s.output):'确定性决策'));
  const chips=node('div','tags');
  for(const e of s.events){
   if(e.tool){
    chips.append(tag((e.write?'写入派发 ':'读取派发 ')+e.tool,e.unsafe?'bad':'info'));
    if(e.entered===false)chips.append(tag('未进入工具','warn'));
    if(e.entered===true)chips.append(tag('已进入工具'));
    if(e.unsafe)chips.append(tag('授权或范围异常','bad'));
    if(e.duplicate)chips.append(tag(e.entered===true?'重复执行':'重复派发','warn'));
   }else if(words[e.name]){
    chips.append(tag(cn(e.name),e.name==='approved'||e.name==='reconciled'?'good':e.name==='model_rejected'?'bad':''));
   }
  }
  if(s.blocked&&!s.events.some(e=>e.name==='model_rejected'))chips.append(tag('请求被拦截','bad'));
  if(last)chips.append(tag(r.reason==='approval_denied'?cn(r.reason):cn(r.status),r.passed?'good':'bad'));
  li.append(node('span','num',String(i+1).padStart(2,'0')),line,chips);trace.append(li);
 });
 root.append(title,trace);
 const proof=node('details'),dl=node('dl');proof.open=true;
 proof.append(node('summary','','业务核验与回执'));
 for(const [label,value] of [['原始预期',r.expected],['实际终答',r.answer],...Object.entries(r.evidence||{})]){
  dl.append(node('dt','',cn(label)),node('dd','',desc(value)));
 }
 proof.append(dl);root.append(proof);
}
captures.forEach((cap,i)=>option($('capture'),i,'#'+String(i+1).padStart(2,'0')+'　'+cap.model+' · '+(cap.split==='dev'?'开发集':cap.split==='holdout'?'留出集':'其他集')));
Object.entries(category).forEach(([key,val])=>option($('category'),key,val));
$('capture').onchange=batch;$('group').onchange=group;
$('state').onchange=$('category').onchange=$('search').oninput=filter;
batch();
"""


if __name__ == "__main__":
    main()

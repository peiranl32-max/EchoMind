"""Opt-in, allowlisted JSONL observations. Never persist text, identities or raw traces."""
import contextvars
import hashlib
import json
import logging
import math
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

LOG = logging.getLogger(__name__)
CURRENT = contextvars.ContextVar('echomind_routing_observation', default=None)
ROLES = frozenset(('general','billing','technical','escalation'))
PROTOCOL_STATES = frozenset(('legacy_plain','structured_valid','mixed_format','damaged_protocol',
    'validation_failed','missing_protocol','truncated_protocol','truncated_text','plain_valid'))


def now():
    return datetime.now(timezone.utc).isoformat()


def role(value):
    value = getattr(value, 'value', value)
    if value not in ROLES:
        raise ValueError('Unknown role')
    return value


def number(value, minimum=0, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value):
        return None
    return value if value >= minimum and (maximum is None or value <= maximum) else None


def fingerprint(files=('agents/agent_orchestrator.py','agents/request_scope.py','agents/graph_orchestrator.py')):
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for name in files:
        digest.update((root/name).read_bytes())
    return digest.hexdigest()


class Journal:
    """One writer process per directory; one bounded O_APPEND write under a thread lock."""
    def __init__(self, directory, *, code_hash=None):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.errors = 0
        self.code_hash = code_hash if code_hash is not None else fingerprint()

    def append(self, event, filename='events.jsonl'):
        if filename not in ('events.jsonl','feedback.jsonl'):
            raise ValueError('Unsupported journal file')
        data = (json.dumps(event,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode('utf-8')
        if len(data) > 16384:
            raise ValueError('Journal event exceeds size limit')
        with self.lock:
            fd = os.open(self.directory/filename, os.O_WRONLY|os.O_CREAT|os.O_APPEND, 0o600)
            try:
                if os.write(fd,data) != len(data):
                    raise OSError('Partial journal write')
            finally:
                os.close(fd)

    def failed(self):
        self.errors += 1
        LOG.warning('Routing journal write/observation failed; routing response unchanged')


def journal_from_environment():
    directory = os.getenv('ECHOMIND_ROUTING_LOG_DIR','').strip()
    try:
        return Journal(directory) if directory else None
    except Exception:
        LOG.warning('Routing journal initialization failed; observation disabled')
        return None


class Observation:
    def __init__(self, owner, req, journal):
        self.owner, self.req, self.journal = owner, req, journal
        self.id = str(uuid.uuid4())
        self.selection = None
        self.started = time.monotonic()

    def select(self, decision, clarification=False, caller_provided=False):
        if self.selection is not None:
            return  # run -> run_parallel is one observation, never two.
        from core.intent_recognizer import IntentCategory
        primary = role(decision.primary_agent)
        auxiliaries = [role(x) for x in decision.supporting_agents]
        if len(set(auxiliaries)) != len(auxiliaries) or primary in auxiliaries:
            raise ValueError('Invalid supporting roles')
        scope = self.owner._request_scope(self.req)
        scores = self.owner._domain_scores(self.req, scope)
        excluded = {state:sum(s == state for _,s in scope.excluded)
                    for state in ('negated','resolved','background')}
        intent = getattr(self.req.intent,'value',None)
        if intent not in {x.value for x in IntentCategory}:
            intent = None
        urgency = getattr(self.req.urgency,'name',None)
        urgency = urgency if urgency in ('LOW','MEDIUM','HIGH','CRITICAL') else None
        action = sorted(auxiliaries)
        kind = 'clarification' if clarification else 'caller_provided' if caller_provided else 'rules'
        event = {'schema_version':1,'kind':'decision','observation_id':self.id,'timestamp':now(),
            'data_origin':'observed','routing_code_sha256':self.journal.code_hash,
            'orchestration_backend':getattr(self.owner,'_orchestration_backend','native'),
            'features':{'intent':intent,'urgency':urgency,
                        'intent_confidence':number(self.req.intent_confidence,maximum=1),
                        'domain_scores':{role(k):number(v) for k,v in scores.items()},
                        'excluded_clause_counts':excluded,
                        'role_available':{role(k):bool(v) for k,v in self.owner._pool.items()},
                        'monitor_degraded':{role(k):bool(self.owner._monitor_degraded(k))
                            for k in self.owner._pool if role(k) in ('technical','billing')}},
            'primary_agent':primary,'selected_aux':action,
            'required_aux':action,'allowed_actions':[action],
            'constraint_basis':'conservative_caller_supplied_action' if caller_provided else 'conservative_current_scoped_tasks',
            'decision_kind':kind,'clarification':clarification,
            'exploration':None if caller_provided else False,
            'behavior_policy':'caller_provided_unknown' if caller_provided else 'current_deterministic_rules',
            'propensity':None if caller_provided else 1.0,
            'partition':'observational_unassigned'}
        # Current auxiliary tasks are conservatively mandatory; no inferred permission to drop them.
        self.journal.append(event)
        self.selection = event

    def finish(self, result=None, error=None):
        if self.selection is None:
            return  # Recognition failed before any routing decision; no fabricated action.
        event = {'schema_version':1,'kind':'outcome','observation_id':self.id,'timestamp':now(),
            'status':'exception' if error else 'returned',
            'error_type':type(error).__name__ if error else None,
            'orchestration_wall_ms':round((time.monotonic()-self.started)*1000,3),
            'response_complete':getattr(result,'response_complete',False),
            'truncated':getattr(result,'truncated',False),
            'protocol_status':getattr(result,'protocol_status',None) if getattr(result,'protocol_status',None) in PROTOCOL_STATES else None,
            'result_agent_type':role(result.agent_type) if result is not None else None,
            'result_agent_types':[role(x) for x in result.agent_types] if result is not None else [],
            'tool_trace_records':len(result.tool_traces) if result is not None else 0,
            'generation_detail_records':len(result.generation_details) if result is not None else 0,
            'sdk_attempts':None,'token_usage':None,'quality_verdict':None}
        self.journal.append(event)
        if result is not None:
            result.routing_observation_id = self.id


def observe_selection(owner, req, decision, caller_provided=False):
    observation = CURRENT.get()
    if observation and observation.owner is owner and observation.req is req:
        try:
            observation.select(decision,caller_provided=caller_provided)
        except Exception:
            observation.journal.failed()


def observe_clarification(owner, req):
    observation = CURRENT.get()
    if observation and observation.owner is owner and observation.req is req:
        try:
            from types import SimpleNamespace
            observation.select(SimpleNamespace(primary_agent='general',supporting_agents=[]),clarification=True)
        except Exception:
            observation.journal.failed()


async def observe_call(owner, req, invoke):
    active = CURRENT.get()
    journal = getattr(owner,'_routing_journal',None)
    if journal is None or (active and active.owner is owner and active.req is req):
        return await invoke()
    observation = Observation(owner,req,journal)
    token = CURRENT.set(observation)
    try:
        try:
            result = await invoke()
        except BaseException as error:
            try:
                observation.finish(error=error)
            except Exception:
                journal.failed()
            raise
        try:
            observation.finish(result=result)
        except Exception:
            journal.failed()
        return result
    finally:
        CURRENT.reset(token)

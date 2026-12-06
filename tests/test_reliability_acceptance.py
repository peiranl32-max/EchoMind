"""Real local graph/SQLite and MCP wire; no model or business database."""
import asyncio
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from workflows.after_sales import AfterSalesWorkflow, TaskNotFound
from workflows.mock_business import MockBusiness
from test_after_sales_workflow import FULL,SINGLE
from test_mcp_protocol import parameters
from echomind_tools.stdio_client import connect_stdio
from echomind_tools.protocol import MCPToolError


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import httpx
    def blocked(*a,**kw):raise AssertionError('No external HTTP allowed')
    monkeypatch.setattr(httpx.HTTPTransport,'handle_request',blocked)
    monkeypatch.setattr(httpx.AsyncHTTPTransport,'handle_async_request',blocked)


def metrics(path,label,durations,**extra):
    ordered=sorted(durations)
    result={'fixture_only':True,'label':label,'count':len(ordered),'seconds':durations,
        'p50_seconds':ordered[(len(ordered)-1)//2],
        'p95_seconds':ordered[min(len(ordered)-1,int(len(ordered)*.95))],**extra}
    path.write_text(json.dumps(result,indent=2))


class CountedBusiness(MockBusiness):
    def __init__(self):self.calls={'order':0,'transactions':0}
    def lookup_order(self,*args):
        self.calls['order']+=1;return super().lookup_order(*args)
    def lookup_transactions(self,*args):
        self.calls['transactions']+=1;return super().lookup_transactions(*args)


def test_24_concurrent_identical_start_and_resume_execute_once(tmp_path):
    business=CountedBusiness();service=AfterSalesWorkflow(tmp_path/'demo',business)
    durations=[]
    def timed(fn,args):
        now=time.monotonic();value=fn(**args);durations.append(time.monotonic()-now);return value
    try:
        args=dict(task_id=str(uuid.uuid4()),user_id='demo-user',conv_id='c1',request_id='same-start',message=FULL)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results=list(pool.map(lambda _:timed(service.start,args),range(24)))
        assert all(r==results[0] for r in results)
        first=results[0];assert first['pause']['kind']=='review'
        args=dict(task_id=first['task_id'],user_id='demo-user',conv_id='c1',request_id='same-review',
            revision=first['revision'],interrupt_id=first['pause']['id'],action='review',decision='continue',reviewer='fixture')
        with ThreadPoolExecutor(max_workers=8) as pool:
            done=list(pool.map(lambda _:timed(service.resume,args),range(24)))
        assert all(r==done[0] for r in done)
        assert done[0]['revision']==2 and done[0]['status']=='completed'
        assert len(done[0]['tool_attempts'])==3 and business.calls=={'order':1,'transactions':1}
        assert not done[0]['refund_executed']
        metrics(tmp_path/'workflow-replay-latency.json','48 calls / one task',durations,business_calls=business.calls)
    finally:service.close()


def test_16_concurrent_tasks_remain_isolated_after_restart(tmp_path):
    business=CountedBusiness();directory=tmp_path/'demo';service=AfterSalesWorkflow(directory,business)
    durations=[]
    def submit(index):
        now=time.monotonic();result=service.start(task_id=str(uuid.uuid4()),user_id='demo-user',conv_id=f'c-{index}',
            request_id='start',message=SINGLE);durations.append(time.monotonic()-now);return result
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(submit,range(16)))
        assert len({r['task_id'] for r in results})==16
        assert all(r['status']=='completed' and len(r['tool_attempts'])==2 for r in results)
        assert business.calls=={'order':16,'transactions':16}
        for index,row in enumerate(results):
            with pytest.raises(TaskNotFound):service.get(row['task_id'],'demo-user',f'c-{index+1}')
        metrics(tmp_path/'workflow-tasks-latency.json','16 distinct tasks / 8 threads',durations)
    finally:service.close()
    restored=AfterSalesWorkflow(directory,business)
    try:
        for index,row in enumerate(results):assert restored.get(row['task_id'],'demo-user',f'c-{index}')==row
        assert business.calls=={'order':16,'transactions':16}
    finally:restored.close()


def test_real_mcp_24_concurrent_requests_and_clean_disconnect(tmp_path):
    async def scenario():
        durations=[]
        async with connect_stdio(parameters()) as client:
            async def query(index):
                now=time.monotonic();rows=await client.search_handler({'query':'退款' if index%2==0 else '审核'})
                durations.append(time.monotonic()-now)
                assert len(rows)==1 and rows[0]['id']=='block-1'
                assert rows[0]['score']==(.9 if index%2==0 else .8)
            await asyncio.gather(*(query(i) for i in range(24)))
            assert client.available
        assert not client.available
        metrics(tmp_path/'mcp-concurrency-latency.json','24 actual stdio requests',durations)
    asyncio.run(scenario())


def test_real_mcp_timeout_invalidates_connection_without_replay(tmp_path):
    async def scenario():
        async with connect_stdio(parameters()) as client:
            client.timeout_s=.1;now=time.monotonic()
            with pytest.raises(MCPToolError,match='mcp_timeout'):await client.search_handler({'query':'offline-slow'})
            elapsed=time.monotonic()-now
            assert not client.available
            with pytest.raises(MCPToolError,match='mcp_connection_unavailable'):await client.search_handler({'query':'退款'})
            metrics(tmp_path/'mcp-timeout-latency.json','100ms fixture timeout',[elapsed],automatic_retry=False)
    asyncio.run(scenario())


def test_crash_before_readonly_tool_receipt_can_requery_but_not_refund(tmp_path):
    """Document the exact-once boundary; never claim arbitrary writes are safe."""
    class CrashBeforeReceipt(CountedBusiness):
        crashed=False
        def lookup_order(self,*args):
            value=super().lookup_order(*args)
            if not self.crashed:
                self.crashed=True
                raise SystemExit('fixture crash after read, before durable receipt')
            return value
    business=CrashBeforeReceipt();directory=tmp_path/'demo';service=AfterSalesWorkflow(directory,business)
    args=dict(task_id=str(uuid.uuid4()),user_id='demo-user',conv_id='c1',request_id='crash-read',message=SINGLE)
    try:
        with pytest.raises(SystemExit):service.start(**args)
    finally:service.close()
    restored=AfterSalesWorkflow(directory,business)
    try:
        done=restored.start(**args)
        assert done['status']=='completed' and not done['refund_executed']
        assert business.calls=={'order':2,'transactions':1} # read without receipt is replayed
        assert len(done['tool_attempts'])==2 # receipts alone cannot count the interrupted read
        assert restored.start(**args)==done
        assert business.calls=={'order':2,'transactions':1}
    finally:restored.close()

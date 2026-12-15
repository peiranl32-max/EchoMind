"""Run an isolated deterministic demo, including close/reopen recovery."""
import argparse
import json
import uuid
from pathlib import Path

from workflows.after_sales import AfterSalesWorkflow


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--storage-dir',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    directory=Path(args.storage_dir)
    output=Path(args.output)
    if directory.exists() or output.exists():
        parser.error('Use new storage and output paths; existing records will not be overwritten')
    output.parent.mkdir(parents=True,exist_ok=True)
    records=[]
    service=AfterSalesWorkflow(directory)
    task_id=str(uuid.uuid4())
    def submit(result, request_id, **payload):
        return service.resume(task_id=task_id,user_id='demo-user',conv_id='demo-conversation',
            request_id=request_id,revision=result['revision'],interrupt_id=result['pause']['id'],
            action=result['pause']['kind'],**payload)
    try:
        result=service.start(task_id=task_id,user_id='demo-user',conv_id='demo-conversation',
            request_id='demo-start',message='我想核验订单信息。')
        records.append({'step':'start', 'result':result})
        result=submit(result,'demo-fields',message='订单号是 #DEMO1001，支付金额是99元，支付渠道是支付宝。')
        records.append({'step':'fields', 'result':result})
    finally:
        service.close()
    service=AfterSalesWorkflow(directory)
    try:
        result=service.get(task_id,'demo-user','demo-conversation')
        records.append({'step':'reopened_storage', 'result':result})
        result=submit(result,'demo-date',message='支付日期是2026-11-01。')
        records.append({'step':'mock_queries', 'result':result})
        done=submit(result,'demo-review',decision='continue',reviewer='demo-reviewer')
        records.append({'step':'mock_review', 'result':done})
        replay=service.resume(task_id=task_id,user_id='demo-user',conv_id='demo-conversation',
            request_id='demo-review',revision=result['revision'],interrupt_id=result['pause']['id'],
            action='review',decision='continue',reviewer='demo-reviewer')
        assert replay==done
        records.append({'step':'same_request_replay', 'result':replay})
    finally:
        service.close()
    with output.open('x',encoding='utf-8') as handle:
        json.dump({'simulation':True,'model_calls':0,'continuous_chat_test':False,
                   'records':records},handle,ensure_ascii=False,indent=2)
    print(json.dumps({'status':done['status'],'model_calls':0,'tool_attempts':len(done['tool_attempts']),
                      'output':str(output)},ensure_ascii=False))


if __name__=='__main__':
    main()

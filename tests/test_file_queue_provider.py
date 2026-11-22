from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import threading
import time

import pytest

from contracts.llm import LLMRequest
from contracts.models import to_json
from contracts.providers.file_queue import FileQueueAdapter
from contracts.registry import atomic_json


def reply(directory, *, valid=True, mutate=False):
    deadline=time.monotonic()+5
    while time.monotonic()<deadline:
        states=list(directory.glob('*/state.json'))
        if states:
            path=states[0].parent
            state=json.loads(states[0].read_text())
            if mutate:
                atomic_json(path/'request.json',{'modified':True})
            (path/'response.txt').write_text('{"decisions":[]}',encoding='utf-8')
            atomic_json(path/'agent_receipt.json',{'agent_id':'isolated-test-worker','fork_turns':'none' if valid else 'all','request_sha256':state['request_sha256']})
            return
        time.sleep(0.01)
    raise AssertionError('No dispatched request')


@pytest.mark.parametrize('valid,mutate,match',[(True,False,None),(False,False,'isolated thread'),(True,True,'modified')])
def test_external_response_requires_original_request_and_isolated_receipt(tmp_path,valid,mutate,match):
    request=LLMRequest('Only test JSON',{'table':'Test'},{'type':'object'})
    thread=threading.Thread(target=reply,args=(tmp_path,),kwargs={'valid':valid,'mutate':mutate})
    thread.start()
    try:
        if match:
            with pytest.raises(ValueError,match=match):
                FileQueueAdapter(tmp_path,timeout=3,poll_seconds=0.01).complete(request)
        else:
            result=FileQueueAdapter(tmp_path,timeout=3,poll_seconds=0.01).complete(request)
            assert result.text=='{"decisions":[]}'
            assert result.usage['external_model_responses']==1
            assert result.usage['output_tokens'] is None
            assert json.loads(next(tmp_path.glob('*/request.json')).read_text())==asdict(request)
    finally:
        thread.join(timeout=5)


def test_unanswered_external_request_times_out_without_fabricating_response(tmp_path):
    with pytest.raises(TimeoutError):
        FileQueueAdapter(tmp_path,timeout=0.03,poll_seconds=0.01).complete(LLMRequest('Test',{'table':'T'},{}))
    assert not list(tmp_path.glob('*/response.txt'))

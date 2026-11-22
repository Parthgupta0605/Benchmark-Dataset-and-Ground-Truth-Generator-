import json
from types import SimpleNamespace
import pytest
from contracts.providers.pragya_rpc import PragyaRPCAdapter


def test_forwarded_http_preserves_payload_and_chunked_response(monkeypatch):
    sent=[]
    def run(command,**kwargs):
        sent.append((command,kwargs['input']))
        return SimpleNamespace(returncode=0,stdout=b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nB\r\n{"ok":true}\r\n0\r\n\r\n')
    monkeypatch.setattr('contracts.providers.pragya_rpc.subprocess.run',run)
    provider=PragyaRPCAdapter(node='allocated001')
    payload={'text':'$(no_execution) `literal` \u20b9'}
    assert provider.api('/api/chat',payload)=={'ok':True}
    command,wire=sent[0]
    assert 'no_execution' not in ' '.join(command)
    assert json.loads(wire.split(b'\r\n\r\n',1)[1])==payload
    assert '-W' in command[-1]


def test_forwarder_rejects_shell_nodes_and_http_errors(monkeypatch):
    with pytest.raises(ValueError): PragyaRPCAdapter(node='node;bad')
    monkeypatch.setattr('contracts.providers.pragya_rpc.subprocess.run',lambda *a,**k:SimpleNamespace(returncode=0,stdout=b'HTTP/1.1 500 Error\r\nContent-Length: 0\r\n\r\n'))
    with pytest.raises(RuntimeError,match='HTTP 500'): PragyaRPCAdapter(node='node').api('/api/chat',{})

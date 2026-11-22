"""Ollama transport through an authenticated login and allocated compute node.

The daemon stays bound to compute-node loopback. Payloads travel over stdin,
never in shell command arguments, and login nodes perform no inference.
"""
import json
import io
import http.client
import re
import shlex
import subprocess
from .ollama import OllamaAdapter

class PragyaRPCAdapter(OllamaAdapter):
    def __init__(self, *, node, **kwargs):
        if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9.-]{0,100}',node):
            raise ValueError('Invalid compute node')
        super().__init__(**kwargs)
        inner=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=accept-new',node,
            '-W','127.0.0.1:11438']
        self.command=['ssh','-S','/tmp/lakegen-pragya-cs1230507.sock','-o','BatchMode=yes',
            '-o','ConnectTimeout=15','cs1230507@pragya.iitd.ac.in',shlex.join(inner)]

    def api(self,path,data=None):
        if not re.fullmatch(r'/api/[a-z]+',path):
            raise ValueError('Invalid API path')
        body=b'' if data is None else json.dumps(data,allow_nan=False).encode()
        wire=((('GET' if data is None else 'POST')+' '+path+' HTTP/1.1\r\nHost: 127.0.0.1:11438\r\n'
            'Content-Type: application/json\r\nConnection: close\r\nContent-Length: '+str(len(body))+'\r\n\r\n').encode()+body)
        result=subprocess.run(self.command,input=wire,capture_output=True,timeout=self.timeout+60)
        if result.returncode:
            # Avoid leaking arbitrary response bodies or shell environment data.
            raise RuntimeError('Authenticated compute-node Ollama RPC failed; exit '+str(result.returncode))
        class Socket:
            def makefile(self,*args,**kwargs): return io.BytesIO(result.stdout)
        response=http.client.HTTPResponse(Socket()); response.begin()
        if response.status != 200:
            raise RuntimeError('Compute-node Ollama HTTP '+str(response.status))
        return json.loads(response.read())

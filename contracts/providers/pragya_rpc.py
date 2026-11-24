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
    def __init__(self, *, node, ssh_host="pragya.iitd.ac.in", control_socket=None, ollama_port=11438, **kwargs):
        if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9.-]{0,100}',node):
            raise ValueError('Invalid compute node')
        if not re.fullmatch(r'(?:[a-zA-Z0-9_][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9][a-zA-Z0-9_.-]*', ssh_host):
            raise ValueError('Invalid SSH login host or alias')
        if type(ollama_port) is not int or not 1 <= ollama_port <= 65535:
            raise ValueError('Invalid Ollama port')
        super().__init__(**kwargs)
        self.endpoint = f"127.0.0.1:{ollama_port}"
        inner = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o',
                 'StrictHostKeyChecking=accept-new', '-W', self.endpoint, node]
        self.command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15']
        if control_socket is not None:
            self.command.extend(['-S', str(control_socket)])
        self.command.extend(['--', ssh_host, shlex.join(inner)])

    def api(self,path,data=None):
        if not re.fullmatch(r'/api/[a-z]+',path):
            raise ValueError('Invalid API path')
        body=b'' if data is None else json.dumps(data,allow_nan=False).encode()
        wire=((('GET' if data is None else 'POST')+' '+path+' HTTP/1.1\r\nHost: '+self.endpoint+'\r\n'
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

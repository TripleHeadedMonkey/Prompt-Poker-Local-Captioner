"""Start the exact configured local model, then the captioner."""
import json,os,pathlib,runpy,socket,subprocess,sys,time,urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[1];BASE='http://127.0.0.1:8081'
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def api(path):
 with OPENER.open(BASE+path,timeout=3) as r:return json.load(r)
def listening():
 with socket.socket() as s:s.settimeout(1);return s.connect_ex(('127.0.0.1',8081))==0
def main():
 cfg=json.loads((ROOT/'config.json').read_text(encoding='utf8'))
 model=pathlib.Path(cfg['qwen_model']);vision=pathlib.Path(cfg['vision']);exe=pathlib.Path(cfg['runtime'])
 for p in (model,vision,exe):
  if not p.is_file():raise FileNotFoundError(f'Required file not found: {p}')
 proc=None;log=None
 try:
  if listening():
   p=api('/props');existing=os.path.normcase(os.path.abspath(p.get('model_path','')));expected=os.path.normcase(os.path.abspath(model))
   if existing!=expected or not p.get('modalities',{}).get('vision'):raise RuntimeError('Port 8081 is occupied by a different server or one without vision. Close it and retry.')
   print('Using the matching model already running on port 8081.',flush=True)
  else:
   data=pathlib.Path(cfg['data_dir']);data.mkdir(parents=True,exist_ok=True);log=(data/'llama-server.log').open('ab')
   args=[str(exe),'-m',str(model),'--mmproj',str(vision),'--no-mmproj-offload','--host','127.0.0.1','--port','8081','--load-mode','mmap','--lazy-mode','on','-ot','per_layer_token_embd=CPU','-ngl','999','--fit','off','-np','1','-fa','on','-ctk','q8_0','-ctv','q8_0','-c','32768','-b','1024','-ub','512','--jinja']
   proc=subprocess.Popen(args,cwd=str(exe.parent),stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));print('Loading Qwen. This may take a few minutes...',flush=True)
   deadline=time.monotonic()+300
   while time.monotonic()<deadline:
    if proc.poll() is not None:raise RuntimeError(f'Model server exited. Check {data / "llama-server.log"}')
    try:
     if api('/health').get('status')=='ok':break
    except Exception:pass
    time.sleep(1)
   else:raise TimeoutError('Model server did not become ready in five minutes.')
   p=api('/props')
   if not p.get('modalities',{}).get('vision'):raise RuntimeError('Model server loaded without vision support.')
  runpy.run_path(str(ROOT/'src'/'captioner.py'),run_name='__main__')
 finally:
  if proc is not None and proc.poll() is None:
   proc.terminate()
   try:proc.wait(timeout=15)
   except subprocess.TimeoutExpired:proc.kill();proc.wait()
  if log:log.close()
if __name__=='__main__':
 try:main()
 except Exception as exc:print('Could not start captioner:',exc,file=sys.stderr);sys.exit(1)

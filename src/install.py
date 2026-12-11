"""Interactive Windows installer. Models stay on the chosen local drive."""
from __future__ import annotations
import hashlib,json,os,pathlib,shutil,subprocess,sys,tempfile,urllib.request,zipfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
QREPO='AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF'
QREV='95e7771c7eddf10c46201b6f425bf03d353b175c'
VREV='056c2fff7a5a15c1068cd0741bb9eb1b9c40b39e'
KREPO='kandinskylab/Kandinsky-ImageSR-2.0-GGUF'
KREV='a7404c7cee2ea0d3dc216dd181102543dc906f5c'
SHARD1='Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf'
SHARD2='Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00002-of-00002.gguf'
VISION='mmproj-Qwen4-35B-A3B-F16.gguf'
KWEIGHTS='Kandinsky-ImageSR-2.0-x1-Q8_0.gguf'
FACE='face_yolov8m.pt'
FACE_HASH='717923c19b3f4bbf5250b728f1fa6b2cb72a33aed1d236ea9caf0e21ad943e5f'
HASHES={SHARD1:'c64444d6549f81d9674738cbde2f65433dc4fa8e84e9c8f7f8ac1e0a5698eee8',SHARD2:'49b857ad091ade192fedea77effbb613853803ec78cfeF2a021d0502106ad089'.lower(),VISION:'2cbab98319622627295d8bc182e79e504e5417c868633119fe1c0037561f1855',KWEIGHTS:'4e56a9da4e37f0114283d2a62bdcf240a7047a3e2252d9fd73568b8f4aff5ac7'}
# Qwen shard 1 hash below is the published SHA-256, not the Xet identifier.
HASHES[SHARD1]='c64444d6549f81d9674738cbde2f65433dc4fa8e84e9c8f7f8ac1e0a5698eee8'
K_SUPPORT={'model_index.json':'30b0f0c5820935680b243b3b1e388cc57db06f2cfa2d41f091ebcb99b29bbab7','transformer/config.json':'6ea93df1a9e2279ca858862bbe1b03b1c3fa4568c1c26961022005b0b550bf9f','vae/config.json':'d37d708148a6d63f00080f2e9ab67904de8a52cb75b2601b1ca9dbd3674850a1','vae/diffusion_pytorch_model.safetensors':'f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3'}
def yes(prompt):
 while True:
  value=input(prompt+' [y/n]: ').strip().lower()
  if value in ('y','yes'):return True
  if value in ('n','no'):return False
  print('Please enter y or n.')
def path_input(prompt,default=None):
 while True:
  value=input(prompt+(f' [{default}]' if default else '')+': ').strip().strip('"') or str(default or '')
  if value:return pathlib.Path(value).expanduser().resolve()
def run(*args):
 print('Installing:',args[-1],flush=True);subprocess.run(list(map(str,args)),check=True)
def verify(path,expected=None):
 path=pathlib.Path(path)
 if not path.is_file():raise FileNotFoundError(f'Missing file: {path}')
 expected=expected or HASHES.get(path.name)
 if expected:
  print(f'Verifying {path.name} (large files can take a while)...',flush=True);h=hashlib.sha256()
  with path.open('rb') as f:
   for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
  if h.hexdigest().lower()!=expected:raise ValueError(f'File does not match the tested version: {path}')
 return path

def secure_extract(archive,destination):
 destination=destination.resolve()
 with zipfile.ZipFile(archive) as z:
  for info in z.infolist():
   target=(destination/info.filename).resolve()
   if target!=destination and destination not in target.parents:raise ValueError('Unsafe path in runtime archive')
  z.extractall(destination)
def download_runtime(data):
 runtime=data/'llama-b12973-cuda-12.4';runtime.mkdir(parents=True,exist_ok=True)
 names=['llama-b12973-bin-win-cuda-12.4-x64.zip','cudart-llama-bin-win-cuda-12.4-x64.zip']
 headers={'User-Agent':'prompt-poker-local-installer','Accept':'application/vnd.github+json'}
 with urllib.request.urlopen(urllib.request.Request('https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b12973',headers=headers),timeout=60) as r:metadata=json.load(r)
 assets={a['name']:a for a in metadata['assets']}
 for name in names:
  item=assets[name];digest=item.get('digest') or ''
  if not digest.startswith('sha256:'):raise RuntimeError('GitHub did not publish a runtime checksum; refusing unverified executable download.')
  file=data/(name+'.download');print('Downloading',name,flush=True)
  try:
   with urllib.request.urlopen(urllib.request.Request(item['browser_download_url'],headers={'User-Agent':'prompt-poker-local-installer'}),timeout=90) as resp,file.open('wb') as f:shutil.copyfileobj(resp,f,1024*1024)
   h=hashlib.sha256()
   with file.open('rb') as f:
    for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
   if h.hexdigest().lower()!=digest.split(':',1)[1].lower():raise RuntimeError('Runtime archive checksum mismatch')
   secure_extract(file,runtime)
  finally:file.unlink(missing_ok=True)
 exe=runtime/'llama-server.exe'
 if not exe.is_file():raise FileNotFoundError('The runtime archive did not contain llama-server.exe')
 return exe

def main():
 if os.name!='nt':raise RuntimeError('This installer currently supports Windows only.')
 print('Prompt Poker Local Captioner: model selection and installation')
 print('A CUDA-capable NVIDIA GPU, current driver, Python 3.12, fast SSD and substantial free space are required.')
 data=path_input('Where should models, runtime and detector files be stored?',ROOT/'data');data.mkdir(parents=True,exist_ok=True)
 from huggingface_hub import snapshot_download
 if yes('Do you already have the exact tested two-part Qwen GGUF model?'):
  qdir=path_input('Folder containing both Qwen GGUF shards')
 else:
  qdir=data/'qwen';qdir.mkdir(parents=True,exist_ok=True);print('Downloading approximately 24 GB of Qwen model files...',flush=True)
  if shutil.disk_usage(data).free<26_000_000_000:raise OSError('The chosen data drive needs at least 26 GB free for the Qwen shards.')
  snapshot_download(QREPO,revision=QREV,local_dir=qdir,allow_patterns=[SHARD1,SHARD2])
 for n in (SHARD1,SHARD2):verify(qdir/n)
 if yes('Do you already have the exact tested Qwen vision projector?'):
  vision=path_input('Full path to '+VISION)
 else:
  vdir=data/'vision';vdir.mkdir(parents=True,exist_ok=True);snapshot_download(QREPO,revision=VREV,local_dir=vdir,allow_patterns=[VISION]);vision=vdir/VISION
 if vision.name!=VISION:raise ValueError('Select the exact tested F16 vision projector.')
 verify(vision)
 if yes('Do you already have Kandinsky ImageSR 2.0 Q8 and its supporting files?'):
  kdir=path_input('Folder containing the Kandinsky model files')
 else:
  kdir=data/'kandinsky';kdir.mkdir(parents=True,exist_ok=True);print('Downloading Kandinsky model and supporting files...',flush=True);snapshot_download(KREPO,revision=KREV,local_dir=kdir,allow_patterns=[KWEIGHTS,'model_index.json','transformer/config.json','vae/config.json','vae/diffusion_pytorch_model.safetensors'])
 weights=verify(kdir/KWEIGHTS)
 for name,digest in K_SUPPORT.items():verify(kdir/name,digest)
 if yes('Do you already have the tested llama.cpp b12973 CUDA 12.4 Windows runtime?'):
  runtime=path_input('Full path to llama-server.exe')
  if not runtime.is_file() or runtime.name.lower()!='llama-server.exe':raise ValueError('Select an existing llama-server.exe')
  version=subprocess.run([str(runtime),'--version'],capture_output=True,text=True,timeout=30,check=True)
  if 'build 12973' not in version.stdout+version.stderr:raise ValueError('The selected runtime is not the tested b12973 build.')
 else:runtime=download_runtime(data)
 devices=subprocess.run([str(runtime),'--list-devices'],capture_output=True,text=True,timeout=60,check=True)
 if 'CUDA' not in devices.stdout+devices.stderr:raise RuntimeError('The selected runtime did not find an NVIDIA CUDA device. Check the NVIDIA driver and CUDA runtime files.')
 if yes('Do you already have the tested face_yolov8m.pt face detector?'):
  face=path_input('Full path to face_yolov8m.pt')
 else:
  folder=data/'face-detector';folder.mkdir(parents=True,exist_ok=True)
  snapshot_download('Bingsu/adetailer',revision='53cc19d',local_dir=folder,allow_patterns=[FACE]);face=folder/FACE
 verify(face,FACE_HASH)
 print('Installing image detection and CUDA libraries into the project environment...',flush=True)
 run(sys.executable,'-m','pip','install','--index-url','https://download.pytorch.org/whl/cu130','torch==2.14.1+cu130','torchvision==0.29.1+cu130')
 run(sys.executable,'-m','pip','install','easyocr==1.7.2','numpy==2.5.2','opencv-python-headless==5.0.0.93','scipy==1.18.1','scikit-image==0.26.0','Pillow==11.3.0','PyYAML==6.0.2')
 run(sys.executable,'-m','pip','install','ultralytics==8.4.143')
 print('Installing the separate Kandinsky environment...',flush=True)
 kvenv=ROOT/'.kandinsky-venv';kpython=kvenv/'Scripts'/'python.exe'
 if not kpython.is_file():run(sys.executable,'-m','venv',kvenv)
 run(kpython,'-m','pip','install','--upgrade','pip<27')
 run(kpython,'-m','pip','install','--index-url','https://download.pytorch.org/whl/cu130','torch==2.14.1+cu130','torchvision==0.29.1+cu130')
 run(kpython,'-m','pip','install','diffusers==0.43.0','transformers==5.24.1','huggingface-hub==1.33.0','accelerate==1.16.0','gguf==0.19.0','safetensors==0.8.0','kandinsky-image-sr[gguf] @ https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/resolve/a7404c7cee2ea0d3dc216dd181102543dc906f5c/python/kandinsky_image_sr-1.1.1-py3-none-any.whl')
 print('Preparing the local text detector...',flush=True)
 run(sys.executable,'-c',"import torch; assert torch.cuda.is_available(), 'CUDA unavailable in the caption environment'")
 run(kpython,'-c',"import torch; assert torch.cuda.is_available(), 'CUDA unavailable in the Kandinsky environment'")
 detector=data/'text-detector';detector.mkdir(parents=True,exist_ok=True)
 run(sys.executable,'-c',"import easyocr,sys; easyocr.Reader(['en'],gpu=False,model_storage_directory=sys.argv[1],download_enabled=True,recognizer=False,verbose=False)",str(detector))
 config={'qwen_model':str((qdir/SHARD1).resolve()),'vision':str(vision.resolve()),'runtime':str(runtime.resolve()),'kandinsky_python':str(kpython.resolve()),'kandinsky_model':str(kdir.resolve()),'kandinsky_weights':str(weights.resolve()),'face_model':str(face.resolve()),'data_dir':str(data.resolve())}
 target=ROOT/'config.json';temp=ROOT/'config.json.tmp';temp.write_text(json.dumps(config,indent=2)+'\n',encoding='utf8');temp.replace(target)
 print('Configuration saved. Start the captioner with Start-Captioner.bat.')
if __name__=='__main__':
 try:main()
 except (Exception,KeyboardInterrupt) as e:print('\nInstallation stopped:',str(e),file=sys.stderr);sys.exit(1)

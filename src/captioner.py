import argparse,base64,json,pathlib,sys,time,urllib.request,urllib.error,threading,re,subprocess,tempfile,atexit,queue,shutil
ROOT=pathlib.Path(__file__).resolve().parents[1]
FORMAT=ROOT/'caption-format.txt'
CONFIG_PATH=ROOT/'config.json'
URL='http://127.0.0.1:8081/v1/chat/completions'
class Cancelled(Exception):pass
def check_cancel(stop):
 if stop is not None and stop.is_set():raise Cancelled()
def config():
 try:return json.loads(CONFIG_PATH.read_text(encoding='utf-8-sig'))
 except FileNotFoundError:raise RuntimeError('Run Install.bat first to configure the models and dependencies.')
def remove_process_sections(text):
 # Only discard an explicit process-note heading and its body. Resume at the
 # next recognized caption heading so legitimate fields are not dropped.
 note=re.compile(r'^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:final\s+check|(?:final\s+)?(?:quality\s+check|self[ -]?check|audit|verification|compliance(?:\s+report)?|reasoning|process\s+notes?))(?:\*\*)?\s*(?::(?:\*\*)?|$)',re.I)
 field=re.compile(r'^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:Mode|Era|Theme|Fashion|Additional Tags|Scene|Subjects|Objects|Relationships|Geometry|Materials and Colour|Lighting|Text and UI|Visible Effects|Prompt)(?:\*\*)?\s*(?::(?:\*\*)?|$)',re.I)
 output=[];discard=False
 for line in text.splitlines():
  if note.match(line):discard=True;continue
  if discard and field.match(line):discard=False
  if not discard:output.append(line)
 return '\n'.join(output).strip()
def remove_duplicate_caption(text):
 # A second full caption sometimes follows the first Prompt. Keep the first
 # complete caption; do not rewrite or deduplicate individual observations.
 mode=re.compile(r'^\s*(?:\*\*)?Mode(?:\*\*)?\s*(?::(?:\*\*)?|$)',re.I)
 prompt=re.compile(r'^\s*(?:\*\*)?Prompt(?:\*\*)?\s*(?::(?:\*\*)?|$)',re.I)
 lines=text.splitlines();seen_prompt=False
 for i,line in enumerate(lines):
  if prompt.match(line):seen_prompt=True
  elif seen_prompt and mode.match(line):
   end=i
   while end and (not lines[end-1].strip() or re.match(r'^\s*#+\s*Caption\s+Fields\s*$',lines[end-1],re.I)):end-=1
   return '\n'.join(lines[:end]).rstrip()
 return text
def remove_self_edit_notes(text):
 # Remove recognisable first-person editing or rule-check notes, including
 # notes appended to a caption line. Resume at the next caption field.
 field=re.compile(r'^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:Mode|Era|Theme|Fashion|Additional Tags|Scene|Subjects|Objects|Relationships|Geometry|Materials and Colour|Lighting|Text and UI|Visible Effects|Prompt)(?:\*\*)?\s*(?::(?:\*\*)?|$)',re.I)
 marker=re.compile(r'(?i)(?:\bwait\s*[-—–:]\s*(?=.{0,200}\b(?:rule|i\s+(?:wrote|said|used|need|should)|check|fix|omit)\b)|\b(?:i\s+(?:wrote|need to|should|must|will|forgot)|let me (?:check|fix|remove|review)|(?:the\s+)?(?:omissions?|output|captioning)\s+rule\s+(?:says|requires|states)|(?:final|self)[ -]?check\s*:|fix\s*:\s*["“]|check\s+["“]))')
 output=[];discard=False
 for line in text.splitlines():
  if discard and field.match(line):discard=False
  if discard:continue
  match=marker.search(line)
  if match:
   before=line[:match.start()].rstrip()
   if before:output.append(before)
   discard=True
  else:output.append(line)
 return '\n'.join(output).strip()
KANDINSKY_WORKER=ROOT/'src'/'kandinsky_worker.py'
_upscaler=None
_detector=None
_face_detector=None
def face_boxes(image):
 global _face_detector
 from PIL import Image
 if _face_detector is None:
  import os
  data=pathlib.Path(config()['data_dir']);settings=data/'ultralytics-settings';settings.mkdir(parents=True,exist_ok=True);os.environ.setdefault('YOLO_CONFIG_DIR',str(settings))
  from ultralytics import YOLO
  model=pathlib.Path(config()['face_model'])
  if not model.is_file():raise RuntimeError('Face detector missing. Run Install.bat again.')
  _face_detector=YOLO(str(model))
 scan=image.copy();scan.thumbnail((768,768),Image.Resampling.LANCZOS);sx=image.width/scan.width;sy=image.height/scan.height
 prediction=_face_detector.predict(scan,conf=.6,device='cpu',imgsz=640,verbose=False,save=False)[0];result=[]
 for box in prediction.boxes:
  x1,y1,x2,y2=box.xyxy[0].tolist();x1,y1,x2,y2=x1*sx,y1*sy,x2*sx,y2*sy
  if x2-x1<16 or y2-y1<16:continue
  pad=max(x2-x1,y2-y1)*.35
  result.append((max(0,int(x1-pad)),max(0,int(y1-pad)),min(image.width,int(x2+pad)),min(image.height,int(y2+pad))))
 return result
def text_detector():
 global _detector
 if _detector is None:
  import easyocr
  _detector=easyocr.Reader(['en'],gpu=False,model_storage_directory=str(pathlib.Path(config()['data_dir'])/'text-detector'),download_enabled=False,recognizer=False,verbose=False)
 return _detector
class KandinskyUpscaler:
 def __init__(self):
  cfg=config();KANDINSKY_PYTHON=pathlib.Path(cfg['kandinsky_python']);KANDINSKY_MODEL=pathlib.Path(cfg['kandinsky_model']);KANDINSKY_WEIGHTS=pathlib.Path(cfg['kandinsky_weights'])
  for item in (KANDINSKY_PYTHON,KANDINSKY_WORKER,KANDINSKY_WEIGHTS):
   if not item.is_file():raise RuntimeError('Kandinsky is unavailable; check the configured environment, model directory and worker.')
  scratch=pathlib.Path(cfg['data_dir'])/'scratch';scratch.mkdir(parents=True,exist_ok=True)
  self.temp=tempfile.TemporaryDirectory(prefix='caption-kandinsky-',dir=str(scratch))
  self.messages=queue.Queue();self.lock=threading.Lock()
  self.proc=subprocess.Popen([str(KANDINSKY_PYTHON),'-u',str(KANDINSKY_WORKER),'--model',str(KANDINSKY_MODEL),'--revision','local-q8','--device','cuda','--creativity','0','--weights',str(KANDINSKY_WEIGHTS)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,encoding='utf8',errors='replace',bufsize=1,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  threading.Thread(target=self._reader,daemon=True).start()
  try:self._receive(360)
  except BaseException:self.close();raise
 def _reader(self):
  for line in self.proc.stdout:
   if line.startswith('KOH_IMAGE_SR:'):
    try:self.messages.put(json.loads(line[len('KOH_IMAGE_SR:'):]))
    except ValueError:self.messages.put({'error':'Invalid response from Kandinsky'})
  self.messages.put({'error':'Kandinsky exited unexpectedly'})
 def _receive(self,timeout):
  try:reply=self.messages.get(timeout=timeout)
  except queue.Empty:raise RuntimeError('Kandinsky did not respond within the time limit.')
  if 'error' in reply:raise RuntimeError('Kandinsky failed: '+reply['error'])
  return reply
 def enlarge(self,image):
  from PIL import Image
  with self.lock:
   source=pathlib.Path(self.temp.name)/'source.png';target=pathlib.Path(self.temp.name)/'output.png'
   image.save(source,format='PNG');target.unlink(missing_ok=True)
   factor=4 if max(image.size)<384 else 2
   self.proc.stdin.write(json.dumps({'input':str(source),'output':str(target),'factor':factor})+'\n');self.proc.stdin.flush();self._receive(300)
   with Image.open(target) as result:result.load();return result.convert('RGB')
 def close(self):
  if hasattr(self,'proc') and self.proc.poll() is None:
   try:self.proc.stdin.write('{"stop":true}\n');self.proc.stdin.flush();self.proc.wait(timeout=15)
   except Exception:
    self.proc.terminate()
    try:self.proc.wait(timeout=15)
    except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
  if hasattr(self,'temp'):self.temp.cleanup()
def upscale_detail(image,progress=lambda stage:None,kind='text',stop=None):
 global _upscaler
 if _upscaler is None:
  progress('Loading the image upscaler')
  _upscaler=KandinskyUpscaler();atexit.register(_upscaler.close)
 check_cancel(stop)
 progress('Enlarging '+kind+' details')
 return _upscaler.enlarge(image)
def caption(image,progress=lambda stage:None,face_crops=True,text_crops=True,megapixels=0.589824,stop=None):
 check_cancel(stop)
 p=pathlib.Path(image);ext=p.suffix.lower(); mime={'.jpg':'image/jpeg','.jpeg':'image/jpeg','.png':'image/png','.webp':'image/webp'}.get(ext)
 if not mime:raise ValueError('Choose a JPEG, PNG, or WebP image.')
 start=time.time()
 # Locate potential lettering locally; never pass an OCR guess as ground truth.
 import numpy as np, cv2, torch
 torch.set_num_threads(4)
 from PIL import Image,ImageOps
 with Image.open(p) as src:
  oriented=ImageOps.exif_transpose(src).copy();has_alpha=oriented.mode in ('RGBA','LA') or 'transparency' in oriented.info
  im=oriented.convert('RGB')
 check_cancel(stop);boxes=[]
 if text_crops:
  progress('Scanning for text');detector=text_detector()
  horizontal,free=detector.detect(cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR))
  for x1,x2,y1,y2 in horizontal[0]: boxes.append((x1,y1,x2,y2))
  for poly in free[0]:
   xs=[v[0] for v in poly];ys=[v[1] for v in poly];boxes.append((min(xs),min(ys),max(xs),max(ys)))
 check_cancel(stop);faces=[]
 if face_crops:progress('Scanning for faces');faces=face_boxes(im)
 check_cancel(stop)
 def image_url(img):
  import io
  b=io.BytesIO();img.save(b,format='PNG');return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode('ascii')
 if boxes:
  content=[{'type':'text','text':'The first image is the complete original scene. The following images are enlarged details of detected text regions from that same still image. Use them to read visible lettering. Produce one caption of the original scene, transcribing exact words only when recognizable; do not describe the detail views or duplicate subjects.'},{'type':'image_url','image_url':{'url':image_url(im)}}]
  for x1,y1,x2,y2 in boxes[:4]:
   check_cancel(stop)
   pad=max(x2-x1,y2-y1)*0.5; crop=im.crop((max(0,int(x1-pad)),max(0,int(y1-pad)),min(im.width,int(x2+pad)),min(im.height,int(y2+pad))))
   if max(crop.size)<768:crop=upscale_detail(crop,progress,stop=stop)
   check_cancel(stop)
   crop.thumbnail((768,768),Image.Resampling.LANCZOS)
   content.append({'type':'image_url','image_url':{'url':image_url(crop)}})
  endpoint=URL
 else:
  # Match the original local proxy: cap the longest edge at 768 and JPEG-encode
  # opaque resized images with quality 95; small inputs remain untouched.
  if max(im.size)>768:
   import io
   oriented.thumbnail((768,768),Image.Resampling.LANCZOS);b=io.BytesIO()
   if has_alpha:oriented.save(b,format='PNG');mime='image/png'
   else:oriented.convert('RGB').save(b,format='JPEG',quality=95,subsampling=0);mime='image/jpeg'
   encoded=base64.b64encode(b.getvalue()).decode('ascii')
  else:encoded=base64.b64encode(p.read_bytes()).decode('ascii')
  content=[{'type':'text','text':'Caption this still image using the requested labeled fields.'},{'type':'image_url','image_url':{'url':'data:'+mime+';base64,'+encoded}}];endpoint=URL
 # The selected megapixel budget applies to the main image; crops always come
 # from the original. Never enlarge a source smaller than the requested area.
 if megapixels is not None:
  if megapixels<=0:raise ValueError('Megapixels must be greater than zero.')
  main=im.copy();scale=min(1.0,(megapixels*1000000/(main.width*main.height))**.5)
  if scale<1:main=main.resize((max(1,round(main.width*scale)),max(1,round(main.height*scale))),Image.Resampling.LANCZOS)
  content[1]={'type':'image_url','image_url':{'url':image_url(main)}}
 else:content[1]={'type':'image_url','image_url':{'url':image_url(im)}}
 if faces:
  content.append({'type':'text','text':'The following images are enlarged face details from the same original still. Use these only as supporting visual evidence, not as separate people; do not invent unseen features.'})
  for box in faces:
   check_cancel(stop)
   crop=im.crop(box)
   if max(crop.size)<768:crop=upscale_detail(crop,progress,'face',stop)
   check_cancel(stop)
   crop.thumbnail((768,768),Image.Resampling.LANCZOS)
   content.append({'type':'image_url','image_url':{'url':image_url(crop)}})
 rules=FORMAT.read_text(encoding='utf-8-sig');body={'model':'local','messages':[{'role':'system','content':rules},{'role':'user','content':content}],'max_tokens':3500,'thinking_budget_tokens':512,'temperature':0.2};req=urllib.request.Request(endpoint,json.dumps(body).encode('utf8'),{'Content-Type':'application/json'})
 check_cancel(stop);progress('Writing the caption');
 with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=240) as r:d=json.load(r)
 check_cancel(stop)
 choice=d['choices'][0];result=choice['message'].get('content','').strip()
 if choice['finish_reason']!='stop' or not result:raise RuntimeError('The model did not complete the caption; no output was saved.')
 # Remove standalone or trailing absence notices without deleting surrounding visual facts.
 result=re.sub(r'(?i)(?:[,;]\s*|\s+with\s+)no\s+visible\s+(?:text|writing|lettering)(?:\s+(?:overlays?|elements?))?(?:\s+or\s+(?:interface(?:\s+elements?)?|ui|overlays?))?(?=[.!?])','',result)
 result=re.sub(r'(?i),\s*(?:with\s+)?no\s+visible\s+(?:text|writing|lettering)(?:\s+or\s+(?:interface|ui))?(?=[.!?])','',result)
 result=re.sub(r'(?i),\s*(?:though|although)\s+the\s+source\s+itself\s+is\s+not\s+visible(?:\s+in\s+(?:the\s+)?(?:frame|image))?(?=[.!?])','',result)
 result=re.sub(r'(?im)^\s*(?:there\s+(?:is|are)\s+)?no\s+(?:visible|legible|readable)\s+(?:text|writing|lettering|interface|ui)(?:\s+or\s+(?:interface|ui|writing|text))?\s*[.!]?\s*$','',result)
 result=remove_duplicate_caption(remove_self_edit_notes(remove_process_sections(result)))
 if not result:raise RuntimeError('The model returned only process notes; no caption was saved. Please retry.')
 return result,round(time.time()-start,1)
def write_new(path,text):
 p=pathlib.Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf8') as f:f.write(text+'\n')
def caption_folder(folder,output_folder,progress=lambda *args:None,stop=None,stage=lambda message:None,on_saved=lambda seconds,remaining:None,face_crops=True,text_crops=True,megapixels=0.589824,include_subfolders=False):
 folder=pathlib.Path(folder);output_folder=pathlib.Path(output_folder)
 if not folder.is_dir():raise ValueError('Choose an existing image folder.')
 candidates=folder.rglob('*') if include_subfolders else folder.iterdir()
 images=sorted((p for p in candidates if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png','.webp')),key=lambda p:str(p.relative_to(folder)).casefold())
 if not images:raise ValueError('No JPEG, PNG or WebP images found in that folder.')
 output_folder.mkdir(parents=True,exist_ok=True);done=skipped=0;errors=[];processed=0
 for index,image in enumerate(images,1):
  if stop and stop.is_set():break
  target=output_folder/image.relative_to(folder).with_suffix('.txt');progress(index,len(images),str(image.relative_to(folder)))
  if target.exists():skipped+=1;processed+=1;continue
  try:
   text,seconds=caption(image,stage,face_crops,text_crops,megapixels,stop);check_cancel(stop);write_new(target,text);done+=1
   remaining=sum(not (output_folder/p.relative_to(folder).with_suffix('.txt')).exists() for p in images[index:]);on_saved(seconds,remaining)
  except Cancelled:break
  except FileExistsError:skipped+=1
  except Exception as exc:errors.append((image.name,str(exc)))
  processed+=1
 return {'saved':done,'skipped':skipped,'errors':errors,'remaining':len(images)-processed,'cancelled':bool(stop and stop.is_set())}
def gui():
 import tkinter as tk
 from tkinter import ttk,filedialog,messagebox
 root=tk.Tk();root.title('Qwen Image Caption');root.geometry('680x680');path=tk.StringVar();status=tk.StringVar(value='Choose an image or a folder of images.');detail=tk.StringVar(value='');started=[None];stage_name=[''];estimate=[''];face_enabled=tk.BooleanVar(value=True);text_enabled=tk.BooleanVar(value=True);subfolders_enabled=tk.BooleanVar(value=False);full_size=tk.BooleanVar(value=False);mp_value=tk.StringVar(value='0.589824');cancel_event=threading.Event()
 ttk.Label(root,text='Image to caption').pack(anchor='w',padx=15,pady=(16,4)); row=ttk.Frame(root);row.pack(fill='x',padx=15);ttk.Entry(row,textvariable=path).pack(side='left',fill='x',expand=True);ttk.Button(row,text='Choose image',command=lambda:path.set(filedialog.askopenfilename(filetypes=[('Images','*.jpg *.jpeg *.png *.webp')]))).pack(side='left',padx=8)
 face_check=ttk.Checkbutton(root,text='Include enhanced face crops (slower)',variable=face_enabled);face_check.pack(anchor='w',padx=15,pady=(6,0))
 text_check=ttk.Checkbutton(root,text='Include enhanced text crops (slower)',variable=text_enabled);text_check.pack(anchor='w',padx=15)
 subfolders_check=ttk.Checkbutton(root,text='Include images in subfolders',variable=subfolders_enabled);subfolders_check.pack(anchor='w',padx=15)
 size_row=ttk.Frame(root);size_row.pack(anchor='w',padx=15,pady=5);full_check=ttk.Checkbutton(size_row,text='Use full-size image',variable=full_size);full_check.pack(side='left');ttk.Label(size_row,text='  or limit to megapixels:').pack(side='left');mp_entry=ttk.Entry(size_row,textvariable=mp_value,width=10);mp_entry.pack(side='left',padx=5)
 def get_mp():
  if full_size.get():return None
  value=float(mp_value.get())
  if not 0<value<=1000:raise ValueError('Enter a megapixel value greater than 0 and at most 1000.')
  return value
 ttk.Label(root,textvariable=status,wraplength=640).pack(anchor='w',padx=15,pady=(12,2));ttk.Label(root,textvariable=detail,wraplength=640).pack(anchor='w',padx=15,pady=(0,8)); info=tk.Text(root,height=8,wrap='word');info.pack(fill='both',expand=True,padx=15,pady=5);info.insert('1.0','The main image uses the selected megapixel limit or full size. Selected face and text crops come from the original image and are sent in the same caption request. Kandinsky enhances small crops; its first load can take several minutes. Existing captions are never overwritten.');info.configure(state='disabled')
 def set_stage(message):root.after(0,lambda m=message:stage_name.__setitem__(0,m))
 def refresh():
  if started[0] is not None:detail.set(f'{stage_name[0]} · {int(time.monotonic()-started[0])} seconds elapsed{estimate[0]}')
  root.after(1000,refresh)
 refresh()
 def run():
  image=path.get().strip()
  if not image:return
  target=pathlib.Path(image).with_suffix('.txt')
  if target.exists():messagebox.showerror('Caption already exists',f'{target}\n\nExisting files are not overwritten.');return
  try:mp=get_mp()
  except ValueError as exc:messagebox.showerror('Invalid image size',str(exc));return
  cancel_event.clear();cancel_button.configure(state='normal');use_faces=face_enabled.get();use_text=text_enabled.get();button.configure(state='disabled');batch_button.configure(state='disabled');face_check.configure(state='disabled');text_check.configure(state='disabled');status.set('Captioning image');started[0]=time.monotonic();stage_name[0]='Preparing image';estimate[0]=''
  def worker():
   try:
    text,seconds=caption(image,set_stage,use_faces,use_text,mp,cancel_event);check_cancel(cancel_event);write_new(target,text);root.after(0,lambda:(started.__setitem__(0,None),detail.set(''),status.set(f'Saved in {seconds} seconds: {target}'),button.configure(state='normal'),batch_button.configure(state='normal'),face_check.configure(state='normal'),text_check.configure(state='normal'),cancel_button.configure(state='disabled')))
   except Cancelled:root.after(0,lambda:(started.__setitem__(0,None),detail.set(''),status.set('Cancelled. No caption was saved for this image.'),button.configure(state='normal'),batch_button.configure(state='normal'),face_check.configure(state='normal'),text_check.configure(state='normal'),cancel_button.configure(state='disabled')))
   except Exception as exc:root.after(0,lambda e=str(exc):(started.__setitem__(0,None),detail.set(''),status.set('Captioning did not complete.'),button.configure(state='normal'),batch_button.configure(state='normal'),face_check.configure(state='normal'),text_check.configure(state='normal'),cancel_button.configure(state='disabled'),messagebox.showerror('Captioning failed',e)))
  threading.Thread(target=worker,daemon=True).start()
 button=ttk.Button(root,text='Create caption',command=run);button.pack(anchor='w',padx=15,pady=6)
 def batch():
  folder=filedialog.askdirectory(title='Choose the folder of images')
  if not folder:return
  try:mp=get_mp()
  except ValueError as exc:messagebox.showerror('Invalid image size',str(exc));return
  out=folder;use_faces=face_enabled.get();use_text=text_enabled.get();use_subfolders=subfolders_enabled.get();cancel_event.clear();cancel_button.configure(state='normal')
  button.configure(state='disabled');batch_button.configure(state='disabled');face_check.configure(state='disabled');text_check.configure(state='disabled');subfolders_check.configure(state='disabled');status.set('Starting folder captioning...');estimate[0]=''
  def worker():
   try:
    def update(i,total,name):root.after(0,lambda:(status.set(f'Image {i} of {total}: {name}'),started.__setitem__(0,time.monotonic()),stage_name.__setitem__(0,'Preparing image')))
    times=[]
    def saved(seconds,remaining):
     times.append(seconds);minutes=round(sum(times)/len(times)*remaining/60,1)
     root.after(0,lambda m=minutes:estimate.__setitem__(0,f' · about {m:g} minutes left (estimate)'))
    result=caption_folder(folder,out,update,stop=cancel_event,stage=set_stage,on_saved=saved,face_crops=use_faces,text_crops=use_text,megapixels=mp,include_subfolders=use_subfolders)
    def finished():
     started[0]=None;detail.set('');button.configure(state='normal');batch_button.configure(state='normal');face_check.configure(state='normal');text_check.configure(state='normal');subfolders_check.configure(state='normal');cancel_button.configure(state='disabled')
     label='Cancelled' if result['cancelled'] else 'Finished';status.set(f"{label}: {result['saved']} saved, {result['skipped']} skipped, {len(result['errors'])} failed, {result['remaining']} remaining.")
     if result['errors']:messagebox.showwarning('Some images failed','\n'.join(f'{name}: {error}' for name,error in result['errors'][:10]))
    root.after(0,finished)
   except Exception as exc:root.after(0,lambda e=str(exc):(started.__setitem__(0,None),detail.set(''),status.set('Folder captioning did not complete.'),button.configure(state='normal'),batch_button.configure(state='normal'),face_check.configure(state='normal'),text_check.configure(state='normal'),subfolders_check.configure(state='normal'),cancel_button.configure(state='disabled'),messagebox.showerror('Folder captioning failed',e)))
  threading.Thread(target=worker,daemon=True).start()
 batch_button=ttk.Button(root,text='Caption a folder',command=batch);batch_button.pack(anchor='w',padx=15,pady=6)
 def cancel():
  cancel_event.set();cancel_button.configure(state='disabled');status.set('Cancelling after the current step finishes...')
 cancel_button=ttk.Button(root,text='Cancel',command=cancel,state='disabled');cancel_button.pack(anchor='w',padx=15,pady=6)
 root.mainloop()
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--image');parser.add_argument('--output');parser.add_argument('--no-face-crops',action='store_true');parser.add_argument('--no-text-crops',action='store_true');parser.add_argument('--megapixels',type=float,default=.589824);parser.add_argument('--full-size',action='store_true');args=parser.parse_args()
 if args.image and args.output:
  result,seconds=caption(args.image,face_crops=not args.no_face_crops,text_crops=not args.no_text_crops,megapixels=None if args.full_size else args.megapixels);write_new(args.output,result);print(json.dumps({'seconds':seconds,'characters':len(result)}))
 elif args.image or args.output:parser.error('Provide both --image and --output')
 else:gui()



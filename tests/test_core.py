import importlib.util,io,pathlib,sys,tempfile,unittest,zipfile,hashlib,types
from unittest import mock
ROOT=pathlib.Path(__file__).resolve().parents[1]
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
caption=load('captioner',ROOT/'src'/'captioner.py')
installer=load('installer',ROOT/'src'/'install.py')
class TestCaption(unittest.TestCase):
 def test_detector_is_loaded_once_and_reused(self):
  reader=mock.Mock(return_value=object());fake=types.SimpleNamespace(Reader=reader)
  with mock.patch.object(caption,'_detector',None),mock.patch.object(caption,'config',return_value={'data_dir':'test'}),mock.patch.dict(sys.modules,{'easyocr':fake}):
   first=caption.text_detector();second=caption.text_detector();self.assertIs(first,second);reader.assert_called_once()
 def test_process_section_before_prompt(self):
  s='Scene: room\n**Final check:** private\nnotes\n**Prompt:** description';r=caption.remove_process_sections(s);self.assertIn('description',r);self.assertNotIn('private',r)
 def test_process_section_after_prompt(self):
  s='Prompt: description\n**Final check:** private';r=caption.remove_process_sections(s);self.assertEqual(r,'Prompt: description')
 def test_no_heading_does_not_change(self):
  s='Prompt: A checkered cloth.';self.assertEqual(caption.remove_process_sections(s),s)
 def test_removes_duplicate_complete_caption(self):
  s='# Caption Fields\n**Mode**\nphoto\n**Prompt**\nfirst\n\n# Caption Fields\n**Mode**\nphoto\n**Prompt**\nsecond';r=caption.remove_duplicate_caption(s);self.assertIn('first',r);self.assertNotIn('second',r);self.assertEqual(r.count('# Caption Fields'),1)
 def test_keeps_single_caption(self):
  s='Mode: photo\nPrompt: A house.';self.assertEqual(caption.remove_duplicate_caption(s),s)
 def test_removes_leaked_wait_notes_after_caption(self):
  s='Prompt: A room.\n\nWait — the omissions rule says never write absence. I wrote "exposing" which is fine. Check "no hard shadows" — that is an absence statement. Fix: "soft daylight." Remove the clause. Also check Text and UI — no lettering, omit. Good.'
  self.assertEqual(caption.remove_self_edit_notes(s),'Prompt: A room.')
 def test_removes_inline_note_and_resumes_at_field(self):
  s='Lighting: Soft daylight. Wait — the rule says I should omit absences.\nMore notes.\nPrompt: A room.'
  self.assertEqual(caption.remove_self_edit_notes(s),'Lighting: Soft daylight.\nPrompt: A room.')
 def test_keeps_legitimate_visible_checkered_pattern(self):
  s='Scene: A checked shirt and a checkered tablecloth.\nPrompt: A person wearing a checked shirt.'
  self.assertEqual(caption.remove_self_edit_notes(s),s)
 def test_folder_skips_existing_continues_after_failure(self):
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d);images=root/'images';out=root/'captions';images.mkdir();out.mkdir()
   for name in ('a.jpg','b.png','c.webp','ignore.txt'):(images/name).write_bytes(b'x')
   (out/'a.txt').write_text('original',encoding='utf8')
   def fake(path,progress,face_crops,text_crops,megapixels,stop):
    if path.name=='b.png':raise RuntimeError('bad image')
    return 'caption',1
   with mock.patch.object(caption,'caption',side_effect=fake):result=caption.caption_folder(images,out)
   self.assertEqual((result['saved'],result['skipped'],len(result['errors'])),(1,1,1));self.assertEqual((out/'a.txt').read_text(encoding='utf8'),'original');self.assertEqual((out/'c.txt').read_text(encoding='utf8'),'caption\n')
 def test_folder_rejects_empty_directory(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(ValueError):caption.caption_folder(d,pathlib.Path(d)/'output')
 def test_optional_nested_folders_save_beside_each_image(self):
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d);sub=root/'nested';deep=sub/'deep';deep.mkdir(parents=True)
   for p in (root/'a.jpg',sub/'a.png',deep/'b.webp'):p.write_bytes(b'x')
   (sub/'a.txt').write_text('existing',encoding='utf8')
   def fake(path,progress,face_crops,text_crops,megapixels,stop):return path.name,1
   with mock.patch.object(caption,'caption',side_effect=fake):
    first=caption.caption_folder(root,root);self.assertEqual(first['saved'],1);self.assertFalse((deep/'b.txt').exists())
    second=caption.caption_folder(root,root,include_subfolders=True)
   self.assertEqual((second['saved'],second['skipped']),(1,2));self.assertEqual((sub/'a.txt').read_text(encoding='utf8'),'existing');self.assertEqual((deep/'b.txt').read_text(encoding='utf8'),'b.webp\n')
 def test_folder_forwards_progress_stages(self):
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d);(root/'one.jpg').write_bytes(b'x');seen=[]
   def fake(path,progress,face_crops,text_crops,megapixels,stop):progress('Scanning for text');progress('Writing the caption');return 'caption',1
   with mock.patch.object(caption,'caption',side_effect=fake):result=caption.caption_folder(root,root/'out',stage=seen.append)
   self.assertEqual(seen,['Scanning for text','Writing the caption']);self.assertEqual(result['saved'],1)
 def test_cancel_during_image_keeps_completed_caption_and_stops(self):
  import threading
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d);out=root/'out';stop=threading.Event()
   for name in ('a.jpg','b.jpg','c.jpg'):(root/name).write_bytes(b'x')
   seen=[]
   def fake(path,progress,face_crops,text_crops,megapixels,event):
    seen.append(path.name)
    if path.name=='b.jpg':event.set();caption.check_cancel(event)
    return 'finished',1
   with mock.patch.object(caption,'caption',side_effect=fake):result=caption.caption_folder(root,out,stop=stop)
   self.assertEqual(seen,['a.jpg','b.jpg']);self.assertEqual(result['saved'],1);self.assertEqual(result['remaining'],2);self.assertTrue(result['cancelled']);self.assertTrue((out/'a.txt').exists());self.assertFalse((out/'b.txt').exists())
class TestInstaller(unittest.TestCase):
 def test_rejects_zip_traversal(self):
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d);z=root/'bad.zip'
   with zipfile.ZipFile(z,'w') as f:f.writestr('../outside.txt','bad')
   with self.assertRaises(ValueError):installer.secure_extract(z,root/'target')
 def test_hashes_are_64_hex_characters(self):
  for digest in installer.HASHES.values():self.assertEqual(len(digest),64);int(digest,16)
 def test_existing_assets_flow_writes_config_without_downloading(self):
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d);q=root/'q';v=root/'v';k=root/'k';data=root/'data';run=root/'runtime';[x.mkdir() for x in (q,v,k,data,run)]
   contents=b'test model data';hashes={}
   for folder,name in [(q,installer.SHARD1),(q,installer.SHARD2),(v,installer.VISION),(k,installer.KWEIGHTS)]:
    (folder/name).write_bytes(contents);hashes[name]=hashlib.sha256(contents).hexdigest()
   for n in ('model_index.json','transformer/config.json','vae/config.json','vae/diffusion_pytorch_model.safetensors'):
    p=k/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'x')
   exe=run/'llama-server.exe';exe.write_bytes(b'x');face=root/installer.FACE;face.write_bytes(contents);answers=iter([str(data),'y',str(q),'y',str(v/installer.VISION),'y',str(k),'y',str(exe),'y',str(face)])
   fake_hub=types.SimpleNamespace(snapshot_download=mock.Mock(side_effect=AssertionError('Unexpected download')))
   fake_version=types.SimpleNamespace(stdout='version build 12973 CUDA0',stderr='')
   support={name:hashlib.sha256(b'x').hexdigest() for name in installer.K_SUPPORT}
   with mock.patch.object(installer,'ROOT',root),mock.patch.object(installer,'FACE_HASH',hashlib.sha256(contents).hexdigest()),mock.patch.dict(installer.HASHES,hashes,clear=True),mock.patch.dict(installer.K_SUPPORT,support,clear=True),mock.patch('builtins.input',side_effect=lambda *_:next(answers)),mock.patch.dict(sys.modules,{'huggingface_hub':fake_hub}),mock.patch.object(installer,'run') as commands,mock.patch.object(installer.subprocess,'run',return_value=fake_version):
    installer.main();cfg=__import__('json').loads((root/'config.json').read_text(encoding='utf8'));self.assertEqual(pathlib.Path(cfg['qwen_model']),q/installer.SHARD1);self.assertEqual(pathlib.Path(cfg['vision']),v/installer.VISION);self.assertEqual(pathlib.Path(cfg['runtime']),exe);self.assertGreater(commands.call_count,1);fake_hub.snapshot_download.assert_not_called()
 def test_download_selection_uses_pinned_revisions(self):
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d);data=root/'data';data.mkdir();content=b'downloaded test data'
   hashes={name:hashlib.sha256(content).hexdigest() for name in (installer.SHARD1,installer.SHARD2,installer.VISION,installer.KWEIGHTS)}
   seen=[]
   def snapshot(repo,revision,local_dir,allow_patterns):
    seen.append((repo,revision));dest=pathlib.Path(local_dir)
    for name in allow_patterns:
     path=dest/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)
   hub=types.SimpleNamespace(snapshot_download=snapshot);answers=iter([str(data),'n','n','n','n','n']);exe=root/'llama-server.exe';exe.write_bytes(b'x')
   support={name:hashlib.sha256(content).hexdigest() for name in installer.K_SUPPORT}
   with mock.patch.object(installer,'ROOT',root),mock.patch.object(installer,'FACE_HASH',hashlib.sha256(content).hexdigest()),mock.patch.dict(installer.HASHES,hashes,clear=True),mock.patch.dict(installer.K_SUPPORT,support,clear=True),mock.patch('builtins.input',side_effect=lambda *_:next(answers)),mock.patch.dict(sys.modules,{'huggingface_hub':hub}),mock.patch.object(installer,'run'),mock.patch.object(installer,'download_runtime',return_value=exe),mock.patch.object(installer.subprocess,'run',return_value=types.SimpleNamespace(stdout='CUDA0',stderr='')):
    installer.main();self.assertEqual(seen,[(installer.QREPO,installer.QREV),(installer.QREPO,installer.VREV),(installer.KREPO,installer.KREV),('Bingsu/adetailer','53cc19d')]);self.assertTrue((root/'config.json').is_file())
if __name__=='__main__':unittest.main()

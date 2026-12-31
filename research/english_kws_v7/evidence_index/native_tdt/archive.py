from pathlib import Path
import hashlib,json,zipfile
P=Path(__file__).resolve().parent;R=P.parent;sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def make(out,files):
 m={}
 with zipfile.ZipFile(out,'w',allowZip64=True)as z:
  for p in sorted(files):
   k=str(p.relative_to(R));m[k]=dict(bytes=p.stat().st_size,sha256=sha(p));z.write(p,k,compress_type=zipfile.ZIP_STORED if p.suffix in ('.npz','.pt')else zipfile.ZIP_DEFLATED)
  z.writestr('MEMBER-SHA256.json',json.dumps(m,indent=2)+'\n',compress_type=zipfile.ZIP_DEFLATED)
 with zipfile.ZipFile(out)as z:
  assert z.testzip()is None
  for k,v in m.items():assert hashlib.file_digest(z.open(k),'sha256').hexdigest()==v['sha256']
 print(out.name,out.stat().st_size,sha(out),len(m)+1,flush=True)
if __name__=='__main__':
 files=[p for p in P.iterdir()if p.is_file()and p.suffix in ('.py','.json','.log','.md','.npz','.pt')and p.name not in ('features.npz','tdt-features.npz','archive-receipt.log')and 'Inventory' not in p.name]
 make(P/'KWS-V1329-Native-TDT-Private.zip',files)
 make(P/'KWS-V1329-Feature-Cache-Private.zip',[P/f for f in ('features.npz','feature-receipt.json','tdt-features.npz','tdt-feature-receipt.json')])

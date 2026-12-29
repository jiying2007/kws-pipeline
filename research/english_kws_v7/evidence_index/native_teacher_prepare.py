"""Narrow frozen-eval adaptation of pinned upstream. No fake k2 module."""
import ast,hashlib,json,shutil
from pathlib import Path
P=Path(__file__).resolve().parent;src=P/'upstream/zipformer_crctc';dst=P/'eval_native';R=json.load(open(P/'upstream-receipt.json'))
for r in R['files']:
 b=(P/'upstream'/r['path']).read_bytes()
 if hashlib.sha256(b).hexdigest()!=r['sha256']:raise ValueError(r['path'])
for k in ('zipformer.py','subsampling.py','encoder_interface.py','scaling_converter.py'):shutil.copy2(src/k,dst/k)
s=(src/'scaling.py').read_text();lines=s.splitlines();tree=ast.parse(s);changes=[]
def setbody(cname,body):
 c=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name==cname);f=next(n for n in c.body if isinstance(n,ast.FunctionDef)and n.name=='forward')
 changes.append((f.lineno-1,f.end_lineno,body.splitlines()))
for n in tree.body:
 if isinstance(n,ast.Import)and len(n.names)==1 and n.names[0].name=='k2':changes.append((n.lineno-1,n.end_lineno,[]))
 if isinstance(n,ast.ClassDef)and n.name=='ActivationDropoutAndLinearFunction':changes.append((n.lineno-1,n.end_lineno,[]))
setbody('SwooshL','''    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            raise RuntimeError("Frozen eval only")
        return torch.logaddexp(torch.zeros_like(x), x - 4.0) - 0.08 * x - 0.035''')
setbody('SwooshR','''    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            raise RuntimeError("Frozen eval only")
        return torch.logaddexp(torch.zeros_like(x), x - 1.0) - 0.08 * x - 0.313261687''')
setbody('ActivationDropoutAndLinear','''    def forward(self, x: Tensor):
        if self.training:
            raise RuntimeError("Frozen eval only")
        if self.activation == "SwooshL":
            x = torch.logaddexp(torch.zeros_like(x), x - 4.0) - 0.08 * x - 0.035
        elif self.activation == "SwooshR":
            x = torch.logaddexp(torch.zeros_like(x), x - 1.0) - 0.08 * x - 0.313261687
        else:
            raise ValueError(self.activation)
        return torch.nn.functional.linear(x, self.weight, self.bias)''')
for a,b,rep in sorted(changes,reverse=True):lines[a:b]=rep
s='\n'.join(lines)+'\n';tree=ast.parse(s)
if any(isinstance(n,ast.Name)and n.id=='k2' for n in ast.walk(tree)):raise ValueError('unremoved k2 dependency')
(dst/'scaling.py').write_text(s)
print('pinned sources adapted; scope frozen eval only')

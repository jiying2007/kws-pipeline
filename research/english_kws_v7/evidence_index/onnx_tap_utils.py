"""Read-only ONNX protobuf wire inspection & output tap, no weights altered."""
def vi(data,i):
    n=0;s=0
    while True:
        if i>=len(data)or s>63:raise ValueError('bad varint')
        b=data[i];i+=1;n|=(b&127)<<s
        if not b&128:return n,i
        s+=7
def enc(n):
    b=bytearray()
    while n>=128:b.append((n&127)|128);n>>=7
    b.append(n);return bytes(b)
def fields(data):
    p=0
    while p<len(data):
        start=p;k,p=vi(data,p);f=k>>3;w=k&7
        if w==0:v,p=vi(data,p);yield f,w,v,start,p
        elif w==2:
            n,p=vi(data,p);q=p+n
            if q>len(data):raise ValueError('truncated bytes')
            yield f,w,data[p:q],start,q;p=q
        elif w in (1,5):
            q=p+(8 if w==1 else 4)
            if q>len(data):raise ValueError('truncated fixed')
            yield f,w,data[p:q],start,q;p=q
        else:raise ValueError('unsupported wire')
def field(n,x):
    if isinstance(x,int):return enc(n*8)+enc(x)
    return enc(n*8+2)+enc(len(x))+x
def graph(data):
    z=[(v,s,e)for f,w,v,s,e in fields(data)if f==7 and w==2]
    if len(z)!=1:raise ValueError('graph count')
    return z[0]
def nodes(g):
    out=[]
    for f,w,v,s,e in fields(g):
        if f!=1:continue
        d={}
        for k,w,x,_,_ in fields(v):
            if k in (1,2,3,4)and w==2:d.setdefault(k,[]).append(x.decode())
        out.append(dict(inputs=d.get(1,[]),outputs=d.get(2,[]),name=d.get(3,[''])[0],op=d.get(4,[''])[0]))
    return out
def output_names(g):return [next(x.decode()for n,w,x,_,_ in fields(v)if n==1 and w==2)for f,w,v,_,_ in fields(g)if f==12]
def add_taps(data,names,rank=3):
    g,s,e=graph(data);ns=nodes(g);known={x for n in ns for x in n['outputs']};existing=output_names(g)
    if not names or len(set(names))!=len(names)or any(n not in known or n in existing for n in names):raise ValueError('invalid graph tap')
    # ValueInfoProto.name and TensorTypeProto (FLOAT, symbolic shape).
    shape=b''.join(field(1,field(2,f'dim{i}'.encode()))for i in range(rank));typ=field(1,field(1,1)+field(2,shape))
    add=b''.join(field(12,field(1,n.encode())+field(2,typ))for n in names)
    gg=g+add
    out=data[:s]+field(7,gg)+data[e:]
    assert graph(out)[0]==gg and output_names(gg)==existing+names
    return out

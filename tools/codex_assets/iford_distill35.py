"""Training-only fusion of round 28 syllables, round 34 words and mined negatives."""
from hashlib import sha256
import io
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]


def margin_loss(torch, logits, labels, background):
    """One margin per word, using only labelled positives and interior negatives."""
    losses = []
    for word in (1,2):
        margin = logits[:,word]-torch.maximum(logits[:,0],logits[:,3-word])
        positive = margin[labels==word]
        negative = margin[background & (labels==0)]
        if positive.numel():
            losses.append((1-positive).relu().mean())
        if negative.numel():
            losses.append((1+negative.topk(min(24,len(negative))).values).relu().mean())
    return sum(losses,logits.sum()*0)/max(1,len(losses))


def widen_mixed(torch, student, teacher, seed):
    """Duplicate channels within each temporal branch, preserving the initial function."""
    if student.stem[0].out_channels!=128 or teacher.stem[0].out_channels!=64:
        raise ValueError("expected 64 to 128 mixed expansion")
    rng = torch.Generator().manual_seed(seed+38)
    source = teacher.state_dict()
    state = {}
    for name, target in student.state_dict().items():
        v = source[name]
        if v.shape[0]!=target.shape[0]:
            v = v.repeat_interleave(2,dim=0)
        if v.ndim==3 and v.shape[1]!=target.shape[1]:
            # Opposite perturbations keep each pair's sum and break gradient symmetry.
            delta = torch.randn(v.shape,generator=rng)*v.std()*.08
            v = torch.stack((v*.5+delta,v*.5-delta),dim=2).flatten(1,2)
        state[name] = v
    student.load_state_dict(state)


class Transfer:
    def __init__(self,torch,model,items,pool,seed,mode):
        from tools.codex_assets import iford_cascade as c, npu_ptq
        from tools.codex_assets.iford_mine35 import WEIGHTS, bound
        from copy import deepcopy
        self.mode = mode
        self.torch = torch
        self.random = random.Random(seed+35)
        self.seen = set()
        self.hard_count = 0
        raw = bound(ROOT/"build/iford-repeat34/all1212/word.pt",WEIGHTS)
        weights = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
        if model.stem[0].out_channels==128:
            from tools.codex_assets.iford_factorial import backbone
            with torch.random.fork_rng(devices=[]):
                self.teacher = backbone(torch,"mixed",64)
            self.teacher.load_state_dict(weights)
            widen_mixed(torch,model,self.teacher,seed)
        else:
            model.load_state_dict(weights)
            self.teacher = deepcopy(model)
        self.teacher.eval().requires_grad_(False)
        self.params = list(model.parameters())
        self.average = [v.detach().clone() for v in self.params]
        self.details = dict(word_teacher=WEIGHTS,mode=mode)
        if mode=="warm":
            return
        graph = c.student_graph(ROOT/"build/iford-acoustic28/research/s0c")
        self.details["phone_teacher"] = sha256(graph).hexdigest()
        if self.details["phone_teacher"]!="7f05b322cab18b714c582d7fe904e36336057f7866b6e08724693f7e87ad369e":
            raise ValueError("unexpected round 28 graph")
        runner = npu_ptq.session(graph)
        bridge = c.stress.evaluation.pair.Bridge(c.stress.vote.R7/"bridge.so")
        for signal,k,_,aux,_ in items:
            pcm = (signal*32768).round().short().numpy().tobytes()
            score = torch.from_numpy(npu_ptq.replay(runner,bridge.features(pcm)))
            # Channel 6 is a competition margin, not a calibrated phone logit.
            old = (score[:,:5]/1.5).softmax(1)
            n = min(len(old),len(aux))
            mix = .45 if k==2 else .2
            aux[:n,:6] *= 1-mix
            aux[:n,:5] += mix*old[:n]
        if mode=="dual":
            return
        meta = json.loads((pool/"index.json").read_text())
        speech = pool/"speech.pt"
        digest = sha256()
        with speech.open("rb") as f:
            for block in iter(lambda:f.read(1<<20),b""):
                digest.update(block)
        if meta["model"]!=WEIGHTS or digest.hexdigest()!=meta["digest"]:
            raise ValueError("mining cache drift")
        self.audio = torch.load(speech,mmap=True,weights_only=True,map_location="cpu")
        rows = meta["rows"]
        sources = sha256(json.dumps([r[:2] for r in rows]).encode()).hexdigest()
        if (len(rows)!=len(self.audio) or len(rows)!=9337 or
                sources!="ba64dc4b050eb06a0916af952fa462cf11a8e81a4ed21274c9e124812ef12521"):
            raise ValueError("unexpected mining split")
        for audio,(_,digest,peaks) in zip(self.audio,rows):
            if (sha256((audio*32768).round().short().numpy().tobytes()).hexdigest()!=digest
                    or len(peaks)!=2 or not all(0<=p<=1 for p in peaks)):
                raise ValueError("invalid training audio or mining score")
        self.hard = [sorted(range(len(rows)),key=lambda i:-rows[i][2][w])[:256] for w in (0,1)]
        self.details.update(pool=meta["digest"],index=sha256((pool/"index.json").read_bytes()).hexdigest())
        if mode=="continuous":
            self.windows = []
            for speaker in sorted(set(r[0] for r in rows)):
                ids = [i for i,row in enumerate(rows) if row[0]==speaker]
                self.random.shuffle(ids)
                size = sum(len(self.audio[i]) for i in ids)
                hop = 144*320
                data = torch.nn.functional.pad(torch.cat([self.audio[i] for i in ids]),
                                               (126*320+80,-size%hop))
                self.windows.extend(data.unfold(0,270*320+80,hop).unbind())
            self.random.shuffle(self.windows)
            self.details["windows"] = len(self.windows)
            self.draws = 0

    def sample(self,length):
        from frontend import features
        torch = self.torch
        out = []
        for j in range(4):
            idx = self.random.choice(self.hard[j]) if j<2 else self.random.randrange(len(self.audio))
            self.seen.add(idx)
            self.hard_count += int(j<2)
            x = self.audio[idx]
            size = length*320+80
            start = self.random.randrange(max(1,len(x)-size+1))
            x = x[start:start+size]
            left = self.random.randint(min(126*320,size-len(x)),size-len(x))
            out.append(features(torch.nn.functional.pad(x,(left,size-len(x)-left))).T)
        if self.mode=="continuous":
            for _ in range(31):
                out.append(features(self.windows[self.draws%len(self.windows)]).T)
                self.draws += 1
        return torch.stack(out)

    def loss(self,x,logits,y,negative):
        torch = self.torch
        if self.mode=="warm":
            return logits.sum()*0
        target = self.teacher(x)[:,:3]
        kl = torch.nn.functional.kl_div((logits[:,:3]/2).log_softmax(1),
                                         (target/2).softmax(1),reduction="none").sum(1)
        loss = .6*kl.mean()
        if self.mode in ("full","continuous"):
            loss = loss+.12*margin_loss(torch,logits,y,negative)
        return loss

    def update(self,model):
        for avg,value in zip(self.average,self.params):
            avg.lerp_(value.detach(),.08)

    def finish(self,model):
        for avg,value in zip(self.average,self.params):
            value.detach().copy_(avg)
        self.details.update(unique=len(self.seen),hard_draws=self.hard_count)
        if self.mode=="continuous":
            self.details["window_draws"] = self.draws

"""Controlled stream training. A neither, B speed, C hard peaks, D both."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
from tools.codex_assets.iford_word_stream import HISTORY, DILATIONS, network, training_data


def backbone(torch, kind, width=64, repeat_head=False):
    """Ablate temporal blocks while retaining the same stem, heads and cache contract."""
    nn = torch.nn
    if width not in (64,128,192,288) or (width!=64 and kind!="mixed"):
        raise ValueError("unsupported backbone width")
    half = width//2

    class WordHeads(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.repeat = nn.Sequential(nn.Conv1d(width,half,1), nn.ReLU(), nn.Conv1d(half,1,1))

        def forward(self, x):
            return torch.cat((self.base(x)[:,:2],self.repeat(x)),1)

    class Memory(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.project = nn.Conv1d(64, 64, 1, bias=False)
            self.memory = nn.Conv1d(64, 64, 3, groups=64, dilation=d, bias=False)
            self.out = nn.Conv1d(64, 64, 1)
            self.trim = 2*d

        def forward(self, frames):
            y = self.project(frames)
            return self.out(y[:, :, self.trim:]+self.memory(y))

    class Mixed(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.short = nn.Conv1d(half, half, 3, groups=half, dilation=d)
            self.long = nn.Conv1d(half, half, 5 if d>1 else 3, groups=half, dilation=max(1,d//2))
            self.out = nn.Conv1d(width, width, 1)

        def forward(self, frames):
            x = torch.cat((self.short(frames[:, :half]),self.long(frames[:, half:])),1)
            return self.out(x.relu())

    model = network(torch,width)
    if kind != "tcn":
        block = {"memory":Memory, "mixed":Mixed}[kind]
        model.blocks = nn.ModuleList(block(d) for d in DILATIONS)
    if repeat_head:
        model.words = WordHeads(model.words)
    return model


def fake_quantize(torch, model):
    """Simulate signed int8 convolution boundaries. Return a cleanup function."""
    from torch.nn.utils import parametrize

    class Weight(torch.nn.Module):
        def forward(self, x):
            scales = x.detach().abs().amax((1,2)).clamp_min(1.e-6)/127
            return torch.fake_quantize_per_channel_affine(
                x,scales,torch.zeros_like(scales,dtype=torch.int32),0,-127,127)

    def act(x):
        scale = max(float(x.detach().abs().amax())/127,1.e-8)
        return torch.fake_quantize_per_tensor_affine(x,scale,0,-127,127)

    layers = [layer for layer in model.modules() if isinstance(layer,torch.nn.Conv1d)]
    hooks = []
    for layer in layers:
        parametrize.register_parametrization(layer,"weight",Weight())
        hooks.append(layer.register_forward_pre_hook(lambda _,args: (act(args[0]),)))
        hooks.append(layer.register_forward_hook(lambda _,args,y: act(y)))

    def remove():
        for handle in hooks:
            handle.remove()
        for layer in layers:
            parametrize.remove_parametrizations(layer,"weight",leave_parametrized=False)
    return remove


def shift_extra(torch, part, delay):
    """Shift a single source's auxiliary labels, invalidating the uncovered edge."""
    if delay:
        part.copy_(torch.roll(part,delay,0))
        edge = part[:delay] if delay>0 else part[delay:]
        edge.zero_()
        edge[:,:4] = -1


def repeat_pair_loss(torch, logits, y, frames=2, word=2):
    """Mine the hardest half of repeat events by their best uninterrupted run."""
    if frames<2 or frames>y.shape[1]:
        raise ValueError("invalid confirmation length")
    valid = y.eq(word)
    starts = valid & ~torch.nn.functional.pad(valid[:,:-1],(1,0))
    ids = starts.flatten().long().cumsum(0).view_as(y)
    pairs = valid.unfold(1,frames,1).all(2)
    if not pairs.any():
        return logits.sum()*0
    logp = logits[:,:3].log_softmax(1)[:,word]
    cost = -logp.unfold(1,frames,1).amin(2)[pairs]
    groups = ids[:,frames-1:][pairs].unique(return_inverse=True)[1]
    best = cost.new_full((int(groups.max())+1,),float("inf"))
    best = best.scatter_reduce(0,groups,cost,reduce="amin")
    return best.topk((len(best)+1)//2).values.mean()


def dip_repeat(torch, envelope, labels, position):
    """Attenuate one trusted syllable, clipped to the source PCM boundaries."""
    peak, index = labels[:,position].max(0)
    if peak < .5:
        return
    center = int(index)*320+160
    lo,hi = max(0,center-1600),min(len(envelope),center+1601)
    if lo<hi:
        window = torch.hann_window(3201,periodic=False)
        envelope[lo:hi] *= 1-.85*window[lo-center+1600:hi-center+1600]


def add_speech(signal, background, snr_db):
    """Mix a training speaker at a specified window SNR without changing alignment."""
    if signal.shape != background.shape:
        raise ValueError("speech window mismatch")
    gain = signal.norm() / background.norm().clamp_min(1e-8) * 10**(-snr_db/20)
    mixed = signal + gain*background
    return mixed / mixed.abs().amax().clamp_min(1.)


def fit(torch, items, steps, seed, arm, protect=False, align=False, negatives_only=False,
        kind="tcn", ctc=False, teacher=None, qat=0, width=64, repeat_head=False, delay=0,
        repeat_loss=False, paired=False, separate=False, colored=False, confirm=2,
        transfer=None, pool=None, audit=None, overlap=0., both_words=False, room=False,
        jitter=False, stream_trainer=None, stream_aux=False):
    if stream_aux and (stream_trainer is None or teacher or separate or
                       any(row[3].shape[1]!=330 for row in items)):
        raise ValueError("expected 330 aligned targets for external stream trainer")
    from frontend import features
    F = torch.nn.functional
    sampler = random.Random(seed)
    noise = random.Random(seed+1)
    warp = random.Random(seed+2)
    white = torch.Generator().manual_seed(seed+3)
    spectrum = random.Random(seed+4)
    interference = random.Random(seed+37)
    acoustics = random.Random(seed+43)
    phase = random.Random(seed+51)
    selection = hashlib.sha256()
    penalties = [0, 0]
    model = backbone(torch, kind, width, repeat_head)
    if transfer:
        from tools.codex_assets.iford_distill35 import Transfer
        mentor = Transfer(torch,model,items,pool,seed,transfer)
    params = list(model.parameters())
    hidden = []
    if teacher:
        # Preserve initial student parameters and use disposable training heads.
        projection = torch.nn.Conv1d(width,328 if separate else 324,1)
        params += list(projection.parameters())
        hook = model.words.register_forward_pre_hook(lambda _,args: hidden.append(args[0]))
    opt = torch.optim.AdamW(params, lr=.00025 if transfer else .002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.000025 if transfer else .0002)
    groups = [[r for r in items if r[1] == k] for k in (0, 1, 2)]
    # Each example has a complete causal history. No padding flush between clips.
    length = HISTORY + 144

    def stream():
        signal = torch.zeros(length*320+80)
        envelope = torch.ones_like(signal) if paired else None
        events = torch.zeros(length, dtype=torch.long)
        negative = torch.zeros(length, dtype=torch.bool)
        segments = []
        phones = torch.zeros(length, 330+int(separate) if teacher or stream_aux else 6)
        key = sampler.getrandbits(64)
        selection.update(key.to_bytes(8, 'little'))
        rng = random.Random(key)
        speed_rng = random.Random(warp.getrandbits(64))
        start = -rng.randrange(80)
        while start < length:
            x, k, end, targets, _ = rng.choice(groups[rng.choice((0, 0, 1, 2))])
            gain = rng.uniform(.2, 1.15)
            if align and k:
                peaks = (targets[:, 4] > .2).nonzero().flatten()
                if len(peaks) and abs(int(peaks[-1])-end) <= 18:
                    end = int(peaks[-1])
            if arm in ("B", "D"):
                speed = speed_rng.uniform(.82, 1.18)
                x = F.interpolate(x[None, None], size=round(len(x)/speed),
                                  mode="linear", align_corners=False).flatten()
                end = round(end/speed)
                targets = F.interpolate(targets.T[None], size=round(len(targets)/speed),
                                        mode="nearest")[0].T
            if room and k==2 and acoustics.random()<.5:
                # Attenuate one syllable without moving the distillation labels.
                x=x.clone()
                center=int(end*320*acoustics.choice((.24,.45,.67,.89)))
                radius=acoustics.randint(700,1800)
                region=x[max(0,center-radius):center+radius]
                if len(region):
                    region.mul_(1-acoustics.uniform(.55,.92)*torch.hann_window(len(region)))
            n = min(len(x), (length-start)*320)
            offset = max(0, -start)
            if n > offset*320:
                signal[(start+offset)*320:start*320+n] = x[offset*320:n]*gain
                count = min(n//320, len(targets))
                if count > offset:
                    phones[start+offset:start+count,:targets.shape[1]] = targets[offset:count]
                    if k==2 and (paired or separate):
                        part = phones[start+offset:start+count]
                        if paired:
                            dip_repeat(torch,envelope[(start+offset)*320:start*320+n],
                                       part[:,6:10],1 if key%2 else 3)
                        if separate:
                            part[:,330] = 1
                    if delay:
                        # Move training-only targets within their own source, never across clips.
                        shift_extra(torch,phones[start+offset:start+count,6:],delay)
                if k and start+end >= 3:
                    events[start+end-3:start+end+9] = k
                    if start>=HISTORY and start+end+5<=length and end>=4:
                        segments.append((start-HISTORY,start+end+5-HISTORY,k))
                if not k:
                    # Require a negative source around the entire analysis frame.
                    lo,hi = start+offset+10,start+n//320-2
                    if hi>lo:
                        negative[lo:hi] = True
            gap=rng.randrange(31)
            start += (len(x)+319)//320 + (0 if room and acoustics.random()<.45 else gap)
        if room and acoustics.random()<.65:
            dry=signal.clone()
            for lo,hi,level in ((120,420,.42),(480,1200,.24),(1300,2500,.12)):
                shift=acoustics.randint(lo,hi)
                signal[shift:]+=dry[:-shift]*acoustics.uniform(-level,level)
            signal*=10**acoustics.uniform(-.95,-.08)
        if overlap and interference.random()<overlap:
            signal = add_speech(signal, interference.choice(mentor.windows),
                                interference.uniform(5,22))
        weak = signal*envelope if paired else None
        if noise.random() < .65:
            background = torch.randn(signal.shape, generator=white)*10**noise.uniform(-4.5, -2.1)
            if colored and spectrum.random()<.75:
                kernel = spectrum.choice((3,5,7,11,15))
                filtered = F.avg_pool1d(background[None,None],kernel,1,kernel//2).flatten()
                ratio = 10**(spectrum.uniform(10,28)/20)
                background = filtered * (signal.norm()/filtered.norm().clamp_min(1e-8)/ratio)
            signal += background
            if paired:
                weak += background
        if jitter:
            # Stay below half a frame so the original centre is still nearest.
            delta = phase.choice((-144,-96,-48,48,96,144))
            weak = F.pad(signal,(delta,-delta))
        if paired or jitter:
            views = torch.stack([features(v.clamp(-1,1)).T for v in (signal,weak)])
            return views, events[HISTORY:], phones[HISTORY:], negative[HISTORY:], segments
        return features(signal.clamp(-1, 1)).T, events[HISTORY:], phones[HISTORY:], negative[HISTORY:], segments

    if stream_trainer is not None:
        if transfer!="continuous" or teacher or paired or jitter:
            raise ValueError("external trainer requires single-view continuous streams")
        return stream_trainer(stream,mentor,length,selection)

    losses = []
    supervised = [0,0]
    for step in range(steps):
        if qat and step==steps-qat:
            restore = fake_quantize(torch,model)
        *batch, segments = zip(*(stream() for _ in range(12)))
        x, y, aux, negative = map(torch.stack,batch)
        if jitter:
            x, offset_view = x.unbind(1)
        if transfer in ("full","continuous"):
            mined = mentor.sample(length)
            count = len(mined)
            x = torch.cat((x,mined))
            y = F.pad(y,(0,0,0,count))
            aux = F.pad(aux,(0,0,0,0,0,count))
            aux[-count:,:,6:10] = -1
            negative = F.pad(negative,(0,0,0,count),value=True)
        if jitter:
            z = model(torch.cat((x,offset_view)))
            logits, shifted = z.split((len(x),len(offset_view)))
        elif paired:
            clean,weak = model(torch.cat(x.unbind(1))).chunk(2)
            logits = clean
        else:
            logits = model(x)
        if teacher:
            extra = projection(hidden.pop()[:len(y)]).transpose(1,2)
            position, latent = aux[:,:,6:10], aux[:,:,10:330]
            if separate:
                repeat = aux[:,:,330:].eq(1)
            aux = aux[:,:,:6]
        word = F.cross_entropy(logits[:, :3], y, weight=torch.tensor([1., 8., 8.]))
        dist = -(logits[:, 3:].log_softmax(1).transpose(1, 2)*aux).sum(-1)
        weights = aux.sum(-1) + 8*aux[:, :, 1:].sum(-1)
        loss = word + .4*(dist*weights).sum()/weights.sum().clamp_min(1)
        if jitter:
            labels = y[:len(shifted)]
            target = logits[:len(shifted),:3].detach().softmax(1)
            diff = F.kl_div(shifted[:,:3].log_softmax(1),target,reduction="none").sum(1)
            weight = 1.+7.*labels.ne(0)
            loss = loss + .4*(diff*weight).sum()/weight.sum()
            loss = loss + .25*F.cross_entropy(shifted[:,:3],labels,weight=torch.tensor([1.,8.,8.]))
        if transfer:
            loss = loss+mentor.loss(x,logits,y,negative)
        if repeat_loss:
            loss = loss + .15*repeat_pair_loss(torch,logits,y,confirm)
        if both_words:
            loss = loss + .15*repeat_pair_loss(torch,logits,y,confirm,word=1)
        if paired:
            mask = y.eq(2)
            target = clean[:,:3].detach().softmax(1)
            kl = F.kl_div(weak[:,:3].log_softmax(1),target,reduction="none").sum(1)
            weak_ce = -weak[:,:3].log_softmax(1)[:,2]
            loss = loss + ((.2*kl+.1*weak_ce)*mask).sum()/mask.sum().clamp_min(1)
        if teacher in ("zip","both"):
            valid = latent.square().sum(2)>.5
            distance = 1-F.cosine_similarity(extra[:,:,4:],latent,dim=2)
            loss = loss + .4*(distance*valid).sum()/valid.sum().clamp_min(1)
        if teacher in ("phone","both","positions","masked"):
            if separate:
                extra = torch.where(repeat,extra[:,:,324:],extra[:,:,:4])
            # Only the auxiliary position head sees these labels.
            position_loss = F.binary_cross_entropy_with_logits(
                extra[:,:,:4],position.clamp_min(0),pos_weight=torch.tensor([20.]*4),reduction="none")
            loss = loss + .15*(position_loss*(position>=0)).mean()
        if ctc:
            clips, labels = [], []
            for i, spans in enumerate(segments):
                for lo,hi,k in spans:
                    clips.append(logits[i,3:,lo:hi].T)
                    labels.append([1,2,3,4] if k==1 else [3,4,3,4])
                    supervised[k-1] += 1
            if clips:
                frames = torch.nn.utils.rnn.pad_sequence(clips)
                loss = loss + .08*F.ctc_loss(frames.log_softmax(2),torch.tensor(labels),
                    torch.tensor([len(c) for c in clips]),torch.full((len(clips),),4))
        if arm in ("C", "D"):
            # Mine false peaks only away from weakly aligned word boundaries.
            far = F.max_pool1d((y != 0).float()[:, None], 21, 1, 10)[:, 0] == 0
            bg = -logits[:, :3].log_softmax(1)[:, 0]
            voiced = F.max_pool1d(aux[:, :, 3:5].sum(2)[:, None], 11, 1, 5)[:, 0] > .2
            if protect:
                far = far & ~voiced
            if negatives_only:
                far = far & negative
            peaks, idx = (bg*far).topk(6, dim=1)
            penalties[0] += int((voiced.gather(1, idx) & (peaks > 0)).sum())
            penalties[1] += int((peaks > 0).sum())
            loss = loss + .25*peaks.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 3., error_if_nonfinite=True)
        opt.step()
        if transfer:
            mentor.update(model)
        schedule.step()
        if step % 50 == 0 or step == steps-1:
            losses.append([step, float(loss.detach())])
    if teacher:
        hook.remove()
    if qat:
        restore()
    if transfer:
        mentor.finish(model)
        audit.update(mentor.details)
    return model.eval(), losses, selection.hexdigest(), penalties, supervised


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--source", type=Path, default=ROOT/"build/iford-model21/research")
    p.add_argument("--output", type=Path)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=1212)
    p.add_argument("--arm", choices=list("ABCD"), required=True)
    p.add_argument("--align", action="store_true")
    p.add_argument("--protect", action="store_true")
    p.add_argument("--negatives-only", action="store_true")
    p.add_argument("--backbone", choices=("tcn","memory","mixed"),default="tcn")
    p.add_argument("--width", type=int, choices=(64,128,192,288),default=64)
    p.add_argument("--repeat-head",action="store_true")
    p.add_argument("--repeat-loss",action="store_true")
    p.add_argument("--paired",action="store_true")
    p.add_argument("--jitter",action="store_true",help="paired sub-frame PCM phase consistency")
    p.add_argument("--room",action="store_true",help="short gaps, reduced syllables and early reflections")
    p.add_argument("--separate",action="store_true")
    p.add_argument("--colored",action="store_true")
    p.add_argument("--overlap",type=float,default=0.,help="fraction mixed with training speech at 5-22 dB")
    p.add_argument("--both-words",action="store_true",help="apply event pair loss to both keywords")
    p.add_argument("--transfer",choices=("warm","dual","full","continuous"))
    p.add_argument("--pool",type=Path)
    p.add_argument("--confirm",type=int,choices=range(2,7),default=2)
    p.add_argument("--delay",type=int,default=0,help="offset of auxiliary supervision in 20 ms frames")
    p.add_argument("--ctc", action="store_true")
    p.add_argument("--teacher", choices=("control","zip","phone","both","soft","positions","masked"))
    p.add_argument("--targets",type=Path)
    p.add_argument("--qat",type=int,default=0,help="simulate int8 during the last N updates")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.jitter and a.paired:
        p.error("choose either phase jitter or paired syllable attenuation")
    if not 0<=a.overlap<=1 or (a.overlap and a.transfer!="continuous"):
        p.error("--overlap requires continuous training and a fraction in [0,1]")
    if a.both_words and not a.repeat_loss:
        p.error("--both-words requires --repeat-loss")
    if a.transfer and (a.backbone!="mixed" or a.width not in (64,128) or a.repeat_head or
                       a.teacher!="masked" or a.paired or (a.transfer in ("full","continuous") and not a.pool)):
        p.error("transfer requires mixed 64/128 masked, no paired or repeat head, and a pool for mined modes")
    audit = {}
    if a.confirm!=2 and not a.repeat_loss:
        p.error("--confirm requires --repeat-loss")
    if (a.paired or a.separate) and (a.teacher!="masked" or a.delay):
        p.error("paired and separate require unshifted masked supervision")
    if abs(a.delay)>16 or (a.delay and a.teacher not in ("zip","positions","masked","both","phone")):
        p.error("invalid auxiliary offset")
    if not 0<=a.qat<=a.steps:
        p.error("invalid QAT duration")
    if bool(a.teacher)!=bool(a.targets) or (a.teacher and a.align):
        p.error("supply --teacher with --targets, without legacy --align")
    if (a.protect or a.negatives_only) and a.arm not in ("C", "D"):
        p.error("background options require C or D")
    if a.steps < 1 or (not a.dry_run and (not a.output or a.output.exists())):
        p.error("positive steps and fresh output required")
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    rows = training_data(torch, a.package, a.source)
    if a.teacher:
        from tools.codex_assets.iford_teacher import enrich
        rows = enrich(torch,rows,a.targets,a.teacher)
    if a.dry_run:
        return
    model, losses, sequence, penalties, supervised = fit(
        torch, rows, a.steps, a.seed, a.arm, a.protect, a.align,a.negatives_only,a.backbone,a.ctc,
        a.teacher,a.qat,a.width,a.repeat_head,a.delay,a.repeat_loss,a.paired,a.separate,a.colored,a.confirm,
        a.transfer,a.pool,audit,a.overlap,a.both_words,a.room,a.jitter)
    a.output.mkdir(parents=True)
    torch.save(model.state_dict(), a.output/"word.pt")
    torch.onnx.export(model, torch.zeros(1, 32, HISTORY+2), a.output/"word.onnx",
                      opset_version=13, input_names=["frames"], output_names=["logits"])
    info = dict(seed=a.seed, steps=a.steps, arm=a.arm, room=a.room, sequence=sequence, penalties=penalties,
                width=a.width,repeat_head=a.repeat_head,delay=a.delay,
                paired=a.paired,jitter=a.jitter,separate=a.separate,repeat_loss=a.repeat_loss,colored=a.colored,
                confirm=a.confirm,transfer=audit,overlap=a.overlap,both_words=a.both_words,
                align=a.align, protect=a.protect, negatives_only=a.negatives_only,backbone=a.backbone,
                ctc=a.ctc, supervised=supervised,teacher=a.teacher,qat=a.qat,
                targets=json.loads((a.targets/"teachers.json").read_text())["digest"] if a.teacher else None,
                losses=losses, pcm=[r[-1] for r in rows],
                parameters=sum(v.numel() for v in model.parameters()))
    (a.output/"train.json").write_text(json.dumps(info))
    print(info["parameters"], losses)


if __name__ == "__main__":
    main()

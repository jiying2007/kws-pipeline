"""R8 restricted-layer adaptation. No development or review-only PCM."""
from collections import Counter
import io


def joins(training):
    """Concatenate only reviewed training negatives, with explicit CTC targets."""
    a = [r for r in training if r[3] == 0 and r[4] == [1, 2, 1, 2]]
    b = [r for r in training if r[3] == 0 and r[4] == [4, 3, 4]]
    if len(a) != 9 or len(b) != 7 or len(training) != 30:
        raise ValueError("unexpected train negatives")
    # Pair long clips with short ones to keep all speech within 255 frames.
    a.sort(key=lambda r: -len(r[2]))
    b.sort(key=lambda r: len(r[2]))
    for i in range(16):
        first, second = a[i % len(a)], b[i % len(b)]
        if i % 2:
            first, second = second, first
        tokens = first[4] + second[4]
        if any(tokens[j:j+4] in ([1, 2, 3, 4], [3, 4, 3, 4]) for j in range(len(tokens)-3)):
            raise ValueError("command across join")
        pcm = first[2] + bytes(32*(0, 80, 240)[i % 3]) + second[2]
        if len(pcm) > (400 + 254*320)*2:
            raise ValueError("joined negative exceeds context")
        yield (first[0]["file_sha256"], second[0]["file_sha256"]), pcm, tokens


def extend(rows, groups, sha):
    train = groups["train"]
    used = {sha(row[2]) for batch in groups.values() for row in batch}
    used.update(sha(row[2]) for row in rows)
    provenance = []
    for parents, pcm, tokens in joins(train):
        digest = sha(pcm)
        if digest in used:
            raise ValueError("duplicate join")
        used.add(digest)
        rows.append(({"parents": parents}, None, pcm, 0, tokens))
        provenance.append([*parents, digest])
    return provenance


def fit(torch, wrapper, batch, checkpoint, mode, steps):
    import torch.nn.functional as F
    core = wrapper.core
    core.load_state_dict(torch.load(io.BytesIO(checkpoint), weights_only=True,
                                    map_location="cpu")["state_dict"])
    wrapper.eval()
    core.requires_grad_(False)
    core.out_proj.requires_grad_(True)
    if mode == "tail":
        core.blocks[-1].requires_grad_(True)
    elif mode != "head":
        raise ValueError("unknown adaptation mode")
    x, lengths, labels, tokens, sizes = batch
    if Counter(labels[:30].tolist()) != {0: 16, 1: 6, 2: 8} or labels[-16:].any():
        raise ValueError("training partition changed")
    mask = torch.arange(x.size(1))[:, None] < lengths[None, :30]
    with torch.no_grad():
        teacher = core(x[:30])[mask].detach()
    trainable = [p for p in wrapper.parameters() if p.requires_grad]
    lr = 0.0005 if mode == "head" else 0.00015
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = wrapper(x)
        logp = logits.log_softmax(-1)
        cost = F.ctc_loss(logp, tokens, lengths, sizes, reduction="none")
        # Penalize both complete keyword paths when they compete with a negative.
        neg = labels == 0
        alternatives = []
        for seq in ([1, 2, 3, 4], [3, 4, 3, 4]):
            alternatives.append(F.ctc_loss(logp[:, neg], torch.tensor(seq).repeat(int(neg.sum()), 1),
                                            lengths[neg], torch.full_like(sizes[neg], 4),
                                            reduction="none"))
        rank = F.softplus(4 + cost[neg] - torch.stack(alternatives).amin(0)).mean()
        preserve = F.mse_loss(logits[:, :30][mask], teacher)
        loss = (cost/sizes).mean() + 0.2*rank + preserve
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 5, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    return losses, dict(lr=lr, rank_margin=4, rank_weight=0.2, preserve=1,
                        trainable=sum(p.numel() for p in trainable))

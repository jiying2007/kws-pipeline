"""Train-only multi-teacher distillation into the unchanged 1212 graph."""
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEACHERS = (
    ("npu-r4-noise-1212", "30244c84d976f00f51d9525c9cadeb29e6df67ca0d982c2035501ae1820aea62"),
    ("npu-r7/v3-broad1212", "2c791468fb3abe569e3837bf6c4a51ab8870aa89a233a2c2abc77b2404d43c6a"),
    ("npu-r8/joint-tail24-media", "3e4d12dc71649fc7671c744cf5c09747a56042165780a1ad11efbc5eacd98571"),
)


def target(torch, predictions, lengths, labels, strategy):
    import torch.nn.functional as F
    base, first, second = predictions
    valid = torch.arange(len(base))[:, None] < lengths[None]
    # Auxiliary training targets can use future context. Inference remains causal.
    if strategy in ("aligned", "prefix"):
        nearby = F.max_pool1d(first.masked_fill(~valid[..., None], 0).permute(1, 2, 0),
                              11, stride=1, padding=5).permute(2, 0, 1)
        evidence = torch.minimum(nearby[..., 1:], second[..., 1:])
        strength = evidence.sum(-1, keepdim=True)
        aux = torch.cat([1-strength, evidence], dim=-1)
    elif strategy == "mean":
        aux = (first + second)*0.5
    else:
        raise ValueError("unknown distillation strategy")
    # Only transfer complementary predictions to positive training scenes.
    selected = (torch.arange(len(labels)) >= 30) & (labels > 0)
    if strategy == "prefix":
        selected &= labels == 1
    if not selected.any():
        raise ValueError("no positive scenes")
    teacher = torch.where(selected[None, :, None], (base+aux)*0.5, base)
    if not torch.isfinite(teacher).all() or teacher.min() < -1e-6:
        raise ValueError("invalid teacher probabilities")
    return teacher.clamp_min(0), valid


def fit(torch, wrapper, batch, strategy, steps):
    import torch.nn.functional as F
    from tools.codex_assets import npu_pair
    x, lengths, labels, _, _ = batch
    core = wrapper.core
    wrapper.eval()
    outputs = []
    with torch.no_grad():
        for name, digest in TEACHERS:
            raw = npu_pair.bound(ROOT/"build"/name/"ctc.pt", digest)
            ckpt = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
            # R7/R8 predate the arm field in the scene training checkpoint.
            if (ckpt["catalog_sha256"] != npu_pair.CATALOG or ckpt.get("arm", "ctc") != "ctc"
                    or ckpt["product_export_compatible"] is not False
                    or tuple(ckpt["state_dict"]["out_proj.weight"].shape) != (5, 64)):
                raise ValueError("incompatible teacher")
            core.load_state_dict(ckpt["state_dict"])
            if not outputs:
                initial = ckpt["state_dict"]
            outputs.append(wrapper(x).softmax(-1))
        core.load_state_dict(initial)
        teacher, valid = target(torch, outputs, lengths, labels, strategy)
    core.requires_grad_(False)
    if strategy != "prefix":
        core.blocks[-1].requires_grad_(True)
    core.out_proj.requires_grad_(True)
    params = [p for p in core.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00008, weight_decay=0)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = wrapper(x)
        divergence = F.kl_div(logits.log_softmax(-1), teacher, reduction="none").sum(-1)
        weight = 1 + 4*(1-teacher[..., 0])
        loss = (weight*divergence)[valid].mean()
        loss.backward()
        if strategy == "prefix":
            # Only ni/hao can change. Keep blank and shared xiao/wo logits fixed.
            for p in params:
                p.grad[0].zero_()
                p.grad[3:].zero_()
        torch.nn.utils.clip_grad_norm_(params, 5, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    updated = 2*(core.out_proj.in_features+1) if strategy == "prefix" else sum(p.numel() for p in params)
    return losses, dict(strategy=strategy, teachers=TEACHERS, lr=0.00008, trainable=updated)

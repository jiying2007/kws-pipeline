"""W3's sole optimization change: nonempty request CTC divided by target U.

No runtime import or model construction occurs here. Other weak-phone training
components, including the procedural noise loss, remain frozen W2 helpers.
"""
from __future__ import annotations

from research.english_kws_v7.weak_phone.format import CLASSES, need
from research.english_kws_v7.weak_phone.model import ctc_minimum_frames


def request_ctc_loss(logits, target_ids, torch):
    minimum = ctc_minimum_frames(target_ids)
    need(logits.ndim == 3 and logits.shape[0] == 1 and logits.shape[-1] == CLASSES and logits.shape[1] >= minimum,
         "FEASIBLE_NONEMPTY_WEAK_PHONE_CTC")
    frames = logits.shape[1]
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1).transpose(0, 1)
    loss = torch.nn.functional.ctc_loss(log_probs, torch.tensor(target_ids, dtype=torch.long),
                                     torch.tensor([frames], dtype=torch.long), torch.tensor([len(target_ids)], dtype=torch.long),
                                     blank=0, reduction="none", zero_infinity=False)[0] / float(len(target_ids))
    need(bool(torch.isfinite(loss)), "FINITE_WEAK_REQUEST_CTC_LOSS_NO_SILENT_ZEROING")
    return loss

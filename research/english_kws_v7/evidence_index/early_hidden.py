"""Read an intermediate transformer block without evaluating later blocks.

Only for eager, single-call inference of an eval-mode module whose block
output is the desired hidden tensor. Verify against the model's full hidden
state contract before using on a corpus; final layer normalization may differ.
"""
def capture_block(model,block,inputs):
    import torch
    if model.training or block.training or not isinstance(inputs,dict):
        raise ValueError("capture requires eval model and explicit input dict")
    class Captured(Exception):pass
    result=[]
    def hook(_module,_args,out):
        x=out[0] if isinstance(out,tuple) else out
        if not isinstance(x,torch.Tensor):raise TypeError("expected tensor block output")
        result.append(x.detach().clone())
        raise Captured
    handle=block.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            try:model(**inputs)
            except Captured:pass
    finally:handle.remove()
    if len(result)!=1:raise RuntimeError("block did not run exactly once")
    return result[0]

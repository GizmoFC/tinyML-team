"""Channel pruning for the EfficientViT-SAM-L0 image encoder.

[Concept] How does it work ? 
  Every block in the encoder works like this:  input channels -> EXPAND to many hidden channels -> shrink back.
  This file removes some of those hidden ("middle") channels. Because the block's input and output
  sizes stay the same, the rest of the model (other blocks, the neck, the decoder) never notices.

  Which hidden channels get removed? The ones the block uses least. We measure "use" by how big the
  weights are that read each hidden channel in the block's last layer.

Technical Details:
  Block types handled:
  ResBlock     conv1 (makes hidden) -> conv2 (reads hidden)
  FusedMBConv  spatial_conv (makes hidden) -> point_conv (reads hidden)
  MBConv       inverted_conv (makes hidden) -> depth_conv (works on each hidden channel alone)
               -> point_conv (reads hidden)
  Stage 4's attention part (LiteMLA) is left alone. Its MBConvs hold most of stage 4's weights anyway.

Groups (the parts we compare): stage0 .. stage4 (backbone stages) and neck (4 FusedMBConv blocks).
"""

from __future__ import annotations

import torch
import torch.nn as nn

# The 6 parts of the encoder the scan compares.
GROUPS = ["stage0", "stage1", "stage2", "stage3", "stage4", "neck"]


def _block_types():
    # Importing team_sam.model first makes the efficientvit code importable.
    from team_sam.model import EVIT_ROOT  
    from efficientvit.models.nn.ops import FusedMBConv, MBConv, ResBlock

    return ResBlock, FusedMBConv, MBConv


def group_blocks(sam, group: str) -> list[nn.Module]:
    """Find every prunable block inside one part of the encoder (e.g. all blocks in stage 4).
    Add ".N" to get only block N of that part, e.g. "stage4.0" = the first block of stage 4."""
    if "." in group:
        part, n = group.split(".")
        return [group_blocks(sam, part)[int(n)]]
    ResBlock, FusedMBConv, MBConv = _block_types()
    enc = sam.image_encoder
    if group == "neck":
        root = enc.neck.middle  # the neck's 4 blocks that mix the stage outputs
    elif group.startswith("stage"):
        root = enc.backbone.stages[int(group[5:])]  # "stage4" -> stages[4]
    else:
        raise ValueError(f"unknown group {group!r}; choose from {GROUPS}")
    # Walk through everything inside that part and keep only the 3 block types we know how to cut.
    return [m for m in root.modules() if isinstance(m, (ResBlock, FusedMBConv, MBConv))]


def _mid_convs(block):
    """For one block, return the layers that touch the hidden channels:
    (layer that MAKES them, optional depthwise layer in between, layer that READS them)."""
    ResBlock, FusedMBConv, MBConv = _block_types()
    if isinstance(block, ResBlock):
        return block.conv1, None, block.conv2
    if isinstance(block, FusedMBConv):
        return block.spatial_conv, None, block.point_conv
    if isinstance(block, MBConv):
        return block.inverted_conv, block.depth_conv, block.point_conv
    raise TypeError(type(block))


def _keep_count(mid: int, ratio: float, multiple: int = 8) -> int:
    """How many hidden channels to KEEP. Round to a multiple of 8 for efficiency."""
    keep = int(round(mid * (1.0 - ratio) / multiple)) * multiple
    return max(multiple, min(mid, keep))


def _slice_out(layer, idx: torch.Tensor, depthwise: bool = False) -> None:
    """Shrink a layer so it only produces the hidden channels listed in idx.
    A ConvLayer = convolution + (optional) BatchNorm, so both get trimmed the same way."""
    conv = layer.conv
    conv.weight = nn.Parameter(conv.weight.data[idx].clone())  # keep only those output filters
    if conv.bias is not None:
        conv.bias = nn.Parameter(conv.bias.data[idx].clone())
    conv.out_channels = len(idx)
    if depthwise:
        # A depthwise layer handles each channel separately, so its input count shrinks too.
        conv.in_channels = len(idx)
        conv.groups = len(idx)
    bn = layer.norm
    if bn is not None:
        # BatchNorm stores 4 numbers per channel. Keep the numbers of the channels we keep.
        if not isinstance(bn, nn.BatchNorm2d):
            raise TypeError(f"expected BatchNorm2d, got {type(bn)}")
        bn.weight = nn.Parameter(bn.weight.data[idx].clone())
        bn.bias = nn.Parameter(bn.bias.data[idx].clone())
        bn.running_mean = bn.running_mean[idx].clone()
        bn.running_var = bn.running_var[idx].clone()
        bn.num_features = len(idx)


def _slice_in(layer, idx: torch.Tensor) -> None:
    """Shrink a layer so it only READS the hidden channels listed in idx."""
    conv = layer.conv
    conv.weight = nn.Parameter(conv.weight.data[:, idx].clone())
    conv.in_channels = len(idx)


@torch.no_grad()
def _correct_bias(cons, removed: torch.Tensor, mean: torch.Tensor) -> None:
    """Bias correction: give back the AVERAGE of what the removed channels used to add.

    The reader layer (cons) sums over hidden channels: out = sum_c W[:, c] * x_c. Removing channels
    drops their share. Their share has a non-zero average (hidden values come out of an activation
    function, so they are mostly positive), and the BatchNorm right after cons subtracts a stored
    average that still includes it. In stages 3-4 that BatchNorm then multiplies by up to ~320x, so
    the missing average turns into a large error. Fix: lower the stored average by the same amount.
    In expectation the block's output is then unchanged. Only the photo-to-photo variation of the
    removed channels is lost.
    mean: average value of every hidden channel on calibration photos (from calibrate()).
    """
    w = cons.conv.weight.detach().float()[:, removed]  # out x removed x kh x kw
    delta = (w.sum(dim=(2, 3)) @ mean[removed].to(w.device).float())  # average share lost, per output
    bn = cons.norm
    if isinstance(bn, nn.BatchNorm2d):
        bn.running_mean -= delta.to(bn.running_mean.dtype)
    elif cons.conv.bias is not None:
        cons.conv.bias += delta.to(cons.conv.bias.dtype)
    else:
        cons.conv.bias = nn.Parameter(delta.to(cons.conv.weight.dtype))


@torch.no_grad()
def _reconstruct(cons, keep: torch.Tensor, mean: torch.Tensor, cov: torch.Tensor, ridge: float = 1e-3) -> None:
    """Least-squares reconstruction: refit the reader's weights on the KEPT channels so its output
    matches the uncut output as closely as possible on the calibration photos.

    Bias correction only gives back the removed channels' average. The kept channels are often
    correlated with the removed ones, so a weighted mix of them can also stand in for much of the
    removed channels' photo-to-photo variation. With x = hidden values, W = reader weights, K = kept:
        W_K' = W Sigma[:, K] Sigma[K, K]^-1         (Sigma = covariance of x on the calibration photos)
    is the best linear stand-in (ordinary least squares), and the average that is still missing,
    W mean - W_K' mean[K], goes into the BatchNorm's stored average as in _correct_bias.
    Only for 1x1 readers (every block in stages 1-4 and the neck). ridge keeps the solve stable.
    """
    w = cons.conv.weight.detach().double()[:, :, 0, 0]  # out x mid
    mu = mean.double().to(w.device)
    sigma = cov.double().to(w.device) - torch.outer(mu, mu)  # covariance
    keep = keep.to(w.device)
    a = sigma[keep][:, keep]
    a = a + ridge * a.diagonal().mean() * torch.eye(len(keep), dtype=a.dtype, device=a.device)
    b = sigma[keep]  # k x mid
    w_keep = torch.linalg.solve(a, b @ w.T).T  # out x k  (= W B^T A^-1, A symmetric)
    delta = w @ mu - w_keep @ mu[keep]  # average share still missing, per output
    cons.conv.weight.data[:, keep, 0, 0] = w_keep.to(cons.conv.weight.dtype)
    bn = cons.norm
    if isinstance(bn, nn.BatchNorm2d):
        bn.running_mean -= delta.to(bn.running_mean.dtype)
    elif cons.conv.bias is not None:
        cons.conv.bias += delta.to(cons.conv.bias.dtype)
    else:
        cons.conv.bias = nn.Parameter(delta.to(cons.conv.weight.dtype))


@torch.no_grad()
def prune_block(block, ratio: float, bias_correct: bool = False, reconstruct: bool = False) -> tuple[int, int]:
    """Cut `ratio` (e.g. 0.5 = half) of one block's hidden channels. Returns (before, after) counts.
    bias_correct: also compensate the average of the removed channels (needs calibrate() first).
    reconstruct: refit the reader on the kept channels by least squares (needs calibrate(..., cov=True));
    includes the bias correction, and falls back to it for readers that are not 1x1."""
    prod, dw, cons = _mid_convs(block)
    mid = prod.conv.out_channels
    keep = _keep_count(mid, ratio)
    if keep >= mid:
        return mid, mid
    # Importance score per hidden channel: size (L2 norm) of the weights that read it.
    # Small score = the block barely listens to that channel = safe-ish to remove.
    importance = cons.conv.weight.detach().float().pow(2).sum(dim=(0, 2, 3)).sqrt()
    # Activation-aware option: if calibrate() ran, also multiply by how big the channel's values
    # really are on photos. A channel with small weights but huge values still matters.
    act = getattr(block, "_act_rms", None)
    if act is not None:
        importance = importance * act.to(importance.device)
    # Pick the `keep` most important channels (sorted back into their original order).
    order = torch.argsort(importance, descending=True)
    idx = order[:keep].sort().values.to(prod.conv.weight.device)
    if reconstruct and getattr(block, "_act_cov", None) is None:
        raise RuntimeError("reconstruct needs calibrate(..., cov=True) to run on this block first")
    if reconstruct and cons.conv.kernel_size == (1, 1):
        _reconstruct(cons, idx, block._act_mean, block._act_cov)  # must run before the reader is sliced
    elif bias_correct or reconstruct:
        mean = getattr(block, "_act_mean", None)
        if mean is None:
            raise RuntimeError("bias_correct needs calibrate() to run on this block first")
        _correct_bias(cons, order[keep:].sort().values, mean)  # must run before the reader is sliced
    _slice_out(prod, idx)  # the producer makes fewer channels
    if dw is not None:
        _slice_out(dw, idx, depthwise=True)  # the middle depthwise layer handles fewer channels
    _slice_in(cons, idx)  # the reader reads fewer channels
    return mid, keep


def prune_group(sam, group: str, ratio: float, bias_correct: bool = False,
                reconstruct: bool = False) -> list[tuple[int, int]]:
    """Cut the same ratio from every block in one part. Changes the model in place."""
    return [prune_block(b, ratio, bias_correct, reconstruct) for b in group_blocks(sam, group)]


def count_params(module: nn.Module) -> int:
    """Number of weights (x 2 bytes = size in FP16)."""
    return sum(p.numel() for p in module.parameters())


def encoder_macs(sam, device="cpu") -> int:
    """Multiply-adds for one 512x512 photo through the encoder. A rough stand-in for speed:
    fewer MACs usually means faster, but only the real iPhone timing tells us for sure."""
    from torchprofile import profile_macs

    enc = sam.image_encoder.eval()
    x = torch.zeros(1, 3, 512, 512, device=device)
    return int(profile_macs(enc, x))

def parse_spec(items: list[str]) -> dict[str, float]:
    """Turn ["stage4:0.5", "neck:0.25"] into {"stage4": 0.5, "neck": 0.25}."""
    spec = {}
    for item in items:
        group, ratio = item.split(":")
        if group.split(".")[0] not in GROUPS:
            raise ValueError(f"unknown group {group!r}; choose from {GROUPS}")
        spec[group] = float(ratio)
    return spec


def apply_spec(sam, spec: dict[str, float], bias_correct: bool = False, reconstruct: bool = False):
    """Cut several parts at once, e.g. {"stage4": 0.5, "neck": 0.25}. Changes the model in place."""
    for group, ratio in spec.items():
        prune_group(sam, group, ratio, bias_correct, reconstruct)
    return sam


def load_pruned(path, device="cpu"):
    """Load a pruned + retrained model saved by scripts/finetune_pruned.py.
    The layer sizes changed, so we first cut a fresh model the same way, then load the saved weights."""
    from team_sam.model import load_sam

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sam = apply_spec(load_sam(device="cpu"), ckpt["spec"])
    sam.load_state_dict(ckpt["state_dict"])
    return sam.to(device).eval()


@torch.no_grad()
def calibrate(sam, inputs, groups=GROUPS, use_for_importance: bool = True, blocks=None, cov: bool = False) -> None:
    """Run a few photos through the encoder and record, for every hidden channel, how big its
    values typically are (RMS) and their average (mean).
    use_for_importance=True: prune_block ranks channels by weight size x RMS (activation rule).
    use_for_importance=False: only the averages are stored, for bias correction with the weight rule.
    inputs: list of preprocessed photos (3 x 512 x 512 tensors, from sam.transform).
    blocks: measure exactly these blocks instead of every block in `groups`. With a single block,
    each photo stops as soon as that block has been measured (used by prune_sequential).
    cov: also record E[x x^T] between hidden channels, for least-squares reconstruction."""
    if blocks is None:
        blocks = [b for g in groups for b in group_blocks(sam, g)]
    stop_early = len(blocks) == 1
    sums = {b: 0.0 for b in blocks}
    firsts = {b: 0.0 for b in blocks}
    seconds = {b: 0.0 for b in blocks}
    counts = {b: 0 for b in blocks}
    hooks = []
    for b in blocks:
        cons = _mid_convs(b)[2].conv

        # A hook is a small function PyTorch calls every time this layer runs. Here it reads the
        # layer's input (the hidden channels) and adds up their squared values per channel.
        def hook(module, inp, out, b=b):
            x = inp[0].detach().float()
            sums[b] = sums[b] + x.pow(2).sum(dim=(0, 2, 3))
            firsts[b] = firsts[b] + x.sum(dim=(0, 2, 3))
            if cov:
                flat = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1]).double()  # one row per pixel
                seconds[b] = seconds[b] + flat.T @ flat
            counts[b] += x.shape[0] * x.shape[2] * x.shape[3]
            if stop_early:
                raise _StopForward  # the rest of the encoder is not needed for this block

        hooks.append(cons.register_forward_hook(hook))
    device = next(sam.parameters()).device
    enc = sam.image_encoder.eval()
    try:
        for x in inputs:
            try:
                enc(x.unsqueeze(0).to(device))
            except _StopForward:
                pass
    finally:
        for h in hooks:
            h.remove()
    for b in blocks:
        b._act_mean = (firsts[b] / counts[b]).cpu()  # used by bias correction
        if cov:
            b._act_cov = (seconds[b] / counts[b]).cpu()  # used by reconstruction
        if use_for_importance:
            b._act_rms = (sums[b] / counts[b]).sqrt().cpu()  # stored on the block, used by prune_block


class _StopForward(Exception):
    """Raised inside a hook to end a forward pass early."""


@torch.no_grad()
def prune_sequential(sam, spec: dict[str, float], inputs, bias_correct: bool = True,
                     use_for_importance: bool = True, reconstruct: bool = False) -> None:
    """Cut the blocks in `spec` ONE AT A TIME, in the order the photo flows through them, and measure
    each block's hidden channels on the model as it is AFTER the earlier cuts.

    Why: calibrate() measures every block on the uncut model. When a whole stage is cut, each block
    then receives an input that the earlier cuts have already changed, so its stored averages are a
    little off, and the errors pile up (stage 3: every single block is fine, all 5 together lose 9-15
    points). Measuring each block after the earlier cuts lets its correction absorb their error too.
    Costs one forward pass over `inputs` per block (they stop early, right after that block).
    Changes the model in place.
    """
    order = {id(m): i for i, m in enumerate(sam.image_encoder.modules())}
    work = {}
    for group, ratio in spec.items():
        for b in group_blocks(sam, group):
            work[id(b)] = (b, ratio)
    for b, ratio in sorted(work.values(), key=lambda br: order[id(br[0])]):
        calibrate(sam, inputs, use_for_importance=use_for_importance, blocks=[b], cov=reconstruct)
        prune_block(b, ratio, bias_correct, reconstruct)
        b._act_cov = None  # free memory (3072 x 3072 per stage 4 block)


@torch.no_grad()
def recalibrate_bn(sam, inputs, groups, batch_size: int = 8, scope: str = "block") -> None:
    """Recompute BatchNorm's stored averages inside the cut blocks, right after cutting.

    Why: BatchNorm remembers the average and spread of its input from training. After a cut, its
    input changes, so those numbers are stale. In stages 3-4 BatchNorm multiplies by up to ~320x
    (found by Issa), so stale numbers blow small errors up. Re-measuring them on real photos fixes that.
    Only BatchNorm layers inside the cut blocks are touched. The rest of the model stays exactly the same.
    inputs: list of preprocessed photos (3 x 512 x 512 tensors, from sam.transform).
    scope="block": every BatchNorm in the cut blocks. scope="output": only the BatchNorm right after
    each block's reader layer, the one whose input the cut changes. The BatchNorms of the producer
    and depthwise layers see the same input as before the cut (for the first cut block exactly),
    so re-measuring them on a few COCO photos only adds noise.
    """
    if scope == "output":
        bns = [n for g in groups for b in group_blocks(sam, g) if isinstance(n := _mid_convs(b)[2].norm, nn.BatchNorm2d)]
    elif scope == "block":
        bns = [m for g in groups for b in group_blocks(sam, g) for m in b.modules() if isinstance(m, nn.BatchNorm2d)]
    else:
        raise ValueError(f"scope must be 'block' or 'output', got {scope!r}")
    if not bns or not inputs:
        return
    momentum = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # None = plain average over all calibration photos
    enc = sam.image_encoder.eval()
    for m in bns:
        m.train()  # only these layers measure their input. Everything else stays in eval mode
    device = next(sam.parameters()).device
    for i in range(0, len(inputs), batch_size):
        enc(torch.stack(inputs[i : i + batch_size]).to(device))
    for m, mom in zip(bns, momentum):
        m.momentum = mom
        m.eval()

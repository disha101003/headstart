"""Verifier loading, reproducible numerics and distillation helpers."""
import os

import torch



# ============================================================================
# Deterministic numerical settings for repeatable training and comparison runs
# ============================================================================


def configure_stable_numerics():
    """Use deterministic algorithms and disable TF32, reduced-precision BF16 matmul and cuDNN autotuning."""
    workspace = os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if workspace not in (':4096:8', ':16:8'):
        raise ValueError('Stable numerics requires a deterministic cuBLAS workspace')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cudnn.benchmark = False


def policy(stable):
    """Name of the numerical policy, for recording with results."""
    return ('deterministic-bf16-v1' if stable else 'default-bf16-v1')


# ============================================================================
# Verifier loading and greedy reference decoding
# ============================================================================


def load_target(model):
    """Load the frozen verifier and its stop-token ids."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    dtype=torch.bfloat16 if device.type=='cuda' else torch.float32
    target=AutoModelForCausalLM.from_pretrained(model,attn_implementation='sdpa',dtype=dtype).to(device).eval()
    target.requires_grad_(False)
    tok=AutoTokenizer.from_pretrained(model)
    ids = target.generation_config.eos_token_id or tok.eos_token_id
    return target, [ids] if isinstance(ids, int) else list(ids)


@torch.no_grad()
def compress_distribution(logits, extra_ids=None, topk=64):
    """Top-k probabilities of ``logits`` and the total mass of all other tokens.

    ``extra_ids`` are added to the kept set. Repeated ids are marked in
    ``unique`` and carry zero mass.
    """
    z = logits.detach().float()
    k = min(topk, z.shape[-1]-1)
    ids = z.topk(k, dim=-1).indices
    if extra_ids is not None:
        ids = torch.cat([ids, extra_ids], -1).sort(-1).values
    unique = torch.cat([torch.ones_like(ids[..., :1], dtype=torch.bool),
                        ids[..., 1:] != ids[..., :-1]], -1)
    prob = (z.gather(-1, ids)-z.logsumexp(-1, keepdim=True)).exp()*unique
    tail = (z.scatter(-1,ids,-torch.inf).logsumexp(-1)-z.logsumexp(-1)).exp()
    total = prob.sum(-1)+tail
    return dict(ids=ids, prob=prob/total[...,None], unique=unique, tail=tail/total)


def bucket_kl(logits, teacher, reverse=False):
    """Per-position KL(teacher || student) over the kept tokens and the tail bucket.

    ``reverse`` gives KL(student || teacher). Repeated ids carry zero mass on both sides.
    """
    z = logits.float()
    ids = teacher['ids'].to(z.device)
    unique = teacher['unique'].to(z.device)
    p = teacher['prob'].to(z.device).detach()
    p_tail = teacher['tail'].to(z.device).detach()
    norm = z.logsumexp(-1)
    logq = z.gather(-1, ids)-norm[..., None]
    has_tail = unique.sum(-1)<z.shape[-1]
    outside = z.scatter(-1, ids, -torch.inf)
    # The gradient of logsumexp over a row of -inf is undefined, even if the
    # result is later multiplied by zero. Rows without a tail bucket therefore
    # use a finite placeholder row.
    outside = torch.where(has_tail[...,None],outside,torch.zeros_like(outside))
    logq_tail = torch.where(has_tail,outside.logsumexp(-1)-norm,0.)
    if reverse:
        q = logq.exp()*unique
        qt = torch.where(has_tail,logq_tail.exp(),0.)
        return (q*(logq-p.clamp_min(1e-30).log())).sum(-1) + qt*(logq_tail-p_tail.clamp_min(1e-30).log())
    return (p*(p.clamp_min(1e-30).log()-logq)).sum(-1) + p_tail*(p_tail.clamp_min(1e-30).log()-logq_tail)

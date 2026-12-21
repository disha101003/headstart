"""Gather the visible KV rows for each branch and verify the selected gather tiling."""
import hashlib
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

from headstart.runtime.decoding.flash_drafter import FlashBranchMask


# Copy each branch's visible K/V rows (`indices`, with `lengths` rows per branch)
# into packed per-branch buffers.
@triton.jit
def _gather_live(keys, values, indices, lengths, packed_keys, packed_values,
                 WIDTH: tl.constexpr, HEADS: tl.constexpr, HEAD_STRIDE: tl.constexpr,
                 ROW_STRIDE: tl.constexpr, DIM: tl.constexpr, ROWS: tl.constexpr,
                 GROUPS: tl.constexpr):
    group, branch, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    length = tl.load(lengths + branch)
    for tile in range(group, tl.cdiv(length, ROWS), GROUPS):
        row = tile * ROWS + tl.arange(0, ROWS)
        source_row = tl.load(indices + branch * WIDTH + row, row < length, 0)
        dim = tl.arange(0, DIM)
        source = head * HEAD_STRIDE + source_row[:, None] * ROW_STRIDE + dim[None, :]
        dest = ((branch * WIDTH + row[:, None]) * HEADS + head) * DIM + dim[None, :]
        valid = row[:, None] < length
        tl.store(packed_keys + dest, tl.load(keys + source, valid, 0), valid)
        tl.store(packed_values + dest, tl.load(values + source, valid, 0), valid)


class LiveBranchMask(FlashBranchMask):
    def __init__(self,prefix,block,buffers):
        super().__init__(prefix,block)
        self.buffers=buffers

    def attend(self,q,k,v):
        from torch.nn.attention.varlen import varlen_attn
        assert not torch.jit.is_tracing() and k.shape == v.shape and k.stride() == v.stride()
        batch, heads, _, dim = k.shape
        assert batch == 1 and k.stride(-1) == 1 and dim == 128
        branches = self.live.numel()
        n=branches*self.width
        keys,values=(buffer[:n] for buffer in self.buffers)
        assert keys.shape==values.shape==(n,heads,dim)
        groups = min(16,triton.cdiv(self.width,8))
        _gather_live[(groups,branches,heads)](k,v,self.indices,self.live,keys,values,self.width,
            heads,k.stride(1),k.stride(2),dim,8,groups)
        out = varlen_attn(q[0].transpose(0,1),keys,values,self.cu_q,self.cu_k,
                          self.block,self.width,seqused_k=self.live,enable_gqa=True,num_splits=1)
        return out.transpose(0,1).unsqueeze(0)


def live_mask_factory(runner, *, compact_indices=False):
    base=runner.model.base
    # DFlash includes the anchor in its packed span. DeepSpec exposes its span width.
    width=runner.max_len+runner.Bk+getattr(base,'body_rows',runner.Bk)
    rows=(runner.budget+runner.bonus_count)*width
    shape=(rows,base.config.num_key_value_heads,base.config.head_dim)
    # All layers on the draft stream consume their inputs before the next
    # layer overwrites the scratch. Fresh drafts follow the end-of-cycle join.
    buffers=tuple(base.fc.weight.new_zeros(shape) for _ in range(2))
    def live_mask(prefix,block,context_positions,span_positions,window=None,*,causal=False):
        assert window is None and not causal
        mask_type = CompactLiveBranchMask if compact_indices else LiveBranchMask
        return mask_type(prefix,block,buffers)
    return live_mask


@triton.jit
def _compact_indices(PREFIX,IDS,LIVE,CONTEXT:tl.constexpr,BLOCK:tl.constexpr,
                     BRANCH_STRIDE:tl.constexpr,TOKEN_STRIDE:tl.constexpr,TILE:tl.constexpr):
    branch=tl.program_id(0)
    pos=tl.arange(0,TILE)
    live_prefix=tl.load(PREFIX+branch*BRANCH_STRIDE+pos*TOKEN_STRIDE,pos<CONTEXT,False)
    width=CONTEXT+BLOCK
    keep=live_prefix|((pos>=CONTEXT)&(pos<width))
    count=tl.sum(keep.to(tl.int32),0)
    cumulative=tl.cumsum(keep.to(tl.int32),0)
    # Valid rows precede padding, preserving the original stable order in each group.
    dest=tl.where(keep,cumulative-1,count+pos-cumulative)
    source=tl.where(pos<CONTEXT,pos,pos+branch*BLOCK)
    tl.store(IDS+branch*width+dest,source,pos<width)
    tl.store(LIVE+branch,count)


class CompactLiveBranchMask(LiveBranchMask):
    def __init__(self, prefix, block, buffers):
        batch, branches, context = prefix.shape
        assert batch == 1
        self.block = block
        self.width = context + block
        self.buffers = buffers
        self.indices = torch.empty((branches, self.width), device=prefix.device, dtype=torch.int64)
        self.live = torch.empty(branches, device=prefix.device, dtype=torch.int32)
        _compact_indices[(branches,)](
            prefix, self.indices, self.live, context, block,
            prefix.stride(1), prefix.stride(2), triton.next_power_of_2(self.width),
        )
        offsets = torch.arange(branches + 1, device=prefix.device, dtype=torch.int32)
        self.cu_q, self.cu_k = offsets * block, offsets * self.width


def install_gather_tiling(runner, destination):
    assert runner.graph is None and runner.green_split.body_sms == 64
    original = LiveBranchMask.attend
    evidence=dict(draft_sms=64,verifier_changed=False,attention_changed=False,
        tile_rows=32,tile_groups=4,capture_calls=0,live_checks=[],synthetic_checks=[],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    # Exercise partial tiles, empty branches, long contexts, and permuted indices.
    generator=torch.Generator(device='cuda').manual_seed(1843)
    for width in (15,135,2056):
        branches,heads,dim=12,8,128
        k=torch.randn((1,heads,width+84,dim),device='cuda',dtype=torch.bfloat16,generator=generator)
        v=torch.randn(k.shape,device='cuda',dtype=k.dtype,generator=generator)
        idx=torch.stack([torch.randperm(width+84,device='cuda',generator=generator)[:width] for _ in range(branches)])
        live=torch.tensor([0,1,7,8,9,15,min(31,width),min(32,width),min(33,width),width-2,width-1,width],device='cuda',dtype=torch.int32).clamp_max_(width)
        ref=[torch.full((branches*width,heads,dim),7,device='cuda',dtype=k.dtype) for _ in range(2)]
        out=[x.clone() for x in ref]
        groups=min(16,triton.cdiv(width,8))
        _gather_live[(groups,branches,heads)](k,v,idx,live,*ref,width,heads,k.stride(1),k.stride(2),dim,8,groups)
        groups=min(4,triton.cdiv(width,32))
        _gather_live[(groups,branches,heads)](k,v,idx,live,*out,width,heads,k.stride(1),k.stride(2),dim,32,groups)
        diff=[int((a!=b).sum()) for a,b in zip(ref,out)]
        assert not any(diff)
        evidence['synthetic_checks'].append(dict(width=width,including_padding=True,differences=diff))
    checked=set()
    def attend(mask,q,k,v):
        from torch.nn.attention.varlen import varlen_attn
        assert k.shape==v.shape and k.stride()==v.stride()
        batch,heads,_,dim=k.shape
        assert batch==1 and k.stride(-1)==1 and dim==128
        branches=mask.live.numel();n=branches*mask.width
        keys,values=(buffer[:n] for buffer in mask.buffers)
        assert keys.shape==values.shape==(n,heads,dim)
        shape=(mask.width,branches,heads)
        capturing=torch.cuda.is_current_stream_capturing()
        needs_check=not capturing and shape not in checked
        if needs_check:
            groups=min(16,triton.cdiv(mask.width,8))
            _gather_live[(groups,branches,heads)](k,v,mask.indices,mask.live,keys,values,mask.width,heads,k.stride(1),k.stride(2),dim,8,groups)
            refs=[keys.clone(),values.clone()]
        groups=min(4,triton.cdiv(mask.width,32))
        _gather_live[(groups,branches,heads)](k,v,mask.indices,mask.live,keys,values,mask.width,heads,k.stride(1),k.stride(2),dim,32,groups)
        if needs_check:
            differences=[int((a!=b).sum()) for a,b in zip(refs,(keys,values))]
            assert not any(differences), 'Actual KV gather values changed'
            checked.add(shape)
            evidence['live_checks'].append(dict(shape=list(shape),differences=differences))
            Path(destination).write_text(json.dumps(evidence,indent=2)+'\n')
        if capturing:
            assert shape in checked
            evidence['capture_calls']+=1
        out=varlen_attn(q[0].transpose(0,1),keys,values,mask.cu_q,mask.cu_k,
                       mask.block,mask.width,seqused_k=mask.live,enable_gqa=True,num_splits=1)
        return out.transpose(0,1).unsqueeze(0)
    LiveBranchMask.attend=attend
    def finish():
        assert evidence['capture_calls']>0 and evidence['live_checks']
        assert all(not any(c['differences']) for c in evidence['live_checks']+evidence['synthetic_checks'])
        evidence['completed']=True
        Path(destination).write_text(json.dumps(evidence,indent=2)+'\n')
        LiveBranchMask.attend=original
    return finish

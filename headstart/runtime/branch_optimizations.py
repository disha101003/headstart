"""Install the per-model branch projections, token reductions and bonus shortlist."""
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout
import json
import os
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from headstart.checkpoint_io import file_sha256
from headstart.runtime.sdpa_overlap.branch_attention import _attend
from headstart.eval.campaign import BONUS_VOCABULARY


@gluon.jit
def cluster_max(LOGITS, IDS, V:gl.constexpr, TILE:gl.constexpr):
    # One four-CTA cluster owns each token row. Reduce across CTAs only after
    # scanning their disjoint vocabulary columns.
    layout:gl.constexpr = BlockedLayout([8], [32], [4], [0], [[1],[2]])
    row = gl.program_id(0)
    lane = gl.arange(0, TILE, layout=gl.constexpr(layout))
    best = gl.full((TILE,), -1, gl.int32, layout=gl.constexpr(layout))
    winner = gl.full((TILE,), V, gl.int32, layout=gl.constexpr(layout))
    for chunk in range(gl.cdiv(V, TILE)):
        col = chunk*TILE + lane
        value = gl.load(LOGITS + row*V + col, col < V, 0.)
        bits = value.to(gl.int16, bitcast=True).to(gl.int32)
        score = gl.where(bits < 0, -32768-bits, bits) + 32769
        score = gl.where((bits & 32767) > 32640, 65537, score)
        score = gl.where(col < V, score, -1)
        winner = gl.where(score > best, col, winner)
        best = gl.maximum(score, best)
    # Smaller vocabulary IDs win ties, including equal NaNs and signed zeros.
    key = (best.to(gl.int64) << 32) + (V-winner)
    packed = gl.max(key, 0)
    gl.store(IDS + row, V-(packed & 0xffffffff))



@triton.jit
def row_max(LOGITS,IDS,V:tl.constexpr,T:tl.constexpr):
    row=tl.program_id(0)
    lane=tl.arange(0,T)
    best_score=tl.full((T,),-1,tl.int32)
    best_col=tl.full((T,),V,tl.int32)
    for start in range(tl.cdiv(V,T)):
        col=start*T+lane
        value=tl.load(LOGITS+row*V+col,col<V,0.)
        bits=value.to(tl.int16,bitcast=True).to(tl.int32)
        score=tl.where(bits<0,-32768-bits,bits)+32769
        score=tl.where((bits&32767)>32640,65537,score)
        score=tl.where(col<V,score,-1)
        best_col=tl.where(score>best_score,col,best_col)
        best_score=tl.maximum(best_score,score)
    peak=tl.max(best_score,0)
    tl.store(IDS+row,tl.min(tl.where(best_score==peak,best_col,V),0))


@triton.jit
def local_max(LOGITS,KEYS,V:tl.constexpr,N:tl.constexpr,T:tl.constexpr):
    tile=tl.program_id(0)
    row=tl.program_id(1)
    lane=tl.arange(0,T)
    col=tile*T+lane
    value=tl.load(LOGITS+row*V+col,col<V,0.)
    bits=value.to(tl.int16,bitcast=True).to(tl.int32)
    score=tl.where(bits<0,-32768-bits,bits)+32769
    score=tl.where((bits&32767)>32640,65537,score)
    key=tl.where(col<V,score*T+(T-1-lane),0)
    tl.store(KEYS+row*N+tile,tl.max(key,0))


@triton.jit
def finish_max(KEYS,IDS,N:tl.constexpr,T:tl.constexpr,K:tl.constexpr):
    row=tl.program_id(0)
    tile=tl.arange(0,K)
    key=tl.load(KEYS+row*N+tile,tile<N,0)
    first=tl.argmax(key//T,axis=0,tie_break_left=True)
    best=tl.load(KEYS+row*N+first)
    tl.store(IDS+row,first*T+(T-1-(best&(T-1))))


@triton.jit
def chunk_max(LOGITS,KEYS,V:tl.constexpr,N:tl.constexpr,CHUNK:tl.constexpr,TILE:tl.constexpr):
    """Scan a contiguous chunk per CTA and reduce once after all vector loads."""
    chunk=tl.program_id(0)
    row=tl.program_id(1)
    lane=tl.arange(0,TILE)
    best=tl.full((TILE,),0,tl.int32)
    for start in tl.static_range(CHUNK//TILE):
        offset=start*TILE+lane
        col=chunk*CHUNK+offset
        value=tl.load(LOGITS+row*V+col,col<V,0.)
        bits=value.to(tl.int16,bitcast=True).to(tl.int32)
        magnitude=bits&32767
        score=tl.where(bits<0,-magnitude,magnitude)+32769
        score=tl.where(magnitude>32640,65537,score)
        key=tl.where(col<V,score*CHUNK+(CHUNK-1-offset),0)
        best=tl.maximum(best,key)
    tl.store(KEYS+row*N+chunk,tl.max(best,0))


def install_gpu_shortlist(run):
    bonus = run.readout
    ranked = bonus.adapter.readout
    target_head = run.target.get_output_embeddings()
    assert ranked.head is target_head and target_head.bias is None
    fitted=os.environ.get('MIXED_BONUS_SHORTLIST')
    if fitted:
        state=json.loads(Path(fitted).read_text())
        assert state['pair']==os.environ['OVERLAP_MODEL_PAIR']
        selected=state['ids']
        assert len(selected)==state['columns'] and len(selected) in (4096,8192,16384)
    else:
        selected=json.loads(BONUS_VOCABULARY.read_text())
        assert len(selected)==16384
    assert len(selected)==len(set(selected)) and min(selected)>=0 and max(selected)<target_head.weight.size(0)
    ids=torch.tensor(selected,dtype=torch.long,device=run.device)
    packed = target_head.weight.detach().index_select(0, ids)
    audited = []
    captured = False

    class ShortHead(nn.Module):
        def forward(self, x):
            nonlocal captured
            scores = F.linear(x, packed)
            capturing = torch.cuda.is_current_stream_capturing()
            captured |= capturing
            if not capturing and len(audited)<4:
                reference = target_head(x).float().topk(ranked.count).indices
                chosen = ids[scores.float().topk(ranked.count).indices]
                audited.append(int(torch.isin(reference,chosen).sum()))
            return scores

    original = bonus.forward
    ranked.head = ShortHead()
    def nominate(hidden):
        return ids[original(hidden)]
    bonus.forward = nominate
    def audit():
        assert captured and audited and run.target.get_output_embeddings() is target_head
        return dict(bonus_vocab=len(ids),shortlist=len(ids),mixed_bonus_shortlist=bool(fitted),full_vocab=target_head.weight.size(0),captured=True,
                    warmup_nominees_retained=audited,nominees_per_call=ranked.count)
    run.pilot_head_audit = audit


# ============================================================================
# FP8 SwiGLU MLP for the candidate branches of the parallel drafter
# ============================================================================
# The MLP weights are stored in FP8 and applied with scaled matmuls, which halves
# the weight traffic of the drafter while it shares the GPU with the verifier.
# Only multi-branch inputs take this path; single-block inputs keep the BF16 MLP.
# Installed for 8b-dspark and by ``-fastbranches`` (4b-dspark, 8b-dflash,
# 14b-dflash, 14b-dspark).


# SwiGLU on rows laid out as [gate | up], clamped to the FP8 range. SCALE divides
# the activation before the clamp to avoid clipping; the caller multiplies it
# back through the scale of the following matmul.
@triton.jit
def _activate(P, OUT, WIDTH:tl.constexpr, TILE:tl.constexpr, SCALE:tl.constexpr=1):
    r = tl.program_id(0)
    col = tl.program_id(1)*TILE + tl.arange(0,TILE)
    ptr = P + r*2*WIDTH + col
    gate = tl.load(ptr,col<WIDTH,0).to(tl.float32)
    up = tl.load(ptr+WIDTH,col<WIDTH,0).to(tl.float32)
    value = tl.minimum(tl.maximum((gate*tl.sigmoid(gate)*up)/SCALE, -448.),448.)
    tl.store(OUT+r*WIDTH+col,value,col<WIDTH)


def pack(weight):
    """Quantize a weight matrix to FP8 with one scale for the whole matrix.

    Returns the transposed FP8 matrix and the scale that maps the largest
    magnitude to 448, the FP8 (E4M3) maximum.
    """
    scale = weight.abs().amax().float().reshape(1).clamp_min(1.e-12)/448
    packed = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    for begin in range(0,weight.shape[0],2048):
        w = weight[begin:begin+2048].float()
        packed[begin:begin+2048].copy_((w/scale).clamp(-448,448))
    return packed.T,scale


def install_fp8_branch_mlp(run):
    """Replace ``PackedDrafterMLP.forward`` with the FP8 path for inputs of more than one block.

    With ``-staticmlp`` all buffers are allocated once per (layer, row count)
    during warm-up, and the result must be bit-identical to the plain FP8
    reference. Each layer must also stay within 25% relative error of the BF16
    MLP on warm-up inputs. ``-lastscaledmlp`` (14b-dspark) divides the last
    layer's activation by 16 before the FP8 clamp and multiplies it back in the
    down projection. Install before graph capture.
    """
    from headstart.runtime.decoding.drafter_kernels import PackedDrafterMLP
    import os
    body=list(run.model.base.body)
    native_tail_keys=set()
    seen_native_tail=set()
    params = {}
    for layer in body:
        m = layer.mlp
        params[m.down_proj.weight.data_ptr()] = (
            pack(torch.cat([m.gate_proj.weight.detach(),m.up_proj.weight.detach()])),
            pack(m.down_proj.weight.detach()))
    static='-staticmlp' in os.environ.get('LM_VARIANT','')
    scratch={}
    byte_checks={}
    old = PackedDrafterMLP.forward
    unit = torch.ones(1,dtype=torch.float32,device=run.device)
    label=os.environ.get('LM_VARIANT','')
    activation_tile=512
    captured_row_counts=set()
    input_tile = 512
    norm_inputs={}
    captured_norms = set()
    if '-lastscaledmlp' in label:
        assert len(body)==5 and os.environ['OVERLAP_MODEL_PAIR']=='14b-dspark'
        scaled_keys={body[-1].mlp.down_proj.weight.data_ptr()}
    else:
        scaled_keys=set()
    assert not scaled_keys or static
    scaled_unit=unit*16 if scaled_keys else unit
    activation_checks={}
    captured,errors = set(),{}
    def forward(module,x):
        key = module.down_proj.weight.data_ptr()
        n = x.numel()//x.shape[-1]
        if key in native_tail_keys and n>run.Bk and torch.cuda.is_current_stream_capturing():
            seen_native_tail.add(key)
        if key not in params or n<=run.Bk:
            return old(module,x)
        (w1,s1),(w2,s2) = params[key]
        activation_scale=16 if key in scaled_keys else 1
        dequant=scaled_unit if key in scaled_keys else unit
        padded=triton.cdiv(n,16)*16
        def reference():
            data=F.pad(x.reshape(n,-1),(0,0,0,padded-n)).clamp(-448,448).to(torch.float8_e4m3fn)
            y=torch._scaled_mm(data,w1,scale_a=unit,scale_b=s1,out_dtype=torch.bfloat16)
            z=torch.empty((padded,module.width),device=x.device,dtype=torch.float8_e4m3fn)
            _activate[(padded,triton.cdiv(module.width,512))](y,z,module.width,512,activation_scale)
            result=torch._scaled_mm(z,w2,scale_a=dequant,scale_b=s2,out_dtype=torch.bfloat16)
            return result[:n].reshape_as(x)
        if static:
            width=x.size(-1)
            buffers=scratch.get((key,n))
            if buffers is None:
                assert not torch.cuda.is_current_stream_capturing(), 'Expected actual branch geometry in warmup'
                buffers=(x.new_empty((padded,width),dtype=w1.dtype),x.new_empty((padded,2*module.width)),
                         x.new_empty((padded,module.width),dtype=w1.dtype),x.new_empty((padded,width)))
                scratch[key,n]=buffers
            data,y,z,result=buffers
            kernel_rows=padded
            flat=x.reshape(n,width)
            if flat.dtype == torch.float8_e4m3fn:
                assert False
                assert padded==n
                data=flat
            else:
                assert flat.stride(-1)==1 and flat.dtype==torch.bfloat16
                _pad_fp8[(kernel_rows,triton.cdiv(width,input_tile))](flat,data,n,width,flat.stride(0),input_tile)
            torch.ops.aten._scaled_mm.out(data,w1,unit,s1,out_dtype=y.dtype,out=y)
            _activate[(kernel_rows,triton.cdiv(module.width,activation_tile))](y,z,module.width,activation_tile,activation_scale)
            torch.ops.aten._scaled_mm.out(z,w2,dequant,s2,out_dtype=result.dtype,out=result)
            out=result[:n].reshape_as(x)
            if not torch.cuda.is_current_stream_capturing() and (key,n) not in byte_checks:
                ref=reference()
                assert torch.equal(out.view(torch.int16),ref.view(torch.int16)), 'Static FP8 MLP changed BF16 output'
                byte_checks[key,n]=out.numel()
        else:
            out=reference()
        if torch.cuda.is_current_stream_capturing():
            captured.add(key)
        elif key not in errors:
            ref = old(module,x).float()
            errors[key] = ((out.float()-ref).norm()/ref.norm().clamp_min(1.e-8)).item()
            if activation_scale!=1:
                gate,up=y[:n].float().chunk(2,dim=-1)
                raw=F.silu(gate)*up
                original_z=torch.empty_like(z)
                _activate[(padded,triton.cdiv(module.width,512))](y,original_z,module.width,512)
                original=torch._scaled_mm(original_z,w2,scale_a=unit,scale_b=s2,out_dtype=torch.bfloat16)
                original_error=float((original[:n].reshape_as(x).float()-ref).norm()/ref.norm().clamp_min(1.e-8))
                layer_index=next(i for i,layer in enumerate(body) if layer.mlp.down_proj.weight.data_ptr()==key)
                activation_checks[layer_index]=dict(input_peak=float(x.abs().amax()),activation_peak=float(raw.abs().amax()),
                    clipped_before=int((raw.abs()>448).sum()),clipped_after=int((raw.abs()>448*activation_scale).sum()),
                    relative_error_before=original_error,relative_error_after=errors[key])
                print('Scaled activation warmup',layer_index,activation_checks[layer_index],flush=True)
            if errors[key]>=0.25 and os.environ.get('OVERLAP_MODEL_PAIR')=='14b-dspark':
                # Diagnostics for a precision check that is about to fail: measure
                # the error of each FP8 stage separately on the same input.
                from headstart.runtime.decoding.drafter_kernels import _packed_swiglu
                packed=F.linear(x,module.weight)
                exact=x.new_empty((n,module.width))
                _packed_swiglu[(n,triton.cdiv(module.width,512))](packed,exact,module.width,512,enable_fp_fusion=False)
                flat=F.pad(x.reshape(n,-1),(0,0,0,padded-n)).float()
                data=flat.clamp(-448,448).to(w1.dtype)
                gate,up=torch._scaled_mm(data,w1,scale_a=unit,scale_b=s1,out_dtype=torch.bfloat16)[:n].float().chunk(2,-1)
                from_fp8=F.silu(gate)*up
                def relative(value):
                    return float((value.reshape_as(ref).float()-ref).norm()/ref.norm().clamp_min(1.e-8))
                def down_only(scale):
                    activation=F.pad(exact.float(),(0,0,0,padded-n)).div(scale).clamp(-448,448).to(w2.dtype)
                    return torch._scaled_mm(activation,w2,scale_a=unit*scale,scale_b=s2,out_dtype=torch.bfloat16)[:n]
                index=next(i for i,layer in enumerate(body) if layer.mlp.down_proj.weight.data_ptr()==key)
                print('14B DSpark failed MLP warmup',dict(layer=index,total_error=errors[key],
                    input_peak=float(x.abs().amax()),input_clipped=int((flat.abs()>448).sum()),
                    activation_peak=float(exact.abs().amax()),activation_clipped=int((exact.abs()>448).sum()),
                    bf16_reference_error=relative(module.down_proj(exact.to(x.dtype))),
                    fp8_gate_up_only=relative(module.down_proj(from_fp8.to(x.dtype))),
                    fp8_down_only=relative(down_only(1)),fp8_scaled_down_only=relative(down_only(16))),flush=True)
            assert errors[key] < 0.25, errors[key]
        return out
    PackedDrafterMLP.forward = forward
    def audit():
        assert set(params)==captured==set(errors)
        assert native_tail_keys==seen_native_tail
        if static:assert byte_checks.keys()==scratch.keys() and {key for key,n in byte_checks}==captured
        assert len(activation_checks)==len(scaled_keys)
        return dict(live_mlp_row_counts=sorted({(n,padded) for _,n,padded in captured_row_counts}),norm_padded_rows=sorted(set(buf.size(0)-n for (_,n),buf in norm_inputs.items())),norm_pack_captures=len(captured_norms),input_tile=input_tile,activation_tile=activation_tile,activation_scale=16 if scaled_keys else 1,activation_checks=activation_checks,native_tail_mlps=len(seen_native_tail),static_mlp=static,matched_bf16_values=sum(byte_checks.values()),branch_mlp_fp8=True,layers=len(captured),relative_errors=list(errors.values()),
                    drafter_sms=run.green_split.body_sms)
    run.pilot_head_audit = audit


# ============================================================================
# FP8 vocabulary projection for the pretrained drafter's LM head on the candidate branches
# ============================================================================
# The LM head weight is stored once in FP8 and applied with a scaled matmul,
# which halves the weight traffic of the largest matrix the drafter reads.
# Installed with ``-observedtail2`` (4b-dspark, 8b-dflash, 14b-dflash,
# 14b-dspark) and by ``-nativepackedfp8`` (8b-dspark).


# Clamp BF16 rows to the FP8 range (+-448) and store them as FP8. Rows past
# ROWS are written as zeros, which pads the matrix to the matmul's row alignment.
# Also used by the FP8 branch MLP above.
@triton.jit
def _pad_fp8(X, Y, ROWS:tl.constexpr, WIDTH:tl.constexpr, STRIDE:tl.constexpr, BLOCK:tl.constexpr):
    row=tl.program_id(0)
    cols=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(X+row*STRIDE+cols,(row<ROWS)&(cols<WIDTH),0.).to(tl.float32)
    tl.store(Y+row*WIDTH+cols,tl.minimum(tl.maximum(x,-448.),448.),cols<WIDTH)


def install_packed_head(run):
    """Replace the pretrained drafter's ``compute_logits`` with an FP8 scaled matmul for branch-shaped input.

    Other inputs use the original head. Warm-up requires the logits to be within
    10% relative error of the BF16 head. With ``PAIR_DEADLINE24=1`` and
    ``BODY_OVERLAP_EVENTS=1`` two timing events around the projection are exposed
    as ``run.vocabulary_events``. Install before graph capture.
    """
    native=run.model.base.native
    original=native.compute_logits
    weight=native.lm_head.weight.detach()
    branches=run.budget+run.bonus_count
    rows=run.Bk-1
    count=branches*rows
    vocab,width=weight.shape
    assert native.lm_head.bias is None
    matrix,scale=pack(weight)
    unit=torch.ones_like(scale)
    padded=triton.cdiv(count,16)*16
    activation=torch.empty((padded,width),device=weight.device,dtype=matrix.dtype)
    output=weight.new_empty((padded,vocab))
    events=None
    if os.environ.get('PAIR_DEADLINE24')=='1' and os.environ.get('BODY_OVERLAP_EVENTS')=='1':
        events=tuple(torch.cuda.Event(enable_timing=True,external=True) for _ in range(2))
        run.vocabulary_events=events
    checked_inputs = captures = 0

    errors=[]
    captured=False
    def score(hidden,*args,**kwargs):
        nonlocal captured, captures
        if not run.armed or hidden.shape!=(branches,rows,width):
            return original(hidden,*args,**kwargs)
        assert hidden.is_contiguous() and not args and not kwargs
        if events:events[0].record()
        _pad_fp8[(padded,triton.cdiv(width,512))](hidden,activation,count,width,width,512)
        torch.ops.aten._scaled_mm.out(activation,matrix,unit,scale,out_dtype=weight.dtype,out=output)
        if events:events[1].record()
        logits=output[:count].view(branches,rows,vocab)
        if torch.cuda.is_current_stream_capturing():
            captured=True
        elif len(errors)<2:
            reference=original(hidden)
            error=float((logits.float()-reference.float()).norm()/reference.float().norm().clamp_min(1.e-8))
            assert error<.10
            errors.append(error)
        return logits
    native.compute_logits=score
    previous=run.pilot_head_audit
    def audit():
        assert captured and errors
        return dict(previous(),packed_vocabulary=dict(branches=branches,rows=rows,columns=vocab,
                                                       warmup_relative_errors=errors,norm_pack_checks=checked_inputs,norm_pack_captures=captures))
    run.pilot_head_audit=audit


# ============================================================================
# FP8 attention projections and MLPs for the candidate branches
# ============================================================================
# The QKV, output-projection and MLP weights of every drafter layer are stored
# in FP8 and applied with scaled matmuls to the rows of all branches at once,
# lowering the weight traffic of the drafter on its 64-SM green context. Used by
# 4b-dflash-b16.


def install_packed_projections(run,mlp=False,streaming=False):
    """Patch each drafter layer's QKV projection, output projection, post-attention norm and MLP.

    The norm writes its output directly in FP8 for the MLP. Inputs that do not
    have the full branch row count use the original modules. During warm-up each
    projection and MLP is compared with its BF16 original (relative error below
    20%). Install before graph capture.
    """
    from headstart.runtime.decoding import fused_draft_dispatch as dispatch
    from headstart.runtime.decoding.drafter_kernels import PackedDrafterMLP
    previous=run.pilot_head_audit
    rows=(run.budget+run.bonus_count)*run.Bk
    assert rows%16==0 and run.green_split.body_sms==64
    unit=torch.ones(1,device=run.device,dtype=torch.float32)
    activation_tile = 512
    packed_output_layers=set()
    first_checks = []
    checked_activations=set()
    captured=set()
    errors={}
    def mm(x,packed):
        w,s=packed
        return torch._scaled_mm(x,w,scale_a=unit,scale_b=s,out_dtype=torch.bfloat16)
    def check(name,x,y):
        if torch.cuda.is_current_stream_capturing():
            captured.add(name)
        elif name not in errors:
            error=float((x.float()-y.float()).norm()/y.float().norm().clamp_min(1.e-8))
            assert error<0.2,(name,error)
            errors[name]=error
    def attention(attn,i):
        proj=attn.packed_span_qkv
        params=pack(proj.weight.detach())
        output=pack(attn.o_proj.weight.detach())
        native=proj.into_cache
        op=attn.o_proj.forward
        def qkv(h,cos,sin,a,scratch,start):
            if h.shape[1]!=rows:
                return native(h,cos,sin,a,scratch,start)
            flat=h.reshape(rows,-1)
            y=mm(flat.to(torch.float8_e4m3fn),params)[None]
            key=f'qkv{i}'
            if torch.cuda.is_current_stream_capturing():captured.add(key)
            elif key not in errors:check(key,y,F.linear(h,proj.weight))
            nq,nk,d=a.num_heads,a.num_kv_heads,a.head_dim
            k,v=scratch
            assert k.stride()==v.stride() and d==128 and start+rows<=k.shape[2]
            q=y.new_empty((1,rows,nq,d))
            dispatch._rotary_to_cache[(rows,nq+nk)](y,q,k,v,a.q_norm.weight,a.k_norm.weight,
                cos,sin,nq,nk,d,cos.stride(1),sin.stride(1),k.stride(1),start,
                a.q_norm.variance_epsilon,enable_fp_fusion=False)
            return q.transpose(1,2),k[:,:,:start+rows],v[:,:,:start+rows]
        def out(h):
            if h.numel()//h.shape[-1]!=rows:return op(h)
            x=h.reshape(rows,-1).to(torch.float8_e4m3fn)
            y=mm(x,output)[None]
            key=f'out{i}'
            if torch.cuda.is_current_stream_capturing():captured.add(key)
            elif key not in errors:check(key,y,op(h))
            return y
        proj.into_cache=qkv
        attn.o_proj.forward=out
    layers=run.model.base.body
    for i,layer in enumerate(layers):attention(layer.self_attn,i)
    norms={id(l.post_attention_layernorm) for l in layers}
    params={}
    for i,l in enumerate(layers):
        m=l.mlp
        params[m.down_proj.weight.data_ptr()]=(i,pack(torch.cat([m.gate_proj.weight.detach(),m.up_proj.weight.detach()])),pack(m.down_proj.weight.detach()))
        l.fused_residual_norm=True
    old_norm=dispatch.drafter_residual_norm
    def norm(h,delta,mod):
        if id(mod) not in norms or h.shape[1]!=rows:return old_norm(h,delta,mod)
        h,delta=h.contiguous(),delta.contiguous()
        residual=torch.empty_like(h)
        x=torch.empty_like(h,dtype=torch.float8_e4m3fn)
        d=h.shape[-1]
        dispatch._residual_norm[(rows,)](h,delta,mod.weight,residual,x,d,mod.variance_epsilon,
                                         triton.next_power_of_2(d),enable_fp_fusion=False)
        return residual,x
    dispatch.drafter_residual_norm=norm
    old_mlp=PackedDrafterMLP.forward
    def forward(mod,h):
        if h.dtype!=torch.float8_e4m3fn:return old_mlp(mod,h)
        i,w1,w2=params[mod.down_proj.weight.data_ptr()]
        x=h.reshape(rows,-1)
        z=x.new_empty((rows,mod.width))
        y=mm(x,w1)
        _activate[(rows,triton.cdiv(mod.width,activation_tile))](y,z,mod.width,activation_tile)
        r=mm(z,w2).reshape(h.shape)
        name=f'mlp{i}'
        if torch.cuda.is_current_stream_capturing():captured.add(name)
        elif name not in errors:check(name,r,old_mlp(mod,h.bfloat16()))
        return r
    PackedDrafterMLP.forward=forward
    def audit():
        count=len(layers)*(3)
        assert len(captured)==count and captured==set(errors),(captured,errors)
        return dict(previous(),packed_attention_output_layers=len(packed_output_layers),first_qkv_matched=sum(first_checks),first_qkv_rows=rows,compact_activation_tile=activation_tile,compact_activation_checks=len(checked_activations),parallel_projection_errors=errors,parallel_mlp_fp8=True,streamed_swiglu=False)
    run.pilot_head_audit=audit


# ============================================================================
# Branch attention that loads each key/value tile once per group of query heads
# ============================================================================
# With grouped-query attention several query heads share one KV head. The kernel
# processes all query heads of a KV head together, so every K/V tile is read once
# instead of once per query head, and writes its output in the (row, head) order
# the output projection consumes. Installed by ``-groupedkv`` (8b-dflash,
# 8b-dspark).


def install_grouped_kv_attention(run,parts=1,kv_tile=64):
    """Replace ``CompactLiveBranchMask.attend`` for masks that cover all branches; return the audit callable.

    ``kv_tile`` is the number of context rows per tile. ``parts`` must be 1:
    this installer does not merge partial results. ``-kvl2-`` in ``LM_VARIANT``
    loads K/V with the ``.cg`` cache modifier. Warm-up compares the result with
    the original attention (tolerance 0.025). Install before graph capture.
    """
    from headstart.runtime.preparation.live_kv import CompactLiveBranchMask
    import os
    cache_local='-kvl2-' in os.environ.get('LM_VARIANT','')
    captured_addresses=set()
    branch_group=0
    old=CompactLiveBranchMask.attend
    branches=run.budget+run.bonus_count
    assert parts in (1,2) and kv_tile in (64,128)
    checks=[]
    captured=False
    compact_captures=0
    run_checks=0
    attention_run_checks=0
    pack_checks=0
    tile_checks = []
    tile_captures = 0
    prefix_checks=prefix_captures=0
    precomputed_tiles=[]
    def attend(mask,q,k,v,*,save_prefix=False):
        nonlocal captured,attention_run_checks,prefix_checks,prefix_captures
        nonlocal tile_captures,pack_checks
        if mask.live.numel()!=branches:
            return old(mask,q,k,v)
        b,heads,rows,d=q.shape
        kv=k.shape[1]
        assert b==1 and rows==branches*mask.block and heads%kv==0 and d==128
        assert q.stride(-1)==k.stride(-1)==1 and k.stride()==v.stride()
        if mask.indices.dtype == torch.int32:
            assert k.numel() and sum((n-1)*s for n,s in zip(k.shape,k.stride())) < 2**31
        group=heads//kv
        m=max(16,min(64,triton.next_power_of_2(mask.block*group)))
        out=q.new_empty((1,rows,heads,d),dtype=q.dtype)
        partial=out
        lse=out
        state=None
        if save_prefix:
            assert False
            if not torch.cuda.is_current_stream_capturing() and len(precomputed_tiles)<3:
                committed=(mask.live-mask.block-run.Bk).clamp_min(0)//kv_tile
                past=torch.arange(mask.width,device=q.device)[None,:] < (kv_tile*committed[:,None])
                assert bool(torch.all(mask.indices[past]<run.program.draft.capacity))
                precomputed_tiles.append(committed.tolist())
            stats=q.new_empty((2,rows,heads),dtype=torch.float32)
            state=(q,k,v,q.new_empty((rows,heads,d),dtype=torch.float32),stats[0],stats[1])
            mask._grouped_prefix=state
        if state is not None:
            assert all(t is u for t,u in zip(state[:3],(q,k,v)))
        grid=(branches,kv)
        _attend[(*grid,triton.cdiv(mask.block*group,m)*parts)](
            q,k,v,mask.indices,mask.live,partial,lse,mask.width,mask.block,group,
            q.stride(1),q.stride(2),k.stride(1),k.stride(2),heads,d,m,kv_tile,parts,rows,cache_local,branch_group,getattr(mask,"runs",None),hasattr(mask,"runs"),
            1 if save_prefix else 2 if state is not None else 0,
            *(state[3:] if state is not None else (None,None,None)),run.Bk,PACK_OUTPUT=False,ADDRESS32=False,PROJECTION_TABLE=None,num_warps=4)
        if save_prefix:return
        if state is not None:
            del mask._grouped_prefix
            if torch.cuda.is_current_stream_capturing():
                assert prefix_checks
                prefix_captures+=1
            elif prefix_checks<3:
                ref=torch.empty_like(out)
                _attend[(*grid,triton.cdiv(mask.block*group,m))](
                    q,k,v,mask.indices,mask.live,ref,ref,mask.width,mask.block,group,
                    q.stride(1),q.stride(2),k.stride(1),k.stride(2),heads,d,m,kv_tile,1,rows,
                    cache_local,branch_group,num_warps=4)
                assert torch.equal(ref.view(torch.int16),out.view(torch.int16))
                prefix_checks+=1
        result=out.transpose(1,2)
        captured |= torch.cuda.is_current_stream_capturing()
        if not torch.cuda.is_current_stream_capturing() and len(checks)<2:
            ref=old(mask,q,k,v)
            torch.testing.assert_close(result,ref,rtol=0.025,atol=0.025)
            assert result.transpose(1,2).reshape(1,rows,-1).data_ptr()==out.data_ptr()
            checks.append(dict(group=group,query_tile=m,max_error=float((result.float()-ref.float()).abs().max())))
        return result
    CompactLiveBranchMask.attend=attend
    def audit():
        assert captured and checks
        return dict(short_address_layers=len(captured_addresses),attention_pack_checks=pack_checks,shared_tile_checks=tile_checks,shared_tile_captures=tile_captures,warmup_prefix_tiles=precomputed_tiles,prefix_checks=prefix_checks,prefix_captures=prefix_captures,mask_run_checks=run_checks,mask_run_attention_checks=attention_run_checks,compact_index_bits=64,compact_mask_captures=compact_captures,launch_branch_group=branch_group,kv_l2_reads=cache_local,grouped_attention=True,kv_partitions=parts,kv_tile=kv_tile,output_token_major=True,checks=checks)
    return audit


# ============================================================================
# Nominate bonus tokens by scoring a vocabulary shortlist from a verifier tap
# ============================================================================
# The bonus token is the extra token the verifier emits after accepting a whole
# block. Its candidates are the top-scoring tokens of a fixed shortlist, scored
# from the hidden state at the routing-probe tap with one matrix product. The
# readout's norm weight and low-rank adapter are folded into the shortlist rows
# ahead of time. Installed by ``-pairbonus16k`` (4b-dspark, 8b-dflash, 8b-dspark,
# 14b-dflash, 14b-dspark) and, for the two Qwen3-4B DFlash pairs, by their
# readout installers in the last two sections.


# Write the tokens of the COUNT highest scores, taking one maximum at a time;
# ties go to the lower shortlist index.
@triton.jit
def _four(LOGITS,IDS,OUT,N:tl.constexpr,COUNT:tl.constexpr=4):
    col = tl.arange(0,N)
    score = tl.load(LOGITS+col).to(tl.float32)
    for i in tl.static_range(COUNT):
        idx = tl.argmax(score,axis=0,tie_break_left=True)
        tl.store(OUT+i,tl.load(IDS+idx))
        score = tl.where(col==idx,-float('inf'),score)


# Shortlist scores as plain dot products, R shortlist rows per program (the
# ``-streambonus-`` scoring path).
@triton.jit
def _stream_scores(H,W,S,D:tl.constexpr,K:tl.constexpr,R:tl.constexpr):
    # Each row of W is read once per nomination, so mark it evict-first to keep
    # the verifier's repeatedly used data in cache.
    rows=tl.program_id(0)*R+tl.arange(0,R)
    cols=tl.arange(0,K)
    hidden=tl.load(H+cols,cols<D,0.).to(tl.float32)
    weights=tl.load(W+rows[:,None]*D+cols[None,:],cols[None,:]<D,0.,
                    eviction_policy="evict_first").to(tl.float32)
    scores=tl.sum(weights*hidden[None,:],axis=1)
    tl.store(S+rows,scores)


def folded_weights(adapter,head,ids):
    """Shortlist rows of the LM head with the readout norm weight and low-rank adapter folded in.

    The RMS factor of the norm is omitted: it is one positive scale per hidden
    state and does not change which tokens score highest.
    """
    ranked = adapter.readout
    assert ranked.head is head and ranked.count in (1,2,4,8)
    assert all(m.bias is None for m in (head,adapter.up,adapter.down))
    scaled = head.weight.index_select(0,ids).float()*ranked.norm.weight.float()
    return (scaled+(scaled @ adapter.up.weight.float()) @ adapter.down.weight.float()).bfloat16()


def install_bonus_shortlist(run,columns=4096,fp8=False):
    """Replace ``run.readout.forward`` with shortlist scoring followed by a top-k.

    ``columns`` is the shortlist length taken from ``bonus_vocabulary.json``;
    ``MIXED_BONUS_SHORTLIST`` substitutes a shortlist fitted for the pair by
    ``headstart.models.branch_selector.fit``. ``fp8`` scores with an FP8 matmul.
    In ``LM_VARIANT``, ``-bonusquarterbank-`` (4b-dspark) keeps the first quarter
    of the shortlist and ``-streambonus-`` (4b-dflash-b16) scores with the
    streaming kernel, checked against ``F.linear`` during warm-up.
    ``BONUS_COVERAGE_TOP12=1`` also writes the 12 best tokens to
    ``run.bonus_coverage_ids``. Warm-up records how many nominated tokens agree
    with the unfolded readout and with the full vocabulary. Install before graph
    capture.
    """
    adapter = run.readout.adapter
    head = run.target.get_output_embeddings()
    prior=BONUS_VOCABULARY
    shortlist=json.loads(prior.read_text())[:columns]
    fitted=os.environ.get('MIXED_BONUS_SHORTLIST')
    if fitted:
        state=json.loads(Path(fitted).read_text())
        assert columns==state['original_columns']==16384 and state['pair']==os.environ['OVERLAP_MODEL_PAIR']
        assert file_sha256(prior)==state['prior_sha256']
        shortlist=state['ids']
        columns=state['columns']
        assert len(set(shortlist))==len(shortlist)==columns and columns in (4096,8192,16384)
    label=os.environ.get('LM_VARIANT','')
    shortlist_divisor=4 if '-bonusquarterbank-' in label else 1
    if shortlist_divisor>1:
        assert len(shortlist)==columns and columns%shortlist_divisor==0
        columns//=shortlist_divisor
        shortlist=shortlist[:columns]
    ids=torch.tensor(shortlist,device=run.device,dtype=torch.long)
    weight=folded_weights(adapter,head,ids)
    count=adapter.readout.count
    streaming='-streambonus-' in os.environ.get('LM_VARIANT','')
    if streaming:
        assert weight.is_contiguous() and columns%8==0
        width=weight.shape[1]
        score_buffer=weight.new_empty((1,columns))
    rank_warps=8
    checks = []
    captured = False
    coverage_ids = None
    if os.environ.get('BONUS_COVERAGE_TOP12') == '1':
        coverage_ids = ids.new_empty((1,12))
        run.bonus_coverage_ids = coverage_ids
    def nominate(hidden):
        nonlocal captured
        if streaming:
            assert hidden.numel()==width and hidden.is_contiguous()
            _stream_scores[(columns//8,)](hidden,weight,score_buffer,width,triton.next_power_of_2(width),8,num_warps=8)
            scores=score_buffer
            if not torch.cuda.is_current_stream_capturing() and len(checks)<3:
                reference=F.linear(hidden,weight).reshape_as(scores).float()
                error=(scores.float()-reference).norm()/reference.norm().clamp_min(1.e-9)
                assert float(error)<0.005
        else:
            x=hidden
            scores=F.linear(x,weight)
        out=ids.new_empty((1,count))
        _four[(1,)](scores,ids,out,ids.numel(),count,num_warps=rank_warps)
        if coverage_ids is not None:
            _four[(1,)](scores,ids,coverage_ids,ids.numel(),12,num_warps=rank_warps)
        capturing = torch.cuda.is_current_stream_capturing()
        captured |= capturing
        if not capturing and len(checks)<3:
            x = adapter.readout.norm(hidden+adapter.up(adapter.down(hidden)))
            full = head(x)
            ref = ids[full.index_select(-1,ids).float().topk(count).indices]
            checks.append(dict(unfolded=int(torch.isin(ref,out).sum()),
                               full_vocab=int(torch.isin(full.float().topk(count).indices,out).sum())))
        return out
    run.readout.forward=nominate
    def audit():
        assert captured and checks
        return dict(aligned_stream=False,packed_stream=False,weight_elements=weight.numel(),
                    escape_elements=0,matched_stream_scores=0,rank_warps=rank_warps,exact_topk=False,shortlist_divisor=shortlist_divisor,streaming_bonus=streaming,precomputed_bonus_weights=True,top4=checks,packed_bonus_topk=False,shortlist=ids.numel(),mixed_bonus_shortlist=bool(fitted),weight_bytes=weight.nbytes,fp8=False,tap=run.model.base.config.probe_layer,captured=True)
    run.pilot_head_audit=audit


# ============================================================================
# FP8 vocabulary readout of the candidate branches for 4b-dflash-b16
# ============================================================================
# All branches are normalized into one padded FP8 matrix, projected onto the
# whole vocabulary and reduced to argmax tokens while the verifier runs. When a
# branch is reused its logits and token ids are copied, so no vocabulary work
# remains after the verifier finishes.


# Per-tile argmax over the vocabulary: for each row and tile, the best key and
# the first index that attains it. Launched by `full_readout` in the last
# section when its token tile is not 1024.
@triton.jit
def _local_argmax(LOGITS,KEYS,IDS,V:tl.constexpr,N:tl.constexpr,T:tl.constexpr):
    tile=tl.program_id(0)
    row=tl.program_id(1)
    idx=tile*T+tl.arange(0,T)
    value=tl.load(LOGITS+row*V+idx,idx<V,0.)
    bits=value.to(tl.int16,bitcast=True).to(tl.int32)
    # Integer key with the order of the BF16 values: -0 equals +0, and NaN ranks
    # above everything so the first NaN wins, as in torch.argmax.
    key=tl.where(bits<0,-32768-bits,bits)
    key=tl.where((bits&32767)>32640,32768,key)
    key=tl.where(idx<V,key,-32769)
    best=tl.max(key,0)
    winner=tl.min(tl.where(key==best,idx,V),0)
    tl.store(KEYS+row*N+tile,best)
    tl.store(IDS+row*N+tile,winner)


# Combine the per-tile winners of `_local_argmax`; ties go to the lower tile.
@triton.jit
def _merge_argmax(KEYS,IDS,OUT,N:tl.constexpr,T:tl.constexpr):
    row=tl.program_id(0)
    idx=tl.arange(0,T)
    key=tl.load(KEYS+row*N+idx,idx<N,-32769)
    tile=tl.argmax(key,axis=0,tie_break_left=True)
    tl.store(OUT+row,tl.load(IDS+row*N+tile))


# RMSNorm of every branch row into a contiguous matrix stored in the matmul's
# input type; rows past the live ones are zero padding. The value is rounded to
# BF16 after the normalization and again after the weight, the same order as the
# PyTorch RMSNorm.
@triton.jit
def _normalize(H,W,X,ROWS:tl.constexpr,BRANCHES:tl.constexpr,D:tl.constexpr,
               BS:tl.constexpr,RS:tl.constexpr,EPS:tl.constexpr,T:tl.constexpr):
    i=tl.program_id(0)
    j=tl.arange(0,T)
    if i<ROWS*BRANCHES:
        offset=(i//ROWS)*BS+(i%ROWS)*RS
        h=tl.load(H+offset+j,j<D,0).to(tl.float32)
        x=(h*tl.rsqrt(tl.sum(h*h,0)/D+EPS)).to(tl.bfloat16).to(tl.float32)
        x=(x*tl.load(W+j,j<D,0).to(tl.float32)).to(tl.bfloat16)
        tl.store(X+i*D+j,x,j<D)
    else:
        tl.store(X+i*D+j,0.,j<D)


# Copy the selected branch's normalized rows, zero-padding to the row alignment.
@triton.jit
def _select_input(X,WHICH,Y,R:tl.constexpr,D:tl.constexpr,T:tl.constexpr):
    row=tl.program_id(0)
    j=tl.arange(0,T)
    if row<R:
        base=tl.load(WHICH)*R*D+row*D
        tl.store(Y+row*D+j,tl.load(X+base+j,j<D,0),j<D)
    else:
        tl.store(Y+row*D+j,0.,j<D)


# Copy the first S columns of the selected branch's early logits into the
# next-step logits. Unless DIRECT is set, also copy columns S..V from TAIL.
# `install_projection` uses S = V with DIRECT set.
@triton.jit
def _commit_logits(PREFIX,TAIL,WHICH,DST,R:tl.constexpr,V:tl.constexpr,S:tl.constexpr,
                   DIRECT:tl.constexpr,T:tl.constexpr):
    row=tl.program_id(0)
    j=tl.program_id(1)*T+tl.arange(0,T)
    base=(tl.load(WHICH)*R+row)*S
    x=tl.load(PREFIX+base+j,j<S,0)
    if DIRECT:
        tl.store(DST+row*V+j,x,j<S)
    else:
        y=tl.load(TAIL+row*(V-S)+j-S,(j>=S)&(j<V),0)
        tl.store(DST+row*V+j,tl.where(j<S,x,y),j<V)


def install_vocabulary_readout(run,placement,early_quarters=2,fp8=True,head_layer=0,fit_hit=False):
    """Install the engine's branch attention, the 16384-token bonus shortlist and the FP8 vocabulary readout.

    Install before graph capture.
    """
    from headstart.runtime.sdpa_overlap.branch_attention import install as attention
    attention(run)
    attention_audit=run.pilot_head_audit
    install_bonus_shortlist(run,columns=16384,fp8=False)
    bonus_audit=run.pilot_head_audit
    install_projection(run,placement,early_quarters,True,head_layer,False,attention_audit,bonus_audit)


def install_projection(run,placement,early_quarters,fp8,head_layer,fit_hit,attention_audit,bonus_audit,
                       generalized=False):
    """Replace the drafter readout with an FP8 projection of all branches onto the whole vocabulary.

    The argmax tokens of all branches are taken right after the projection, and
    ``run._select_next`` copies the reused branch's logits and token ids. Warm-up
    forces a selection of the last branch and requires it to be within 12%
    relative error of the BF16 readout. ``attention_audit`` and ``bonus_audit``
    are included in the audit this sets. Install before graph capture.
    """
    base=run.model.base
    head=run.target.get_output_embeddings()
    assert base._lm_head is head
    norm=base.norm
    assert head.bias is None
    assert not run.program.draft.return_hidden and run.green_split.body_sms==64
    rows=run.Bk-1
    branches=run.budget+run.bonus_count
    all_rows=branches*rows
    weight=head.weight.detach()
    fit_metadata=None
    vocab,width=weight.shape
    assert early_quarters in (1,2,3,4)
    split=vocab
    matrix,scale=pack(weight)
    one=torch.ones_like(scale)
    def multiply(inp,w,out):
        return torch.ops.aten._scaled_mm.out(inp,w,one,scale,out_dtype=weight.dtype,out=out)
        return torch.mm(inp,w,out=out)
    first,last=matrix[:,:split],matrix[:,split:]
    nrows=triton.cdiv(all_rows,16)*16
    padded=triton.cdiv(rows,16)*16
    x=torch.empty((nrows,width),device=run.device,dtype=matrix.dtype)
    chosen=x.new_zeros((padded,width))
    # Selecting a branch copies its FP8 rows as raw bytes, so the copy is exact
    # and the zero padding stays zero.
    copy_dtype=torch.uint8
    x_bits=x.view(copy_dtype)
    chosen_bits=chosen.view(copy_dtype)
    prefix=weight.new_empty((nrows,split))
    early_ids=None
    early_ids=torch.empty(all_rows,device=weight.device,dtype=torch.long)
    cached_ids=run.next_logits.argmax(dim=-1)
    store_native_logits=run._store_next_logits
    def store_with_ids(logits):
        store_native_logits(logits)
        torch.argmax(run.next_logits,dim=-1,out=cached_ids)
    run._store_next_logits=store_with_ids
    run._proposal_tokens=lambda:cached_ids
    original_state=run._state
    run._state=lambda:[*original_state(),cached_ids]
    backing=weight.new_empty((padded,vocab))
    original=run.next_logits
    backing[:rows].copy_(original[0])
    run.next_logits=backing[:rows][None]
    dest=backing[:,split:]
    # If columns were left for the selected branch (split < vocab), this would
    # test before graph capture whether the matmul can write straight into the
    # strided tail columns of the logits buffer. Here split == vocab, so the test
    # is skipped and `direct` stays True.
    chosen.fill_(0.25)
    backing.fill_(137)
    expected=weight.new_empty((padded,vocab-split))
    direct=True
    if split<vocab:
        multiply(chosen,last,expected)
        try:
            multiply(chosen,last,dest)
            direct=bool((backing[:,:split]==137).all()) and torch.equal(dest,expected)
        except RuntimeError as exc:
            if 'out of memory' in str(exc).lower():raise
            direct=False
    backing[:rows].copy_(original[0])
    tail=dest if direct else torch.empty_like(expected)
    old=base.readout
    state={}
    checks=[]
    captured=set()
    def project_selected(which,output,part):
        if split<vocab:
            _select_input[(padded,)](x_bits,which,chosen_bits,rows,width,triton.next_power_of_2(width))
            multiply(chosen,last,part)
        _commit_logits[(rows,triton.cdiv(split if direct else vocab,512))](
            prefix,part if split<vocab else prefix,which,output,rows,vocab,split,direct,512)

    def check_selected(h,which,output,source):
        if split==vocab:
            _select_input[(padded,)](x_bits,which,chosen_bits,rows,width,triton.next_power_of_2(width))
        selected=h.index_select(1,which).view(1,rows,width)
        reference=(old(selected))[0]
        full=multiply(chosen,matrix,torch.empty_like(backing))[:rows]
        actual=output[:rows]
        torch.testing.assert_close(actual,full,atol=0.125,rtol=0.01)
        error=float((actual.float()-reference.float()).norm()/reference.float().norm().clamp_min(1.e-8))
        assert error<(0.12),error
        checks.append(dict(source=source,relative_error=error,
                           top1=int((reference.argmax(-1)==actual.argmax(-1)).sum())))

    pending=False
    head_events=None
    if early_ids is not None and (os.environ.get('PROFILE_FULL_PROJECTION')=='1' or os.environ.get('PAIR_DEADLINE24')=='1') and os.environ.get('BODY_OVERLAP_EVENTS')=='1':
        head_events=tuple(torch.cuda.Event(enable_timing=True,external=True) for _ in range(3))
        run.full_projection_events=head_events
    def project_prefix():
        if head_events:head_events[0].record()
        multiply(x,first,prefix)
        if head_events:head_events[1].record()
        if early_ids is not None:
            torch.argmax(prefix[:all_rows],dim=-1,out=early_ids)
            if head_events:head_events[2].record()
        h=state['hidden']
        if torch.cuda.is_current_stream_capturing():captured.add('prefix')
        elif not checks:
            # Warm-up may never reuse a branch, so exercise the selection path
            # once on the last branch, writing into scratch storage.
            trial=backing.new_empty(backing.shape)
            trial_tail=trial[:,split:] if direct else torch.empty_like(expected)
            branch=torch.full((1,),branches-1,device=run.device,dtype=torch.long)
            project_selected(branch,trial,trial_tail)
            check_selected(h,branch,trial,'forced setup branch')
            if early_ids is not None:
                assert torch.equal(early_ids[-rows:],trial[:rows].argmax(-1))


    def project(h):
        nonlocal pending
        if not run.armed or h.shape!=(1,branches,rows,width):return old(h)
        assert not pending
        _normalize[(nrows,)](h,norm.weight,x,rows,branches,width,h.stride(1),h.stride(2),
                             norm.variance_epsilon,triton.next_power_of_2(width),enable_fp_fusion=False)
        state['hidden']=h
        project_prefix()
        return prefix[:all_rows].view(1,branches,rows,split)
    def select(which,needed):
        assert not pending
        def hit():
            project_selected(which,backing,tail)
            if early_ids is not None:
                torch.index_select(early_ids.view(branches,rows),0,which.reshape(1),out=cached_ids)
            if torch.cuda.is_current_stream_capturing():captured.add('selected')
            elif len(checks)<3:
                check_selected(state['hidden'],which,backing,'verified warmup hit')
        run._conditional(needed,hit)
    base.readout=project
    run._select_next=select
    def audit():
        assert not pending and captured=={'prefix','selected'} and run.next_logits.data_ptr()==backing.data_ptr()
        return dict(attention=attention_audit(),nomination=bonus_audit(),early_columns=split,
                    token_ids_before_verifier_join=early_ids is not None,tiled_argmax=False,
                    fused_projection_argmax=False,early_projection_parts=1,direct_projection_parts=False,
                    selected_columns=vocab-split,weight_dtype=str(matrix.dtype),weight_bytes=matrix.nbytes,
                    fp8_weight_bytes=matrix.nbytes,output_direct=direct,
                    sampled_hit_checks=checks,placement=placement,prefix_after_verifier_attention=head_layer,
                    hit_readout_fit=fit_metadata)
    run.pilot_head_audit=audit


# ============================================================================
# Branch attention, bonus nomination and vocabulary readout for 4b-dflash
# ============================================================================
# ``install_dflash_branch_readout`` combines the engine's branch attention with
# a bonus-token nominator and a readout that projects all branches over the full
# vocabulary and takes their argmax tokens during verification.


def full_readout(run):
    """Project all branches onto the full vocabulary and take their argmax tokens during verification.

    The projection is the drafter's own readout. When a branch is reused its
    logits and token ids are copied, so no vocabulary work remains after the
    verifier finishes. With ``PAIR_DEADLINE24=1`` and ``BODY_OVERLAP_EVENTS=1``
    three timing events are exposed as ``run.full_projection_events``. Returns
    the audit callable.
    """
    from headstart.runtime.branch_selection import select_into
    base=run.model.base
    ordinary=base.readout
    branches=run.budget+run.bonus_count
    rows=run.Bk-1
    ids=run.next_logits.argmax(-1)
    packed_ids=ids.new_empty((branches,rows))
    tile=1024
    packed_keys=False
    packed_keys |= False
    if packed_keys:
        from headstart.runtime.branch_optimizations import local_max, finish_max
        tile=4096
    tiled=tile!=1024
    if tiled:
        import triton
        vocab=run.next_logits.size(-1)
        tiles=triton.cdiv(vocab,tile)
        keys=packed_ids.new_empty((branches*rows,tiles),dtype=torch.int32)
        winners=None if packed_keys else torch.empty_like(keys)
    store_native=run._store_next_logits
    def store(logits):
        store_native(logits)
        torch.argmax(run.next_logits,dim=-1,out=ids)
    run._store_next_logits=store
    run._proposal_tokens=lambda:ids
    original_state=run._state
    run._state=lambda:[*original_state(),ids]
    captured=set()
    checks=[]
    events=None
    if os.environ.get('PAIR_DEADLINE24')=='1' and os.environ.get('BODY_OVERLAP_EVENTS')=='1':
        events=tuple(torch.cuda.Event(enable_timing=True,external=True) for _ in range(3))
        run.full_projection_events=events
    def project(hidden):
        candidate=run.armed and hidden.shape[:3]==(1,branches,rows)
        if candidate and events:events[0].record()
        logits=ordinary(hidden)
        if candidate:
            if events:events[1].record()
            if tiled:
                assert logits.is_contiguous() and logits.dtype==torch.bfloat16 and logits.size(-1)==vocab
                if packed_keys:
                    local_max[(tiles,branches*rows)](logits,keys,vocab,tiles,tile)
                    finish_max[(branches*rows,)](keys,packed_ids,tiles,tile,triton.next_power_of_2(tiles))
                else:
                    _local_argmax[(tiles,branches*rows)](logits,keys,winners,vocab,tiles,tile)
                    _merge_argmax[(branches*rows,)](keys,winners,packed_ids,tiles,triton.next_power_of_2(tiles))
            else:
                torch.argmax(logits[0],dim=-1,out=packed_ids)
            if events:events[2].record()
            if torch.cuda.is_current_stream_capturing():captured.add('projection')
            elif len(checks)<2:
                assert torch.equal(packed_ids,logits[0].argmax(-1))
                checks.append(logits.shape[-1])
        return logits
    def select(which,needed):
        def hit():
            select_into(run.drafts,which,needed,run.next_logits)
            torch.index_select(packed_ids,0,which.reshape(1),out=ids)
            if torch.cuda.is_current_stream_capturing():captured.add('selection')
        run._conditional(needed,hit)
    base.readout=project
    run._select_next=select
    def audit():
        assert captured=={'projection','selection'} and checks and all(v==run.next_logits.size(-1) for v in checks)
        return dict(early_vocabulary=checks[0],total_vocabulary=checks[0],early_token_ids=True,tiled_ids=tiled,row_token_selection=False,cluster_token_ctas=1,packed_token_keys=packed_keys,token_tile=tile if tiled else None)
    return audit


def install_dflash_branch_readout(run, placement, groups=2):
    """Install the engine's branch attention, a bonus nominator and ``full_readout``.

    With ``-hybridfolded16k-`` in ``LM_VARIANT`` (4b-dflash) the nominator is
    ``install_bonus_shortlist`` with 16384 columns; otherwise it is the engine's
    bonus shortlist. Install before graph capture.
    """
    from headstart.runtime.sdpa_overlap.branch_attention import install as direct
    direct(run)
    attention = run.pilot_head_audit
    if '-hybridfolded16k-' in os.environ.get('LM_VARIANT',''):
        folded = install_bonus_shortlist
        folded(run,columns=16384 if '-hybridfolded16k-' in os.environ.get('LM_VARIANT','') else 4096)
    else:
        install_gpu_shortlist(run)
    nomination = run.pilot_head_audit
    vocab=full_readout(run)
    def audit():
        return dict(attention=attention(),nomination=nomination(),exact_vocabulary=vocab())
    run.pilot_head_audit=audit

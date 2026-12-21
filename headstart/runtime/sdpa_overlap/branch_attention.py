"""Gather and attend to the visible KV tiles for each speculative branch."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
import torch


@triton.jit
def shared_lengths(IDS, LIVE, END, WIDTH:tl.constexpr, N:tl.constexpr, TILE:tl.constexpr):
    branch = 2 * tl.program_id(0)
    pos = tl.arange(0, TILE)
    length = tl.minimum(tl.load(LIVE + branch), tl.load(LIVE + branch + 1))
    left = tl.load(IDS + branch*WIDTH + pos, pos < length, 0)
    right = tl.load(IDS + (branch+1)*WIDTH + pos, pos < length, 0)
    first_difference = tl.min(tl.where((pos < length) & (left != right), pos, length), 0)
    tl.store(END + branch//2, first_difference//N)


@triton.jit
def _update(q, k, v, valid, peak, mass, acc, D:tl.constexpr):
    # On complete shared tiles the bounds mask folds away. Keep the same
    # FP32 rounding before the softmax subtraction as the masked native tile.
    scale = 1.4426950408889634 / tl.sqrt(float(D))
    scores = libdevice.mul_rn(tl.dot(q, tl.trans(k)), scale)
    scores = tl.where(valid[None,:], scores, -float('inf'))
    m = tl.maximum(peak, tl.max(scores, 1))
    factor = tl.exp2(peak - m)
    prob = tl.exp2(scores - m[:,None])
    acc = acc * factor[:,None] + tl.dot(prob.to(v.dtype), v)
    return m, mass * factor + tl.sum(prob, 1), acc


@triton.jit
def _suffix(q, K, V, IDS, live, first, peak, mass, acc, KH:tl.constexpr, KR:tl.constexpr,
            D:tl.constexpr, N:tl.constexpr):
    d = tl.arange(0,D)
    for tile in range(first, tl.cdiv(live,N)):
        pos = tile*N + tl.arange(0,N)
        idx = tl.load(IDS + pos, pos < live, 0)
        off = tl.program_id(1)*KH + idx[:,None]*KR + d[None,:]
        k = tl.load(K+off, pos[:,None] < live, 0)
        v = tl.load(V+off, pos[:,None] < live, 0)
        peak,mass,acc = _update(q,k,v,pos < live,peak,mass,acc,D)
    return acc/mass[:,None]


@triton.jit
def attend_pair(Q,K,V,IDS,LIVE,END,OUT, WIDTH:tl.constexpr, B:tl.constexpr, G:tl.constexpr,
                QH:tl.constexpr, QR:tl.constexpr, KH:tl.constexpr, KR:tl.constexpr,
                HEADS:tl.constexpr, D:tl.constexpr, M:tl.constexpr, N:tl.constexpr):
    # The frozen grouped kernel uses the same query rows and visits each
    # branch's compact index list in tiles of N, including its private tail.
    branch = 2*tl.program_id(0)
    head = tl.program_id(1)
    r = tl.program_id(2)*M + tl.arange(0,M)
    d = tl.arange(0,D)
    row = branch*B + r%B
    qh = head*G + r//B
    qoff = qh[:,None]*QH + row[:,None]*QR + d[None,:]
    q0 = tl.load(Q+qoff,r[:,None]<B*G,0)
    q1 = tl.load(Q+qoff+B*QR,r[:,None]<B*G,0)
    peak0 = tl.full((M,),-float('inf'),tl.float32)
    mass0 = tl.full((M,),0,tl.float32)
    acc0 = tl.full((M,D),0,tl.float32)
    peak1, mass1, acc1 = peak0, mass0, acc0
    first = tl.load(END+branch//2)
    for tile in range(first):
        j = tl.arange(0,N)
        idx = tl.load(IDS + branch*WIDTH + tile*N + j)
        off = head*KH + idx[:,None]*KR + d[None,:]
        k = tl.load(K+off)
        v = tl.load(V+off)
        peak0,mass0,acc0 = _update(q0,k,v,j<N,peak0,mass0,acc0,D)
        peak1,mass1,acc1 = _update(q1,k,v,j<N,peak1,mass1,acc1,D)
    y0 = _suffix(q0,K,V,IDS+branch*WIDTH,tl.load(LIVE+branch),first,peak0,mass0,acc0,KH,KR,D,N)
    y1 = _suffix(q1,K,V,IDS+(branch+1)*WIDTH,tl.load(LIVE+branch+1),first,peak1,mass1,acc1,KH,KR,D,N)
    dst = (row[:,None]*HEADS+qh[:,None])*D + d[None,:]
    tl.store(OUT+dst,y0,r[:,None]<B*G)
    tl.store(OUT+dst+B*HEADS*D,y1,r[:,None]<B*G)


@triton.jit
def _mask_runs(P, IDS, LIVE, RUN, CAP:tl.constexpr, C:tl.constexpr, B:tl.constexpr,
               PS:tl.constexpr, TS:tl.constexpr, T:tl.constexpr):
    branch=tl.program_id(0)
    j=tl.arange(0,T)
    valid=tl.load(P+branch*PS+j*TS,j<C,False)
    committed=valid&(j<CAP)
    fresh=valid&(j>=CAP)
    n=tl.sum(committed.to(tl.int32),0)
    m=tl.sum(fresh.to(tl.int32),0)
    first=tl.min(tl.where(committed,j,C),0)
    second=tl.min(tl.where(fresh,j,C),0)
    end1=tl.max(tl.where(committed,j,-1),0)
    end2=tl.max(tl.where(fresh,j,-1),0)
    regular=((n==0)|(end1-first+1==n))&((m==0)|(end2-second+1==m))
    tl.store(RUN+branch*3,tl.where(regular,n,-1))
    tl.store(RUN+branch*3+1,first)
    tl.store(RUN+branch*3+2,second)
    tl.store(LIVE+branch,n+m+B)
    if not regular:
        active=valid|((j>=C)&(j<C+B))
        dst=tl.cumsum(active.to(tl.int32),0)-1
        tl.store(IDS+branch*(C+B)+dst,tl.where(j<C,j,j+branch*B),active)


@triton.jit
def _projection_input(rounded,table):
    bits=rounded.to(tl.uint16,bitcast=True).to(tl.int32)
    return tl.load(table+bits)


@triton.jit
def _check_projection_input(SRC,DST,TABLE,TILE:tl.constexpr):
    i=tl.program_id(0)*TILE+tl.arange(0,TILE)
    tl.store(DST+i,_projection_input(tl.load(SRC+i),TABLE))


@triton.jit
def _attend(Q,K,V,IDS,LIVE,O,LSE,WIDTH:tl.constexpr,B:tl.constexpr,G:tl.constexpr,
            QH:tl.constexpr,QR:tl.constexpr,KH:tl.constexpr,KR:tl.constexpr,
            HEADS:tl.constexpr,D:tl.constexpr,M:tl.constexpr,N:tl.constexpr,PARTS:tl.constexpr,ROWS:tl.constexpr,CACHE_LOCAL:tl.constexpr,BRANCH_GROUP:tl.constexpr=0,RUN=None,USE_RUNS:tl.constexpr=False,
            STAGE:tl.constexpr=0,ACC=None,PEAK=None,MASS=None,BK:tl.constexpr=0,PACK_OUTPUT:tl.constexpr=False,ADDRESS32:tl.constexpr=False,PROJECTION_TABLE=None):
    if BRANCH_GROUP:
        lane=tl.program_id(0)
        head=lane//BRANCH_GROUP
        branch=tl.program_id(1)*BRANCH_GROUP+lane%BRANCH_GROUP
    else:
        branch=tl.program_id(0)
        head=tl.program_id(1)
    part=tl.program_id(2)%PARTS
    r = (tl.program_id(2)//PARTS)*M+tl.arange(0,M)
    d = tl.arange(0,D)
    qid = branch*B+r%B
    qh = head*G+r//B
    q = tl.load(Q+qh[:,None]*QH+qid[:,None]*QR+d[None,:],r[:,None]<B*G,0)
    live = tl.load(LIVE+branch)
    if USE_RUNS:
        count=tl.load(RUN+branch*3)
        first=tl.load(RUN+branch*3+1)
        second=tl.load(RUN+branch*3+2)
    peak = tl.full((M,),-float('inf'),tl.float32)
    mass = tl.full((M,),0,tl.float32)
    acc = tl.full((M,D),0,tl.float32)
    row=qid*HEADS+qh
    first_tile=part
    stop_tile=tl.cdiv(live,N)
    if STAGE:
        tl.static_assert(PARTS==1)
        # The sorted mask puts committed rows first, then at most BK fresh
        # rows, then B private span rows. Never split an attention tile.
        boundary=tl.maximum(0,live-B-BK)//N
        if STAGE==1:
            stop_tile=boundary
        else:
            first_tile=boundary
            peak=tl.load(PEAK+row,r<B*G,-float('inf'))
            mass=tl.load(MASS+row,r<B*G,0.)
            acc=tl.load(ACC+row[:,None]*D+d[None,:],r[:,None]<B*G,0.)
    for tile in range(first_tile,stop_tile,PARTS):
        j = tile*N+tl.arange(0,N)
        if USE_RUNS:
            if count>=0:
                ids=tl.where(j<count,first+j,tl.where(j<live-B,second+j-count,WIDTH-B+branch*B+j-(live-B)))
            else:
                ids=tl.load(IDS+branch*WIDTH+j,j<live,0).to(tl.int32)
        else:
            ids=tl.load(IDS+branch*WIDTH+j,j<live,0)
        if ADDRESS32:
            ids=ids.to(tl.int32)
        offset = head*KH+ids[:,None]*KR+d[None,:]
        if CACHE_LOCAL:
            k = tl.load(K+offset,j[:,None]<live,0,cache_modifier=".cg")
            v = tl.load(V+offset,j[:,None]<live,0,cache_modifier=".cg")
        else:
            k = tl.load(K+offset,j[:,None]<live,0)
            v = tl.load(V+offset,j[:,None]<live,0)
        scores = tl.dot(q,tl.trans(k))*(1.4426950408889634/tl.sqrt(float(D)))
        scores = tl.where(j[None,:]<live,scores,-float('inf'))
        m = tl.maximum(peak,tl.max(scores,axis=1))
        factor = tl.exp2(peak-m)
        prob = tl.exp2(scores-m[:,None])
        acc = acc*factor[:,None]+tl.dot(prob.to(v.dtype),v)
        mass = mass*factor+tl.sum(prob,axis=1)
        peak=m
    target = (qid[:,None]*HEADS+qh[:,None])*D+d[None,:]
    if STAGE==1:
        tl.store(ACC+target,acc,r[:,None]<B*G)
        tl.store(PEAK+row,peak,r<B*G)
        tl.store(MASS+row,mass,r<B*G)
    elif PARTS==1:
        value=acc/mass[:,None]
        if PACK_OUTPUT:
            # Preserve the original BF16 rounding before converting the projection input.
            rounded=value.to(tl.bfloat16)
            value=_projection_input(rounded,PROJECTION_TABLE)
        tl.store(O+target,value,r[:,None]<B*G)
    else:
        # An empty partition has zero contribution when the two partials merge.
        idx=(part*ROWS+qid)*HEADS+qh
        tl.store(O+idx[:,None]*D+d[None,:],acc/tl.maximum(mass,1.)[:,None],r[:,None]<B*G)
        tl.store(LSE+idx,peak+tl.log2(tl.maximum(mass,1.)),r<B*G)


@triton.jit
def _merge_two(P,LSE,O,ELEMS:tl.constexpr,D:tl.constexpr,R:tl.constexpr):
    row=tl.program_id(0)*R+tl.arange(0,R)
    d=tl.arange(0,D)
    a=tl.load(LSE+row,row<ELEMS,0.)
    b=tl.load(LSE+ELEMS+row,row<ELEMS,0.)
    m=tl.maximum(a,b)
    x=tl.exp2(a-m)
    y=tl.exp2(b-m)
    offset=row[:,None]*D+d[None,:]
    v0=tl.load(P+offset,row[:,None]<ELEMS,0.)
    v1=tl.load(P+ELEMS*D+offset,row[:,None]<ELEMS,0.)
    tl.store(O+offset,(x[:,None]*v0+y[:,None]*v1)/(x+y)[:,None],row[:,None]<ELEMS)


def install_grouped_attention(run,parts=1,kv_tile=64):
    from headstart.runtime.preparation.live_kv import CompactLiveBranchMask
    import os
    cache_local='-kvl2-' in os.environ.get('LM_VARIANT','')
    label=os.environ.get('LM_VARIANT','')
    address32='-kvaddress32-' in label
    checked_addresses=set()
    captured_addresses=set()
    branch_group=2 if '-kvorder2-' in label else 4 if '-kvorder4-' in label else 0
    old=CompactLiveBranchMask.attend
    branches=run.budget+run.bonus_count
    assert not branch_group or branches%branch_group==0
    assert parts in (1,2) and kv_tile in (64,128)
    checks=[]
    captured=False
    compact_captures=0
    use_runs='-maskruns-' in label
    run_checks=0
    attention_run_checks=0
    narrow_indices = '-maskoffsets-index32-' in label
    if '-maskoffsets-' in label or use_runs:
        from headstart.runtime.preparation.live_kv import _compact_indices
        original_init=CompactLiveBranchMask.__init__
        assert original_init.__module__=='headstart.runtime.preparation.live_kv' and original_init.__qualname__=='CompactLiveBranchMask.__init__'
        def init(mask,prefix,block,buffers):
            nonlocal compact_captures,run_checks
            capture=torch.cuda.is_current_stream_capturing()
            if prefix.size(1)!=branches or not run.armed or (not capture and not use_runs):
                return original_init(mask,prefix,block,buffers)
            batch,_,context=prefix.shape
            assert batch==1
            mask.block=block
            mask.width=context+block
            mask.buffers=buffers
            # The branch indices address the joined prefix and speculative tokens.
            index_dtype = torch.int32 if narrow_indices else torch.int64
            if narrow_indices:
                assert context + branches * block < 2**31
            mask.indices=torch.empty((branches,mask.width),device=prefix.device,dtype=index_dtype)
            mask.live=torch.empty(branches,device=prefix.device,dtype=torch.int32)
            # Grouped attention consumes per-branch indices and lengths directly.
            if use_runs:
                cap=run.program.draft.capacity
                assert context==cap+run.Bk
                mask.runs=torch.empty((branches,3),device=prefix.device,dtype=torch.int32)
                _mask_runs[(branches,)](prefix,mask.indices,mask.live,mask.runs,cap,context,block,
                    prefix.stride(1),prefix.stride(2),triton.next_power_of_2(mask.width))
                if not capture:
                    ref=object.__new__(CompactLiveBranchMask)
                    original_init(ref,prefix,block,buffers)
                    mask.cu_q,mask.cu_k=ref.cu_q,ref.cu_k
                    if run_checks<3:
                        j=torch.arange(mask.width,device=prefix.device)[None,:]
                        n,first,second=mask.runs.T
                        stop=mask.live[:,None]-block
                        branch=torch.arange(branches,device=prefix.device)[:,None]
                        direct=torch.where(j<n[:,None],first[:,None]+j,torch.where(j<stop,
                            second[:,None]+j-n[:,None],context+branch*block+j-stop))
                        ids=torch.where(n[:,None]>=0,direct,mask.indices)
                        valid=j<mask.live[:,None]
                        assert torch.equal(mask.live,ref.live) and torch.equal(ids[valid],ref.indices[valid])
                        run_checks+=1
                    # The warmup reference attention consumes the ordinary gather map.
                    mask.indices=ref.indices
            else:
                _compact_indices[(branches,)](prefix,mask.indices,mask.live,context,block,
                    prefix.stride(1),prefix.stride(2),triton.next_power_of_2(mask.width))
            compact_captures+=int(capture)
        CompactLiveBranchMask.__init__=init
    share_tiles = '-sharedtiles-' in label
    if share_tiles:
        assert parts==1 and not cache_local and not branch_group and not use_runs
        assert branches%2==0 and kv_tile==64 and '-stageprefix-' not in label
    pack_output = '-attnoutpack-' in label
    projection_table=None
    if pack_output:
        assert run.Bk==16 and parts==1 and not share_tiles and not use_runs
        words=torch.arange(65536,device=run.device,dtype=torch.int32).to(torch.uint16)
        values=words.view(torch.bfloat16)
        projection_table=values.to(torch.float8_e4m3fn).view(torch.uint8)
        packed=torch.empty(65536,device=run.device,dtype=torch.uint8)
        _check_projection_input[(256,)](values,packed,projection_table,256)
        assert torch.equal(packed,projection_table)
    pack_checks=0
    tile_checks = []
    tile_captures = 0
    stage_prefix='-stageprefix-' in label
    if stage_prefix:assert parts==1 and not use_runs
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
        short_address=address32 and run.armed
        if short_address or use_runs or mask.indices.dtype == torch.int32:
            assert k.numel() and sum((n-1)*s for n,s in zip(k.shape,k.stride())) < 2**31
        group=heads//kv
        m=max(16,min(64,triton.next_power_of_2(mask.block*group)))
        capture_pack=pack_output and run.armed and torch.cuda.is_current_stream_capturing()
        check_pack=pack_output and run.armed and not capture_pack and pack_checks<len(run.model.base.body)
        out=q.new_empty((1,rows,heads,d),dtype=torch.uint8 if capture_pack else q.dtype)
        partial=out if parts==1 else q.new_empty((parts,rows,heads,d),dtype=torch.float32)
        lse=out if parts==1 else q.new_empty((parts,rows,heads),dtype=torch.float32)
        state=getattr(mask,'_grouped_prefix',None) if stage_prefix else None
        if save_prefix:
            assert stage_prefix and state is None and run.armed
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
        grid=(kv*branch_group,branches//branch_group) if branch_group else (branches,kv)
        if share_tiles and run.armed:
            if not hasattr(mask,'shared_tiles'):
                mask.shared_tiles=mask.live.new_empty(branches//2)
                shared_lengths[(branches//2,)](mask.indices,mask.live,mask.shared_tiles,mask.width,
                    kv_tile,triton.next_power_of_2(mask.width))
            attend_pair[(branches//2,kv,triton.cdiv(mask.block*group,m))](
                q,k,v,mask.indices,mask.live,mask.shared_tiles,out,mask.width,mask.block,group,
                q.stride(1),q.stride(2),k.stride(1),k.stride(2),heads,d,m,kv_tile,num_warps=4)
            if torch.cuda.is_current_stream_capturing():
                assert tile_checks
                tile_captures+=1
            elif len(tile_checks)<5:
                ref=torch.empty_like(out)
                _attend[(*grid,triton.cdiv(mask.block*group,m))](
                    q,k,v,mask.indices,mask.live,ref,ref,mask.width,mask.block,group,
                    q.stride(1),q.stride(2),k.stride(1),k.stride(2),heads,d,m,kv_tile,1,rows,
                    False,num_warps=4)
                assert torch.equal(ref.view(torch.int16),out.view(torch.int16))
                tile_checks.append(mask.shared_tiles.tolist())
        else:
            _attend[(*grid,triton.cdiv(mask.block*group,m)*parts)](
                q,k,v,mask.indices,mask.live,partial,lse,mask.width,mask.block,group,
                q.stride(1),q.stride(2),k.stride(1),k.stride(2),heads,d,m,kv_tile,parts,rows,cache_local,branch_group,getattr(mask,"runs",None),hasattr(mask,"runs"),
                1 if save_prefix else 2 if state is not None else 0,
                *(state[3:] if state is not None else (None,None,None)),run.Bk,PACK_OUTPUT=capture_pack,ADDRESS32=short_address,PROJECTION_TABLE=projection_table if capture_pack else None,num_warps=4)
            if short_address:
                layer=k.data_ptr()
                if torch.cuda.is_current_stream_capturing():
                    assert layer in checked_addresses
                    captured_addresses.add(layer)
                elif layer not in checked_addresses:
                    assert parts==1 and not capture_pack and state is None
                    ref=torch.empty_like(out)
                    _attend[(*grid,triton.cdiv(mask.block*group,m))](
                        q,k,v,mask.indices,mask.live,ref,ref,mask.width,mask.block,group,
                        q.stride(1),q.stride(2),k.stride(1),k.stride(2),heads,d,m,kv_tile,1,rows,
                        cache_local,branch_group,num_warps=4)
                    assert torch.equal(ref.view(torch.int16),out.view(torch.int16))
                    checked_addresses.add(layer)
            if check_pack:
                probe=out.new_empty(out.shape,dtype=torch.uint8)
                _attend[(*grid,triton.cdiv(mask.block*group,m))](
                    q,k,v,mask.indices,mask.live,probe,probe,mask.width,mask.block,group,
                    q.stride(1),q.stride(2),k.stride(1),k.stride(2),heads,d,m,kv_tile,1,rows,
                    cache_local,branch_group,PACK_OUTPUT=True,PROJECTION_TABLE=projection_table,num_warps=4)
                assert torch.equal(probe,out.to(torch.float8_e4m3fn).view(torch.uint8))
                pack_checks+=1
            if capture_pack:
                out=out.view(torch.float8_e4m3fn)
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
        if use_runs and hasattr(mask,'runs') and not torch.cuda.is_current_stream_capturing() and attention_run_checks<2:
            assert parts==1
            reference=torch.empty_like(out)
            _attend[(*grid,triton.cdiv(mask.block*group,m))](
                q,k,v,mask.indices,mask.live,reference,reference,mask.width,mask.block,group,
                q.stride(1),q.stride(2),k.stride(1),k.stride(2),heads,d,m,kv_tile,1,rows,
                cache_local,branch_group,num_warps=4)
            assert torch.equal(out.view(torch.int16),reference.view(torch.int16))
            attention_run_checks+=1
        if parts==2:
            _merge_two[(triton.cdiv(rows*heads,8),)](partial,lse,out,rows*heads,d,8,num_warps=4)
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
        if use_runs:assert run_checks and attention_run_checks and compact_captures
        if share_tiles:assert tile_checks and tile_captures
        if stage_prefix:assert prefix_checks and prefix_captures and precomputed_tiles
        if pack_output:assert pack_checks==len(run.model.base.body)
        if address32:assert len(captured_addresses)==len(run.model.base.body)
        return dict(short_address_layers=len(captured_addresses),attention_pack_checks=pack_checks,shared_tile_checks=tile_checks,shared_tile_captures=tile_captures,warmup_prefix_tiles=precomputed_tiles,prefix_checks=prefix_checks,prefix_captures=prefix_captures,mask_run_checks=run_checks,mask_run_attention_checks=attention_run_checks,compact_index_bits=32 if narrow_indices else 64,compact_mask_captures=compact_captures,launch_branch_group=branch_group,kv_l2_reads=cache_local,grouped_attention=True,kv_partitions=parts,kv_tile=kv_tile,output_token_major=True,checks=checks)
    return audit


@triton.jit
def _live_attention(Q, K, V, IDS, LIVE, OUT, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
                    GROUP: tl.constexpr, QH: tl.constexpr, QR: tl.constexpr,
                    KH: tl.constexpr, KR: tl.constexpr, OH: tl.constexpr, OR_: tl.constexpr,
                    D: tl.constexpr, N: tl.constexpr):
    branch = tl.program_id(0)
    kv_head = tl.program_id(1)
    row = tl.program_id(2) * 16 + tl.arange(0, 16)
    h = kv_head * GROUP + row // BLOCK
    query_row = branch * BLOCK + row % BLOCK
    valid = row < GROUP * BLOCK
    dim = tl.arange(0, D)
    q = tl.load(Q + h[:, None]*QH + query_row[:, None]*QR + dim[None, :],
                valid[:, None], 0)
    live = tl.load(LIVE + branch)
    peak = tl.full((16,), -float('inf'), tl.float32)
    mass = tl.full((16,), 0, tl.float32)
    numerator = tl.full((16, D), 0, tl.float32)
    for tile in range(tl.cdiv(live, N)):
        j = tile*N + tl.arange(0, N)
        ids = tl.load(IDS + branch*WIDTH + j, j < live, 0)
        offsets = kv_head*KH + ids[:, None]*KR + dim[None, :]
        k = tl.load(K + offsets, (j < live)[:, None], 0)
        score = tl.dot(q, tl.trans(k)) * (1.4426950408889634 / tl.sqrt(float(D)))
        score = tl.where(j[None, :] < live, score, -float('inf'))
        new_peak = tl.maximum(peak, tl.max(score, axis=1))
        rescale = tl.exp2(peak-new_peak)
        prob = tl.exp2(score-new_peak[:,None])
        v = tl.load(V + offsets, (j < live)[:, None], 0)
        numerator = numerator*rescale[:,None] + tl.dot(prob.to(v.dtype), v)
        mass = mass*rescale + tl.sum(prob, axis=1)
        peak = new_peak
    tl.store(OUT+h[:,None]*OH+query_row[:,None]*OR_+dim[None,:],
             numerator/mass[:,None], valid[:,None])


def install(run):
    from headstart.runtime.preparation.live_kv import CompactLiveBranchMask
    import os
    if os.environ.get('LM_VARIANT','').endswith(('-groupkv','-groupfp8','-groupboth','-streammlp','-combinedkernelcpu','-combinedkernelgpu','-combinedkernel16k')):
        grouped = install_grouped_attention
        run.pilot_head_audit=grouped(run)
        return
    label=os.environ.get('LM_VARIANT','')
    if '-hybridgroup64-' in label or '-hybridgroup128-' in label:
        grouped = install_grouped_attention
        run.pilot_head_audit=grouped(run,kv_tile=128 if '-hybridgroup128-' in label else 64)
        return
    original = CompactLiveBranchMask.attend
    branches = run.budget + run.bonus_count
    checked = False
    captured = False
    max_error = None

    def attend(mask, q, k, v):
        nonlocal checked, captured, max_error
        if mask.live.numel() != branches:
            return original(mask, q, k, v)
        batch, heads, rows, dim = q.shape
        kvheads = k.shape[1]
        assert batch == 1 and rows == branches*mask.block and dim == 128
        assert heads % kvheads == 0 and k.stride() == v.stride()
        assert q.stride(-1) == k.stride(-1) == 1
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        group = heads // kvheads
        _live_attention[(branches, kvheads, triton.cdiv(mask.block*group,16))](
            q,k,v,mask.indices,mask.live,out,mask.width,mask.block,group,
            q.stride(1),q.stride(2),k.stride(1),k.stride(2),out.stride(1),out.stride(2),
            dim,32,num_warps=4)
        capturing = torch.cuda.is_current_stream_capturing()
        captured |= capturing
        if not checked and not capturing:
            ref = original(mask,q,k,v)
            torch.testing.assert_close(out,ref,atol=0.025,rtol=0.025)
            max_error = (out.float()-ref.float()).abs().max().item()
            checked = True
        return out

    CompactLiveBranchMask.attend = attend
    def audit():
        assert checked and captured
        return dict(direct_cache_attention=True, captured=True, warmup_max_abs_error=max_error)
    run.pilot_head_audit = audit

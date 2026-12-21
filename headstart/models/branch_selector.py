"""The linear selector that chooses which rejection branches are drafted.

The first part works offline on recorded decoding traces: it builds the
candidate features, fits the selector weights, measures coverage, and chooses
the bonus-token shortlist used by ``install_bonus_shortlist`` in
``headstart.runtime.branch_optimizations``. The second part installs the fitted
selector in the decoding graph as one GPU kernel.
"""
import json
from pathlib import Path
import torch
from torch.nn import functional as F
import os
import triton
import triton.language as tl

from headstart.models.routing_probe import first_rejection_target


def features(accept,scores,conf):
    """Seven features for each (position, alternative) rejection candidate.

    ``accept`` is the per-position acceptance probability, ``scores`` the probe's
    scores for the alternatives, and ``conf`` three drafter confidence values
    followed by the drafter's log-probabilities of the alternatives.
    """
    accept=accept.clamp(1e-6,1-1e-6)
    reach=F.pad(accept.log().cumsum(1)[:,:-1],(1,0))
    alternative=scores.log_softmax(-1)
    lp=conf[:,:,3:]
    def broad(x):return x[:,:,None].expand_as(alternative)
    return torch.stack([broad(reach),broad(torch.log1p(-accept)),alternative,
                        lp-lp.amax(-1,keepdim=True),broad(conf[:,:,0]),
                        broad(conf[:,:,1]),broad(conf[:,:,2])],-1)


def batch_features(model,batch):
    """Run the probe on a batch of recorded blocks and return their candidate features."""
    accept,scores=model(batch,0)
    conf=torch.cat([batch['confidence'].float(),batch['logp'].float()],dim=-1)
    return features(accept.sigmoid(),scores,conf)


def labeled(batch):
    """Label each recorded block.

    Returns whether the block had a rejection, whether the verifier's replacement
    token was among the alternatives at the rejected position, and the flat index
    of that candidate.
    """
    accepted = batch['accepted']
    alternatives = batch['tokens'][..., 1:]
    rejected, in_pool, rank = first_rejection_target(accepted, alternatives, batch['correction'])
    return rejected, in_pool, accepted * alternatives.size(2) + rank


def score(x,state):
    """Selector score of every candidate: weighted features plus position and rank biases."""
    w,p,r=(torch.as_tensor(state[name],device=x.device) for name in ('weights','positions','ranks'))
    return (x@w+p[None,:,None]+r[None,None,:]).flatten(1)


def hits(y,t):
    """Number of blocks whose correct candidate is among the 4 and the 8 best scores."""
    order=y.argsort(dim=1,descending=True,stable=True)
    return {k:int((order[:,:k]==t[:,None]).any(1).sum()) for k in (4,8)}


def bonus_shortlist(data,domain_ids,n,prior):
    """Choose the vocabulary shortlist from which bonus tokens are nominated.

    Tokens are ordered by how often they followed a fully accepted block in the
    training split, averaged over the three domains. The result is the shortest
    prefix (4096, 8192 or all) that covers at least as many development cases as
    the existing shortlist ``prior`` in every domain, or ``prior`` itself.
    """
    from collections import Counter
    train=data['train']
    full=train['accepted']==n
    frequency=Counter()
    for domain in range(3):
        ids=train['correction'][full & (domain_ids['train']==domain)].tolist()
        assert ids
        for token,count in Counter(ids).items():
            frequency[token]+=count/len(ids)
    # Break frequency ties by the order of the existing shortlist.
    prior_order={v:i for i,v in enumerate(prior)}
    ordered=sorted(frequency,key=lambda token:(-frequency[token],prior_order.get(token,len(prior)+token)))
    ordered.extend(v for v in prior if v not in frequency)
    dev=data['development']
    groups=[dev['correction'][(dev['accepted']==n) & (domain_ids['development']==domain)].tolist()
            for domain in range(3)]
    assert all(groups)
    def counts(ids):
        members=set(ids)
        return [sum(token in members for token in group) for group in groups]
    baseline=counts(prior)
    selected=prior
    for width in (4096,8192,len(prior)):
        ids=ordered[:width]
        matched=counts(ids)
        if all(a>=b for a,b in zip(matched,baseline)):
            selected=ids
            break
    return dict(ids=selected,original_columns=len(prior),columns=len(selected),
                development=dict(opportunities=list(map(len,groups)),deployed=baseline,selected=counts(selected)))


def fit(out,spec,data,base,head,embedding,domain_ids,prior_path):
    """Fit the selector for one pair and write ``selector.json`` and ``bonus-shortlist.json``.

    The weights minimise a domain-balanced cross-entropy over the candidates with
    L-BFGS for three ridge strengths. The fit that finds the most correct
    candidates among the top 4 and top 8 on the development split is kept, unless
    none beats the unfitted starting weights.
    """
    from headstart.training import probe_fit as sweep
    tap=spec['layer']
    checkpoint=out/f'H{tap}.pt'
    selected=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=sweep.LayerProbe(embedding,{**base,**selected['base']},selected['head'],spec['margin_count']).to(embedding.device)
    splits={}
    with torch.no_grad():
        for name,rows in data.items():
            xs,ys,domains=[],[],[]
            for ix in torch.arange(len(rows['h'])).split(64):
                b=sweep.subset(rows,ix,embedding.device,0)
                _,in_pool,y=labeled(b)
                xs.append(batch_features(model,b)[in_pool])
                ys.append(y[in_pool])
                domains.append(domain_ids[name][ix].to(embedding.device)[in_pool])
            splits[name]=(torch.cat(xs),torch.cat(ys),torch.cat(domains))
    x,y,d=splits['train']
    vx,vy,vd=splits['development']
    n=x.size(1)
    initial=x.new_tensor([1.,1.,1.,0.,0.,0.,0.])
    loss_weight=1/d.bincount(minlength=3).float()[d]
    loss_weight/=loss_weight.sum()
    def evaluate(state):
        q=score(vx,state)
        by_domain={i:hits(q[vd==i],vy[vd==i]) for i in range(3)}
        assert all((vd==i).any() for i in range(3))
        value=sum((counts[4]+counts[8])/int((vd==i).sum()) for i,counts in by_domain.items())
        return value,by_domain
    best=dict(weights=initial.tolist(),positions=[0.]*n,ranks=[0.]*8,ridge=None)
    best_value,baseline=evaluate(best)
    chosen_counts=baseline
    for ridge in (.001,.01,.1):
        w=torch.nn.Parameter(initial.clone())
        p=torch.nn.Parameter(x.new_zeros(n));r=torch.nn.Parameter(x.new_zeros(8))
        opt=torch.optim.LBFGS([w,p,r],max_iter=50,line_search_fn='strong_wolfe')
        def objective():
            opt.zero_grad()
            logits=(x@w+p[None,:,None]+r[None,None,:]).flatten(1)
            loss=(F.cross_entropy(logits,y,reduction='none')*loss_weight).sum()+ridge*((w-initial).square().sum()+p.square().sum()+r.square().sum())
            loss.backward()
            return loss
        opt.step(objective)
        state=dict(weights=w.tolist(),positions=p.tolist(),ranks=r.tolist(),ridge=ridge)
        value,counts=evaluate(state)
        if value>best_value:
            best,best_value,chosen_counts=state,value,counts
    best.update(pair=spec['name'],probe_sha256=sweep.sha(checkpoint),validation_baseline=baseline,
                validation_hits=chosen_counts,validation_in_pool=vd.bincount(minlength=3).tolist(),
                domains=['codealpaca','nemotron-math','nemotron-chat'])
    prior_path=Path(prior_path)
    prior=json.loads(prior_path.read_text())
    assert len(prior)==len(set(prior))==16384
    bonus=bonus_shortlist(data,domain_ids,n,prior)
    bonus.update(pair=spec['name'],probe_sha256=best['probe_sha256'],prior_sha256=sweep.sha(prior_path))
    path=out/'bonus-shortlist.json'
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(bonus));tmp.replace(path)
    path=out/'selector.json'
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(best,indent=2));tmp.replace(path)


def coverage(model,batch,state,bonus_masks=None):
    """Count how often the top 4, 8 and 12 selector choices contain the rejected position and the exact replacement token.

    With ``bonus_masks`` it also counts the bonus tokens covered by each shortlist mask.
    """
    eligible,in_pool,target=labeled(batch)
    order=score(batch_features(model,batch),state).argsort(dim=1,descending=True,stable=True)
    result=dict(rejections=int(eligible.sum()),in_pool=int(in_pool.sum()))
    for k in (4,8,12):
        picked=order[:,:k]
        result[f'position{k}']=int(((picked//8==batch['accepted'][:,None]).any(1)&eligible).sum())
        result[f'joint{k}']=int(((picked==target[:,None]).any(1)&in_pool).sum())
    if bonus_masks is not None:
        tokens=batch['correction'][~eligible]
        result['bonus_opportunities']=tokens.numel()
        for name,mask in bonus_masks.items():
            result['bonus_in_'+name]=int(mask[tokens].sum())
    return result


# ============================================================================
# Choose the rejection branches with a fitted linear selector, in one GPU kernel
# ============================================================================
# Each candidate is a (rejected position, replacement token) pair from the
# routing probe's pool of 8 alternatives per position. The selector weights are
# fitted by ``fit`` above. ``headstart.eval.serving_benchmark`` installs
# this after ``configure_parallel_drafter`` when ``MIXED_SELECTOR_PATH`` is set.


# Score every (position, alternative) candidate and write the K best as rejection
# branches, followed by the J bonus branches at position B. The score combines
# the log-probability of reaching the position, the log-probability of rejection
# there, the probe's score for the alternative, the drafter's own log-probability
# for it, three confidence features, and per-position and per-rank biases; it is
# the same linear form as `score` above. ONE_TOPK replaces the K successive
# maxima with one top-k that picks the same candidates.
@triton.jit
def _rank(A,S,C,IDS,BONUS,W,POSBIAS,RANKBIAS,POS,VALID,ANCHORS,STRIDE:tl.constexpr,
          CS:tl.constexpr,K:tl.constexpr,J:tl.constexpr,B:tl.constexpr,ONE_TOPK:tl.constexpr=False):
    row = tl.arange(0,B)
    col = tl.arange(0,8)
    flat = row[:,None]*8+col[None,:]
    a = tl.minimum(1.-1.e-6,tl.maximum(1.e-6,tl.load(A+row,row<B-1,0)))
    loga = tl.log(a)
    reach = tl.cumsum(loga,axis=0)-loga
    scores = tl.load(S+flat,row[:,None]<B-1,0)
    scores -= tl.max(scores,axis=1)[:,None]
    scores -= tl.log(tl.sum(tl.exp(scores),axis=1))[:,None]
    orig = tl.load(C+CS*row[:,None]+3+col[None,:],row[:,None]<B-1,0)
    orig -= tl.max(orig,axis=1)[:,None]
    base = tl.load(POSBIAS+row,row<B-1,0)+tl.load(W)*reach+tl.load(W+1)*tl.log(1.-a)
    for j in tl.static_range(3):
        base += tl.load(W+4+j)*tl.load(C+CS*row+j,row<B-1,0).to(tl.float32)
    mass = base[:,None]+scores*tl.load(W+2)+orig*tl.load(W+3)+tl.load(RANKBIAS+col)[None,:]
    mass = tl.where(row[:,None]<B-1,mass,-float('inf'))
    if ONE_TOPK:
        # One top-k over integer keys. The high bits order like the float
        # scores (with -0 equal to +0) and the low 8 bits make the smaller
        # candidate index win ties, exactly as in the iterative selection below.
        bits=mass.to(tl.uint32,bitcast=True)
        bits=tl.where((bits & 0x7fffffff)==0,0,bits)
        ordered=tl.where((bits>>31)!=0,bits ^ 0xffffffff,bits ^ 0x80000000).to(tl.uint64)
        key=(ordered<<8) | (255-flat).to(tl.uint64)
        best=tl.topk(tl.reshape(key,(B*8,)),K)
        index=255-(best & 255).to(tl.int32)
        slot=tl.arange(0,K)
        tl.store(POS+slot,index//8+1)
        tl.store(ANCHORS+slot,tl.load(IDS+index//8*STRIDE+index%8))
        tl.store(VALID+slot,True)
    else:
        for slot in tl.static_range(K):
            best = tl.max(tl.max(mass,axis=1),axis=0)
            index = tl.min(tl.min(tl.where(mass==best,flat,B*8),axis=1),axis=0)
            tl.store(POS+slot,index//8+1)
            tl.store(ANCHORS+slot,tl.load(IDS+index//8*STRIDE+index%8))
            tl.store(VALID+slot,True)
            mass = tl.where(flat==index,-float('inf'),mass)
    j = tl.arange(0,J)
    tl.store(POS+K+j,B)
    tl.store(ANCHORS+K+j,tl.load(BONUS+j))


def install_branch_selector(run,selector_path):
    """Replace the probe's branch hand-off with the fitted selector. Install before graph capture.

    During warm-up the kernel's choice is compared with a PyTorch evaluation of
    the same scores. ``MIXED_RANK_SINGLE_TOPK=1`` selects the single top-k for
    budgets of 4 or 8 rejection branches.
    """
    path=Path(selector_path)
    fit=json.loads(path.read_text())
    assert fit['pair']==os.environ['OVERLAP_MODEL_PAIR']
    w,p,r = (torch.tensor(fit[name],device=run.device) for name in ('weights','positions','ranks'))
    budget = run.budget
    bonuses=run.bonus_count
    assert run.Bk in (8,16) and p.numel()==run.Bk-1 and bonuses in (1,2,4,8) and budget in (4,8,12)
    one_topk=os.environ.get('MIXED_RANK_SINGLE_TOPK')=='1'
    one_topk = one_topk and budget in (4,8)
    checked = []
    captured = False
    def handoff(a,s,ids,bonus,block):
        nonlocal captured
        assert bonus.numel()==bonuses and block==run.Bk and s.is_contiguous() and ids.stride(-1)==1
        c = run.span.conf[:,1:]
        positions = ids.new_empty((1,budget+bonuses))
        anchors = torch.empty_like(positions)
        valid = torch.empty((1,budget),device=run.device,dtype=torch.bool)
        _rank[(1,)](a,s,c,ids,bonus,w,p,r,positions,valid,anchors,ids.stride(1),c.stride(1),
                    budget,bonuses,block,one_topk,enable_fp_fusion=False)
        captured |= torch.cuda.is_current_stream_capturing()
        if not torch.cuda.is_current_stream_capturing() and len(checked)<3:
            target = (features(a,s,c)@w+p[None,:,None]+r[None,None,:]).flatten()
            best = target.argsort(descending=True,stable=True)[:budget]
            torch.testing.assert_close(positions[0,:budget], best//8+1)
            torch.testing.assert_close(anchors[0,:budget], ids.flatten()[best])
            assert torch.equal(anchors[:,budget:],bonus.reshape(1,bonuses))
            checked.append(True)
        return (positions[:,:budget],valid,anchors[:,:budget]),positions,anchors
    run.program.probe.handoff = handoff
    def audit():
        assert captured and checked
        return dict(ranker=str(path),budget=budget,bonus_count=bonuses,single_topk=one_topk,matched_reference=len(checked),probe_sha256=fit.get('probe_sha256'))
    run.pilot_head_audit = audit

"""CUDA-event timing hooks for sequential and parallel decoding.

They record the verifier time of every decoding cycle and, for parallel
decoding, when the drafter runs relative to the verifier.
"""
import json
import os
from headstart.eval.campaign import rows


def instrument(run,generate,folder,bench):
    """Wrap ``generate`` so that every decoding cycle is timed with CUDA events.

    The verifier forward time of each cycle is always written to
    ``verify.jsonl`` in ``folder``. Environment variables switch on further
    overlap timing when BODY_OVERLAP_EVENTS is enabled. Each prompt has one
    warm-up followed by three timed requests.
    """
    import torch
    before,after=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(2)]
    target=run.runner
    overlap = []
    span_slack = []
    measure_overlap = os.environ.get('BODY_OVERLAP_EVENTS')=='1' and hasattr(run, 'program') and hasattr(run.program,'draft')
    if measure_overlap:
        begin_body, end_body = [torch.cuda.Event(enable_timing=True,external=True) for _ in range(2)]
        body = run.program.draft
        original_body = body.forward
        def measure_body(*args,**kwargs):
            if not run.armed:
                return original_body(*args,**kwargs)
            begin_body.record()
            out = original_body(*args,**kwargs)
            end_body.record()
            return out
        body.forward = measure_body
        # Some schedules run the last drafter layers later, from a verifier
        # forward hook. Time that part as a second interval on its own stream.
        tails=[(layer,key,fn) for layer in run.target.model.layers
               for key,fn in layer._forward_hooks.items()
               if getattr(fn,'__name__',None)=='finish_at_native_tap']
        if tails:
            assert len(tails)==1
            layer,key,finish_tail=tails[0]
            late_start,late_end=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(2)]
            early_marks=getattr(run,'parallel_stage_marks',[(begin_body,end_body)])
            assert len(early_marks)==1
            run.parallel_stage_marks=[*early_marks,(late_start,late_end)]
            def measure_tail(module,args,out):
                if not run.armed:return finish_tail(module,args,out)
                side=run.stream or torch.cuda.current_stream(run.device)
                side.wait_stream(torch.cuda.current_stream(run.device))
                late_start.record(side)
                value=finish_tail(module,args,out)
                late_end.record(side)
                return value
            layer._forward_hooks[key]=measure_tail
    forward=target._forward_contiguous
    def measured(*args):
        before.record()
        value=forward(*args)
        after.record()
        return value
    target._forward_contiguous=measured
    vocab_rows=[]
    vocab_events=getattr(run,"vocabulary_events",None)
    projection_rows = []
    projection_events=getattr(run,"full_projection_events",None)
    staged = []
    step=run.step
    times=[]
    gather_rows=[]
    def timed_step():
        step()
        after.synchronize()
        if vocab_events:
            vocab_events[-1].synchronize()
            vocab_rows.append([before.elapsed_time(e) for e in vocab_events])
        if projection_events:
            start,logits,ids=projection_events
            ids.synchronize()
            projection_rows.append([before.elapsed_time(event) for event in (start,logits,ids)])
        times.append(before.elapsed_time(after))
        if hasattr(run,'parallel_stage_marks'):
            pairs=run.parallel_stage_marks
            pairs[-1][1].synchronize()
            staged.append([[before.elapsed_time(a),before.elapsed_time(b)] for a,b in pairs])
        if hasattr(run,'span_ready_markers'):
            ready,h28 = run.span_ready_markers
            ready.synchronize()
            span_slack.append(ready.elapsed_time(h28))
        if measure_overlap:
            end_body.synchronize()
            start = before.elapsed_time(begin_body)
            end = before.elapsed_time(end_body)
            assert end >= start and start >= 0
            overlap.append([start,end,times[-1]])
        if measure_overlap and calls%4==0 and hasattr(run,'gather_traffic_counters'):
            # Read these counters only on the warm-up call, which is not timed.
            skipped,live,_=run.gather_traffic_counters
            saved_counts,live_counts=skipped.tolist(),live.tolist()
            assert len(saved_counts)==len(live_counts) and all(0<=s<=n for s,n in zip(saved_counts,live_counts))
            gather_rows.append((sum(saved_counts),sum(live_counts)))
    run.step=timed_step
    calls=0
    prompts=rows(bench)
    def timed(*args,**kwargs):
        nonlocal calls
        times.clear()
        gather_rows.clear()
        staged.clear()
        projection_rows.clear()
        vocab_rows.clear()
        overlap.clear()
        span_slack.clear()
        res=generate(*args,**kwargs)
        idx,rep=divmod(calls,4)
        calls+=1
        if gather_rows:
            assert rep==0 and len(gather_rows)==len(res.acceptance_lengths) and gather_rows[0][0]==0
            with (folder/'gather-traffic.jsonl').open('a') as f:
                f.write(json.dumps(dict(prompt=prompts[idx]['prompt_hash'],index=prompts[idx]['suite_index'],
                    bytes_per_branch_row=run.gather_traffic_counters[2],skipped_and_live_rows=gather_rows))+'\n')
        if rep:
            assert len(times)==len(res.acceptance_lengths) and min(times)>0
            if hasattr(run,'program') and rep==1:
                ranks={}
                for cycle in res.cycles[:-1]:
                    if cycle['verify_size']!=run.Bk or cycle['produced']!=cycle['accepted_drafts']+1:continue
                    source=cycle['proposal_source']
                    count,accepted=ranks.get(source,(0,0))
                    ranks[source]=[count+1,accepted+cycle['accepted_drafts']]
                with (folder/'proposal-ranks.jsonl').open('a') as f:
                    f.write(json.dumps(dict(prompt=prompts[idx]['prompt_hash'],suite=prompts[idx]['source'],
                        index=prompts[idx]['suite_index'],counts_and_accepted=ranks))+'\n')
            if projection_rows:
                assert len(projection_rows)==len(times)
                assert all(0<=a<=b<=c for a,b,c in projection_rows)
                with (folder/'full-projection.jsonl').open('a') as f:
                    f.write(json.dumps(dict(prompt=prompts[idx]['prompt_hash'],repeat=rep-1,
                        start_logits_ids_ms=projection_rows,verify_ms=times))+'\n')
            if vocab_rows or projection_rows:
                logits_rows=vocab_rows or [[a,b] for a,b,c in projection_rows]
                assert len(logits_rows)==len(times) and all(0<=a<=b for a,b in logits_rows)
                with (folder/'vocabulary-time.jsonl').open('a') as f:
                    f.write(json.dumps(dict(prompt=prompts[idx]['prompt_hash'],repeat=rep-1,
                        start_end_ms=logits_rows,verify_ms=times))+'\n')
            if staged:
                assert len(staged)==len(times)
                with (folder/'drafter-stages.jsonl').open('a') as f:
                    f.write(json.dumps(dict(prompt=prompts[idx]['prompt_hash'],repeat=rep-1,stages=staged,verify=times))+'\n')
            if span_slack:
                assert len(span_slack) == len(times)
                with (folder/'prep-slack.jsonl').open('a') as f:
                    f.write(json.dumps(dict(prompt=prompts[idx]['prompt_hash'],repeat=rep-1,
                                            ms_before_h28=span_slack))+'\n')
            if measure_overlap:
                assert len(overlap)==len(times)
                with (folder/'body-overlap.jsonl').open('a') as f:
                    f.write(json.dumps(dict(prompt=prompts[idx]['prompt_hash'],repeat=rep-1,
                        body_start_end_and_verifier_end_ms=overlap))+'\n')
            record=dict(prompt=prompts[idx]['prompt_hash'],repeat=rep-1,ms=times)
            with (folder/'verify.jsonl').open('a') as f:
                f.write(json.dumps(record)+'\n')
        return res
    return timed

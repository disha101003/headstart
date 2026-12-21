"""Measure autoregressive, sequential and parallel decoding on the selected prompts."""
from contextlib import nullcontext
import fcntl
import gc
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import torch

from headstart.eval.campaign import REPOSITORY
from headstart.runtime.decoding.graphed import StaticTarget
from headstart.eval.telemetry import ThermalMonitor


def ar_control(target, ids, stops, path, monitor=None):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            cached = json.loads(path.read_text())
            if all(len(cached.get(key, [])) == 3 for key in ('decode_seconds', 'request_seconds', 'thermal')):
                return cached
        length=ids.size(1)
        cap=2048-length
        v=StaticTarget(target,2049,1)
        positions=torch.arange(length,device=ids.device)[None]
        v.prefill(ids,positions)
        v.cursor._bind()
        pre=torch.cuda.CUDAGraph()
        with torch.cuda.graph(pre):
            v.cursor._shared.zero_()
            anchor=v._forward(ids,positions).logits[:,-1].argmax(-1)
        pre.replay()
        v.cursor.value=length
        pos=positions[:,-1:].clone()+1
        token=anchor.reshape(1,1).clone()
        v.verify(token,pos,length)
        samples=[]
        request_times=[]
        thermal=[]
        pre_start, pre_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for _ in range(3):
            torch.cuda.synchronize()
            with monitor.measure() if monitor else nullcontext(None) as reading:
                start=perf_counter()
                pre_start.record()
                pre.replay()
                pre_end.record()
                v.cursor.value=length
                emitted=[int(anchor.item())]
                while len(emitted)<cap and emitted[-1] not in stops:
                    at=length+len(emitted)-1
                    pos.fill_(at)
                    token.fill_(emitted[-1])
                    logits=v.verify(token,pos,at).logits
                    emitted.append(int(logits[0,-1].argmax().item()))
                torch.cuda.synchronize()
                elapsed=perf_counter()-start
            request_times.append(elapsed)
            samples.append(elapsed-pre_start.elapsed_time(pre_end)/1000)
            thermal.append(reading)
        result=dict(ids=emitted,decode_seconds=samples,request_seconds=request_times,
                    thermal=thermal,backend='stock SDPA fixed-2048 plain AR CUDA graph',prompt_length=length)
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(result))
        tmp.replace(path)
        return result

def compact(sample,reference,stock):
    ids=sample['ids']
    arrival=sample['arrival_minus_decision_ms']
    return dict(tokens=len(ids), cycles=sample['cycles'], reused=sample['reused'],
                fallback_policy=sample['fallback_policy'],
                eligible=sample['eligible_cycles'], late=sum(t>0 for t in arrival),
                arrivals=len(arrival), ar_match=ids==reference,stock_match=ids==stock,
                seconds=sample['seconds']+sample.get('request_cleanup_seconds',0),
                decode_seconds=sample['seconds']+sample.get('request_cleanup_seconds',0)-sample['prefill_graph_ms']/1000)


def run_benchmark(pair, target, stops, generate, verifier_graphs):
    monitor=ThermalMonitor()
    root=REPOSITORY / 'data/suites'
    output=Path(os.environ['FULL_GRID_OUT'])
    suite=os.environ['STOCK_SUITE']
    arm=os.environ['STOCK_FULL_ARM']
    prompts=list(map(json.loads,(root/(suite+'.jsonl')).open()))
    offset=int(os.environ['STOCK_OFFSET'])
    for prompt_index in range(offset,offset+int(os.environ['STOCK_PROMPTS'])):
        row=prompts[prompt_index]
        path=output/pair/suite
        path.mkdir(parents=True,exist_ok=True)
        dest=path/f'{prompt_index:04}.json'
        data=json.loads(dest.read_text()) if dest.exists() else dict(pair=pair,suite=suite,prompt_hash=row['prompt_hash'],id=row['benchmark_id'],arm=arm,arms={})
        ids=torch.tensor(row['input_ids'],device='cuda:0')[None]
        arpath=output/'ar-e2e-thermal'/pair.split('-')[0]/suite/(row['prompt_hash']+'.json')
        ar=ar_control(target,ids,stops,arpath,monitor)
        data['ar_seconds']=ar['decode_seconds']
        data['ar_request_seconds']=ar['request_seconds']
        data['ar_thermal']=ar['thermal']
        data['timing_shard']=[offset,offset+int(os.environ['STOCK_PROMPTS'])]
        data['ar_tokens']=len(ar['ids'])
        for name,a,b in [('sequential',8,4)]+[(f'{a}+{b}',a,b) for a in (4,8,12) for b in (4,8)]:
            if len(data['arms'].get(name, [])) == 3:
                continue
            mode='sequential' if name=='sequential' else arm
            force_refresh = False
            timed=[]
            for rep in range(4):
                for device in (0,1):torch.cuda.synchronize(device)
                with monitor.measure() if rep else nullcontext(None) as reading:
                    enabled=gc.isenabled()
                    if os.environ['FULL_PACKET']=='1':gc.disable()
                    try:
                        # A peer KV projection can round differently from the native prefix.
                        # Only retry a failed warmup. Keep that policy for every timed repeat.
                        try:
                            sample=generate(ids,mode,perf_counter(),a,b,allow_capture=rep==0, suite=suite, prompt_index=prompt_index, force_refresh=force_refresh)
                        except ValueError as error:
                            if rep or not str(error).startswith("peer-preprojected changed stock fallback tokens"):
                                raise
                            force_refresh = True
                        if force_refresh and not rep:
                            for device in (0, 1):
                                torch.cuda.synchronize(device)
                            verifier_graphs.clear()
                            gc.collect()
                            print("Retrying warmup with stock KV refresh", pair, suite, prompt_index, name, flush=True)
                            sample=generate(ids,mode,perf_counter(),a,b,allow_capture=rep==0, suite=suite, prompt_index=prompt_index, force_refresh=force_refresh)
                    finally:
                        cleanup=perf_counter()
                        if enabled and os.environ['FULL_PACKET']=='1':
                            counts,thresh=gc.get_count(),gc.get_threshold()
                            if counts[0]>=thresh[0]:
                                gc.collect(2 if counts[2]>=thresh[2] else int(counts[1]>=thresh[1]))
                            gc.enable()
                    sample['request_cleanup_seconds']=perf_counter()-cleanup
                if not rep and name=='sequential':
                    data['stock_ids']=sample['ids']
                if rep:
                    record=compact(sample,ar['ids'],data['stock_ids'])
                    record.update(request_seconds=record['seconds'],thermal=reading)
                    timed.append(record)
            data['arms'][name]=timed
            tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(data))
            tmp.replace(dest)
            verifier_graphs.clear()
            gc.collect()
            print('saved',pair,suite,prompt_index,name,flush=True)


def main():
    root = Path(os.environ["FULL_GRID_DIR"])
    phase = os.environ.get("GRID_PHASE", "tasks")
    tasks = json.loads((root / f"{phase}.json").read_text())
    task = tasks[int(os.environ["SLURM_ARRAY_TASK_ID"])]
    os.environ.update(task["opts"])
    os.environ["FULL_PACKET"] = str(int(task["packet"]))

    from headstart.runtime.two_gpu.decode_fixed_early_inputs import main as run_decoder
    run_decoder()

    output = Path(os.environ["FULL_GRID_OUT"])
    with (output / "report.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        report = [sys.executable, "-m", "headstart.eval.benchmark_reports", "two-gpu"]
        subprocess.run(report, check=True)
        if phase == "pre24":
            subprocess.run([*report, "--pre24"], check=True)


if __name__ == "__main__":
    main()

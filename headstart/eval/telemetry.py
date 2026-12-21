"""Capture thermal evidence for single-GPU and peer-GPU benchmarks."""
import subprocess
import os
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path


class ThermalMonitor:
    interval = 0.2

    def __init__(self):
        import torch
        import pynvml as nv
        self.nv = nv
        nv.nvmlInit()
        self.devices = []
        for index in range(2):
            uuid = str(torch.cuda.get_device_properties(index).uuid)
            if not uuid.startswith('GPU-'):
                uuid = 'GPU-' + uuid
            self.devices.append((uuid, nv.nvmlDeviceGetHandleByUUID(uuid)))
        assert self.devices[0][0] != self.devices[1][0]

    def counters(self, handle):
        nv = self.nv
        try:
            fields = nv.nvmlDeviceGetFieldValues(handle, [269, 270])
            return [int(f.value.ullVal) if f.nvmlReturn == nv.NVML_SUCCESS and
                    f.valueType == nv.NVML_VALUE_TYPE_UNSIGNED_LONG_LONG else None for f in fields]
        except nv.NVMLError:
            return [None, None]

    @contextmanager
    def measure(self):
        nv = self.nv
        devices = [dict(uuid=u, cuda_index=i, samples=0, errors=0, sw=False, hw=False)
                   for i, (u, _) in enumerate(self.devices)]
        result = dict(devices=devices, host=socket.gethostname(), job=os.getenv('SLURM_JOB_ID'),
                      start_unix=time.time(), poll_interval_seconds=self.interval)

        def sample():
            for device, (_, handle) in zip(devices, self.devices):
                try:
                    flags = nv.nvmlDeviceGetCurrentClocksThrottleReasons(handle)
                except nv.NVMLError:
                    device['errors'] += 1
                    continue
                device['samples'] += 1
                device['sw'] |= bool(flags & 0x20)
                device['hw'] |= bool(flags & 0x40)

        stop = threading.Event()
        def poll():
            while not stop.wait(self.interval):
                sample()

        before = [self.counters(handle) for _, handle in self.devices]
        sample()
        thread = threading.Thread(target=poll, daemon=True)
        thread.start()
        try:
            yield result
        finally:
            stop.set()
            thread.join()
            sample()
            for device, start, (_, handle) in zip(devices, before, self.devices):
                end = self.counters(handle)
                for index, kind in enumerate(('sw','hw')):
                    a, b = start[index], end[index]
                    delta = b-a if a is not None and b is not None and b >= a else None
                    device[kind+'_thermal_ns'] = delta
                    device[kind] |= bool(delta)
                counters_valid = all(device[k+'_thermal_ns'] is not None for k in ('sw','hw'))
                sampled = device['samples'] >= 2 and not device['errors']
                device['status'] = ('throttled' if device['sw'] or device['hw'] else
                                    'clear' if counters_valid or sampled else 'unknown')
            statuses = {d['status'] for d in devices}
            result['status'] = 'throttled' if 'throttled' in statuses else 'unknown' if 'unknown' in statuses else 'clear'
            result['end_unix'] = time.time()


@contextmanager
def capture(path):
    import torch

    if torch.cuda.device_count()!=1:
        raise RuntimeError('Expected a single visible CUDA device for paired telemetry')
    uuid=str(torch.cuda.get_device_properties(0).uuid)
    identifier=uuid if uuid.startswith('GPU-') else 'GPU-'+uuid
    fields=['timestamp','uuid','temperature.gpu','clocks.current.sm','clocks.current.memory',
            'utilization.gpu','utilization.memory','pstate','power.draw']
    # Both spellings occur across installed NVIDIA driver generations.
    for prefix in ('clocks_event_reasons','clocks_throttle_reasons'):
        flags=[prefix+'.sw_thermal_slowdown',prefix+'.hw_thermal_slowdown']
        command=['nvidia-smi','-i',identifier,'--query-gpu='+','.join(fields+flags),'--format=csv,nounits']
        probe=subprocess.run(command,capture_output=True,text=True)
        if probe.returncode==0 and len(probe.stdout.splitlines())>=2:
            break
    else:
        raise RuntimeError(f'Cannot sample thermal counters for {identifier}: {probe.stdout} {probe.stderr}')
    path=Path(path)
    with path.open('w',buffering=1) as stream, path.with_suffix('.stderr').open('w') as errors:
        # Write a verified initial sample even if the child is interrupted
        # before nvidia-smi flushes its first periodic sample.
        stream.write(probe.stdout)
        stream.flush()
        args=[*command[:-1],'--format=csv,noheader,nounits','-l','5']
        child=subprocess.Popen(['stdbuf','-oL',*args],stdout=stream,stderr=errors)
        try:
            yield path
        finally:
            child.terminate()
            try:
                child.wait(10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    return

"""Measure guarded warm-prompt cases supplied as mode:tokens:cap arguments."""
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

from bandwidth import cool

root = Path(__file__).resolve().parents[2]
runtime = Path.home() / 'local-ai/qwen4-cpu'
work, output = (Path(p).resolve() for p in sys.argv[1:3])
output.mkdir(parents=True, exist_ok=True)
columns = ('mode tokens cap status first_text_s transfer_s state_bytes decode_tps '
           'cpu_prompt gpu_prompt cpu_decode gpu_decode output_sha256 peak_c').split()

with (output / 'prompt.csv').open('a') as report:
    writer = csv.writer(report)
    if report.tell() == 0:
        writer.writerow(columns)
    for case in sys.argv[3:]:
        mode, length, cap = case.split(':')
        if mode not in ('cpu', 'threshold', 'handoff', 'kleidi', 'q4experts', 'q4packed'):
            sys.exit(f'unknown mode {mode}')
        if not 0 < int(cap) <= 640 or not 1 < int(length) <= 2048:
            sys.exit('unsupported cap or prompt length')
        if subprocess.check_output(['powerprofilesctl', 'get'], text=True).strip() != 'balanced':
            sys.exit('Balanced required')
        env = dict(os.environ, LD_LIBRARY_PATH=f'{root}/runtime:{runtime}/llama-tuned/build/bin',
                   INKLING_GUARD_GPU='1', GGML_OP_OFFLOAD_MIN_BATCH='32')
        env.pop('GGML_BACKEND_PATH', None)
        if mode in ('threshold', 'handoff'):
            env['GGML_BACKEND_PATH'] = str(runtime / 'accel-research/ubuntu-vulkan-arm64/llama-b12973/libggml-vulkan.so')
        model = env.get('ENGINE_MODEL', root / 'Inkling-2-Mini-Base-Q4_K_M.gguf')
        cool()
        name = f'{mode}-{length}-{cap}-{time.time_ns()}'
        temperature = work / (name + '.csv')
        command = [sys.executable, root / 'benchmarks/guard.py', '--require-ac', temperature,
                   'uclampset', '-m', '0', '-M', cap, 'taskset', '-c', '6-17',
                   work / 'prompt', mode, length, model]
        with (work / (name + '.log')).open('w') as log:
            run = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=log, text=True)
        with temperature.open() as log:
            peak = max(float(row['peak_cpu_gpu_c']) for row in csv.DictReader(log))
        values = [''] * 9
        if run.returncode == 0:
            fields = run.stdout.strip().split()
            if fields[:3] != ['result', mode, length] or len(fields) != 12:
                raise ValueError(f'unexpected output for {case}: {run.stdout!r}')
            values = fields[3:-1] + [hashlib.sha256(bytes.fromhex(fields[-1])).hexdigest()]
        row = [mode, length, cap, run.returncode, *values, peak]
        writer.writerow(row)
        report.flush()
        print(row, flush=True)

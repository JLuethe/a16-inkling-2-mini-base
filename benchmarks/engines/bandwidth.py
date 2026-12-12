"""Run inside guard.py at cap 640. Each reader uses its own resident allocation."""
import concurrent.futures
import csv
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time


def cool():
    sensors = [z / 'temp' for z in Path('/sys/class/thermal').glob('thermal_zone*')
               if (z / 'type').read_text().startswith(('cpu-', 'cpullc', 'gpu-', 'gpuss-'))]
    deadline = time.monotonic() + 180
    while max(int(sensor.read_text()) for sensor in sensors) > 58000:
        if time.monotonic() >= deadline:
            raise RuntimeError('CPU/GPU sensors stayed above the 58°C start temperature')
        time.sleep(.5)


def trial(work, configs):
    cool()
    processes = []
    try:
        for config in configs:
            env = os.environ.copy()
            if config in ('cpu0', 'cpu6'):
                first, count = ('0', '6') if config == 'cpu0' else ('6', '12')
                command = [work/'stream', 'cpu', first, count]
            else:
                memory, width, loads, lanes = config.split(':')
                shader = work / f'{width}-{loads}-{lanes}.spv'
                command = ['taskset', '-c', '0', work/'stream', 'gpu', shader, width, loads, lanes]
                env.pop('STREAM_MEM', None)
                if memory != 'auto':
                    env['STREAM_MEM'] = memory
            reader = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True, env=env)
            processes.append(reader)
            if reader.stdout.readline().strip() != 'ready':
                raise RuntimeError(reader.stderr.read())

        start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor() as pool:
            jobs = [pool.submit(p.communicate, f'{start+.8}\n', timeout=15) for p in processes]
            outputs = [job.result() for job in jobs]
        rates = []
        for reader, (stdout, stderr) in zip(processes, outputs):
            if reader.returncode:
                raise RuntimeError(stderr)
            passes = [(float(a), float(b), int(n))
                      for a, b, n in (line.split() for line in stdout.splitlines())]
            begin, end = start + .15, start + .70
            if not passes or passes[0][0] > begin or passes[-1][1] < end:
                raise RuntimeError('reader missed the shared measurement window')
            # Prorate the first and last pass to the intersection of the measurement windows.
            total = sum(n * max(0, min(b, end) - max(a, begin)) / (b-a) for a, b, n in passes)
            rates.append(total / (end-begin) / 1e9)
        return rates, outputs[-1][1]
    finally:
        for reader in processes:
            if reader.poll() is None:
                reader.kill()
            reader.wait()


def main():
    if subprocess.check_output(['powerprofilesctl', 'get'], text=True).strip() != 'balanced':
        sys.exit('Balanced required')
    work, output = (Path(p).resolve() for p in sys.argv[1:3])
    output.mkdir(exist_ok=True, parents=True)
    with (output / 'bandwidth.csv').open('x') as report:
        writer = csv.writer(report)
        writer.writerow(['test', 'source_1', 'source_2', 'GB_s_1', 'GB_s_2', 'total_GB_s'])

        def run(tag, configs):
            rates, info = trial(work, configs)
            writer.writerow([tag, configs[0], configs[1] if len(configs) > 1 else '', round(rates[0], 3),
                             round(rates[1], 3) if len(rates) > 1 else '', round(sum(rates), 3)])
            report.flush()
            print(tag, configs, [round(x, 1) for x in rates], flush=True)
            return rates, info

        _, info = run('probe', ['auto:4:16:128'])
        (output / 'memory.txt').write_text(info)
        types = [int(i) for i, flags in re.findall(r'type=(\d+) flags=(\d+)', info) if int(flags) & 2]
        scores = {}
        for memory in types:
            for shape in ('1:32:128', '4:16:128', '4:32:128', '4:64:256'):
                config = f'{memory}:{shape}'
                scores[config] = statistics.median(run('screen', [config])[0][0] for _ in range(2))
        best = max(scores, key=scores.get)
        cases = [['cpu6'], ['cpu0'], [best], ['cpu6', 'cpu0'], ['cpu6', best]]
        for rep in range(3):
            for case in cases if rep % 2 == 0 else reversed(cases):
                run('matched', case)


if __name__ == '__main__':
    main()

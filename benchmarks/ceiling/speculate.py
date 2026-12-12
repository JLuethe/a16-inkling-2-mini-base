"""Probe greedy verification and prompt lookup with a disposable one-loop draft GGUF."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from compare import LIB, PROMPTS, ROOT

ORIGINAL = ROOT / "Inkling-2-Mini-Base-Q4_K_M.gguf"


def make_draft(path):
    # A Btrfs copy-on-write clone shares the large immutable weight extents.
    subprocess.run(["cp", "--reflink=always", "--", ORIGINAL, path], check=True)
    with path.open("r+b") as f:
        header = f.read(1 << 20)
        for key, tag, old, new in [("count", 4, struct.pack("<I", 3), struct.pack("<I", 1)),
                                   ("varying", 7, b"\x00", b"\x01")]:
            name = ("inkling2_loop.loop." + key).encode()
            field = struct.pack("<Q", len(name)) + name + struct.pack("<I", tag) + old
            if header.count(field) != 1:
                raise ValueError("unexpected serialized Inkling loop metadata")
            f.seek(header.index(field) + len(field) - len(old))
            f.write(new)


def run(mode, work, output):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    args = [str(LIB / "llama-server"), "-m", str(ORIGINAL), "--offline", "--device", "none",
            "-ngl", "0", "--no-repack", "-t", "12", "-tb", "12", "--cpu-range", "6-17",
            "--cpu-strict", "1", "--cpu-range-batch", "6-17", "--cpu-strict-batch", "1",
            "-c", "2048", "--host", "127.0.0.1", "--port", str(port), "--parallel", "1",
            "--spec-type", mode]
    env = dict(os.environ, LD_LIBRARY_PATH=f"{ROOT}/runtime:{LIB}")
    if mode == "draft-simple":
        draft = work / "loop1.gguf"
        make_draft(draft)
        source = LIB.parent.parent
        hook = work / "draft-pool.so"
        subprocess.run(["c++", "-std=c++17", "-O2", "-shared", "-fPIC", f"-I{source}/include",
                        f"-I{source}/ggml/include", HERE / "draft-pool.cpp", "-ldl", "-o", hook], check=True)
        env["LD_PRELOAD"] = str(hook)
        args.extend(["--spec-draft-model", str(draft), "--spec-draft-device", "none",
                     "--spec-draft-ngl", "0", "--spec-draft-n-max", "3", "--spec-draft-n-min", "1",
                     "--spec-draft-threads", "12", "--spec-draft-threads-batch", "12",
                     "--spec-draft-cpu-range", "6-17", "--spec-draft-cpu-strict", "1"])
    url = f"http://127.0.0.1:{port}"
    with (output / f"spec-{mode}.log").open("w") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=log, env=env)
        try:
            for _ in range(2400):
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited with {proc.returncode}, see {log.name}")
                try:
                    with urlopen(url + "/health", timeout=1) as resp:
                        if resp.status == 200: break
                except (URLError, TimeoutError): pass
                time.sleep(.1)
            else:
                raise TimeoutError("server startup timed out")
            results = []
            for label in ("prose", "code"):
                payload = dict(prompt=PROMPTS[label], n_predict=96, temperature=0, seed=42,
                               ignore_eos=True, cache_prompt=False)
                req = Request(url + "/completion", data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
                start = time.monotonic()
                with urlopen(req, timeout=90) as resp:
                    reply = json.load(resp)
                results.append(dict(prompt=label, wall_s=time.monotonic()-start, timings=reply["timings"],
                                    sha256=hashlib.sha256(reply["content"].encode()).hexdigest()))
                (output / f"spec-{mode}.json").write_text(json.dumps(results, indent=2)+"\n")
                print(mode, label, results[-1]["timings"], flush=True)
        finally:
            if proc.poll() is None: proc.terminate()
            try: proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("none", "ngram-simple", "draft-simple"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        run(args.mode, Path(temp), args.output)

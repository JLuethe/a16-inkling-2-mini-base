"""Rebuild the project-local CPU backend from the existing pinned llama.cpp build."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path.home() / "local-ai/qwen4-cpu/llama-tuned"
BUILD = SOURCE / "build"
ORIGINAL = SOURCE / "ggml/src/ggml-cpu/unary-ops.cpp"
REVISION = "59b716523f1ba73be12a9f0f51eb4c072b7fa523"

def main():
    head = subprocess.check_output(["git", "-C", SOURCE, "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        raise SystemExit(f"This patch targets llama.cpp {REVISION}; found {head}")
    entries = json.loads((BUILD / "compile_commands.json").read_text())
    entry = next(e for e in entries if Path(e["file"]) == ORIGINAL)
    target = "bin/libggml-cpu.so.1.1.1"
    link = next(line for line in (BUILD / "build.ninja").read_text().splitlines()
                if line.startswith(f"build {target}: CXX_SHARED_LIBRARY_LINKER"))
    objects = shlex.split(link.partition(" |")[0])[3:]
    output_dir = ROOT / "runtime"
    output_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as temp:
        work = Path(temp)
        patched = work / ORIGINAL.name
        subprocess.run(["patch", "--batch", "--fuzz=0", "-o", patched, ORIGINAL,
                        ROOT / "patches/wide-unary.patch"], check=True)
        compile_cmd = shlex.split(entry["command"])
        output_index = compile_cmd.index("-o") + 1
        old_object = compile_cmd[output_index]
        new_object = str(work / "unary-ops.o")
        compile_cmd[output_index] = new_object
        compile_cmd[compile_cmd.index(str(ORIGINAL))] = str(patched)
        subprocess.run(compile_cmd + ["-I" + str(ORIGINAL.parent)], cwd=BUILD, check=True)
        objects[objects.index(old_object)] = new_object
        lib = work / "libggml-cpu.so.1"
        subprocess.run(["c++", "-shared", "-Wl,-soname,libggml-cpu.so.1",
                        "-Wl,-rpath," + str(BUILD / "bin"), "-o", lib, *objects,
                        "bin/libggml-base.so.1.1.1", "_deps/kleidiai-build/libkleidiai.a"],
                       cwd=BUILD, check=True)
        os.replace(lib, output_dir / lib.name)

if __name__ == "__main__":
    main()

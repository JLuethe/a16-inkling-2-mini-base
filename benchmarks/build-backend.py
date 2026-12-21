"""Rebuild the project-local CPU backend from the existing pinned llama.cpp build."""
import argparse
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

def compile_patched(entries, objects, work, original, patch):
    patched = work / original.name
    subprocess.run(["patch", "--batch", "--fuzz=0", "-o", patched, original, ROOT / "patches" / patch], check=True)
    entry = next(e for e in entries if Path(e["file"]) == original)
    cmd = shlex.split(entry["command"])
    index = cmd.index("-o") + 1
    old_object = cmd[index]
    cmd[index] = str(work / (original.name + ".o"))
    cmd[cmd.index(str(original))] = str(patched)
    subprocess.run(cmd + ["-I" + str(original.parent)], cwd=BUILD, check=True)
    objects[objects.index(old_object)] = cmd[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-small", action="store_true", help="build the serial stretch experiment in runtime/grouped")
    parser.add_argument("--route", action="store_true", help="build isolated one-token routed projections")
    parser.add_argument("--route-v2", action="store_true", help="build the isolated dynamic routing module")
    parser.add_argument("--general", action="store_true", help="build only the generic direct-ID candidate")
    args = parser.parse_args()
    if args.general:
        args.route=True
    if args.route_v2:
        args.route=True
    if args.route and args.group_small:
        parser.error("select one experiment")
    head = subprocess.check_output(["git", "-C", SOURCE, "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        raise SystemExit(f"This patch targets llama.cpp {REVISION}; found {head}")
    entries = json.loads((BUILD / "compile_commands.json").read_text())
    target = "bin/libggml-cpu.so.1.1.1"
    link = next(line for line in (BUILD / "build.ninja").read_text().splitlines()
                if line.startswith(f"build {target}: CXX_SHARED_LIBRARY_LINKER"))
    objects = shlex.split(link.partition(" |")[0])[3:]
    output_dir = ROOT / "runtime"
    if args.group_small:
        output_dir = output_dir / "grouped"
    if args.route:
        output_dir=output_dir / ("general" if args.general else "route-v2" if args.route_v2 else "route")
    if args.route_v2 and os.getenv("INK_WEIGHTED_BUILD"):
        output_dir=ROOT/"runtime/weighted"
    if args.route and os.getenv("INK_PREDICT_BUILD"):
        output_dir=ROOT/"runtime/predict"
    if os.getenv("INK_PRIVATE_BUILD"):
        output_dir=Path(os.environ["INK_PRIVATE_BUILD"]).resolve()
        output_dir.mkdir(parents=True)
    else:
        output_dir.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as temp:
        work = Path(temp)
        if not args.general:
            compile_patched(entries, objects, work, ORIGINAL, "wide-unary.patch")
        if args.group_small:
            compile_patched(entries, objects, work, ORIGINAL.with_name("ggml-cpu.c"), "group-small.patch")
        if args.route:
            unit=ORIGINAL.with_name("ggml-cpu.c")
            text=unit.read_text()
            pos=text.index("    if (ith == 0) {\n        // initialize matrix_row_counts",text.index("static void ggml_compute_forward_mul_mat_id("))
            patched=work/unit.name
            header=ROOT/"benchmarks"/("route-v2.h" if args.route_v2 else "route-decode.h")
            if os.getenv("INK_PREDICT_BUILD"):header=ROOT/"runtime/predict-route.h"
            if args.general:header=Path(os.environ.get("INK_GENERAL_HEADER",ROOT/"runtime/general-route.h"))
            patched.write_text(text[:pos]+header.read_text()+text[pos:])
            entry=next(e for e in entries if Path(e["file"])==unit)
            cmd=shlex.split(entry["command"])
            idx=cmd.index("-o")+1
            obj=objects.index(cmd[idx])
            objects[obj]=cmd[idx]=str(work/"route.o")
            cmd[cmd.index(str(unit))]=str(patched)
            subprocess.run(cmd+["-I"+str(unit.parent)],cwd=BUILD,check=True)
        lib = work / "libggml-cpu.so.1"
        subprocess.run(["c++", "-shared", "-Wl,-soname,libggml-cpu.so.1",
                        "-Wl,-rpath," + str(BUILD / "bin"), "-o", lib, *objects,
                        "bin/libggml-base.so.1.1.1", "_deps/kleidiai-build/libkleidiai.a"],
                       cwd=BUILD, check=True)
        os.replace(lib, output_dir / lib.name)

if __name__ == "__main__":
    main()

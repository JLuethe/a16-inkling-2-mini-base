"""Build an instrumented CPU backend in runtime-trace/ for barrier timing.

It is the project backend (wide-unary patch) plus timing hooks in the graph
loop of the pinned checkout's ggml-cpu.c, including that checkout's local
changes. Tracing is active only when INKLING_BARRIER_TRACE names an output CSV.
"""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SOURCE = Path.home() / "local-ai/qwen4-cpu/llama-tuned"
BUILD = SOURCE / "build"
CPU_DIR = SOURCE / "ggml/src/ggml-cpu"
REVISION = "59b716523f1ba73be12a9f0f51eb4c072b7fa523"

# (anchor, text to insert after the anchor); each anchor must occur exactly once.
HOOKS = [
    ('#include "tiled/tiled.h"\n', '#include "barrier-trace.h"\n'),
    ("""        /*.use_ref    =*/ cplan->use_ref,
    };
""", """    const int bt = bt_on() && params.nth <= BT_MAX_THREADS;
    int bt_seq = 0;
    const struct ggml_tensor * bt_tail = NULL;
    if (bt && state->ith == 0) bt_graph_begin(cgraph, params.nth);
"""),
    ("""        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
""", """        if (bt) bt_mark_start(bt_seq, state->ith);
        const struct ggml_tensor * bt_node = node;
"""),
    ("""            ggml_compute_forward(&params, node);
        }
""", """        if (bt) bt_mark_done(bt_seq, state->ith);
        bt_tail = bt_node;
"""),
    ("""            ggml_barrier(state->threadpool);
        }
    }
""", ""),
]

def instrument(text):
    for anchor, insert in HOOKS:
        if text.count(anchor) != 1:
            raise SystemExit(f"anchor not unique: {anchor!r}")
    for anchor, insert in HOOKS[:4]:
        text = text.replace(anchor, anchor + insert)
    # The barrier anchor: aggregate on thread 0 right after it, then advance.
    old = """            ggml_barrier(state->threadpool);
        }
    }
"""
    new = """            ggml_barrier(state->threadpool);
            if (bt && state->ith == 0) bt_after_barrier(bt_node, bt_seq);
            bt_tail = NULL;
        }
        bt_seq++;
    }
"""
    text = text.replace(old, new)
    end = """#endif

    ggml_barrier(state->threadpool);
"""
    if text.count(end) != 1:
        raise SystemExit("final barrier anchor not unique")
    return text.replace(end, end + """    if (bt && state->ith == 0) {
        if (bt_tail) bt_after_barrier(bt_tail, bt_seq - 1);
        bt_graph_end();
    }
""")

def compile_one(entries, source, replacement, work):
    entry = next(e for e in entries if Path(e["file"]) == source)
    cmd = shlex.split(entry["command"])
    i = cmd.index("-o") + 1
    old_obj, new_obj = cmd[i], str(work / (source.name + ".o"))
    cmd[i] = new_obj
    cmd[cmd.index(str(source))] = str(replacement)
    subprocess.run(cmd + ["-I" + str(CPU_DIR), "-I" + str(HERE)], cwd=BUILD, check=True)
    return old_obj, new_obj

def main():
    head = subprocess.check_output(["git", "-C", SOURCE, "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        raise SystemExit(f"expected llama.cpp {REVISION}; found {head}")
    entries = json.loads((BUILD / "compile_commands.json").read_text())
    target = "bin/libggml-cpu.so.1.1.1"
    link = next(l for l in (BUILD / "build.ninja").read_text().splitlines()
                if l.startswith(f"build {target}: CXX_SHARED_LIBRARY_LINKER"))
    objects = shlex.split(link.partition(" |")[0])[3:]
    out_dir = ROOT / "runtime-trace"
    out_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as temp:
        work = Path(temp)
        unary = work / "unary-ops.cpp"
        subprocess.run(["patch", "--batch", "--fuzz=0", "-o", unary, CPU_DIR / "unary-ops.cpp",
                        ROOT / "patches/wide-unary.patch"], check=True)
        cpu = work / "ggml-cpu.c"
        cpu.write_text(instrument((CPU_DIR / "ggml-cpu.c").read_text()))
        for src, repl in ((CPU_DIR / "unary-ops.cpp", unary), (CPU_DIR / "ggml-cpu.c", cpu)):
            old, new = compile_one(entries, src, repl, work)
            objects[objects.index(old)] = new
        lib = work / "libggml-cpu.so.1"
        subprocess.run(["c++", "-shared", "-Wl,-soname,libggml-cpu.so.1",
                        "-Wl,-rpath," + str(BUILD / "bin"), "-o", lib, *objects,
                        "bin/libggml-base.so.1.1.1", "_deps/kleidiai-build/libkleidiai.a"],
                       cwd=BUILD, check=True)
        os.replace(lib, out_dir / lib.name)
    print(out_dir / "libggml-cpu.so.1")

if __name__ == "__main__":
    main()

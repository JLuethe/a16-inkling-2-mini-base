"""Rebase the audited direct-ID branch onto a supplied CPU source for review."""
from pathlib import Path
import difflib
import subprocess
import sys

path = 'ggml/src/ggml-cpu/ggml-cpu.c'
patch = Path(__file__).with_name('general.patch')
src = Path(sys.argv[1])
old = src.read_text()
new = subprocess.check_output(['patch','--batch','--forward','--silent','--fuzz=0','-o','-',src,patch],text=True)
begin = new.index('    // For one token, partition the requested projection matrices directly.')
end = new.index('    if (ith == 0) {\n        // initialize matrix_row_counts',begin)
body = new[begin:end]
if (new[:begin]+new[end:] != old or body.count('getenv("GGML_CPU_DIRECT_ID")') != 1
        or 'dst->type==GGML_TYPE_F32' not in body or 'src1->type==GGML_TYPE_F32' not in body):
    raise ValueError('unexpected routing patch')
body = body.replace(' && getenv("GGML_CPU_DIRECT_ID")','')
if 'getenv' in body:
    raise ValueError('review switch')
new = new[:begin] + '#ifdef GGML_CPU_EXPERIMENTAL_DIRECT_ID\n' + body + '#endif\n' + new[end:]
sys.stdout.writelines(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+path,'b/'+path))

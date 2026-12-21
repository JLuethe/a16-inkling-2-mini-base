"""Build an isolated, shape-general, single-token CPU patch from the original direct route."""
from pathlib import Path
import difflib,subprocess
root=Path.home()/'local-ai/qwen4-cpu/llama-tuned'
pin='59b716523f1ba73be12a9f0f51eb4c072b7fa523'
path='ggml/src/ggml-cpu/ggml-cpu.c'
old=subprocess.check_output(['git','-C',root,'show',pin+':'+path],text=True)
body=Path('benchmarks/route-decode.h').read_text()
body=body.replace('One token only. Partition the eight requested','For one token, partition the requested').replace('n_ids==8 && n_as==128','n_ids>0 && n_ids<=16 && n_as>=n_ids && ne01>0').replace('ne11==8','ne11==n_ids')
body=body.replace('!params->use_ref && getenv("INKLING_ROUTE")','!params->use_ref && ggml_is_contiguous(dst) && getenv("GGML_CPU_DIRECT_ID")')
body=body[:body.index('        static int reported')]+body[body.index('        ggml_vec_dot_t dot'):]
pos=old.index('    if (ith == 0) {\n        // initialize matrix_row_counts',old.index('static void ggml_compute_forward_mul_mat_id('))
new=old[:pos]+body+old[pos:]
patch=''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+path,'b/'+path))
Path('benchmarks/general.patch').write_text(patch.replace('\n \n','\n\n'))
Path('runtime').mkdir(exist_ok=True)
instrumented=body.replace('        ggml_barrier(params->threadpool);','        if(!ith) fprintf(stderr,"direct_id_entered\\n");\n        ggml_barrier(params->threadpool);')
Path('runtime/general-route.h').write_text(instrumented)

"""Build an isolated, shape-general, single-token CPU patch from the original direct route."""
from pathlib import Path
import difflib,subprocess,os
root=Path.home()/'local-ai/qwen4-cpu/llama-tuned'
pin='59b716523f1ba73be12a9f0f51eb4c072b7fa523'
path='ggml/src/ggml-cpu/ggml-cpu.c'
old=subprocess.check_output(['git','-C',root,'show',pin+':'+path],text=True)
body=Path('benchmarks/route-decode.h').read_text()
body=body.replace('One token only. Partition the eight requested','For one token, partition the requested').replace('n_ids==8 && n_as==128','n_ids>0 && n_ids<=16 && n_as>=n_ids && ne01>0').replace('ne11==8','ne11==n_ids')
body=body.replace('!params->use_ref && getenv("INKLING_ROUTE")','!params->use_ref && ggml_is_contiguous(dst) && getenv("GGML_CPU_DIRECT_ID")')
body=body[:body.index('        static int reported')]+body[body.index('        ggml_vec_dot_t dot'):]
# A repeated expert may trigger a tiled multi-row reduction. Preserve that path.
body=body.replace('    if(n_ids>0', '    bool direct_id = n_ids>0',1)
body=body.replace('getenv("GGML_CPU_DIRECT_ID")){', """getenv("GGML_CPU_DIRECT_ID");
    if (direct_id) {
        int32_t seen[16];
        for (int j = 0; j < n_ids && direct_id; ++j) {
            memcpy(&seen[j], (const char *) ids->data + j*ids->nb[0], sizeof(int32_t));
            for (int i = 0; i < j; ++i) {
                if (seen[j] >= 0 && seen[i] == seen[j]) {
                    direct_id = false;
                    break;
                }
            }
        }
    }
    if (direct_id) {""")
assert 'bool direct_id' in body and 'seen[16]' in body
pos=old.index('    if (ith == 0) {\n        // initialize matrix_row_counts',old.index('static void ggml_compute_forward_mul_mat_id('))
new=old[:pos]+body+old[pos:]
patch=''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+path,'b/'+path))
patch=patch.replace('\n \n','\n\n')
target=Path('benchmarks/general.patch')
if os.getenv('INK_GENERAL_HEADER'):
    if target.read_text()!=patch:
        raise ValueError('patch out of date')
else:
    target.write_text(patch)
Path('runtime').mkdir(exist_ok=True)
instrumented=body.replace('        ggml_barrier(params->threadpool);','        if(!ith) fprintf(stderr,"direct_id_entered\\n");\n        ggml_barrier(params->threadpool);')
Path(os.environ.get('INK_GENERAL_HEADER','runtime/general-route.h')).write_text(instrumented)

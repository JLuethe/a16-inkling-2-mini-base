"""Compile the candidate's actual dispatch predicate in isolation."""
from pathlib import Path
import subprocess
import tempfile
import os

lines=Path('benchmarks/general.patch').read_text().splitlines()
code='\n'.join(l[1:] for l in lines if l.startswith('+') and not l.startswith('+++'))
start=code.index('bool direct_id')
predicate=code[start:code.index(';',start)+1]
program='''#include "ggml.h"
#include <assert.h>
#include <stdlib.h>
struct params {bool use_ref;};
static bool allowed(enum ggml_type output) {
    struct ggml_tensor a={.type=GGML_TYPE_F32},b={.type=output},i={.type=GGML_TYPE_I32};
    i.ne[1]=1;
    struct ggml_tensor *src1=&a,*dst=&b,*ids=&i;
    struct params p={0},*params=&p;
    int n_ids=8,n_as=128,ne01=512,ne12=1,ne13=1,ne03=1,ne11=1,type=GGML_TYPE_Q4_K;
    // Model the permissive contiguous case for every output type.
    #define ggml_is_contiguous(x) true
    '''+predicate+'''
    return direct_id;
}
int main(void){
    assert(allowed(GGML_TYPE_F32));
    assert(!allowed(GGML_TYPE_F16));
    assert(!allowed(GGML_TYPE_BF16));
    return 0;
}
'''
with tempfile.TemporaryDirectory() as t:
    path=Path(t)/'predicate'
    inc=Path(os.environ['V1'])/'llama.cpp/ggml/include'
    subprocess.run(['cc','-std=c11','-Wall','-Werror','-I',inc,'-x','c','-','-o',path],
                   text=True,input=program,check=True)
    subprocess.run([path],env={**os.environ,'GGML_CPU_DIRECT_ID':'1'},check=True)
print('three output guards passed')

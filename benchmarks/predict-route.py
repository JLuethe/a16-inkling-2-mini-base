"""Insert a small per-matrix history into an isolated single-token decoder."""
from pathlib import Path
s=Path('benchmarks/route-decode.h').read_text()
i=s.index('        ggml_barrier')
j=s.index('        ggml_vec_dot_t dot=',i)
s=s[:i]+'''        // The prediction is made before inspecting the fresh ID tensor.
        // Integer keys only. Never dereference a previous matrix address.
        typedef struct { uintptr_t key; int last[8],prior[8]; } route_record;
        static _Thread_local route_record history[512];
        const uintptr_t key=(uintptr_t)src0->data;
        unsigned h=((key>>12)^(key>>21)^(key>>30))&511;
        for(int probe=0;probe<8 && history[h].key && history[h].key!=key;probe++)
            h=(h+1)&511;
        route_record *record=history+h;
        const int depth=getenv("INK_LINES")?atoi(getenv("INK_LINES")):0;
        const bool issued=depth>0 && depth<=32 && record->key==key && nth==4;
        if(issued){
            for(int j=ith*2;j<ith*2+2;j++){
                int id=record->last[j];
                if(id<0 || id>=n_as || id!=record->prior[j])continue;
                const char *p=(const char *)src0->data+id*nb02;
                for(size_t off=0;off<(size_t)depth*64 && off<nb01;off+=64)
                    __builtin_prefetch(p+off,0,1);
            }
        }
        ggml_barrier(params->threadpool);
        if(nth==4 && depth>0){
            for(int j=ith*2;j<ith*2+2;j++){
                int32_t id;
                memcpy(&id,(const char *)ids->data+j*ids->nb[0],sizeof id);
                record->prior[j]=record->key==key?record->last[j]:-1;
                record->last[j]=id;
            }
            record->key=key;
        }
''' +s[j:]
Path('runtime/predict-route.h').write_text(s)

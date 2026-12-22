"""Instrument the isolated direct path with an explicit, optional order tensor."""
from pathlib import Path
import sys

src=Path('benchmarks/route-decode.h').read_text()
src=src.replace('        static int reported=0;', '''        // Private graph ABI. All physical addresses still follow the original slot.
        const struct ggml_tensor *plan=dst->src[4];
        GGML_ASSERT(plan && plan->type==GGML_TYPE_I32 && ggml_nelements(plan)==8 && ggml_is_contiguous(plan));
        int32_t order[8];
        memcpy(order,plan->data,sizeof order);
        unsigned mask=0;
        for(int j=0;j<8;j++){
            GGML_ASSERT(order[j]>=0 && order[j]<8);
            mask|=1u<<order[j];
        }
        GGML_ASSERT(mask==255);
        if(ith==0)fprintf(stderr,"slot_route\\n");
        static int reported=0;''')
src=src.replace('!params->use_ref && getenv', 'dst->src[4] && ggml_is_contiguous(dst) && !params->use_ref && getenv')
src=src.replace('const int slot=chunk/per;', 'const int ordinal=chunk/per, slot=order[ordinal];')
src=src.replace('(slot+1)*per','(ordinal+1)*per').replace('next-slot*per','next-ordinal*per')
assert src.count('ordinal')==4 and 'mask==255' in src
src=src.replace('if(ith==0)fprintf','if(ith==0 && !getenv("SLOT_QUIET"))fprintf')
src=src.replace('        ggml_barrier(params->threadpool);', """        bool mixed=nth==4 && getenv("SLOT_CAPACITY");
        if(mixed){
            int cpu=sched_getcpu();
            matrix_row_counts[ith]=(cpu>=0 && cpu<6)?584:1024;
        }
        ggml_barrier(params->threadpool);""")
src=src.replace('const int64_t start=per*n_ids*ith/nth, end=per*n_ids*(ith+1)/nth;', """int64_t before=ith,after=ith+1,total=nth;
        if(mixed){
            before=total=0;
            for(int i=0;i<nth;i++){
                if(i<ith)before+=matrix_row_counts[i];
                total+=matrix_row_counts[i];
            }
            after=before+matrix_row_counts[ith];
        }
        const int64_t start=per*n_ids*before/total, end=per*n_ids*after/total;""")
assert 'before/total' in src and 'sched_getcpu' in src
src=src.replace('        bool mixed=', """        bool dynamic=getenv("SLOT_DYNAMIC")!=NULL;
        atomic_int *cursor=(atomic_int *)atomic_current_chunk;
        if(dynamic && !ith)atomic_store_explicit(cursor,0,memory_order_relaxed);
        int hints=0;
        if(dst->src[5]){
            GGML_ASSERT(dst->src[5]->type==GGML_TYPE_I32 && ggml_nelements(dst->src[5])==1);
            memcpy(&hints,dst->src[5]->data,sizeof hints);
        }
        bool mixed=""")
src=src.replace('const int64_t start=per*n_ids*before/total, end=per*n_ids*after/total;', """for(;;){
        int64_t start=dynamic?atomic_fetch_add_explicit(cursor,8,memory_order_relaxed):per*n_ids*before/total;
        if(start>=per*n_ids)break;
        int64_t end=dynamic?MIN(start+8,per*n_ids):per*n_ids*after/total;""")
src=src.replace('        ggml_compute_forward_mul_mat_id_scale', """        if(!dynamic)break;
        }
        ggml_compute_forward_mul_mat_id_scale""")
src=src.replace('for(int64_t r=row;r<limit;r++) dot(ne00,out+r,0,weight+r*nb01,0,input,0,1);', """for(int64_t r=row;r<limit;r++){
                    if((hints&(1<<slot)) && r+4<limit)__builtin_prefetch(weight+(r+4)*nb01,0,1);
                    dot(ne00,out+r,0,weight+r*nb01,0,input,0,1);
                }""")
assert '__builtin_prefetch' in src and 'atomic_fetch_add_explicit' in src
Path(sys.argv[1]).write_text(src)

    // One token only. Partition the eight requested projection matrices directly.
    if(n_ids==8 && n_as==128 && ids->ne[1]==1 && ids->type==GGML_TYPE_I32 &&
       ne12==1 && ne13==1 && ne03==1 && (ne11==1 || ne11==8) &&
       src1->type==GGML_TYPE_F32 && dst->type==GGML_TYPE_F32 && (type==GGML_TYPE_Q4_0 || type==GGML_TYPE_Q4_K || type==GGML_TYPE_Q5_0 || type==GGML_TYPE_Q6_K) &&
       !params->use_ref && getenv("INKLING_ROUTE")){
        // The generic ID operator already reserves aligned scratch for counts and chunks.
        const bool dynamic=getenv("INK_DYNAMIC")!=NULL;
        const bool ordered=getenv("INK_ORDERED")!=NULL;
        // X2 experiment. Each worker publishes a snapshot before the existing barrier.
        const bool weighted=getenv("INK_WEIGHTED") && nth<=32 && !dynamic;
        if(weighted){
            int cpu=sched_getcpu();
            matrix_row_counts[16+ith]=(cpu>=0 && cpu<6)?584:1024;
        }
        const int distance=getenv("INK_PREFETCH")?atoi(getenv("INK_PREFETCH")):0;
        // Only hint complete rows within a contiguous, non-overlapping expert arena.
        const size_t arena=ggml_nbytes(src0);
        const bool safe_hint=distance>0 && ne01>0 && nb01>0 && nb02>0 &&
            ggml_is_contiguous(src0) && (size_t)ne01<=nb02/nb01 &&
            (size_t)n_as<=arena/nb02;
        atomic_int *cursor=(atomic_int *)atomic_current_chunk;
        if(ith==0){
            if(dynamic) atomic_store_explicit(cursor,0,memory_order_relaxed);
            for(int j=0;j<n_ids;j++){
                int32_t id;
                memcpy(&id,(const char *)ids->data+j*ids->nb[0],sizeof id);
                GGML_ASSERT(id>=-1 && id<n_as);
                matrix_row_counts[j]=id;
                int pos=j;
                while(ordered && pos && matrix_row_counts[matrix_row_counts[n_ids+pos-1]]>id){
                    matrix_row_counts[n_ids+pos]=matrix_row_counts[n_ids+pos-1];
                    pos--;
                }
                matrix_row_counts[n_ids+pos]=j;
            }
        }
        ggml_barrier(params->threadpool);
        static _Thread_local int reported=0;
        if(ith==0 && !reported++){
            fprintf(stderr,"inkling_route %d %ld %ld\n",type,(long)ne00,(long)ne01);
        }
        ggml_vec_dot_t dot=type_traits_cpu[type].vec_dot;
        const size_t stride=ggml_row_size(vec_dot_type,ne10);
        const int64_t per=(ne01+15)/16;
        const int64_t total=per*n_ids;
        int64_t before=ith,after=ith+1,denom=nth;
        if(weighted){
            before=denom=0;
            for(int i=0;i<nth;i++){
                const int64_t capacity=matrix_row_counts[16+i];
                if(i<ith)before+=capacity;
                denom+=capacity;
            }
            after=before+matrix_row_counts[16+ith];
        }
        const int grain=4;
        for(;;){
        const int64_t start=dynamic?atomic_fetch_add_explicit(cursor,grain,memory_order_relaxed):total*before/denom;
        if(start>=total) break;
        const int64_t end=dynamic?MIN(total,start+grain):total*after/denom;
        for(int64_t chunk=start;chunk<end;){
            const int ordinal=chunk/per;
            const int slot=matrix_row_counts[n_ids+ordinal];
            const int64_t row=(chunk%per)*16;
            const int64_t next=MIN(end,(ordinal+1)*per);
            const int64_t limit=MIN(ne01,(next-ordinal*per)*16);
            const int expert=matrix_row_counts[slot];
            float *out=(float *)((char *)dst->data+slot*nb1);
            if(expert==-1){
                memset(out+row,0,(limit-row)*sizeof(float));
            }else{
                const char *weight=(const char *)src0->data+expert*nb02;
                const char *input=(const char *)params->wdata+(slot%ne11)*stride;
                for(int64_t r=row;r<limit;r++){
                    if(safe_hint && distance<ne01-r)
                        __builtin_prefetch(weight+(r+distance)*nb01,0,1);
                    dot(ne00,out+r,0,weight+r*nb01,0,input,0,1);
                }
            }
            chunk=next;
        }
        if(!dynamic)break;
        }
        ggml_compute_forward_mul_mat_id_scale(params,dst);
        return;
    }

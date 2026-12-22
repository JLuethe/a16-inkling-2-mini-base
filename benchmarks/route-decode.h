    // One token only. Partition the eight requested projection matrices directly.
    if(n_ids==8 && n_as==128 && ids->ne[1]==1 && ids->type==GGML_TYPE_I32 &&
       ne12==1 && ne13==1 && ne03==1 && (ne11==1 || ne11==8) &&
       src1->type==GGML_TYPE_F32 && dst->type==GGML_TYPE_F32 && (type==GGML_TYPE_Q4_0 || type==GGML_TYPE_Q4_K || type==GGML_TYPE_Q5_0 || type==GGML_TYPE_Q6_K) &&
       !params->use_ref && getenv("INKLING_ROUTE")){
        ggml_barrier(params->threadpool);
        static int reported=0;
        if(ith==0 && !reported++){
            fprintf(stderr,"inkling_route %d %ld %ld\n",type,(long)ne00,(long)ne01);
        }
        ggml_vec_dot_t dot=type_traits_cpu[type].vec_dot;
        const size_t stride=ggml_row_size(vec_dot_type,ne10);
        const int64_t per=(ne01+15)/16;
        const int64_t start=per*n_ids*ith/nth, end=per*n_ids*(ith+1)/nth;
        for(int64_t chunk=start;chunk<end;){
            const int slot=chunk/per;
            const int64_t row=(chunk%per)*16;
            const int64_t next=MIN(end,(slot+1)*per);
            const int64_t limit=MIN(ne01,(next-slot*per)*16);
            int32_t expert;
            memcpy(&expert,(const char *)ids->data+slot*ids->nb[0],sizeof expert);
            GGML_ASSERT(expert>=-1 && expert<n_as);
            float *out=(float *)((char *)dst->data+slot*nb1);
            if(expert==-1){
                memset(out+row,0,(limit-row)*sizeof(float));
            }else{
                const char *weight=(const char *)src0->data+expert*nb02;
                const char *input=(const char *)params->wdata+(slot%ne11)*stride;
                for(int64_t r=row;r<limit;r++) dot(ne00,out+r,0,weight+r*nb01,0,input,0,1);
            }
            chunk=next;
        }
        ggml_compute_forward_mul_mat_id_scale(params,dst);
        return;
    }

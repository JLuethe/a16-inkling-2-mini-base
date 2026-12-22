// Each worker derives the same greedy assignment from the live routing tensor.
// The operator is experimental, limited to the checked Q4_K shape.
static void routed(ggml_tensor *dst,int ith,int nth,void *){
    const auto *w=static_cast<unsigned char*>(dst->src[0]->data);
    const auto *x=static_cast<float*>(dst->src[1]->data);
    const auto *ids=static_cast<int*>(dst->src[2]->data);
    auto *out=static_cast<float*>(dst->data);
    const int n=dst->ne[2];
    assert(n>0 && n<=108 && nth==4);
    static thread_local float src[K*112],tmp[M*112];
    int rows[E][108],counts[E]={},order[E],load[4]={};
    for(int i=0;i<n*A;i++){
        int e=ids[i];
        assert(e>=0 && e<E && counts[e]<108);
        rows[e][counts[e]++]=i;
    }
    std::iota(order,order+E,0);
    std::sort(order,order+E,[&](int a,int b){
        return counts[a]!=counts[b]?counts[a]>counts[b]:a<b;
    });
    for(int e:order){
        int r=counts[e];
        if(!r)break;
        int owner=std::min_element(load,load+4)-load;
        int pad=(r+3)&~3;
        load[owner]+=16*((r+15)/16)+pad;
        if(owner!=ith)continue;
        for(int i=0;i<r;i++)std::copy_n(x+K*rows[e][i],K,src+i*K);
        std::fill(src+r*K,src+pad*K,0.f);
        x2_bank_panel(GGML_TYPE_Q4_K,w+e*M*144,reinterpret_cast<unsigned char*>(src),tmp,M,pad,K,0,1);
        for(int i=0;i<r;i++)std::copy_n(tmp+i*M,M,out+M*rows[e][i]);
    }
}

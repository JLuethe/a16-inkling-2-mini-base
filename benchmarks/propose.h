#pragma once
static IDs propose(const IDs &h,int budget){
    int n=int(h.size());
    for(int width=std::min(6,n-1);width>=2;width--){
        for(int j=n-1;j>=width;j--){
            if(!std::equal(h.end()-width,h.end(),h.begin()+j-width))continue;
            return IDs(h.begin()+j,h.begin()+std::min(n,j+budget));
        }
    }
    return {};
}

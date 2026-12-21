#include "affinity-plan.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <sstream>
#include <string>
using Slots=std::array<int32_t,8>;
int main(int argc,char **argv){
    const bool report_returns=argc==2 && std::string(argv[1])=="--returns";
    return_state fresh{};
    int32_t bad[8]={0,1,2,3,4,5,6,6}, tmp[8];
    for(int v:{6,-1,128}){
        bad[7]=v;
        assert(!return_plan(&fresh,bad,tmp) && !fresh.used);
    }
    std::array<return_state,48> returns{};
    int gaps=0, saved=0;
    affinity_state state{};
    Slots order{},ids{},last{};
    assert(!affinity_plan(&state,ids.data(),order.data(),1));
    ids={-1,1,2,3,4,5,6,7};
    assert(!affinity_plan(&state,ids.data(),order.data(),1));
    ids[0]=128;
    assert(!affinity_plan(&state,ids.data(),order.data(),1));
    assert(state.used==0);
    std::array<affinity_state,48> histories{};
    std::array<Slots,48> previous{};
    std::array<int,48> lengths{};
    int slot_count=0,repeats=0,kept=0,predictions=0,hits=0;
    int threshold;
    std::cin>>threshold;
    if(report_returns && threshold!=1 && threshold!=-2)return 2;
    std::string line;
    std::getline(std::cin,line);
    while(std::getline(std::cin,line)){
        std::istringstream in(line);
        std::string name;
        int pos;
        assert(in>>name>>pos);
        if(name=="shape"){
            int width;
            assert(in>>width && width==200058 && pos>5);
            for(int len:lengths)assert(len==pos);
            assert(std::cin.peek()==EOF);
            if(report_returns){
                std::cout<<threshold<<","<<repeats<<","<<kept<<","<<gaps<<","<<saved<<"\n";
                return 0;
            }
            std::cout<<threshold<<","<<slot_count<<","<<repeats<<","<<kept<<","<<predictions<<","<<hits<<"\n";
            return 0;
        }
        assert(name.find("ffn_moe_topk-")==0);
        int layer=std::stoi(name.substr(13));
        assert(layer>=0 && layer<48 && pos==lengths[layer]++);
        for(auto &id:ids)assert(in>>id);
        std::string extra;
        assert(!(in>>extra));
        auto &s=histories[layer];
        if(pos>=5 && threshold>0){
            for(int id:s.last)if(s.count[id]>=threshold){
                predictions++;
                hits+=std::find(ids.begin(),ids.end(),id)!=ids.end();
            }
        }
        auto prior=returns[layer];
        if(threshold==-2)assert(return_plan(&returns[layer],ids.data(),order.data()));
        else if(threshold>0)assert(affinity_plan(&s,ids.data(),order.data(),threshold));
        else{
            for(int j=0;j<8;j++)order[j]=j;
            if(threshold<0)std::sort(order.begin(),order.end(),[&](int a,int b){return ids[a]<ids[b];});
        }
        last=previous[layer];
        int seen=0;
        for(int j=0;j<8;j++){
            int slot=order[j];
            assert(slot>=0 && slot<8 && !(seen&(1<<slot)));
            seen|=1<<slot;
            int id=ids[slot];
            previous[layer][j]=id;
            if(report_returns && threshold==1)returns[layer].slot_plus_one[id]=j+1;
            if(pos>=5 && prior.slot_plus_one[id] && std::find(last.begin(),last.end(),id)==last.end()){
                gaps++;
                saved+=(prior.slot_plus_one[id]-1)==j;
            }
            if(pos>=5){
                slot_count++;
                auto it=std::find(last.begin(),last.end(),id);
                if(it!=last.end()){
                    repeats++;
                    if(report_returns)assert(it-last.begin()==j);
                    kept+=int(it-last.begin())/2==j/2;
                }
            }
        }
        assert(seen==255);
    }
    return 1;
}

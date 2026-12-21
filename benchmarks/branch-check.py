"""Generate a teacher-forced diagnostic from the same CPU context and suffix code."""
from pathlib import Path
import sys

source=Path("benchmarks/spec.cpp").read_text()
head=source[:source.index('    puts("case,mode')]
head=head.replace('    auto forward=', '    std::vector<float> gaps;\n    auto forward=')
head=head.replace('        IDs pred;', '        IDs pred; gaps.clear();')
head=head.replace('            check(std::isfinite(*best));','''            float second=-INFINITY;
            for(int j=0;j<vocab;j++)if(scores+j!=best)second=std::max(second,scores[j]);
            gaps.push_back(*best-second);
            check(std::isfinite(*best));''')
body=r"""
    check(!rollback);
    std::ifstream file(argv[2]);
    std::string line;
    for(int j=0;j<3;j++)check(bool(std::getline(file,line)));
    IDs input(128);
    int n=llama_tokenize(v,line.data(),line.size(),input.data(),128,true,false);
    check(n>1 && n<=128);input.resize(n);
    IDs target;
    std::vector<float> baseline;
    int first=forward(input,0,false).back();
    target.push_back(first);
    baseline.push_back(gaps.back());
    for(int i=1;i<64;i++){
        int next=forward({target.back()},n+i-1,true).back();
        check(!llama_vocab_is_eog(v,next));
        target.push_back(next);baseline.push_back(gaps.back());
    }
    puts("policy,call,position,width,offset,accepted,earlier_trims,reference,observed,reference_gap,observed_gap");
    // 0 original. 1 split verification into single rows. 2 discard rejected
    // candidates before processing (oracle). 3 change only rejected suffix IDs.
    for(int policy=0;policy<4;policy++){
        llama_memory_clear(mem,true);
        check(forward(input,0,false).back()==first);
        IDs h=input;
        int calls=0,trims=0;
        for(int j=0;j<63;){
            int pos=n+j;
            h.push_back(target[j]);
            IDs d=propose(h,std::min(1,62-j));
            if(!d.empty() && llama_vocab_is_eog(v,d[0])) d.clear();
            bool good=!d.empty() && d[0]==target[j+1];
            if(!good && policy==2)d.clear();
            if(!d.empty() && !good && policy==3)d[0]=(d[0]+1)%vocab;
            IDs batch={target[j]};
            if(!d.empty())batch.push_back(d[0]);
            IDs answers;
            std::vector<float> margins;
            if(policy==1){
                for(int k=0;k<int(batch.size());k++){
                    answers.push_back(forward({batch[k]},pos+k,true).back());
                    margins.push_back(gaps.back());
                }
            }else{
                answers=forward(batch,pos,true);
                margins=gaps;
            }
            ++calls;
            for(int k=0;k<=int(good);k++){
                const int t=j+1+k;
                printf("%d,%d,%d,%zu,%d,%d,%d,%d,%d,%.9g,%.9g\n",policy,calls,t+1,batch.size(),k,
                       good,trims,target[t],answers[k],baseline[t],margins[k]);
            }
            if(!d.empty() && !good){
                check(llama_memory_seq_rm(mem,0,pos+1,-1));
                trims++;
            }
            j++;
            if(good)h.push_back(target[j++]);
            check(llama_memory_seq_pos_max(mem,0)==n+j-1);
        }
        fflush(stdout);
    }
    llama_batch_ext_free(b);llama_free(ctx);llama_model_free(model);llama_backend_free();
}
"""
with Path(sys.argv[1]).open('x') as f:
    f.write(head+body)

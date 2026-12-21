"""Build an isolated trace of CPU reference and snapshot verification on the coding case."""
from pathlib import Path
import os
p=Path('benchmarks/spec.cpp').read_text()
def edit(before,after):
    global p
    assert p.count(before)==1
    p=p.replace(before,after)
edit('        IDs input(128);','        if(id!=1)continue;\n        IDs input(128);')
edit('for(int mode:{0,1,2})','for(int mode:{0,2})')
edit('    auto forward=', '''    std::vector<float> margins;
    auto forward=''')
edit('        IDs pred;', '        IDs pred; margins.clear();')
edit('            check(std::isfinite(*best));','''            float second=-INFINITY;
            for(int j=0;j<vocab;j++)if(scores+j!=best)second=std::max(second,scores[j]);
            margins.push_back(*best-second);
            check(std::isfinite(*best));''')
edit('            auto start=Clock::now();','''            bool after_partial=false;
            auto start=Clock::now();''')
edit('                token=answers[good];','''                for(size_t j=0;j<=good;j++){
                    int index=pos+j+1;
                    int expected=mode && index<int(reference.size())?reference[index]:answers[j];
                    fprintf(stderr,"decision,%d,%d,%d,%d,%zu,%zu,%zu,%d,%d,%.8f\\n",
                        mode,int(index-input.size()),calls,int(after_partial),draft.size(),good,j,expected,answers[j],margins[j]);
                }
                after_partial=good<draft.size();
                token=answers[good];''')
edit('            check(reference==history);','            if(reference!=history)fprintf(stderr,"sequence mismatch recorded\\n");')
d=Path(os.environ['H'])/'local'
(d/'spec-trace.cpp').write_text(p)

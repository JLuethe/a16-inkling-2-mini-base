"""Produce a separate one-proposal diagnostic. Re-evaluate the committed row on rejection."""
from pathlib import Path
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as temp:
    tmp=Path(temp)/"timed.cpp"
    subprocess.run([sys.executable,"benchmarks/spec-times.py",tmp],check=True)
    text=tmp.read_text()


def edit(src,dst):
    global text
    if text.count(src)!=1:
        raise ValueError(src)
    text=text.replace(src,dst)


edit("index<=6","index<=1")
edit('const int mode=index && std::getenv("INK_REVERSE") ? 7-index : index;', 'const int mode=index;')
edit('''                if(good<draft.size() && !llama_memory_seq_rm(mem,0,history.size(),-1)){
                    llama_memory_clear(mem,true);
                    token=forward(history,0,false).back();
                }''','''                if(good<draft.size()){
                    check(good==0 && draft.size()==1 && history.size()==size_t(pos+1));
                    check(llama_memory_seq_rm(mem,0,pos,-1));
                    check(llama_memory_seq_pos_max(mem,0)==pos-1);
                    token=forward({history.back()},pos,true).back();
                    check(llama_memory_seq_pos_max(mem,0)==pos);
                }''')
with Path(sys.argv[1]).open("x") as f:
    f.write(text)

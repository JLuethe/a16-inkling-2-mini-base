"""Write exact quantizer overrides, or verify that only the 48 expert tensors changed."""
from collections import defaultdict
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'ceiling'))
from header import read_header, verify

original=Path(sys.argv[1])
metadata,tensors=read_header(original)
def convert(name,dtype):
    return 'q4_0' if name.endswith(('.ffn_gate_up_exps.weight','.ffn_down_exps.weight')) else dtype
if len(sys.argv)>2:
    verify(original,Path(sys.argv[2]),metadata,tensors,convert)
else:
    groups=defaultdict(list)
    for name,(dtype,*_) in tensors.items():
        if dtype not in ('f16','f32'):
            groups[convert(name,dtype)].append(re.escape(name))
    for dtype,names in groups.items():
        print('^('+'|'.join(names)+')$='+dtype)

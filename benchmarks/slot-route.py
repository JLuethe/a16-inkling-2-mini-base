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
Path(sys.argv[1]).write_text(src)

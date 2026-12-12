"""Inspect Inkling's GGUF, prepare exact tensor overrides, or verify the Q5_0 copy."""
import argparse
from collections import defaultdict
import csv
import ctypes as C
from pathlib import Path
import re
import sys

LIB = Path.home() / "local-ai/qwen4-cpu/llama-tuned/build/bin/libggml-base.so"
lib = C.CDLL(str(LIB))


class Params(C.Structure):
    _fields_ = [("no_alloc", C.c_bool), ("ctx", C.c_void_p)]


def bind(name, result, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


ptr, i64, name = C.c_void_p, C.c_int64, C.c_char_p
open_file = bind("gguf_init_from_file", ptr, name, Params)
close_file = bind("gguf_free", None, ptr)
count = bind("gguf_get_n_tensors", i64, ptr)
tensor_name = bind("gguf_get_tensor_name", name, ptr, i64)
tensor_type = bind("gguf_get_tensor_type", C.c_int, ptr, i64)
type_name = bind("ggml_type_name", name, C.c_int)
shape = bind("gguf_get_tensor_ne", C.POINTER(i64), ptr, i64)
size = bind("gguf_get_tensor_size", C.c_size_t, ptr, i64)
offset = bind("gguf_get_tensor_offset", C.c_size_t, ptr, i64)
base = bind("gguf_get_data_offset", C.c_size_t, ptr)
find = bind("gguf_find_key", i64, ptr, name)
u32 = bind("gguf_get_val_u32", C.c_uint32, ptr, i64)


def read_header(path):
    ctx = open_file(bytes(path), Params(True, None))
    if not ctx:
        raise ValueError(f"could not open {path}")
    try:
        metadata = {}
        for key in ("block_count", "expert_count", "expert_used_count", "loop.start", "loop.end", "loop.count"):
            idx = find(ctx, ("inkling2_loop." + key).encode())
            if idx < 0:
                raise ValueError(f"missing {key} in {path}")
            metadata[key] = u32(ctx, idx)
        tensors = {}
        for i in range(count(ctx)):
            tensors[tensor_name(ctx, i).decode()] = (
                type_name(tensor_type(ctx, i)).decode(), tuple(shape(ctx, i)[:4]),
                size(ctx, i), base(ctx) + offset(ctx, i))
        return metadata, tensors
    finally:
        close_file(ctx)


def target(tensor, dtype):
    return "q5_0" if tensor.endswith(".ffn_down_exps.weight") and dtype == "q8_0" else dtype


def verify(original, candidate, metadata, tensors, convert=target):
    new_metadata, new_tensors = read_header(candidate)
    if metadata != new_metadata or tensors.keys() != new_tensors.keys():
        raise ValueError("model architecture or tensor names changed")
    changed = 0
    with original.open("rb") as a, candidate.open("rb") as b:
        for tensor, (dtype, dims, length, start) in tensors.items():
            new_type, new_dims, new_length, new_start = new_tensors[tensor]
            if new_type != convert(tensor, dtype) or dims != new_dims:
                raise ValueError(f"unexpected type or shape for {tensor}")
            if new_type != dtype:
                changed += 1
                continue
            if length != new_length:
                raise ValueError(f"size changed for {tensor}")
            a.seek(start)
            b.seek(new_start)
            for pos in range(0, length, 4 << 20):
                n = min(length - pos, 4 << 20)
                left = a.read(n)
                if len(left) != n or left != b.read(n):
                    raise ValueError(f"unexpected difference in {tensor}")
    print(f"{changed} converted tensors, {len(tensors)-changed} byte-identical tensor payloads")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--type-file", action="store_true")
    options.add_argument("--verify-down5", type=Path)
    args = parser.parse_args()
    metadata, tensors = read_header(args.model)
    if args.verify_down5:
        verify(args.model, args.verify_down5, metadata, tensors)
    elif args.type_file:
        groups = defaultdict(list)
        for tensor, (dtype, *_) in tensors.items():
            if dtype not in ("f16", "f32"):
                groups[target(tensor, dtype)].append(re.escape(tensor))
        for dtype, names in groups.items():
            print("^(" + "|".join(names) + ")$=" + dtype)
    else:
        print(metadata, file=sys.stderr)
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["tensor", "type", "width", "rows", "experts", "outer", "bytes"])
        for tensor, (dtype, dims, length, _) in tensors.items():
            writer.writerow([tensor, dtype, *dims, length])

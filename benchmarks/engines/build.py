"""Build the local accelerator benchmarks against the same pinned checkout as the launcher."""
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
work = Path(sys.argv[1]).resolve()
work.mkdir(parents=True, exist_ok=True)
runtime = Path.home() / 'local-ai/qwen4-cpu'
tree = runtime / 'llama-tuned'
host = Path.home() / 'local-ai/sme-clean.qN28Ny/guide/accelerators/x2-kernels/adreno.hpp'
vulkan = runtime / 'prompt-paths/vulkan-deps/usr/include'

# The shared test host normally picks the first coherent allocation. Expose the
# input allocation only, so the bandwidth screen can also test noncoherent reads.
source = host.read_text()
marker = 'alloc.memoryTypeIndex=j;'
if source.count(marker) != 1:
    sys.exit(f'unrecognized Vulkan helper: {host}')
selection = '''if (i==0 && getenv("STREAM_MEM")) {
    j=std::stoul(getenv("STREAM_MEM"));
    if (j>=memory.memoryTypeCount || !(req.memoryTypeBits & (1u<<j)) ||
        !(memory.memoryTypes[j].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
        throw std::runtime_error("ineligible memory type");
}
'''
(work / 'adreno-stream.hpp').write_text(source.replace(marker, selection + marker))
common = ['c++', '-O3', '-std=c++17', f'-I{tree}/ggml/include', f'-I{tree}/include',
          f'-I{tree}/ggml/src', f'-I{tree}/ggml/src/ggml-cpu', f'-I{vulkan}', f'-I{host.parent}']
subprocess.run(common + ['-fopenmp', f'-I{work}', here/'stream.cpp', '-lvulkan', '-o', work/'stream'], check=True)
for width, loads, lanes in [(1,32,128), (4,16,128), (4,32,128), (4,64,256)]:
    subprocess.run(['glslc', '-O', f'-DWIDTH={width}', f'-DLOADS={loads}', f'-DLANES={lanes}',
                    here/'stream.comp', '-o', work/f'{width}-{loads}-{lanes}.spv'], check=True)
for target in ['expert', 'latency']:
    subprocess.run(['glslc', '-O', here/f'{target}.comp', '-o', work/f'{target}.spv'], check=True)
subprocess.run(common + ['-shared', '-fPIC', here/'expert.cpp', '-ldl', '-lvulkan', '-o', work/'expert.so'], check=True)
subprocess.run(common + [here/'latency.cpp', '-lvulkan', '-o', work/'latency'], check=True)
subprocess.run(common + [here/'prompt.cpp', f'-L{tree}/build/bin', '-lllama', '-lggml', '-lggml-base',
                         '-lggml-cpu', '-ldl', '-o', work/'prompt'], check=True)
subprocess.run(common + ['-shared', '-fPIC', here/'pack-hook.cpp', '-ldl', '-o', work/'pack-hook.so'], check=True)

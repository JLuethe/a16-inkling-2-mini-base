"""Read local accelerator availability without opening the FastRPC devices."""
import ctypes
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

if len(sys.argv) > 1:
    count = ctypes.c_uint()
    status = ctypes.CDLL('libOpenCL.so.1').clGetPlatformIDs(0, None, ctypes.byref(count))
    print(f'clGetPlatformIDs status={status} platforms={count.value}')
else:
    for path in map(Path, ['/dev/fastrpc-cdsp', '/dev/dma_heap/system']):
        print(path, path.owner(), path.group(), oct(stat.S_IMODE(path.stat().st_mode)))
    print('clinfo:', shutil.which('clinfo'))
    for directory in map(Path, ['/etc/OpenCL/vendors','/usr/share/OpenCL/vendors']):
        print(directory, sorted(str(p) for p in directory.glob('*.icd')))
    for name, env in [('default',os.environ), ('Rusticl freedreno',os.environ | {'RUSTICL_ENABLE':'freedreno'})]:
        result = subprocess.check_output([sys.executable,__file__,'probe'],env=env,text=True)
        print(name,result.strip())

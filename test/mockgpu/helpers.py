import ctypes, os, re
from tinygrad.runtime.support import c
from test.mockgpu import ptx_cpu

gpuocelot_lib = c.DLL("ocelot", "gpuocelot")
@gpuocelot_lib.bind(None, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int)
def ptx_run(source:bytes, n_args:int, args:c.POINTER[ctypes.c_void_p], blck_x:int, blck_y:int, blck_z:int,
            grid_x:int, grid_y:int, grid_z:int, shared_mem_size:int): pass
ocelot_run = ptx_run

def ptx_run(source:bytes, n_args:int, args, blck_x:int, blck_y:int, blck_z:int, grid_x:int, grid_y:int, grid_z:int, shared_mem_size:int):
  if os.getenv("PTX_EMULATOR") != "ocelot" and ptx_cpu.run(source.decode(), args, (blck_x, blck_y, blck_z), (grid_x, grid_y, grid_z)): return
  ocelot_run(source, n_args, args, blck_x, blck_y, blck_z, grid_x, grid_y, grid_z, shared_mem_size)

def ocelot_source(src:str) -> bytes: return re.sub(r"\.target sm_\d+", ".target sm_50", src).encode() # gpuocelot's parser rejects targets past sm_5x

import ctypes, hashlib, os, pathlib, platform, re, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from tinygrad.helpers import cache_dir

class Unsupported(Exception): pass

C_TYPES = {"pred": "uint8_t", "b8": "uint8_t", "u8": "uint8_t", "s8": "int8_t", "b16": "uint16_t", "u16": "uint16_t", "s16": "int16_t",
           "f16": "_Float16", "b32": "uint32_t", "u32": "uint32_t", "s32": "int32_t", "f32": "float", "b64": "uint64_t", "u64": "uint64_t",
           "s64": "int64_t", "f64": "double"}
BITWISE = {"and": "&", "or": "|", "xor": "^"}
WIDTHS = {name: int(name[1:]) for name in C_TYPES if name[1:].isdigit()} | {"pred": 1}
INT_LIMITS = {"u8": (0, 255), "s8": (-128, 127), "u16": (0, 65535), "s16": (-32768, 32767), "u32": (0, 4294967295),
              "s32": (-2147483648, 2147483647), "u64": (0, 18446744073709551615), "s64": (-9223372036854775808, 9223372036854775807)}
PRELUDE = r"""
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
static inline float f32_bits(uint32_t bits) { float value; memcpy(&value, &bits, 4); return value; }
static inline double f64_bits(uint64_t bits) { double value; memcpy(&value, &bits, 8); return value; }
static inline _Float16 f16_bits(uint16_t bits) { _Float16 value; memcpy(&value, &bits, 2); return value; }
#define PTX_MAX_MIN(name, type, keep_greater, zero_choice) static inline type name(type a, type b) { \
  if (a != a) return b; \
  if (b != b) return a; \
  if (a == b) return zero_choice; \
  return (a > b) == keep_greater ? a : b; }
PTX_MAX_MIN(max_f32, float, 1, signbit(a) ? b : a)
PTX_MAX_MIN(min_f32, float, 0, signbit(a) ? a : b)
PTX_MAX_MIN(max_f64, double, 1, signbit(a) ? b : a)
PTX_MAX_MIN(min_f64, double, 0, signbit(a) ? a : b)
"""

def _is_float(ptx_type:str) -> bool: return ptx_type[0] == "f"
def _is_signed(ptx_type:str) -> bool: return ptx_type[0] == "s"

class Translator:
  def __init__(self, source:str):
    self.registers: dict[str, str] = {}
    self.shared: dict[str, int] = {}
    self.shared_size, self.barriers, self.body = 0, 0, []
    self.parse(source)

  def parse(self, source:str):
    header, _, rest = source.partition("(")
    self.name = header.split()[-1]
    params, _, rest = rest.partition(")")
    self.params = [line.split()[-1].rstrip(",") for line in params.splitlines() if line.strip().startswith(".param")]
    for line in rest.splitlines():
      line = line.strip()
      if not line or line in ("{", "}") or line.startswith(".maxntid"): continue
      if line.startswith(".reg"):
        _, ptx_type, name = line.rstrip(";").split()
        if match := re.fullmatch(r"%(\w+)<(\d+)>", name):
          for index in range(int(match.group(2))): self.registers[f"{match.group(1)}{index}"] = ptx_type[1:]
        else: self.registers[name[1:]] = ptx_type[1:]
      elif line.startswith(".shared"):
        match = re.fullmatch(r"\.shared\s+\.align\s+(\d+)\s+\.b8\s+(\w+)\[(\d+)\];", line)
        if match is None: raise Unsupported(line)
        align = int(match.group(1))
        self.shared_size = (self.shared_size + align - 1) // align * align
        self.shared[match.group(2)] = self.shared_size
        self.shared_size += int(match.group(3))
      elif line.endswith(":"): self.body.append(f"{line[:-1]}:;")
      else: self.body.append(self.instruction(line.rstrip(";")))

  def register(self, token:str) -> str:
    if token[1:] not in self.registers: raise Unsupported(f"unknown register {token}")
    return f"t->{token[1:]}"

  def value(self, token:str, ptx_type:str) -> str:
    token = token.strip()
    if token.startswith("%"):
      if token in ("%ctaid.x", "%ctaid.y", "%ctaid.z"): return f"block_{token[-1]}"
      if token in ("%tid.x", "%tid.y", "%tid.z"): return f"t->thread_{token[-1]}"
      return self.register(token)
    if token.startswith("0f"): return f"f32_bits(0x{token[2:]}u)"
    if token.startswith("0d"): return f"f64_bits(0x{token[2:]}ull)"
    if token.startswith("0x") and ptx_type == "f16": return f"f16_bits(0x{token[2:]})"
    if re.fullmatch(r"-?(0x[0-9a-fA-F]+|\d+)U?", token):
      return f"(({C_TYPES.get(ptx_type, 'int64_t')}){token.rstrip('U')}{'ull' if token.endswith('U') else 'll'})"
    raise Unsupported(f"operand {token}")

  def register_type(self, token:str) -> str: return self.registers[token.strip()[1:]]

  def address(self, token:str) -> str:
    match = re.fullmatch(r"\[(%?\w+)\+(-?\d+)\]", token.strip())
    if match is None: raise Unsupported(f"address {token}")
    return f"((char*)(uintptr_t){self.register(match.group(1))} + {match.group(2)})"

  def instruction(self, line:str) -> str:
    predicate = ""
    if line.startswith("@"):
      guard, line = line.split(None, 1)
      predicate = f"if ({'!' if guard[1] == '!' else ''}{self.register(guard.lstrip('@!'))}) "
    opcode, operand_text = (re.split(r"\s+", line, maxsplit=1) + [""])[:2]
    operands = [operand.strip() for operand in re.split(r",(?![^{]*})", operand_text)] if operand_text.strip() else []
    return predicate + "{ " + self.statement(opcode.split("."), operands) + " }"

  def statement(self, parts:list[str], operands:list[str]) -> str:
    op, ptx_type = parts[0], parts[-1]
    if op == "ret": return "return 1;"
    if op == "bra": return f"goto {operands[0]};"
    if op == "bar":
      self.barriers += 1
      return f"t->resume = {self.barriers}; return 0; RESUME_{self.barriers}:;"
    if op == "ld" and parts[1] == "param":
      destination, index = self.register(operands[0]), self.params.index(operands[1].strip("[]").split("+")[0])
      return f"memcpy(&{destination}, &args[{index}], sizeof({destination}));"
    if op in ("ld", "st"): return self.memory(op, parts, operands)
    if op == "mov": return self.move(ptx_type, operands)
    if op == "cvt": return self.convert(parts, operands)
    destination = self.register(operands[0])
    values = [self.value(operand, ptx_type) for operand in operands[1:]]
    if op == "setp":
      comparison = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
      if parts[1] == "neu": return f"{destination} = !({values[0]} == {values[1]});"
      if parts[1] not in comparison: raise Unsupported(".".join(parts))
      return f"{destination} = {values[0]} {comparison[parts[1]]} {values[1]};"
    if op == "selp": return f"{destination} = {values[2]} ? {values[0]} : {values[1]};"
    if ptx_type == "pred": return f"{destination} = {values[0]} {BITWISE[op]} {values[1]};"
    width = WIDTHS[ptx_type]
    if _is_float(ptx_type):
      if parts[1:-1] not in ([], ["rn"]): raise Unsupported(".".join(parts))
      if ptx_type == "f16":
        if op not in ("add", "mul", "max"): raise Unsupported(".".join(parts))
        if op == "max": return f"{destination} = (_Float16)max_f32((float){values[0]}, (float){values[1]});"
        return f"{destination} = (_Float16)((float){values[0]} {'+' if op == 'add' else '*'} (float){values[1]});"
      suffix = "f" if ptx_type == "f32" else ""
      if op in ("add", "sub", "mul", "div"): return f"{destination} = {values[0]} {dict(add='+', sub='-', mul='*', div='/')[op]} {values[1]};"
      if op == "fma": return f"{destination} = fma{suffix}({values[0]}, {values[1]}, {values[2]});"
      if op == "rcp": return f"{destination} = 1.0{suffix} / {values[0]};"
      if op == "sqrt": return f"{destination} = sqrt{suffix}({values[0]});"
      if op in ("max", "min"): return f"{destination} = {op}_{ptx_type}({values[0]}, {values[1]});"
      raise Unsupported(".".join(parts))
    if op in ("add", "sub"): return f"{destination} = {values[0]} {'+' if op == 'add' else '-'} {values[1]};"
    if op == "mul" and parts[1] == "lo": return f"{destination} = {values[0]} * {values[1]};"
    if op == "mad" and parts[1] == "lo": return f"{destination} = {values[0]} * {values[1]} + {values[2]};"
    if op in BITWISE: return f"{destination} = {values[0]} {BITWISE[op]} {values[1]};"
    if op in ("max", "min"): return f"{destination} = {values[0]} {'>' if op == 'max' else '<'} {values[1]} ? {values[0]} : {values[1]};"
    if op in ("div", "rem"):
      minimum = INT_LIMITS.get(ptx_type, (0, 0))[0]
      overflow = f" || ({values[0]} == ({C_TYPES[ptx_type]})({minimum}ll) && {values[1]} == -1)" if _is_signed(ptx_type) else ""
      result = f"{values[0]} {'/' if op == 'div' else '%'} {values[1]}"
      return f"{destination} = ({values[1]} == 0{overflow}) ? ({C_TYPES[ptx_type]})({'-1' if op == 'div' else values[0]}) : {result};"
    if op == "shl": return f"{destination} = (uint32_t){values[1]} >= {width} ? 0 : ({C_TYPES[ptx_type]})((uint64_t){values[0]} << {values[1]});"
    if op == "shr":
      overflow = f"({values[0]} < 0 ? -1 : 0)" if _is_signed(ptx_type) else "0"
      return f"{destination} = (uint32_t){values[1]} >= {width} ? {overflow} : {values[0]} >> {values[1]};"
    raise Unsupported(".".join(parts))

  def memory(self, op:str, parts:list[str], operands:list[str]) -> str:
    space, memory_type = parts[1], parts[-1]
    if space not in ("global", "shared"): raise Unsupported(".".join(parts))
    count = int(parts[2][1:]) if parts[2].startswith("v") else 1
    registers, address = (operands[0], operands[1]) if op == "ld" else (operands[1], operands[0])
    registers_list = [register.strip() for register in registers.strip("{}").split(",")]
    if len(registers_list) != count: raise Unsupported(".".join(parts))
    size = WIDTHS[memory_type] // 8
    statements = []
    for index, register in enumerate(registers_list):
      pointer = f"{self.address(address)} + {index * size}"
      register_type = self.register_type(register) if register.startswith("%") else memory_type
      if op == "ld":
        if memory_type[0] == "b" or register_type == memory_type: statements.append(f"memcpy(&{self.register(register)}, {pointer}, {size});")
        else: statements.append(f"{{ {C_TYPES[memory_type]} loaded; memcpy(&loaded, {pointer}, {size}); {self.register(register)} = loaded; }}")
      else:
        value = self.value(register, register_type)
        if memory_type[0] == "b" and register_type in C_TYPES and WIDTHS[register_type] // 8 == size:
          statements.append(f"{{ {C_TYPES[register_type]} stored = {value}; memcpy({pointer}, &stored, {size}); }}")
        else: statements.append(f"{{ {C_TYPES[memory_type]} stored = ({C_TYPES[memory_type]}){value}; memcpy({pointer}, &stored, {size}); }}")
    return " ".join(statements)

  def move(self, ptx_type:str, operands:list[str]) -> str:
    destination, source = operands
    destination_type = self.register_type(destination)
    if match := re.fullmatch(r"(\w+)\[(\d+)\]", source):
      return f"{self.register(destination)} = (uint64_t)(uintptr_t)(shared + {self.shared[match.group(1)] + int(match.group(2))});"
    if source.startswith("%") and source[1:] in self.registers and self.register_type(source) != destination_type and destination_type != "pred":
      if WIDTHS[self.register_type(source)] != WIDTHS[destination_type]: raise Unsupported(f"mov {destination}, {source}")
      return f"memcpy(&{self.register(destination)}, &{self.register(source)}, sizeof({self.register(destination)}));"
    return f"{self.register(destination)} = {self.value(source, destination_type)};"

  def convert(self, parts:list[str], operands:list[str]) -> str:
    modifiers, destination_type, source_type = parts[1:-2], parts[-2], parts[-1]
    destination, source = self.register(operands[0]), self.value(operands[1], source_type)
    if source_type in ("u8", "s8"): source = f"(({C_TYPES[source_type]}){source})"
    if _is_float(source_type) and not _is_float(destination_type):
      if modifiers != ["rzi"]: raise Unsupported(".".join(parts))
      low, high = INT_LIMITS[destination_type]
      return (f"{{ double value = (double){source}; {destination} = value != value ? 0 : value <= {low}.0 ? ({C_TYPES[destination_type]}){low}ll"
              f" : value >= {high}.0 ? ({C_TYPES[destination_type]}){high}ull : ({C_TYPES[destination_type]})value; }}")
    if _is_float(source_type) and destination_type == source_type and modifiers == ["rzi"]:
      return f"{destination} = trunc{'f' if source_type == 'f32' else ''}({source});" if source_type != "f16" else \
        f"{destination} = (_Float16)truncf((float){source});"
    return f"{destination} = ({C_TYPES[destination_type]}){source};"

  def render(self) -> str:
    fields = "\n".join(f"  {C_TYPES[ptx_type]} {name};" for name, ptx_type in self.registers.items())
    resumes = "".join(f" case {index}: goto RESUME_{index};" for index in range(1, self.barriers + 1))
    body = "\n  ".join(self.body)
    return f"""{PRELUDE}
typedef struct {{
{fields}
  uint32_t thread_x, thread_y, thread_z;
  int resume;
}} thread_state;

static int run_thread(thread_state *restrict t, void **restrict args, char *restrict shared, uint32_t block_x, uint32_t block_y, uint32_t block_z) {{
  switch (t->resume) {{ case 0: break;{resumes} }}
  {body}
  return 1;
}}

void run_blocks(void **args, int threads_x, int threads_y, int threads_z, int blocks_x, int blocks_y, long first, long last) {{
  int count = threads_x * threads_y * threads_z;
  thread_state *threads = calloc(count, sizeof(thread_state));
  uint8_t *finished = calloc(count, 1);
  char *shared = aligned_alloc(16, {max(16, (self.shared_size + 15) // 16 * 16)});
  for (long block = first; block < last; block++) {{
    uint32_t block_x = block % blocks_x, block_y = (block / blocks_x) % blocks_y, block_z = block / ((long)blocks_x * blocks_y);
    for (int index = 0; index < count; index++) {{
      memset(&threads[index], 0, sizeof(thread_state));
      threads[index].thread_x = index % threads_x;
      threads[index].thread_y = (index / threads_x) % threads_y;
      threads[index].thread_z = index / (threads_x * threads_y);
      finished[index] = 0;
    }}
    for (int remaining = count; remaining > 0;) {{
      for (int index = 0; index < count; index++)
        if (!finished[index] && run_thread(&threads[index], args, shared, block_x, block_y, block_z)) {{ finished[index] = 1; remaining--; }}
    }}
  }}
  free(threads); free(finished); free(shared);
}}
"""

COMPILE_FLAGS = ["-O2", "-std=gnu11", "-ffp-contract=off", "-fwrapv", "-fno-math-errno", "-fno-strict-aliasing", "-shared", "-fPIC", "-w"] + \
  (["-march=native"] if platform.machine() in ("x86_64", "AMD64") else [])
libraries: dict[str, ctypes.CDLL | None] = {}
worker_count = os.cpu_count() or 1
workers = ThreadPoolExecutor(worker_count)

def library(source:str) -> ctypes.CDLL | None:
  key = hashlib.sha256(source.encode() + pathlib.Path(__file__).read_bytes() + " ".join(COMPILE_FLAGS).encode()).hexdigest()
  if key in libraries: return libraries[key]
  path = os.path.join(cache_dir, "ptx_cpu", f"{key}.so")
  if not os.path.exists(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
      c_source = Translator(source).render()
      with tempfile.TemporaryDirectory(dir=os.path.dirname(path)) as directory:
        with open(c_path := os.path.join(directory, "kernel.c"), "w") as file: file.write(c_source)
        subprocess.run([os.getenv("CC", "clang"), *COMPILE_FLAGS, c_path, "-o", built := os.path.join(directory, "kernel.so"), "-lm"], check=True)
        os.replace(built, path)
    except Exception: # anything the translator does not cover runs on gpuocelot
      libraries[key] = None
      return None
  libraries[key] = ctypes.CDLL(path)
  libraries[key].run_blocks.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 5 + [ctypes.c_long] * 2
  return libraries[key]

def run(source:str, args, block:tuple[int, int, int], grid:tuple[int, int, int]) -> bool:
  if (kernel := library(source)) is None: return False
  total = grid[0] * grid[1] * grid[2]
  chunk = max(1, -(-total // (worker_count * 4)))
  arguments = ctypes.cast(args, ctypes.c_void_p)
  list(workers.map(lambda first: kernel.run_blocks(arguments, *block, grid[0], grid[1], first, min(total, first + chunk)), range(0, total, chunk)))
  return True

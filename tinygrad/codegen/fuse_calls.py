import re, hashlib
from collections import defaultdict
from dataclasses import replace
from tinygrad.helpers import to_tuple, DEBUG, FUSE_CALLS, FUSE_MAX_GRID, FUSE_MAX_MEMBERS, FUSE_MAX_TEXTURES, FUSE_MAX_IMAGE_WRITES, FUSE_MAX_LOCAL_BYTES
from tinygrad.codegen.compile import get_call_outs_ins
from tinygrad.uop.ops import UOp, Ops, KernelInfo, ProgramInfo
from tinygrad.device import Device, DEV
from tinygrad.dtype import AddrSpace
from tinygrad.renderer import Estimates

KERNEL_PATTERN = re.compile(r"\A((?:#pragma[^\n]*\n)*)__kernel void (\w+)\(([^)]*)\) \{\n(.*)\n\}\s*\Z", re.S)
UNSUPPORTED_BUILTINS = re.compile(r"get_global_id|get_num_groups|get_global_size|get_global_offset|get_work_dim")
LOCAL_DECLARATION = re.compile(r"^[ \t]*(?:__attribute__ \(\([^;\n]*\)\) )?__local [^;\n]*;[ \t]*\n", re.M)
LOCAL_NAME = re.compile(r"__local [\w ]+?[ *]+(\w+)\[")

def buffer_footprint(argument:UOp) -> list[tuple]:
  root, offset = argument, 0
  while root.op in (Ops.AFTER, Ops.BITCAST, Ops.SHRINK, Ops.MSELECT):
    offset, root = offset + (root.src[1].arg * root.src[0].dtype.itemsize if root.op is Ops.SHRINK else 0), root.src[0]
  if root.op is Ops.MSTACK: return [footprint for source in root.src for footprint in buffer_footprint(source)]
  if root.op is Ops.ALLOC: return [(("alloc", id(root)), offset, offset + argument.max_numel() * argument.dtype.itemsize)]
  return [((root.op.name, root.arg.slot if hasattr(root.arg, "slot") else id(root)), 0, 1 << 60)]

def overlaps(first:list, second:list) -> bool:
  return any(left[0] == right[0] and left[1] < right[2] and right[1] < left[2] for left in first for right in second)

def call_footprints(call:UOp) -> tuple[list, list]:
  outs, ins = get_call_outs_ins(call)
  buffers = [(i, footprint) for i, argument in enumerate(call.src[1:]) if argument.addrspace is not AddrSpace.ALU
             for footprint in buffer_footprint(argument)]
  return [footprint for _, footprint in buffers], [footprint for i, footprint in buffers if i in outs or i not in ins]

def is_fence(call:UOp) -> bool:
  if call.arg.hcq is not None: return True
  body = call.body
  return not (body.op in (Ops.PROGRAM, Ops.STORE) or (body.op is Ops.NATIVE and body.arg.code == "encdec"))

def dependency_levels(calls:list[UOp]) -> list[int]:
  footprints = [call_footprints(call) for call in calls]
  levels:list[int] = []
  floor = 0
  for index in range(len(calls)):
    if is_fence(calls[index]):
      levels.append(max(levels, default=-1) + 1)
      floor = levels[index] + 1
      continue
    reads, writes = footprints[index]
    level = floor
    for earlier in range(index):
      earlier_reads, earlier_writes = footprints[earlier]
      if overlaps(reads, earlier_writes) or overlaps(writes, earlier_writes) or overlaps(writes, earlier_reads):
        level = max(level, levels[earlier] + 1)
    levels.append(level)
  return levels

def parse_member(call:UOp):
  program = call.src[0]
  if program.op is not Ops.PROGRAM or len(program.src) < 4 or program.src[2].op is not Ops.SOURCE or program.src[3].op is not Ops.BINARY: return None
  if call.arg.hcq is not None: return None
  parsed = KERNEL_PATTERN.match(program.src[2].arg)
  if parsed is None or UNSUPPORTED_BUILTINS.search(parsed.group(4)) or "__local char pool[" in parsed.group(4): return None
  info = program.arg
  if any(param.addrspace is AddrSpace.ALU for param in info.params): return None
  if tuple(info.globals) != tuple(range(len(call.src) - 1)) or len(info.params) != len(call.src) - 1: return None
  parameters = [text.strip() for text in parsed.group(3).split(",")]
  if len(parameters) != len(info.params): return None
  return parsed.group(1), parsed.group(2), parameters, parsed.group(4)

def rename_identifiers(text:str, names:list[str], suffix:str) -> str:
  if not names: return text
  pattern = re.compile(r"\b(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")\b")
  return pattern.sub(lambda match: match.group(1) + suffix, text)

def parameter_class(declaration:str) -> int:
  if "write_only image" in declaration: return 0
  if "image2d_t" in declaration: return 1
  return 2

def parameter_order(members:list[tuple]) -> list[tuple[int, int]]:
  keyed = [(parameter_class(declaration), member_index, local_index) for member_index, member in enumerate(members) for local_index, declaration in enumerate(member[2])]
  return [(member_index, local_index) for _, member_index, local_index in sorted(keyed)]

def merge_source(members:list[tuple], grid_sizes:list[int], order:list[tuple[int, int]]) -> tuple[str, str]:
  pragmas, signature_parts, local_lines, blocks = [], [], [], []
  renamed_parameters:dict[tuple[int, int], str] = {}
  offset = 0
  for index, ((pragma_block, name, parameters, body), grid) in enumerate(zip(members, grid_sizes)):
    suffix = f"_f{index}"
    for line in pragma_block.splitlines():
      if line not in pragmas: pragmas.append(line)
    parameter_names = [re.search(r"(\w+)\s*$", parameter).group(1) for parameter in parameters]
    local_declarations = LOCAL_DECLARATION.findall(body + "\n")
    local_names = [LOCAL_NAME.search(declaration).group(1) for declaration in local_declarations]
    body_without_locals = LOCAL_DECLARATION.sub("", body + "\n").rstrip("\n")
    renamed_body = rename_identifiers(body_without_locals, parameter_names + local_names, suffix)
    if offset: renamed_body = renamed_body.replace("get_group_id(0)", f"(get_group_id(0)-{offset})")
    for local_index, parameter in enumerate(parameters): renamed_parameters[(index, local_index)] = re.sub(r"(\w+)\s*$", lambda match: match.group(1) + suffix, parameter)
    local_lines += [rename_identifiers(declaration, local_names, suffix).rstrip("\n") for declaration in local_declarations]
    blocks.append((offset + grid, renamed_body))
    offset += grid
  signature_parts = [renamed_parameters[key] for key in order]
  digest = hashlib.md5("".join(member[1] + member[3] for member in members).encode()).hexdigest()[:6]
  name = f"F{len(members)}_{members[0][1]}_{digest}"
  lines = pragmas + [f"__kernel void {name}({', '.join(signature_parts)}) {{"] + local_lines
  for index, (limit, body) in enumerate(blocks):
    head = "if" if index == 0 else "else if" if index < len(blocks) - 1 else "else"
    condition = f" (get_group_id(0) < {limit})" if head != "else" else ""
    lines.append(f"  {head}{condition} {{\n{body}\n  }}")
  lines.append("}")
  return name, "\n".join(lines) + "\n"

def merge_calls(calls:list[UOp], members:list[tuple]) -> UOp:
  programs = [call.src[0] for call in calls]
  grid_sizes = [int(program.arg.global_size[0]) for program in programs]
  order = parameter_order(members)
  name, source = merge_source(members, grid_sizes, order)
  renderer = Device.renderer_for(Device.canonicalize(to_tuple(calls[0].device)[0]), DEV)
  binary = renderer.compiler.compile_cached(source)
  new_slot = {key: position for position, key in enumerate(order)}
  params, arguments = [], []
  for position, (member_index, local_index) in enumerate(order):
    parameter = programs[member_index].arg.params[local_index]
    params.append(parameter.replace(arg=replace(parameter.arg, slot=position)))
    arguments.append(calls[member_index].src[1 + local_index])
  first = programs[0].arg
  merged_grid = (sum(grid_sizes), first.global_size[1], first.global_size[2])
  outs, ins = [], []
  for member_index, program in enumerate(programs):
    outs += [new_slot[(member_index, i)] for i in program.arg.outs]
    ins += [new_slot[(member_index, i)] for i in program.arg.ins]
  info = ProgramInfo(merged_grid, first.local_size, tuple(params), tuple(range(len(params))), tuple(sorted(set(outs))), tuple(sorted(set(ins))), first.target)
  estimates = None
  sink_infos = [program.src[0].arg for program in programs]
  if all(isinstance(sink_info, KernelInfo) and sink_info.estimates is not None for sink_info in sink_infos): estimates = sum((sink_info.estimates for sink_info in sink_infos), Estimates())
  sink = UOp.sink(arg=KernelInfo(name=name, estimates=estimates, optimized=True))
  merged_program = UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=()), UOp(Ops.SOURCE, arg=source), UOp(Ops.BINARY, arg=binary)), arg=info)
  return calls[0].replace(src=(merged_program, *arguments))

LOCAL_SIZE = re.compile(r"__local (\w+) \w+\[(\d+)\]")
LOCAL_ITEM_BYTES = {"float": 4, "half": 2, "int": 4, "uint": 4, "float4": 16, "half4": 8, "char": 1, "uchar": 1}

def local_bytes(member:tuple) -> int:
  return sum(LOCAL_ITEM_BYTES.get(kind, 16) * int(count) for kind, count in LOCAL_SIZE.findall(member[3]))

def chunked(indices:list[int], parsed:list, max_members:int) -> list[list[int]]:
  max_textures, max_writes = FUSE_MAX_TEXTURES.value, FUSE_MAX_IMAGE_WRITES.value
  max_local = FUSE_MAX_LOCAL_BYTES.value
  chunks, current, textures, writes, local = [], [], 0, 0, 0
  for index in indices:
    classes = [parameter_class(declaration) for declaration in parsed[index][2]] if parsed[index] is not None else []
    member_textures, member_writes = classes.count(1), classes.count(0)
    member_local = local_bytes(parsed[index]) if parsed[index] is not None else 0
    if current and (len(current) >= max_members or textures + member_textures > max_textures or writes + member_writes > max_writes or local + member_local > max_local):
      chunks.append(current)
      current, textures, writes, local = [], 0, 0, 0
    current.append(index)
    textures, writes, local = textures + member_textures, writes + member_writes, local + member_local
  if current: chunks.append(current)
  return chunks

def fuse_calls(linear:UOp) -> UOp:
  if not FUSE_CALLS.value or any(call.op is Ops.AFTER for call in linear.src): return linear
  calls = list(linear.src)
  levels = dependency_levels(calls)
  max_grid = FUSE_MAX_GRID.value
  max_members = FUSE_MAX_MEMBERS.value
  parsed = [parse_member(call) for call in calls]
  by_level:dict[int, list[int]] = defaultdict(list)
  for index, level in enumerate(levels): by_level[level].append(index)
  output:list[UOp] = []
  for level in sorted(by_level):
    groups:dict[tuple, list[int]] = defaultdict(list)
    singles:list[int] = []
    for index in by_level[level]:
      member = parsed[index]
      if member is None: singles.append(index); continue
      info = calls[index].src[0].arg
      if info.global_size[0] * info.global_size[1] * info.global_size[2] > max_grid: singles.append(index); continue
      groups[(tuple(info.local_size), info.global_size[1], info.global_size[2], info.target, calls[index].src[1].device)].append(index)
    for indices in [*([i] for i in singles), *groups.values()]:
      for chunk in chunked(indices, parsed, max_members):
        if len(chunk) == 1: output.append(calls[chunk[0]])
        else: output.append(merge_calls([calls[i] for i in chunk], [parsed[i] for i in chunk]))
  if DEBUG >= 1: print(f"fuse_calls: {len(calls)} -> {len(output)} calls, {max(levels) + 1 if levels else 0} levels")
  return linear.replace(src=tuple(output))

import unittest
from dataclasses import replace
from tinygrad import Tensor, dtypes, nn
from tinygrad.helpers import Context
from tinygrad.codegen.compile import compile_cache, compile_linear, lower_and_compile
from tinygrad.codegen.fuse_calls import dependency_levels, fuse_calls, is_fence
from tinygrad.runtime.support.hcq2 import HCQInfo
from tinygrad.uop.ops import KernelInfo, UOp

def independent_chain_calls() -> list:
  a = Tensor.full((4,), 2, dtype=dtypes.int32, device="NULL").contiguous().realize()
  b = Tensor.full((4,), 3, dtype=dtypes.int32, device="NULL").contiguous().realize()
  out = ((a + 1).contiguous() + (b + 1).contiguous()).contiguous()
  return list(lower_and_compile(out.linear_with_externs()[0]).src)

class TestFuseCalls(unittest.TestCase):
  def test_levels_without_fence(self):
    self.assertEqual(dependency_levels(independent_chain_calls()), [0, 0, 1])

  def test_fence_is_not_crossed(self):
    calls = independent_chain_calls()
    self.assertFalse(any(is_fence(call) for call in calls))
    calls[1] = calls[1].replace(arg=replace(calls[1].arg, hcq=HCQInfo(("NULL",))))
    self.assertTrue(is_fence(calls[1]))
    levels = dependency_levels(calls)
    self.assertGreater(levels[1], levels[0])
    self.assertGreater(levels[2], levels[1])

  def test_fence_follows_every_earlier_call(self):
    calls = independent_chain_calls()
    calls[2] = calls[2].replace(arg=replace(calls[2].arg, hcq=HCQInfo(("NULL",))))
    levels = dependency_levels(calls)
    self.assertGreater(levels[2], max(levels[:2]))

  def test_lane_reader_follows_multi_writer(self):
    sharded = Tensor.empty(8, 4, device="NULL").shard(("NULL:1", "NULL:2"), axis=0).realize()
    for gathered in ((sharded + 1).contiguous().to("NULL"), sharded.to("NULL").shard(("NULL:1", "NULL:2"), axis=0) + 1):
      calls = list(lower_and_compile(gathered.contiguous().linear_with_externs()[0]).src)
      levels = dependency_levels(calls)
      self.assertEqual(levels, sorted(levels))
      self.assertGreater(levels[-1], 0)

  def test_undetected_read_follows_writer(self):
    def kernel(out:UOp, source:UOp) -> UOp:
      index = UOp.range(4, 0)
      value = UOp.native("atomic_load({0})", fmt=True, dtype=dtypes.int32).call(source.index(index))
      return out.index(index).store(value).end(index).sink(arg=KernelInfo(opts_to_apply=()))
    source = (Tensor.empty(4, dtype=dtypes.int32, device="NULL") + 1).contiguous()
    out = Tensor.custom_kernel(Tensor.empty(4, dtype=dtypes.int32, device="NULL"), source, fxn=kernel)[0]
    self.assertEqual(dependency_levels(list(lower_and_compile(out.linear_with_externs()[0]).src)), [0, 1])

  def test_gradient_reader_follows_atomic_writer(self):
    with Context(USE_ATOMICS=1, DEV="NULL"):
      embedding = nn.Embedding(16, 8)
      embedding.weight = Tensor.empty(16, 8).is_param_(True)
      hidden = embedding(Tensor.empty(2, 4, dtype=dtypes.int32)) @ Tensor.empty(8, 8)
      (hidden.relu() @ Tensor.empty(8, 8)).square().sum().backward()
      calls = list(lower_and_compile((embedding.weight.grad * 2).contiguous().linear_with_externs()[0]).src)
    names = [call.src[0].src[0].arg.name for call in calls]
    levels = dependency_levels(calls)
    self.assertGreater(levels[-1], levels[names.index("embedding_bwd")])

  def test_devices_are_not_merged(self):
    with Context(DEV="NULL:OPENCL", FUSE_CALLS=1):
      outputs = [(Tensor.empty(64, 4, device=device) + 1).contiguous() for device in ("NULL:1", "NULL:1", "NULL:2")]
      fused = fuse_calls(lower_and_compile(Tensor.linear_with_externs(*outputs)[0]))
    self.assertEqual([{argument.device for argument in call.src[1:]} for call in fused.src], [{"NULL:1"}, {"NULL:2"}])

  def test_compiled_linear_is_unchanged(self):
    with Context(FUSE_CALLS=1):
      compiled = compile_linear((Tensor.empty(4, device="NULL") + 1).linear_with_externs()[0])
      self.assertIs(compile_linear(compiled), compiled)

  def test_fuse_knobs_change_compile_cache_key(self):
    linear = Tensor.full((4,), 2, dtype=dtypes.int32, device="NULL").contiguous().realize()
    linear = (linear + 1).contiguous().linear_with_externs()[0]
    for knob, value in [("FUSE_CALLS", 1), ("FUSE_MAX_GRID", 8), ("FUSE_MAX_MEMBERS", 2), ("FUSE_MAX_TEXTURES", 4),
                        ("FUSE_MAX_IMAGE_WRITES", 2), ("FUSE_MAX_LOCAL_BYTES", 1024), ("NO_MEMORY_PLANNER", 1)]:
      with self.subTest(knob=knob):
        compile_cache.clear()
        with Context(CACHELEVEL=0):
          compile_linear(linear, cache=True)
          with Context(**{knob: value}): compile_linear(linear, cache=True)
        self.assertEqual(len(compile_cache), 2)

if __name__ == "__main__":
  unittest.main()

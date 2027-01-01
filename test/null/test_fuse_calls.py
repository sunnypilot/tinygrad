import unittest
from dataclasses import replace
from tinygrad import Tensor, dtypes
from tinygrad.helpers import Context
from tinygrad.codegen.compile import compile_cache, compile_linear, lower_and_compile
from tinygrad.codegen.fuse_calls import dependency_levels, is_fence
from tinygrad.runtime.support.hcq2 import HCQInfo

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

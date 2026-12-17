import unittest
import numpy as np
from tinygrad import Tensor, TinyJit, Device
from tinygrad.helpers import Context

def run_graph(fuse:int) -> list[np.ndarray]:
  with Context(FUSE_CALLS=fuse):
    @TinyJit
    def graph(x:Tensor) -> tuple[Tensor, Tensor, Tensor]:
      first, second = (x * 2 + 1).contiguous(), (x - 3).contiguous()
      return (first + second).contiguous().realize(), first.sum(axis=1).realize(), (second * first).realize()
    rng = np.random.default_rng(0)
    for _ in range(3): outputs = graph(Tensor(rng.standard_normal((8, 64)).astype(np.float32), device="CL").realize())
    return [output.numpy() for output in outputs]

@unittest.skipUnless(Device.DEFAULT == "CL", "needs the CL device")
class TestFuseCallsParity(unittest.TestCase):
  def test_outputs_identical(self):
    for reference, fused in zip(run_graph(0), run_graph(1)): np.testing.assert_array_equal(reference, fused)

if __name__ == "__main__":
  unittest.main()

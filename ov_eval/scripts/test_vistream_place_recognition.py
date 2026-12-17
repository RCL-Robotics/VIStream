"""Place recognition: the SALAD aggregator's descriptor and the checkpoint check (no weights needed)."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import vistream_place_recognition as place

READY = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(READY, "needs PyTorch")
class AggregatorTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.manual_seed(0)
        self.torch, (_, self.Aggregator) = torch, place._modules(torch)

    def test_the_descriptor_is_one_unit_row_of_8448_values(self):
        aggregator = self.Aggregator().eval()
        with self.torch.no_grad():
            rows = aggregator(self.torch.randn(2, place.CHANNELS, 28, 37), self.torch.randn(2, place.CHANNELS))
        self.assertEqual(tuple(rows.shape), (2, 8448))
        self.assertTrue(self.torch.allclose(rows.norm(dim=1), self.torch.ones(2), atol=1e-5))

    def test_a_checkpoint_without_the_aggregator_is_refused(self):
        holder = self.torch.nn.Module()
        holder.aggregator = self.Aggregator()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "salad.ckpt"
            self.torch.save({"state_dict": {}}, path)
            with self.assertRaisesRegex(RuntimeError, "aggregator"):
                place.load_checkpoint(holder, str(path), self.torch)
            self.torch.save({"state_dict": {"model." + k: v for k, v in holder.state_dict().items()}}, path)
            place.load_checkpoint(holder, str(path), self.torch)       # the reference checkpoint's key prefix


if __name__ == "__main__":
    unittest.main()

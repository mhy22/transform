import unittest
import torch
from src.model import PatchEmbed, ViTTiny


class TestViTShapes(unittest.TestCase):
    def test_patch_embedding_shape(self):
        model = PatchEmbed(image_size=32, patch_size=4, embed_dim=192)
        self.assertEqual(tuple(model(torch.randn(2, 3, 32, 32)).shape), (2, 64, 192))

    def test_model_output_shape(self):
        model = ViTTiny()
        self.assertEqual(tuple(model(torch.randn(2, 3, 32, 32)).shape), (2, 10))

    def test_attention_shape(self):
        model = ViTTiny()
        logits, attentions = model(torch.randn(2, 3, 32, 32), return_attention=True)
        self.assertEqual(tuple(logits.shape), (2, 10))
        self.assertEqual(len(attentions), 6)
        self.assertEqual(tuple(attentions[0].shape), (2, 3, 65, 65))


if __name__ == "__main__":
    unittest.main()

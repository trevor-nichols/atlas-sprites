"""Small offline checks. Optional full-weight checks use the local review folders."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from PIL import Image

from atlas_sprites import Atlas, prepare_image
from atlas_sprites._dit import AtlasDiT, sample
from atlas_sprites.pipeline import choose_device


class TestInference(unittest.TestCase):
    def test_prepare(self):
        x = Image.new("RGBA", (28, 70))
        x.paste((255, 0, 0, 255), (0, 0, 16, 8))
        y = prepare_image(x, fit=True)
        self.assertEqual(y.size, (128, 128))
        self.assertEqual(y.getpixel((64, 64)), (255, 0, 0))
        self.assertEqual(y.getpixel((0, 0)), (229, 229, 229))
        with self.assertRaises(ValueError):
            prepare_image(Image.new("RGBA", (24, 24)))

    def test_config_integrity(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "configuration"):
                Atlas(tmp)

    def test_invalid_parameters(self):
        a = Atlas.__new__(Atlas)
        a.variant = "text"
        a.defaults = dict(text_guidance=3, image_guidance=2)
        for kwargs in [{}, {"image": "no.png"}, {"prompt": " "}, {"prompt": "apple", "steps": 0},
                       {"prompt": "apple", "cfg": float("nan")}, {"prompt": "apple", "count": 32}]:
            with self.assertRaises(ValueError):
                a.generate(**kwargs)

    def test_cpu(self):
        self.assertEqual(choose_device("cpu"), (torch.device("cpu"), torch.float32))

    @torch.no_grad()
    def test_guidance_and_mask(self):
        torch.manual_seed(0)
        net = AtlasDiT(dict(width=16, heads=2, depth=1, text_width=8, text_length=4))
        for p in net.parameters():
            p.uniform_(-0.1, 0.1)
        net.freq.fill_(0.5)
        yes = torch.tensor([True, False])
        features = torch.randn(2, 4, 8)
        valid = torch.tensor([[True, True, False, False]] * 2)
        ctx = net.condition(features, valid, None, yes, ~torch.ones_like(yes))
        noise = torch.randn(1, 4, 16, 16)
        x = sample(net, noise, ctx, 3, 2)
        self.assertTrue(torch.isfinite(x).all())
        features[1] += 100
        features[~valid] = 400
        ctx = net.condition(features, valid, None, yes, ~torch.ones_like(yes))
        torch.testing.assert_close(x, sample(net, noise, ctx, 3, 2), rtol=0, atol=0)


@unittest.skipUnless(os.getenv("ATLAS_TEST_WEIGHTS"), "Set ATLAS_TEST_WEIGHTS for real models")
class TestModels(unittest.TestCase):
    def test_incomplete_export(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            good = Path(os.environ["ATLAS_TEST_WEIGHTS"]) / "text" / "config.json"
            (folder / "config.json").write_bytes(good.read_bytes())
            (folder / "model.safetensors").write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                Atlas(folder)

    def test_generation(self):
        device = os.getenv("ATLAS_TEST_DEVICE", "auto")
        variants = ["text"]
        if os.getenv("ATLAS_TEST_MULTIMODAL") == "1":
            variants.append("multimodal")
        for variant in variants:
            model = Atlas(Path(os.environ["ATLAS_TEST_WEIGHTS"]) / variant, device=device)
            image = Image.new("RGB", (64, 72), "green")
            cases = []
            if variant == "multimodal":
                cases.append(dict(image=image))
            cases.append(dict(prompt="A yellow pear"))
            if variant == "multimodal":
                cases.append(dict(image=image, prompt="A green gem"))
            for case in cases:
                result = model.generate(**case, steps=3)[0]
                if 'prompt' not in case:
                    self.assertIsNone(model.encoder)
                self.assertEqual((result.size, result.mode), ((16, 16), "RGBA"))
            del model


if __name__ == "__main__":
    unittest.main()

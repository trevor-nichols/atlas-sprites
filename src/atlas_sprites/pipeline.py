"""Public local inference API for Atlas v1."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file

from ._dit import AtlasDiT, sample
from ._encoder import CaptionEncoder, sha256
from ._release import CONFIG_HASHES


def choose_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    device = torch.device(name)
    if device.type == "cpu":
        return device, torch.float32
    if device.type == "cuda" and torch.cuda.is_available():
        with torch.cuda.device(device):
            bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        return device, torch.bfloat16 if bf16 else torch.float32
    if device.type == "mps" and torch.backends.mps.is_available():
        bf16 = torch.backends.mps.is_macos_or_newer(14, 0)
        return device, torch.bfloat16 if bf16 else torch.float32
    raise ValueError(f"Unsupported or unavailable device {name}. Try cpu.")


def prepare_image(image, fit=False):
    """Use the training background. 'fit' centers a subject with existing transparency."""
    if isinstance(image, Image.Image):
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
    else:
        with Image.open(image) as src:
            rgba = ImageOps.exif_transpose(src).convert("RGBA")
    bbox = rgba.getchannel("A").point(lambda v: 255 if v >= 128 else 0).getbbox()
    if not bbox:
        raise ValueError("No visible subject in the input image.")
    gray = (229, 229, 229)
    if fit:
        crop = rgba.crop(bbox)
        framed = ImageOps.pad(crop, (100, 100), method=Image.Resampling.LANCZOS)
        rgba = Image.new("RGBA", (128, 128))
        rgba.paste(framed, (14, 14))
    rgb = Image.new("RGB", rgba.size, gray)
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    return ImageOps.pad(rgb, (128, 128), method=Image.Resampling.LANCZOS, color=gray)


class Atlas:
    """One verified generator. The text encoder loads only on the first text request."""

    def __init__(self, model_dir, *, device="auto", encoder_dir=None):
        root = Path(model_dir)
        cfg_path = root / "config.json"
        if sha256(cfg_path) not in CONFIG_HASHES:
            raise ValueError("Unrecognized Atlas configuration. Check the package and model versions.")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        weights = root / "model.safetensors"
        if sha256(weights) != cfg["model_sha256"]:
            raise ValueError("Atlas weights failed SHA-256 verification.")
        self.device, self.dtype = choose_device(device)
        self.variant = cfg["variant"]
        self.encoder_dir = encoder_dir
        self.encoder = None
        self.defaults = cfg["sampler"]
        with torch.device("meta"):
            net = AtlasDiT(cfg)
        net.load_state_dict(load_file(weights), strict=True, assign=True)
        freq = net.freq.float().clone()
        self.net = net.eval().requires_grad_(False).to(device=self.device, dtype=self.dtype)
        self.net.freq = freq.to(self.device)

    @torch.inference_mode()
    def generate(self, prompt=None, *, image=None, seed=713, count=1,
                 steps=30, cfg=None, fit=False, hard_alpha=False):
        """Return a list of native RGBA PIL images. Consecutive seeds yield variations."""
        text = prompt is not None
        picture = image is not None
        if text and (not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 512):
            raise ValueError("Provide a nonempty, short description.")
        if picture and self.variant != "multimodal":
            raise ValueError("Reference images require the multimodal variant.")
        if not text and not picture:
            raise ValueError("Supply a prompt or an image.")
        if fit and not picture:
            raise ValueError("Fitting needs a reference image.")
        if cfg is None:
            cfg = self.defaults["image_guidance" if picture else "text_guidance"]
        for name, value, lo, hi in [
            ("count", count, 1, 16), ("steps", steps, 1, 80), ("seed", seed, 0, 2**32 - 1)
        ]:
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"{name} must be an integer in [{lo}, {hi}].")
        if type(cfg) not in (int, float) or not 0 <= cfg <= 8:
            raise ValueError("CFG must be between 0 and 8.")
        dev = self.device
        reference = None
        if picture:
            array = np.repeat(np.asarray(prepare_image(image, fit))[None], count, axis=0)
            pixels = torch.from_numpy(array).permute(0, 3, 1, 2).to(dev).float() / 127.5 - 1
            reference = pixels.to(self.dtype)
        if text:
            if self.encoder is None:
                self.encoder = CaptionEncoder(self.encoder_dir, dev, self.dtype)
            features, valid = self.encoder([prompt] * count)
        else:
            features = torch.zeros(count, 1, 2048, dtype=self.dtype, device=dev)
            valid = torch.ones(count, 1, dtype=torch.bool, device=dev)
        flags = torch.ones(count, device=dev, dtype=torch.bool)
        if cfg != 1:
            features = torch.cat((features, features))
            valid = torch.cat((valid, valid))
            if picture:
                reference = torch.cat((reference, reference))
            flags = torch.cat((flags, torch.zeros_like(flags)))
        context = self.net.condition(features, valid, reference, flags & text, flags & picture)
        noise = torch.stack([
            torch.randn(4, 16, 16, generator=torch.Generator().manual_seed((seed + i) % 2**32))
            for i in range(count)
        ]).to(dev)
        result = sample(self.net, noise, context, steps, float(cfg)).cpu()
        if not torch.isfinite(result).all():
            raise RuntimeError("Non-finite result. Retry using CPU.")
        rgba = ((result.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy()
        if hard_alpha:
            rgba[..., 3] = np.where(rgba[..., 3] >= 128, 255, 0)
        rgba[rgba[..., 3] == 0, :3] = 0
        return [Image.fromarray(row) for row in rgba]


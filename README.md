# Atlas Sprites

Atlas v1 turns short English descriptions into transparent 16×16 sprites. It samples directly in RGBA space. Use the Python API to keep the model loaded, or run the CLI for individual assets.

![Selected Atlas outputs enlarged without smoothing](examples/sprites.png)

## Private review

The [text specialist](https://huggingface.co/trevor-nichols/atlas-v1-text) contains the 200,000-step EMA weights. This checkout includes the runtime and examples. Only authorized reviewers can download the weights. The 225,000-step multimodal candidate remains offline pending review.

The text specialist passed checks on CPU, Apple Silicon MPS and NVIDIA CUDA. On an RTX 4090, a warm 30-step single draw took about 0.24 seconds. See [device checks](docs/benchmarks.md) for details.

## Credits

Thank you to [Angais](https://huggingface.co/Angais) for creating [Pixel Art Atlas](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m) and publishing the sprites and original English captions. We designed the 316M-parameter generator, trained it from scratch with a frozen Voyage 4 Nano encoder, and built the inference and evaluation tools. We used no Angais model weights.

For the multimodal study, we added synthetic references to 1,050,109 training records. The text specialist used only captions and sprite targets. Neither dataset is included here.

## First sprite

Use Python 3.11 or later. From a clean checkout on macOS or Linux, run these commands in a terminal. For NVIDIA, [install the CUDA build of PyTorch](https://pytorch.org/get-started/locally/) inside the virtual environment before installing the package.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
hf auth login
hf download trevor-nichols/atlas-v1-text --revision e58051c754e485f7e183dda27acc77a37e41f5cf --local-dir weights/text
atlas-sprites --model weights/text --prompt "A purple wizard with a crooked hat" --seed 713 --output wizard.png
```

If you already have the reviewed weights, put the config and Safetensors file in `weights/text/` and skip both `hf` commands. Start with 30 sampling steps and guidance 3. The first text request downloads a pinned [Voyage 4 Nano](https://huggingface.co/MongoDB/voyage-4-nano) snapshot. Inference runs locally. See [installation and offline use](docs/installation.md) for verified versions, disk requirements and device selection.

## Python

```python
from atlas_sprites import Atlas

model = Atlas("weights/text", device="auto")
images = model.generate("A blue crab with one oversized claw", count=4, seed=713)
for i, image in enumerate(images):
    image.save(f"crab-{i}.png")
```

Each result is a Pillow RGBA image. The [example settings](examples/generation.json) include the original prompts and seeds. Enlarge previews with nearest-neighbor interpolation. Keep the native PNG for export. To get a binary mask, pass `hard_alpha=True` or `--hard-alpha`. For the full CLI, run `atlas-sprites --help`.

## Evaluation and limits

The text specialist matched the target most closely in 77.3% of 4,604 held-out cases when compared with 19 other sprites in the same category. In a separate masked review of 100 of those cases, one AI reviewer recognized 81 subjects. Both text checkpoints struggled more with unseen families.

The model works best on individual subjects. Precise spatial relationships, counts, text, tiny details and multiple objects can fail. Occasionally the foreground fills the canvas. Check transparency and edges before using a sprite in a game.

- [Final evaluation and limitations](docs/benchmarks.md)
- [Generator, encoder and sampling](docs/architecture.md)
- [Data sources, attribution and release status](THIRD_PARTY.md)

Atlas is an independent project. No license for redistribution of these release candidates is granted in this review build.


# Atlas v1

**Generate transparent 16×16 pixel art from text, an image, or both.** Atlas draws each sprite at its final resolution, including the alpha channel. Save the native PNG or enlarge it with nearest-neighbor scaling for a crisp preview.

[Try Sprite Studio](https://huggingface.co/spaces/trevor-nichols/atlas-sprite-studio) · [Text model](https://huggingface.co/trevor-nichols/atlas-v1-text) · [Multimodal model](https://huggingface.co/trevor-nichols/atlas-v1-multimodal) · [Gallery](showcase/README.md) · [Evaluation](docs/benchmarks.md)

![Three Atlas sprites on an illustrated sunset landscape, a fox, wizard and crowned slime](showcase/hero.png)

## Choose a model

| Start with | Checkpoint | Suggested settings |
| --- | --- | --- |
| A short English description | [Text specialist](https://huggingface.co/trevor-nichols/atlas-v1-text) · 200k EMA | 30 steps, guidance 3 |
| A photo, illustration or render | [Multimodal](https://huggingface.co/trevor-nichols/atlas-v1-multimodal) · 225k EMA | 30 steps, guidance 2 |
| A reference plus a detail like “purple potion” | [Multimodal](https://huggingface.co/trevor-nichols/atlas-v1-multimodal) · 225k EMA | 30 steps, guidance 2 |

Use the [browser studio](https://huggingface.co/spaces/trevor-nichols/atlas-sprite-studio) to crop, remove a background, compare seeds and download a sprite. Run the Python package locally on CPU, Apple Silicon MPS or NVIDIA CUDA.

![A photograph, cartoon, render and illustration become sprites. A fixed bottle drawing yields three potion colors.](showcase/conditioning.png)

## Generate your first sprite

Use Python 3.11 or newer. The [installation guide](docs/installation.md) covers pip, uv, CUDA, offline use and checksum verification. On NVIDIA, install a [compatible CUDA build of PyTorch](https://pytorch.org/get-started/locally/) inside the environment before installing Atlas.

```sh
git clone https://github.com/trevor-nichols/atlas-sprites.git
cd atlas-sprites
uv venv --python 3.12
source .venv/bin/activate
uv pip install .
hf download trevor-nichols/atlas-v1-text --revision v1.0.0 --local-dir weights/text
atlas-sprites --model weights/text --prompt "A purple wizard with a crooked hat" --seed 713 --output wizard.png
```

The first text prompt downloads a pinned [Voyage 4 Nano](https://huggingface.co/MongoDB/voyage-4-nano) encoder. The runtime verifies the model configuration and weights before loading them. Each generator is about 1.27 GB. Image-only inference skips the text encoder.

For a reference, download the second model. These commands use the same illustration and seed. The second adds a color cue.

```sh
hf download trevor-nichols/atlas-v1-multimodal --revision v1.0.0 --local-dir weights/multimodal
atlas-sprites --model weights/multimodal --image showcase/inputs/potion.png --fit --output bottle.png
atlas-sprites --model weights/multimodal --image showcase/inputs/potion.png --fit --prompt "A round glass bottle of purple potion with a cork" --output potion.png
```

![With the same seed, a caption adds a green leaf to an apple and color to a potion](showcase/combined.png)

## Python API

```python
from atlas_sprites import Atlas

text = Atlas("weights/text", device="auto")
dragons = text.generate("A little baby dragon", count=8, seed=768, cfg=2, steps=30)
for i, sprite in enumerate(dragons):
    sprite.save(f"dragon-{i}.png")

model = Atlas("weights/multimodal")
bottle = "showcase/inputs/potion.png"
model.generate(image=bottle, fit=True, seed=713)[0].save("flask.png")
purple = model.generate(
    "A round glass bottle of purple potion with a cork",
    image=bottle, fit=True, seed=713, cfg=2,
)
purple[0].save("purple.png")
```

Each call returns Pillow RGBA images. A batch uses consecutive seeds. Keep the batch size, precision, software and device fixed for the closest reproduction. Use `--fit` to center the visible pixels of a transparent input. For an opaque photo, crop around one subject or remove its background first. See `atlas-sprites --help` for all options.

![Three prompts rendered across eight seeds each](showcase/variations.png)

These are curated generations. The [gallery](showcase/README.md) includes the original 16×16 PNGs, inputs, prompts and settings. The hero combines three untouched outputs with an illustrated landscape.

## How it works

We trained a **316,339,696-parameter single-stream diffusion transformer** from scratch. It learns rectified-flow velocity over 2×2 RGBA patches. The generator sees sprite, text and spatial reference tokens together. A frozen Voyage 4 Nano encoder represents the prompt.

Angais created and publicly released the original [Pixel Art Atlas dataset](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m). We preserved the original sprites and captions, developed a subject taxonomy and quality checks, and created over a million synthetic reference pairs. We designed the generator, ran the architecture experiments, developed the multimodal curriculum and evaluation, and built the inference runtime and demo.

All **1,127,509** eligible sprites appeared in the 200,000-step text phase. The 25,000-step continuation mixed text, images, both and unconditional examples. It used **709,415 distinct pairs** from 1,050,109 available, with 880,000 image-conditioned draws.

[Architecture](docs/architecture.md) · [Data, augmentation and training](docs/training.md) · [Credits and third-party terms](THIRD_PARTY.md)

## Evaluation and limits

We generated one output per protected case and mode. The automated score ranks the target sprite by color and shape among 20 same-category candidates. A separate masked AI review assessed recognizability on a smaller stratified sample.

| Checkpoint and input | Cases | Closest target | Recognizable in sample |
| --- | ---: | ---: | ---: |
| Text specialist · text | 4,604 | 77.3% | 81/100 |
| Multimodal · text | 4,604 | 76.2% | 82/100 |
| Multimodal · image | 504 | 88.3% | 54/58 |
| Multimodal · both | 504 | 91.7% | 56/58 |

Several drawings can fit one prompt. Similarity to the target can miss a good alternative. The visual sample is small, and the image tests used synthetic references derived from the targets. See [methods, cohort breakdowns and uncertainty](docs/benchmarks.md) before interpreting the differences.

Atlas works best with one subject. Small lettering, precise poses, unfamiliar compounds and relationships between objects can be unreliable. Combined conditioning can change the outline along with an attribute. Inspect edges on the intended background before importing into a game.

![One unchanged transparent sprite on checkerboard, cream and dusk backgrounds](showcase/transparency.png)

## License

Atlas Sprites 1.0.0, Atlas Sprite Studio and both Atlas v1 generator checkpoints are available under the [Apache License 2.0](LICENSE). The original dataset, separately downloaded encoder and other third-party materials retain their respective terms. See the [credits and notices](THIRD_PARTY.md).

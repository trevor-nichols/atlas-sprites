# Install Atlas Sprites

Use Python 3.11 or newer and a compatible [PyTorch build](https://pytorch.org/get-started/locally/). The commands below use a macOS or Linux shell. You can run every example locally after downloading the required weights.

## 1. Install the runtime

```sh
git clone https://github.com/trevor-nichols/atlas-sprites.git
cd atlas-sprites
```

Choose **one** of the following installation methods. On NVIDIA, check the [CUDA instructions](#device-selection) before installing the package.

### With uv

Create a [uv virtual environment](https://docs.astral.sh/uv/pip/environments/) and install the checkout.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install .
uv pip check
atlas-sprites --help
```

### With pip

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
python -m pip check
atlas-sprites --help
```

### Device selection

The default `auto` tries CUDA first, then Apple Silicon MPS, then CPU. Explicitly choosing an unavailable device raises an error. Use `--device` on the command line or pass `device="cpu"`, `device="mps"` or `device="cuda"` to `Atlas`.

| Device | Setup and checks |
| --- | --- |
| CPU | FP32. Set `OMP_NUM_THREADS=2` to limit CPU use on a shared machine. |
| Apple Silicon | Use native arm64 Python. Check `python -c "import torch; print(torch.backends.mps.is_available())"`. Atlas uses BF16 on MPS with macOS 14 or newer and FP32 on earlier versions. |
| NVIDIA CUDA | In the activated environment, use [PyTorch's installation selector](https://pytorch.org/get-started/locally/) to install the Torch wheel for your system **before** installing Atlas. Use `uv pip install` in place of `pip install` with uv. Check `python -c "import torch; print(torch.cuda.is_available())"`. Atlas selects BF16 if supported natively, otherwise FP32. |

We checked both generators on Apple Silicon with Python 3.14 and the text specialist on Linux with Python 3.12.3 and an RTX 4090. The [macOS dependency snapshot](../requirements-macos.txt) is specific to that Mac environment. See [device checks and timings](benchmarks.md#inference-checks).

## 2. Download the generators

The package installs the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli). Run either or both commands from the checkout. The [text specialist](https://huggingface.co/trevor-nichols/atlas-v1-text) is the default recommendation for text. The [multimodal model](https://huggingface.co/trevor-nichols/atlas-v1-multimodal) accepts images, text or both.

```sh
hf download trevor-nichols/atlas-v1-text --revision v1.0.0 --local-dir weights/text
hf download trevor-nichols/atlas-v1-multimodal --revision v1.0.0 --local-dir weights/multimodal
```

Allow approximately 1.27 GB per generator and 705 MB for the shared text encoder, in addition to Python and PyTorch. Each generator directory needs its matching `config.json` and `model.safetensors`. The package checks the configuration against a pinned SHA-256 digest, then verifies the weights against the configuration. Preserve both files byte for byte. If verification fails, check that the model and package versions match, then download a fresh copy.

To verify the complete snapshots, run the following in each downloaded model folder. Use the command for your operating system.

```sh
# macOS
shasum -a 256 -c SHA256SUMS
# Linux
sha256sum -c SHA256SUMS
```

## 3. Generate a sprite

Run the examples from the repository root. The first text request also downloads the pinned [Voyage 4 Nano encoder](https://huggingface.co/MongoDB/voyage-4-nano). Image-only inference skips the encoder.

```sh
atlas-sprites --model weights/text --prompt "A purple wizard with a crooked hat" --seed 713 --output wizard.png
atlas-sprites --model weights/multimodal --image examples/reference.png --fit --output reference-sprite.png
atlas-sprites --model weights/multimodal --image examples/reference.png --fit --prompt "A red apple with a green leaf" --output apple.png
```

For repeated requests, keep one model loaded. Each `generate` call returns a list of Pillow RGBA images. The Python API accepts a path or a Pillow image as the reference.

```python
from PIL import Image
from atlas_sprites import Atlas

model = Atlas("weights/multimodal", device="auto")
sprites = model.generate(
    "A red apple with a green leaf",
    image="examples/reference.png",
    fit=True,
    seed=713,
    count=4,
    steps=30,
    cfg=2,
)
for index, sprite in enumerate(sprites):
    sprite.save(f"variation-{index}.png")

sprites[0].resize((256, 256), Image.Resampling.NEAREST).save("preview.png")
```

### Settings

| Option | Behavior |
| --- | --- |
| `--prompt` | Short English description. The limits are 512 characters and 64 encoder tokens. Longer prompts raise an error. |
| `--image` | A Pillow-readable image. Start with one isolated subject and a simple background. |
| `--fit` | Center the region with alpha of at least 128 on a light-gray square. For an opaque photograph this fits the whole image. Remove the background first if needed. |
| `--seed` | Integer from 0 to 4,294,967,295. Defaults to 713. |
| `--count` | 1–16. Each variation increments the seed with 32-bit wraparound. Use one at a time on low-memory devices. |
| `--cfg` | 0–8. Start at 3 for text or 2 with a reference. Try 2 for more variation from text. |
| `--steps` | 1–80. The default and evaluation setting is 30. |
| `--hard-alpha` | Threshold alpha at 128 for binary transparency. The default preserves continuous alpha. |
| `--output` | PNG path. For multiple results, `sprite.png` becomes `sprite-01.png`, `sprite-02.png` and so on. The CLI refuses to overwrite existing outputs. |

## Offline inference

The local runtime processes prompts and images on your device. For text or combined conditioning on an offline machine, populate the shared encoder directory ahead of time. Run this with the installed package on a connected computer.

```python
from huggingface_hub import snapshot_download
from atlas_sprites._encoder import FILES, REPO, REVISION

snapshot_download(
    REPO, revision=REVISION, allow_patterns=list(FILES),
    local_dir="encoder", token=False,
)
```

Transfer this directory, including the upstream license and notice, along with the generator folders. Install the runtime on the destination. Use `--encoder-dir encoder` or `Atlas("weights/text", encoder_dir="encoder")`. The runtime verifies every required encoder file by SHA-256 and executes no downloaded model code. If you have already populated the normal Hugging Face cache on that machine, you can also use `HF_HUB_OFFLINE=1`.

## Run the tests

The first command runs the small offline tests. The second also exercises both generators and all three conditioning modes using a short three-step sampling check. It requires the two weight directories and access to the encoder or a populated encoder cache.

```sh
python -m unittest discover -v -s tests
ATLAS_TEST_WEIGHTS=weights ATLAS_TEST_DEVICE=cpu ATLAS_TEST_MULTIMODAL=1 python -m unittest discover -v -s tests
```

Replace `cpu` with `mps` or `cuda` on the corresponding hardware. Omit `ATLAS_TEST_MULTIMODAL=1` to test just the text specialist. Use the 30-step examples above for a visual check.

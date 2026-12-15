# Installation and operation

## Requirements

Use Python 3.11+ and a compatible PyTorch build. The release checks used Python 3.14 on Apple Silicon for both models and Python 3.12.3 on Linux with an RTX 4090 for the text specialist. See [verification results](benchmarks.md) for the tested versions. [PyTorch's installation selector](https://pytorch.org/get-started/locally/) lists current Python, OS and GPU combinations. The complete Mac environment is recorded in [requirements-macos.txt](../requirements-macos.txt). Do not install that platform-specific snapshot on a CUDA machine.

Use an isolated environment. On macOS and Linux, run the following commands from the source checkout.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
python -m pip check
atlas-sprites --help
```

To use a review wheel in an activated virtual environment, replace the source installation step with `python -m pip install atlas_sprites-1.0.0rc1-py3-none-any.whl` from the distribution directory. The wheel contains the runtime. Use the source archive for documentation, examples and tests. For the pinned Mac dependencies, run `python -m pip install -r requirements-macos.txt` before installing the package on the matching Python and macOS platform.

For an NVIDIA machine install the matching CUDA-enabled Torch wheel before `python -m pip install .`. Check `python -c "import torch; print(torch.cuda.is_available())"` and select `--device cuda`. On Apple Silicon, select `--device mps`. The default `auto` checks CUDA first, then MPS, then CPU. Explicitly requested unavailable devices fail with an error. On CPU, setting `OMP_NUM_THREADS=2` can be useful when sharing a computer.

## Weight layout

After installing the runtime, follow the [private download instructions](../README.md) or use the matching RC1 files supplied separately for review. The private Hub repository contains the text variant only. The CLI reads from a directory. Each variant is self-contained except for the shared text encoder. Copy files as bytes. Editing or reformatting the config invalidates its integrity check.

```text
weights/
  text/
    config.json
    model.safetensors
```

Allow about 1.27 GB per generator and 705 MB for the shared encoder, plus Python and PyTorch. A load reads and checks the entire selected weight file, so an external drive can slow startup. Reuse the same Atlas instance for interactive use. Only download checkpoints from a trusted distribution and verify the checksums. The Python package pins the two configuration hashes. Each configuration pins a Safetensors hash.

Verify the supplied files in each complete model directory before use with `shasum -a 256 -c SHA256SUMS` on macOS or `sha256sum -c SHA256SUMS` on Linux. Each checksum file covers the model card and preview as well as the generator and configuration. Check the distributions directory separately with the same command.

## Offline operation

The first text request fetches only a pinned set of public data files from [MongoDB/voyage-4-nano](https://huggingface.co/MongoDB/voyage-4-nano/tree/587d8d6dcaec029a9779c2098d6af020e4a07c01). The package verifies each named file by SHA-256. No downloaded Python code runs. The package does not require an inference API key or send prompts and images to a provider.

To populate a local folder in advance on a connected computer with the package installed, run this once.

```python
from huggingface_hub import snapshot_download
from atlas_sprites._encoder import FILES, REPO, REVISION

snapshot_download(REPO, revision=REVISION, allow_patterns=list(FILES),
                  local_dir="encoder", token=False)
```

Keep the upstream license and notice with that snapshot. Transfer the folder with the installed environment or install the package on the destination first. Use `--encoder-dir encoder` or `Atlas("weights/text", encoder_dir="encoder")`. A prepopulated Hub cache also works with `HF_HUB_OFFLINE=1`. Image-only use needs just the multimodal generator and installed package.

## Options

| Option | Behavior |
| --- | --- |
| `--seed` | Integer from 0 to 4,294,967,295. Defaults to 713. |
| `--count` | 1–16. Additional results increment the seed with 32-bit wraparound. |
| `--cfg` | 0–8. Defaults to 3 for text, 2 with references. Try 2 for more text variation. |
| `--steps` | 1–80. Use 30 to reproduce the benchmark settings. |
| `--image` | A Pillow-readable image, ideally a tightly cropped transparent PNG. |
| `--fit` | Fit the visible bounding box on a light-gray square. This consumes existing alpha. For photos, isolate the subject first. |
| `--hard-alpha` | Set alpha to 0 or 255 using a threshold of 128. |
| `--output` | New PNG filename. With multiple draws, `sprite.png` becomes `sprite-01.png`, `sprite-02.png` and so on. Existing outputs are never overwritten. |

Descriptions are limited to 512 characters and 64 encoder tokens. Use short phrases. If the model follows unwanted scenery, isolate the subject or supply an accurate object name. If memory runs low, request one image at a time. The optional background removal in the development playground is separate from this portable package.

## Tests

```sh
python -m unittest discover -v -s tests
ATLAS_TEST_WEIGHTS=weights ATLAS_TEST_DEVICE=cpu python -m unittest discover -v -s tests
```

Replace `cpu` with `mps` or `cuda` on matching hardware. The second command tests the text weights. Internal reviewers with both model directories can set `ATLAS_TEST_MULTIMODAL=1` to include the additional image cases. Use the README examples for a full 30-step quality check.



## Local multimodal review

The runtime supports image-only and combined conditioning for reviewers who already have the local 225k export. Keep its matching files in `weights/multimodal/`. These examples use the original geometric apple input. The weights are unavailable for download.

```sh
atlas-sprites --model weights/multimodal --image examples/reference.png --fit --output reference-sprite.png
atlas-sprites --model weights/multimodal --image examples/reference.png --fit --prompt "A red apple with a green leaf" --output apple.png
```

Use guidance 2 and 30 steps. Begin with a tightly cropped foreground. A prompt can supply missing details. Conflicting edits are unreliable.

# Source credits and release status

The original Atlas generator and runtime are private review candidates. This build grants no public redistribution license. The terms of each independent upstream project apply to its own assets. No third-party model weights, datasets or provider reference images are bundled here.

## Sprite targets and descriptions

Credit to Angais for [Pixel Art Atlas](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m), including its original English captions. Angais makes a [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) dedication to the extent of the rights held by Angais. The dataset is synthetic and its captions describe the intended subject. Some fine details disagree with the image.

The dataset card identifies Krea 2 Turbo and a pixel-art adapter as upstream generation tools. See the [Krea 2 Community License](https://www.krea.ai/krea-2-licensing), especially sections 2.3 and 5.3, and [acceptable use policy](https://www.krea.ai/krea-2-use-policy). No Krea parameters or adapter files are part of Atlas. CC0 cannot waive third-party rights, including trademark or publicity rights.

## Synthetic conditioning references

The text specialist never used synthetic reference images as inputs. For a separate multimodal continuation, we paired selected sprites with generated references. Of 1,050,109 eligible pairs, 709,415 distinct references were used during training. Sources included FLUX 3.1 Image through Runware and GPT Image through the OpenAI API. See [Runware terms](https://runware.ai/terms), [Black Forest Labs developer terms](https://bfl.ai/legal/developer-terms-of-service), [BFL service terms](https://bfl.ai/legal/terms-of-service) and the [OpenAI Services Agreement](https://openai.com/policies/services-agreement/). Applicability of the respective model and account terms to training and distribution remains under review. No reference data is released.

## Optional encoder and runtime dependencies

Text generation uses [Voyage 4 Nano](https://huggingface.co/MongoDB/voyage-4-nano), copyright 2026 MongoDB, Inc., built on Qwen 3 by Alibaba Cloud. The encoder repository specifies [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Downloads are pinned to revision `587d8d6dcaec029a9779c2098d6af020e4a07c01` with the original [license](https://huggingface.co/MongoDB/voyage-4-nano/blob/587d8d6dcaec029a9779c2098d6af020e4a07c01/LICENSE.txt) and [notice](https://huggingface.co/MongoDB/voyage-4-nano/blob/587d8d6dcaec029a9779c2098d6af020e4a07c01/NOTICE.txt). The package loads data through Transformers and uses its own adapter for bidirectional attention and projection. No upstream model Python files are included or executed from the snapshot.

Dependencies are installed separately. Their upstream license and attribution files remain part of their distributions. See [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE), [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt), [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE), [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE), [Hugging Face Hub](https://github.com/huggingface/huggingface_hub/blob/main/LICENSE) and [Safetensors](https://github.com/huggingface/safetensors/blob/main/LICENSE).

The geometric apple input is an original illustration for this project. All example sprites are AI-generated with the Atlas release candidates. No protected holdout or external benchmark images are used as illustrations. Names identify sources and imply no endorsement.

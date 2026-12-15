# Credits and third-party notices

Atlas v1 is an independent project. We designed and implemented its generator, trained it from scratch, developed the taxonomy and quality checks, built the synthetic reference pairs, and implemented the [training curriculum](docs/training.md), [evaluation](docs/benchmarks.md) and inference runtime. The generator uses no Angais, Krea, FLUX or GPT model weights.

## Original sprites and captions

Thanks to **[Angais](https://huggingface.co/Angais)** for creating and publicly releasing [Pixel Art Atlas](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m). It supplied the 16×16 sprite targets and original English captions for both models. Our training pipeline preserved the published captions. Some descriptions differ from the visible details.

Angais dedicates the collection under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) to the extent of the rights Angais can waive. CC0 leaves third-party rights such as trademarks and publicity rights intact. The dataset card identifies Krea 2 Turbo and a pixel-art LoRA as the source generation tools and references the [Krea 2 Community License](https://www.krea.ai/krea-2-licensing), particularly sections 2.3 and 5.3, and [acceptable use policy](https://www.krea.ai/krea-2-use-policy). The dedication does not license Krea's models or adapters.

## Synthetic conditioning images

The text specialist used only sprite targets and captions. For the multimodal continuation we built a pool of 1,050,109 eligible pairs. The generator saw 709,415 distinct synthetic references during this phase.

| Reference generator | Distinct inputs used |
| --- | ---: |
| Black Forest Labs FLUX 3.1 Image via Runware | 707,468 |
| GPT Image 2.6 Sunburst via the OpenAI API | 1,947 |

The original training sprites, annotations and conditioning references are outside the inference distribution. For source terms, see [Runware](https://runware.ai/terms), [Black Forest Labs developer terms](https://bfl.ai/legal/developer-terms-of-service), [Black Forest Labs service terms](https://bfl.ai/legal/terms-of-service) and the [OpenAI Services Agreement](https://openai.com/policies/services-agreement/).

## Text encoder

Atlas uses [Voyage 4 Nano](https://huggingface.co/MongoDB/voyage-4-nano), copyright © 2026 MongoDB, Inc., built on Qwen 3, copyright © 2024–2025 Alibaba Cloud. The encoder is available separately under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The runtime downloads a pinned set of data files including the original [license](https://huggingface.co/MongoDB/voyage-4-nano/blob/587d8d6dcaec029a9779c2098d6af020e4a07c01/LICENSE.txt) and [notice](https://huggingface.co/MongoDB/voyage-4-nano/blob/587d8d6dcaec029a9779c2098d6af020e4a07c01/NOTICE.txt). Retain those files with any copy of the encoder. The Atlas runtime uses Transformers with its own bidirectional attention mask and projection adapter. It executes no Python source from the encoder snapshot.

## Examples

The showcase uses [Red apple on white background](https://commons.wikimedia.org/wiki/File:Red_apple_on_white_background.jpg) by **Sprinno**, released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The PNG copy omits camera metadata. The other example references were drawn or rendered for this project. The showcased sprites are curated Atlas generations. No protected evaluation examples serve as illustrations.

## Software dependencies

The package installs its dependencies separately under their respective licenses. See [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE), [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt), [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE), [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE), [Hugging Face Hub](https://github.com/huggingface/huggingface_hub/blob/main/LICENSE) and [Safetensors](https://github.com/huggingface/safetensors/blob/main/LICENSE).

Names identify sources and imply no endorsement.

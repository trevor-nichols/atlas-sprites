# Atlas v1 architecture

Atlas is a single-stream diffusion transformer (DiT) operating directly on **16×16 RGBA** pixels. It starts with Gaussian noise and predicts how the four channels should change at each sampling step. Alpha is part of that prediction. There is no separate image decoder, palette quantizer or upscaler.

| Component | Shape or size |
| --- | --- |
| Generator | 316,339,696 parameters plus a buffer of 384 time frequencies |
| Frozen text encoder | 346,451,968 parameters, loaded separately on the first text request |
| Transformer | 24 blocks, width 768, 12 heads of 64 channels |
| Feed-forward layer | 4,608 hidden features, GELU with tanh approximation |
| Sprite state | 64 tokens, each representing a 2×2 RGBA patch |
| Text | Up to 64 tokens, projected from 2,048 to 768 features |
| Reference | 128×128 RGB mapped to 64 spatial tokens |

The [text specialist](https://huggingface.co/trevor-nichols/atlas-v1-text) and [multimodal model](https://huggingface.co/trevor-nichols/atlas-v1-multimodal) share the same parameter layout. The image pathway becomes active only in the final 25,000 steps of [multimodal training](training.md). Use the 225k checkpoint whenever you supply an image.

## How information flows

1. **Sprite.** A convolution with a 2×2 kernel and stride 2 embeds the current noisy sprite on an 8×8 grid. Learned positions distinguish the 64 patches.
2. **Text.** Frozen [Voyage 4 Nano](https://huggingface.co/MongoDB/voyage-4-nano) processes the prompt with bidirectional attention. Atlas uses the projected hidden state at each valid token, without pooling or embedding normalization. A learned linear projection, layer normalization and positional embeddings put these vectors into the generator's feature space.
3. **Reference.** The runtime applies EXIF orientation, composites alpha on RGB (229, 229, 229), and pads and resizes to a 128×128 square while preserving aspect ratio. Optional fitting first centers the region with alpha ≥128 within a 100×100 area. After scaling RGB to [−1, 1], four stride-two 4×4 convolutions project to 32, 64, 128 and 768 channels. SiLU follows the first three. Layer normalization and learned spatial positions complete the tokens.
4. **Joint attention.** The transformer processes one sequence of sprite, text and image tokens. Each missing input activates its learned null token. Padding and disabled keys are masked. Without a reference, the sampler skips the 64 image patches. Each block updates the conditioning tokens alongside the sprite, so spatial and language information can interact throughout the network.
5. **Time and output.** A sinusoidal time embedding passes through two learned layers. Each block derives shifts, scales and residual gates for attention and the feed-forward network. After the last block a layer norm and linear projection produce 16 values per sprite token. Pixel shuffle restores four 16×16 velocity channels.

See the [generator](../src/atlas_sprites/_dit.py), [encoder integration](../src/atlas_sprites/_encoder.py) and [inference pipeline](../src/atlas_sprites/pipeline.py).

## Sampling

The default sampler performs 30 Euler steps along the learned path from noise to the target. With classifier-free guidance at scale `g`, the velocity is `v_empty + g × (v_conditioned − v_empty)`. The empty branch masks both text and image. At scale 1, the sampler evaluates only the conditioned branch. Otherwise it batches both evaluations in one forward pass per step.

The evaluation times are uniformly spaced from zero through `min(1 − 1/steps, 0.95)`. The final update integrates the remaining interval to 1. The runtime accumulates the state in FP32, clamps it to [−1, 1] and maps it to unsigned bytes. It optionally thresholds alpha at 128 and always clears RGB where alpha is zero.

## Precision and reproducibility

The Safetensors files contain FP32 generator weights averaged during training. The runtime uses BF16 on supported Apple and NVIDIA accelerators and falls back to FP32 elsewhere. Time and rotary position frequencies remain FP32. Each seed creates its own Gaussian tensor with a CPU random generator. Accelerator kernels, precision and batch size can still change individual pixels. See the [cross-device checks](benchmarks.md#inference-checks) before relying on byte-for-byte reproduction.

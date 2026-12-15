# Atlas v1 architecture

Atlas generates a single 16 × 16 transparent sprite from Gaussian noise. The same transformer supports text and spatial inputs. Each checkpoint contains 316,339,696 generator parameters and one 384-value frequency buffer. The external 346,451,968-parameter text encoder loads only when a prompt is supplied. The generator does not use a VAE, palette quantizer or latent upscaler.

## Inputs

1. Sample four channels of Gaussian noise on a 16 × 16 grid. A stride-two 2 × 2 convolution produces 64 sprite tokens. Add learned sprite positions.
2. For text, run the original English description through the frozen [Voyage 4 Nano](https://huggingface.co/MongoDB/voyage-4-nano) bidirectional encoder. Atlas uses the 2,048-dimensional projected hidden state of each valid token with no pooling or embedding normalization. The learned text projection, layer normalization and positions produce up to 64 tokens of width 768.
3. For an image, apply the orientation from its metadata. Composite alpha on RGB (229, 229, 229) and pad to a 128 × 128 square while preserving aspect ratio. Optionally fit the opaque region inside a 100 × 100 square first. Convert RGB to [−1, 1]. Four 4 × 4 stride-two convolutions with channels 32, 64, 128 and 768 map the image to an 8 × 8 grid. SiLU follows the first three convolutions. Normalize these tokens and add image positions.
4. Include a learned null token for each missing modality. Mask unused keys and padding. Skip the 64 masked image patches for generation without a reference. The text checkpoint retains the same parameter layout but has never learned to consume images.

## Generator

A single sequence holds sprite and conditioning tokens. Each of 24 transformer blocks applies multi-head self-attention with 12 heads of 64 channels. A sinusoidal time embedding controls shifts, scales and gates for attention and the 4,608-wide GELU feed-forward layer. Conditioning tokens also update throughout the transformer. A final layer norm and linear projection read out 16 values per sprite token. Pixel shuffle restores four 16 × 16 channels.

## Sampling

The model predicts velocity along a straight path from noise to a normalized RGBA target. At guidance scale g, the velocity equals the empty prediction plus g times the difference between conditioned and empty predictions. The empty branch drops both modalities. A scale of 1 uses a single conditioned pass. The solver accumulates in FP32 with a uniform grid through min(1 − 1/steps, 0.95), then advances to 1 with the final velocity. The default is 30 calls. The API clamps to [−1, 1], maps to bytes, optionally thresholds alpha at 128 and clears RGB where alpha is zero.

The trained runtime uses BF16 generator and encoder weights on supported accelerators. Sinusoidal frequencies and rotary position frequencies stay FP32. CPU and CUDA without native BF16 use FP32. Sampling uses an independent CPU noise generator for each seed. Device kernels, precision and batch shape may affect the resulting pixels.

## Training lineage

Both variants use an exponential moving average with decay 0.999. The first 200,000 updates trained the generator from scratch on text and targets, with 10% random caption dropout. The 225,000-step checkpoint continues that run for 25,000 updates with 40% text, 35% image, 20% image plus text and 5% unconditional examples. No extra caption dropout was applied in this phase. Each update used 64 examples. The loss emphasizes visible color while supervising alpha everywhere. Target sprites remain at native resolution.

The training pool included 1,127,509 records, of which 1,050,109 had eligible references. Original captions were retained. Selection excluded reserved development families, protected evaluation IDs, normalized protected captions, and screened exact or near-duplicate leakage. The uppercase Atlas name here refers to the generator. Angais independently published the Pixel Art Atlas dataset.


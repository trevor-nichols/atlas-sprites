# How Atlas v1 was trained

Atlas learns to draw a transparent 16×16 sprite from a short English description, a reference image, or both. We trained the generator from scratch, using [Voyage 4 Nano](https://huggingface.co/MongoDB/voyage-4-nano) as a frozen text encoder. The [text specialist](https://huggingface.co/trevor-nichols/atlas-v1-text) is the first 200,000 steps of the same run that produced the [multimodal model](https://huggingface.co/trevor-nichols/atlas-v1-multimodal) at 225,000 steps.

## Where the examples came from

**Angais** created and publicly released [Pixel Art Atlas](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m), a collection of 1,409,404 synthetic pixel-art sprites with English captions. We kept the published captions unchanged and the original sprites at native resolution. The dataset and the Atlas v1 generator are separate projects.

We grouped the subjects by category, subcategory and family. Families connect related subjects so that we could hold out a whole group, rather than just one drawing of a familiar subject. The final training pool covered 15 categories, 124 category/subcategory combinations, 5,032 subjects and 3,578 families.

### Building reference pairs

We added a second view of the subject by generating a larger, realistic interpretation of a sprite. We placed sprites on neutral grids, requested a matching photographic or rendered subject in each cell, and cropped the resulting sheets back into individual references using the recorded coordinates. Each accepted crop retained its association with the source sprite. The **reference is an input** during training. The **original sprite is always the target**.

Structural checks screened for missing foreground, composition problems, background drift and spill across cell boundaries. Visual review considered identity, pose, orientation, major colors and distinguishing details. Failed cases could be regenerated. Eight unresolved references stayed out of image-conditioned training. Their original sprites remained eligible without images.

| Eligible records | Count |
| --- | ---: |
| All training sprites with captions | 1,127,509 |
| With a reference | 1,050,109 |
| Without a reference | 77,400 |

The paired pool had 1,012,361 photographic and 37,748 realistic-render treatments. Of the eligible references, 25,531 received individual visual review. The remaining 1,024,578 passed structural checks in batches with sampled visual review. Individual mismatches can remain. See [provenance and credits](../THIRD_PARTY.md) for the image generators.

### Keeping test and training data separate

We reserved all 4,096 examples in Angais's validation split and our own 512 test examples across every training modality. Four source IDs overlap, giving 4,604 distinct final test cases. We also reserved 1,800 development examples, including cases from 248 families withheld from training.

We screened for exact and near-duplicate sprites and reference images. For sprites, the comparison included reflected silhouettes and color differences over shared foreground. We also rejected matching protected captions after trimming and case folding the comparison keys. The training audit found no protected source IDs, matching caption keys or members of the 256 project test families reserved as unseen. These checks reduce leakage risk. Other visually or semantically similar examples can remain.

## How many records the models actually saw

A **draw** is one example in a training batch. A **distinct record** is one source sprite ID. A sprite can appear in multiple modes or multiple passes.

| Stage | Conditioning | Draws | Distinct records |
| --- | --- | ---: | ---: |
| First 200k steps | Text | 11,517,885 | 1,127,509 |
| | Unconditional | 1,282,115 | 786,697 |
| | **All modes** | **12,800,000** | **1,127,509** |
| Next 25k steps | Text only (40%) | 640,000 | 640,000 |
| | Image only (35%) | 560,000 | 560,000 |
| | Image and text (20%) | 320,000 | 320,000 |
| | Unconditional (5%) | 80,000 | 80,000 |
| | **All modes** | **1,600,000** | **960,026** |

The multimodal model received **880,000 image-conditioned draws from 709,415 distinct reference pairs**. This covered all 5,032 training subjects. Some pairs appeared in both image modes. The full curriculum totaled 14,400,000 draws over 1,127,509 distinct sprites. We checked the reconstructed text-stage order against every logged batch interval, verified the caption dropout mask, and counted source IDs and mode flags recorded during multimodal training.

## Training recipe

Small-scale experiments compared patch sizes, prediction targets, text encoders, attention layouts, guidance and weight averaging. These informed the [single-stream architecture](architecture.md) and the decision to learn text-to-sprite first. We monitored progress on development panels before using the [final holdout](benchmarks.md).

| Setting | Both stages unless specified |
| --- | --- |
| Generator | 316,339,696 parameters, 24 blocks, width 768, 12 attention heads |
| Target | Native 16×16 RGBA, non-overlapping 2×2 patches |
| Objective | Rectified flow with velocity prediction |
| Training batch | 64 on one NVIDIA RTX 5090 |
| Arithmetic | BF16 autocast, FP32 exponential moving average |
| Optimizer | Fused AdamW, learning rate 0.0001, weight decay 0.01, global gradient norm clipped at 1 |
| Learning rate | Linear warmup over 50 updates, then constant for shared parameters |
| EMA | Decay 0.999 after every optimizer step, continued across both stages |
| Seeds | 20261211 for initialization and text training, 76012026 for caption masking, 20261214 for the mixed stage |
| Development checkpoints | 25k, 50k, 100k, 150k, 200k, 205k, 210k, 215k and 225k |

**Text stage.** We shuffled the full population without replacement on each pass. The generator received no image input. We independently hid the caption with probability 0.10 to train the unconditional branch used for classifier-free guidance.

**Multimodal stage.** We continued from the trained weights, optimizer and EMA. The 11 newly activated image-path tensors had zero Adam moments. We reset only their step counters and warmed their learning rate from 0.000001 to 0.0001 over 100 updates. Each mode sampled its own shuffled order, with image modes restricted to eligible pairs. The explicit unconditional quota replaced random caption dropout.

### Preprocessing and augmentation

We zeroed RGB beneath fully transparent target pixels, scaled all four channels to [−1, 1] and preserved the pixel grid. For references we applied EXIF orientation, composited transparency onto light gray (#E5E5E5), and resized and padded to 128×128 RGB with Lanczos resampling. The extra supervision came from synthetic references and varying which inputs were present. We used no random flips, color jitter, spatial crops or caption rewrites during these training stages.

### Loss and transparency

For a clean target `x` and independent standard Gaussian noise `z`, we sampled a time `t` by applying a sigmoid to a standard normal draw and capping it at 0.95. The model received `(1 − t) z + t x` and predicted the velocity `x − z`.

The loss adds two terms per sprite.

- **RGB** uses mean squared velocity error across color channels, averaged over pixels with weight `0.1 + 0.9 × alpha` where the target alpha ranges from 0 to 1. We divide by the sum of the pixel weights.
- **Alpha** uses mean squared velocity error over every pixel with unit weight.

This keeps the silhouette supervised across the canvas while giving visible colors more influence. Both downloadable models contain the averaged generator weights. The inference package loads the frozen text encoder separately when a prompt is supplied.

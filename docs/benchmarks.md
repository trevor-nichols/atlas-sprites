# Atlas v1 RC1 evaluation

We froze both EMA checkpoints, the sampling settings and the evaluation roster before generating any final examples. The test used **4,604 distinct sprites**, including 504 with accepted image references. We generated 10,216 outputs in total. Every test case produced a 16×16 RGBA result. At an alpha threshold of 128, no results were empty. One image-only result filled the entire canvas even though its target had 44 background pixels. Thresholding cannot recover missing transparency.

## Overall results

| Mode | Cases | Closest | Mask IoU | Color match | Recognizable | Strong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 200k · text | 4,604 | 77.3% | 0.799 | 98.4% (1790 cases) | 81/100 | 45/100 |
| 225k · text | 4,604 | 76.2% | 0.796 | 98.3% (1790 cases) | 82/100 | 45/100 |
| 225k · reference | 504 | 88.3% | 0.801 | 95.8% (143 cases) | 54/58 | 41/58 |
| 225k · both | 504 | 91.7% | 0.816 | 97.9% (143 cases) | 56/58 | 45/58 |

**Closest** measures resemblance to one original sprite among 20 same-category choices. The other 19 are random distractors from the protected union. Chance is 5%. A correct alternative depiction may score poorly. Similar colors and outlines can score well for a wrong subject. **Recognizable** and **strong** are visual judgments on a smaller, stratified sample. They cannot be read as acceptance rates over the full dataset.

### What this means for generation

Start with the specialist for a short text prompt. It had the higher target match rate, especially on the original unseen families. The masked text results were effectively tied. For a less familiar subject or a particular viewpoint, supply an isolated reference to the multimodal model. In the matched unseen-family sample, each image mode produced 22 recognizable sprites out of 24, compared with 13 out of 24 for either text checkpoint. Use a short matching caption when a detail matters. The test used matching captions throughout. It gives no evidence for contradictory edits.

The masked review showed two recurring failure modes. A compound subject can collapse to a single object, and an unfamiliar word can trigger a more familiar shape. Text alone also sometimes produced a different viewpoint. An isolated reference often helped with these failures, although it could still lose small distinguishing details.

## Protected populations

Each percentage below is the closest-target score. Read across a row for matched comparisons between text models or between image modes. Text and image columns have different denominators. For example, only 12 of the 4,096 validation rows have an accepted reference. The project has 496 usable references and 16 exclusions. Four shared rows have a reference, so there are eight additional eligible validation-only rows.

| Population | Text cases | Ref cases | 200k text | 225k text | 225k ref | 225k both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Union | 4604 | 504 | 77.3% | 76.2% | 88.3% | 91.7% |
| Angais validation | 4096 | 12 | 79.4% | 78.6% | 100.0% | 100.0% |
| Project holdout | 512 | 496 | 60.9% | 56.8% | 88.1% | 91.5% |
| Shared IDs | 4 | 4 | 100.0% | 100.0% | 100.0% | 100.0% |
| Original unseen families | 256 | 249 | 48.4% | 43.4% | 86.7% | 90.4% |
| Still familiar variants | 225 | 219 | 74.2% | 71.6% | 89.5% | 93.6% |
| Families reserved for development | 27 | 24 | 66.7% | 59.3% | 91.7% | 87.5% |
| Originally unmatched variants | 4 | 4 | 75.0% | 75.0% | 75.0% | 75.0% |
| All currently familiar | 229 | 223 | 74.2% | 71.6% | 89.2% | 93.3% |
| All currently unseen | 283 | 273 | 50.2% | 44.9% | 87.2% | 90.1% |

The top populations overlap. The four cohort rows immediately below Shared IDs partition the project holdout. We kept the original cohorts even though the larger training split changed subject exposure. Of the 252 originally familiar variants, 27 now have families reserved for development. The four originally unmatched variants now have training counterparts. The last two rows regroup all 512 by present exposure. Four-case percentages are descriptive only.

The union contains 4,592 distinct caption strings. The evaluation unit is the source sprite ID. We rechecked the frozen training membership and found no protected IDs, exact caption matches after trimming and case folding, or matches to the 256 originally unseen project families among 1,127,509 eligible training records. The original split also screened exact and near-duplicate sprites and references. For example, normalized sprites with mask IoU of at least 0.90 and overlapping mean RGB error at most 18 were excluded, including horizontal reflections. Other similarities can remain.

## Masked visual sample

| Masked panel | 200k text | 225k text | 225k ref | 225k both |
| --- | ---: | ---: | ---: | ---: |
| Validation only | 39/42 | 39/42 | n/a | n/a |
| All project rows | 42/58 | 43/58 | 54/58 | 56/58 |
| Original unseen families | 13/24 | 13/24 | 22/24 | 22/24 |
| Still familiar variants | 19/23 | 20/23 | 22/23 | 23/23 |
| Families reserved for development | 6/7 | 6/7 | 7/7 | 7/7 |
| Originally unmatched variants | 4/4 | 4/4 | 3/4 | 4/4 |

Each cell reports recognizable outputs divided by reviewed rows. A seeded sample included 48 validation-only cases and 60 project cases with references. The visual review followed the development exclusion for weapons and defenses, leaving 42 and 58 cases respectively. All categories remain in the automated results. One AI reviewer scored 316 outputs with columns permuted independently for each row. The original sprite, caption and available reference were visible. Similarity to an input can suggest the mode even when labels are hidden.

Scores were 0 for broken, 1 for wrong subject, 2 for ambiguous or missing an essential part, 3 for recognizable despite minor errors and 4 for clear identity and distinguishing detail. Both 3 and 4 counted as recognizable. Exact pixel reconstruction was unnecessary. The sample overrepresents held-out families and includes the small historical groups. It measures identification on selected cases. It does not measure game readiness, safety or user satisfaction.

On the same 100 rows, 3 cleared the recognition threshold only for the text specialist and 4 only for multimodal text. Among the 58 reference rows, 0 cleared it only for the image input and 2 only with the caption added. The paired difference for 225k text minus 200k was +1.0 points (-4.0 to +6.1). Adding the caption to the reference changed recognition by +3.4 points (+0.0 to +8.6). These are descriptive 95% percentile intervals from 10,000 paired family resamples. They omit reviewer, training and generation-seed uncertainty. A ceiling score on a small sample provides little information about the true failure rate.

## Reproduction and interpretation

- We used the released FP32 Safetensors with the evaluation sampler on Apple Silicon MPS in BF16. Each source ID received a matched CPU Gaussian draw seeded with 713 plus its original integer row ID. We used 30 Euler steps, guidance 3 for text alone and 2 with a reference. Batch sizes were 24 and 12 respectively, with shorter final batches. The last solver interval started at 0.95.
- The target descriptor combines visible RGB centered on mid-gray with occupancy, average pooled from 16×16 to 8×8. We rank by mean squared distance. Ties share credit. Targets are sorted by source ID. NumPy's default generator with seed 22225 chose distinct distractor IDs without replacement within each trial.
- Mask IoU measures the intersection over union of generated and target pixels with alpha at least 128. Color match counts each named color that covers at least 5% of the visible target and also reaches that threshold in the output. The score averages fractions over qualifying captions. This measures overlap with the target even for image-only inference. Color bins are approximate.
- [All aggregate results](metrics.csv) include 15 category breakdowns. `rgb` is the absolute difference of mean visible RGB averaged across channels on a 0–255 scale. `mirror` measures how often the flipped mask matches better on asymmetric targets with mirror IoU below 0.8. `color_n` and `mirror_n` count eligible rows. `top1` is the closest score. `fill` is visible area fraction, `soft_alpha` counts the fraction of all pixels with alpha from 26 to 229, and `isolated` is the fraction of visible pixels with no visible neighbor. `palette` counts visible colors at five bits per channel. `blank` and `solid` give fractions with zero or 256 visible pixels.
- Holdout inputs and sprite-level results stay private. Synthetic references are derived from target sprites. This setup favors shape preservation. It cannot establish performance on photographs with clutter, arbitrary editing, novel styles or unrelated user prompts. There was one draw per case. The gallery uses independent demonstration prompts. No competitor was scored on this exact panel.

## Inference checks

We installed the package outside the training workspace in a fresh Python 3.14.10 environment. With a fresh, verified encoder cache and network access disabled in the Hub client, all 15 Apple Silicon MPS examples matched the original playground's RGBA pixels. Four CPU cases covered both text checkpoints and both image modes. Their foreground masks matched MPS on these examples. Cross-device pixels can vary. The text specialist also passed the CUDA checks below. The multimodal weights remained on the local machine.

The warm 30-step MPS text examples took 0.64–0.93 seconds per single draw on the test Mac. The four CPU requests took 3.9–5.7 seconds each with two threads. These are observations from individual calls, excluding generator load and including first-use encoder setup for text. A concurrent evaluation was active. They are not throughput guarantees.


### NVIDIA text verification

We installed the standalone wheel in a fresh Python 3.12.3 environment with PyTorch 2.15.0, CUDA 13.2 and Transformers 5.27.1. The 200k weights came from a new, checksum-verified download of the staged model. We transferred that file, the config, the wheel, pinned dependencies and the demo test cases. The worker fetched the public encoder separately. Generation ran with the Hub client offline and BF16 enabled.

All 12 text outputs from [the example settings](../examples/generation.json) ran successfully on an RTX 4090. The first wizard call took 5.46 seconds including encoder setup, after 0.99 seconds to load the generator. The seven warm single-sprite calls took 0.238–0.239 seconds each at 30 steps. A batch of four took 0.239 seconds. Peak PyTorch allocation was 1.27 GiB and peak reservation 1.30 GiB. These figures exclude CUDA context overhead.

The same seed repeated exactly on CUDA and the CLI reproduced the API wizard. Across CUDA and MPS, 9 of 12 foreground masks matched exactly. Mean foreground mask IoU was 0.9975. Mean absolute RGB difference over shared foreground pixels was 0.74 on a 0–255 scale, averaging across sprites. None of the 12 cross-device PNGs were pixel-identical. These checks cover the text specialist. No multimodal weights were transferred for this test.

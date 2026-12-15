# Atlas v1 gallery

![A fox, a wizard and a crowned slime together on a grassy ledge at sunset](hero.png)

Atlas generated the three characters separately. We placed the [fox](outputs/fox-0.png), [wizard](outputs/scholar-0.png) and [slime](outputs/slime-1.png) on an illustrated landscape created for this banner. Each sprite is an untouched 16×16 RGBA output enlarged with nearest-neighbor scaling.

These are **curated examples**. For results on the protected evaluation sets, see the [benchmarks](../docs/benchmarks.md).

## Text to sprite

![Twenty-four text generations covering characters, inventory, food and outdoor objects](text.png)

The [text specialist](https://huggingface.co/trevor-nichols/atlas-v1-text) generated each sprite from a short English description. The top row starts with “A bearded wizard with a blue hat holding a magic wand” and “A sitting orange fox with a white-tipped tail.” All 24 used guidance 3 and 30 sampling steps.

## Images and captions

![A photograph, cartoon, render and illustration paired with their generated sprites, plus three requested potion colors](conditioning.png)

The [multimodal model](https://huggingface.co/trevor-nichols/atlas-v1-multimodal) saw only the reference images for the top four results. For the three flasks below, we kept the [grayscale drawing](inputs/potion.png) and seed 713 fixed. We changed only the color in “A round glass bottle of purple potion with a cork.”

![How a caption adds a leaf to an apple and purple liquid to a bottle](combined.png)

A caption can supply details that the image leaves open. It can also change the silhouette or shading, so check the whole sprite after changing the text.

## Variations

![Eight consecutive outputs for each of three prompts describing a dragon, a wizard and a robot](variations.png)

Each row shows all eight outputs from one call at guidance 2, starting at seed 768. The last dragon has a different palette even though the prompt stayed the same.

## Transparency

![The same smiling crowned slime on a checkerboard, cream and dusk-blue background](transparency.png)

The [original slime PNG](outputs/slime-1.png) retains the model’s alpha channel. All three previews use that same file.

## Reproduce a sprite

[Install the package and download the weights](../docs/installation.md). Run this from the repository root to replay the crowned slime. Set `key` to another entry in the [manifest](manifest.json), such as `potion-purple-0`, to use a different example.

```python
import json
from pathlib import Path

from atlas_sprites import Atlas

root = Path("showcase")
gallery = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
key = "slime-1"
record = gallery["outputs"][key]
args = record["generate"].copy()
if args["image"]:
    args["image"] = root / args["image"]

model = Atlas(Path("weights") / record["variant"], device="auto")
sprite = model.generate(**args)[record["index"]]
sprite.save(f"{key}.png")
```

The manifest lists sprites in reading order for each board. It includes the model and encoder identifiers, original inputs, prompts, generation arguments, batch positions and SHA-256 checksums. The effective seed is the batch’s starting seed plus the zero-based index. Repeat the entire batch to preserve its shape. The original run used Apple Silicon MPS and bfloat16. Device, precision and library differences can change individual pixels.

- [Native outputs](outputs) and [reference inputs](inputs)
- [Wide banner](hero.png) and [16∶9 social graphic](social.png)

## Artwork credits

[Red apple on white background](https://commons.wikimedia.org/wiki/File:Red_apple_on_white_background.jpg) by Sprinno, released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The [PNG copy](inputs/apple.png) preserves the decoded RGB pixels and omits camera metadata.

The [cartoon duck](inputs/duck.png), [rendered mushroom](inputs/mushroom.png), [illustrated bottle](inputs/potion.png), landscape and lettering were created for this gallery. The sprites come from Atlas v1. See the [project credits](../THIRD_PARTY.md) for the original dataset by Angais, the Voyage encoder and other contributions.

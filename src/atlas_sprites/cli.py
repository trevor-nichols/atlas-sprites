"""Command line entry point."""
import argparse
from pathlib import Path
import time

from .pipeline import Atlas


def main():
    p = argparse.ArgumentParser(description="Generate transparent 16×16 Atlas sprites locally.")
    p.add_argument("--model", type=Path, required=True, help="Directory with config.json and model.safetensors")
    p.add_argument("--encoder-dir", type=Path, help="Offline Voyage snapshot directory")
    p.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    p.add_argument("--prompt", help="A short description in English")
    p.add_argument("--image", type=Path, help="Image path for the multimodal model")
    p.add_argument("--fit", action="store_true", help="Fit the opaque area on neutral gray")
    p.add_argument("--seed", type=int, default=713)
    p.add_argument("--count", type=int, default=1, help="Number of outputs, from 1 to 16")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, help="Guidance, default 3 for text or 2 with an image")
    p.add_argument("--hard-alpha", action="store_true", help="Threshold transparency at 128")
    p.add_argument("--output", type=Path, required=True, help="New PNG file, numbered for multiple outputs")
    args = p.parse_args()
    if not (args.prompt or args.image):
        p.error("Supply --prompt, --image, or both.")
    if args.output.suffix.lower() != ".png":
        p.error("Choose a .png output filename.")
    if not 1 <= args.count <= 16:
        p.error("Use --count between 1 and 16.")
    paths = [args.output] if args.count == 1 else [
        args.output.with_name(f"{args.output.stem}-{i+1:02d}.png") for i in range(args.count)
    ]
    if any(path.exists() for path in paths):
        p.error("An output already exists. Choose a new filename.")
    start = time.perf_counter()
    try:
        model = Atlas(args.model, device=args.device, encoder_dir=args.encoder_dir)
        results = model.generate(
            args.prompt, image=args.image, fit=args.fit, seed=args.seed, count=args.count,
            steps=args.steps, cfg=args.cfg, hard_alpha=args.hard_alpha,
        )
        args.output.parent.mkdir(exist_ok=True, parents=True)
        for i, (result, path) in enumerate(zip(results, paths, strict=True)):
            with path.open("xb") as stream:
                result.save(stream, format="PNG")
            print(f"{path}  seed {(args.seed+i) % 2**32}")
    except (OSError, ValueError, RuntimeError) as exc:
        p.error(str(exc))
    print(f"{model.device} · {time.perf_counter()-start:.2f}s including loading")


if __name__ == "__main__":
    main()

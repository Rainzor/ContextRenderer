"""Run ContextRenderer-H3-FAR-4step on a bundled example or your own video."""

import argparse
from pathlib import Path

from .pipeline import DEFAULT_WEIGHTS, ContextRendererPipeline


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h3", type=Path, default=Path("MiniMax-H3"), help="Directory containing Ref2VA")
    p.add_argument(
        "--weights", type=Path, default=DEFAULT_WEIGHTS,
        help="Directory containing the adapter and config.json (default: %(default)s)",
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--check-models", action="store_true", help="Verify local Ref2VA files and adapter without a GPU")
    source.add_argument("--example", type=Path, help="Example folder, e.g. examples/paper-river")
    source.add_argument("--proxy", "--structure", type=Path, help="24 fps control video")
    p.add_argument("--first", type=Path, help="Target first frame")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--prompt", type=Path, help="UTF-8 prompt file")
    group.add_argument("--timeline", type=Path, help="JSON with chunk prompts and optional subject sheets")
    p.add_argument("--proxy-note", default="", help="Description of the proxy format")
    p.add_argument(
        "--center-crop", action="store_true", help="Center crop proxy and VAE inputs before resizing"
    )
    p.add_argument("--semantic", action="store_true", help="Use nearest-neighbor resizing for label maps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check-inputs", action="store_true", help="Validate a clip without models or a GPU")
    p.add_argument("--out", type=Path, default=Path("render.mp4"))
    args = p.parse_args(argv)
    pipe = ContextRendererPipeline(args.h3, args.weights, device=args.device)
    clip = dict(
        example=args.example,
        proxy=args.proxy,
        first=args.first,
        prompt=args.prompt,
        timeline=args.timeline,
        proxy_note=args.proxy_note,
        center_crop=args.center_crop,
        semantic=args.semantic,
    )
    try:
        if args.check_models:
            if args.check_inputs or any(clip.values()):
                p.error("--check-models takes model paths only, without clip inputs")
            from .models.adapter import check_bundle
            from .utils.base import verify_base

            verify_base(pipe.base)
            print("Ref2VA code, configuration and shard sizes verified.")
            path, _ = check_bundle(pipe.weights)
            print(f"Adapter header and SHA-256 verified: {path.name}")
            return
        if args.check_inputs:
            print(pipe.check_inputs(**clip))
            return
        path = pipe(**clip, seed=args.seed, out=args.out)
    except (ValueError, OSError) as error:
        p.error(str(error))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()

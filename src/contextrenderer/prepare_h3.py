"""Download only the required native MiniMax H3 Ref2VA components."""

import argparse
from pathlib import Path

from .models.adapter import BASE, REVISION
from .utils.base import verify_base
from huggingface_hub import snapshot_download


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=Path("MiniMax-H3"))
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if not args.check_only:
        snapshot_download(
            BASE,
            revision=REVISION,
            local_dir=args.dir,
            allow_patterns=["LICENSE", "NOTICE", "Ref2VA/model_index.json"]
            + [
                f"Ref2VA/{part}/*"
                for part in ("transformer", "processor", "tokenizer", "text_encoder", "video_vae")
            ],
        )
    verify_base(args.dir / "Ref2VA")
    print("Ref2VA configuration and code verified. Weight shards present.")


if __name__ == "__main__":
    main()

"""Build the optional Metal submission helper with the Apple toolchain."""

import argparse
import subprocess
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parent.parent / "detector_lab/native/submit.mm"
    subprocess.run(
        [
            "clang++",
            "-O3",
            "-fobjc-arc",
            "-dynamiclib",
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            str(source),
            "-o",
            str(args.output),
        ],
        check=True,
    )

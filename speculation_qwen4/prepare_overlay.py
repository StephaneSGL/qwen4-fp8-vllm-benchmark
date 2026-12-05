"""Prepare two patched files offline. The caller supplies the pinned image's vllm directory."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


FILES = {
    "model_executor/models/config.py": (
        "307e3633a8449cf0f401e976e3247a69504f9061be2eb7894b62b5af5e03848a",
        "568db3b2feab89b9b27b3aa29dd0742afb01959082cf1f07c15034226c1b8032",
    ),
    "models/qwen4_exp/nvidia/model.py": (
        "7231086ca7f183da3806f30ffc9eb4f9e697c81e6471c206a715fcd2dd8a18cb",
        "fd15b646f527be29798ac3fcebd1f05607a39af1ae552f9222423d6d039b1e69",
    ),
}


def verify(path, expected):
    observed = hashlib.sha256(path.read_bytes()).hexdigest()
    if observed != expected:
        raise ValueError(f"{path}: SHA-256 {observed}, expected {expected}")


def prepare(vllm_directory, output):
    patch = Path(__file__).with_name("qwen4_dflash2_taps.diff").resolve()
    verify(patch, "1383a994073a6f8e56aab82e6c4724b6752aca4e59bb4382851553da0cca93bd")
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp, "overlay")
        for name, (original, _) in FILES.items():
            dest = staging / "vllm" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(vllm_directory / name, dest)
            verify(dest, original)
        with patch.open("rb") as stream:
            subprocess.run(
                ["patch", "-p1", "--fuzz=0", "--forward", "--batch"],
                cwd=staging, stdin=stream, check=True,
            )
        for name, (_, patched) in FILES.items():
            verify(staging / "vllm" / name, patched)
        os.rename(staging, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vllm_directory", type=Path)
    parser.add_argument("output", type=Path, help="New directory for the two files")
    args = parser.parse_args()
    prepare(args.vllm_directory, args.output)

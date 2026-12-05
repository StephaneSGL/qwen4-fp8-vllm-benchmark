"""Prepare the optional DFlash2 head and a process-local vLLM overlay in a Job."""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import urllib.request


IMAGE_DIGEST = "sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae"
VLLM_VERSION = "0.1.dev26393+gf247de72b"
DRAFT_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
DRAFT_REV = "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
DRAFT_FILES = {
    "config.json": (2072, "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"),
    "model.safetensors": (790326352, "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"),
}
HELPER_SHA = "039aff1cec09b79ebc5c82dab5ed3d437965e8d9404b06c22666d606b54a1195"
PATCH_SHA = "1383a994073a6f8e56aab82e6c4724b6752aca4e59bb4382851553da0cca93bd"
LICENSE_SHA = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"


def event(event_type, /, **fields):
    print(json.dumps({"schema": "qwen4-vllm/1", "event": event_type, **fields},
                     sort_keys=True, ensure_ascii=False), flush=True)


def download_public_file(folder, name):
    size, expected = DRAFT_FILES[name]
    request = urllib.request.Request(
        f"https://huggingface.co/{DRAFT_REPO}/resolve/{DRAFT_REV}/{name}?download=true",
        headers={"Accept-Encoding": "identity", "User-Agent": "qwen4-dflash2-pilot/1"},
    )
    digest = hashlib.sha256()
    copied = 0
    temp = folder / (name + ".part")
    # The worker bounds this synchronous transfer with its process-wide deadline.
    # urllib uses no Hub credentials or implicit token, including on the CDN redirect.
    with urllib.request.urlopen(request, timeout=40) as response, temp.open("xb") as local:
        if response.status != 200:
            raise RuntimeError(f"Incomplete HTTP response for {name}: {response.status}")
        while chunk := response.read(4 * 1024**2):
            copied += len(chunk)
            if copied > size:
                raise ValueError(f"Oversize DFlash2 artifact: {name}")
            digest.update(chunk)
            local.write(chunk)
    if copied != size or digest.hexdigest() != expected:
        raise ValueError(f"DFlash2 size or SHA-256 mismatch: {name}")
    temp.rename(folder / name)
    event("dflash_draft_verified_file", repo=DRAFT_REPO, revision=DRAFT_REV,
          name=name, bytes=size, sha256=expected)


def apply_exact_diff(stock, overlay, patch, helper):
    # Minimal images need not ship GNU patch. The admitted unified diff has two
    # text files, normal context hunks and terminated lines. Never accept offsets.
    lines = patch.read_bytes().splitlines(keepends=True)
    for name, (original, patched) in helper.FILES.items():
        src, dest = stock / name, overlay / "vllm" / name
        helper.verify(src, original)
        i = lines.index(f"--- a/vllm/{name}\n".encode()) + 1
        if lines[i] != f"+++ b/vllm/{name}\n".encode():
            raise ValueError(f"Unexpected patch destination for {name}")
        i += 1
        original_lines = src.read_bytes().splitlines(keepends=True)
        result, offset = [], 0
        while i < len(lines) and lines[i].startswith(b"@@ "):
            match = re.match(rb"@@ -(\d+),(\d+) \+(\d+),(\d+) @@", lines[i])
            if not match:
                raise ValueError(f"Unexpected patch hunk in {name}")
            old_start, old_n, new_start, new_n = map(int, match.groups())
            start = old_start - 1
            result.extend(original_lines[offset:start])
            if start < offset or len(result) != new_start - 1:
                raise ValueError(f"Misaligned patch hunk in {name}")
            i += 1
            old, new = [], []
            while i < len(lines) and not lines[i].startswith((b"@@ ", b"--- ")):
                op = lines[i][:1]
                if op not in (b" ", b"-", b"+"):
                    raise ValueError(f"Unsupported patch line in {name}")
                if op != b"+":
                    old.append(lines[i][1:])
                if op != b"-":
                    new.append(lines[i][1:])
                i += 1
            if len(old) != old_n or len(new) != new_n or original_lines[start:start+old_n] != old:
                raise ValueError(f"Patch context differs in {name}")
            result.extend(new)
            offset = start + old_n
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"".join(result + original_lines[offset:]))
        helper.verify(dest, patched)


def complete_package(stock, overlay):
    # vLLM is a regular package. Mirroring its other entries keeps its compiled
    # extensions and resource layout available without touching the installed copy.
    for dest in list(overlay.iterdir()):
        if dest.is_dir():
            complete_package(stock / dest.name, dest)
    for src in stock.iterdir():
        if src.name != "__pycache__" and not (overlay / src.name).exists():
            (overlay / src.name).symlink_to(src, target_is_directory=src.is_dir())


def prepare(bundle: Path, work: Path, env: dict) -> tuple[Path, dict]:
    image = env.get("HF_JOB_IMAGE", "")
    if image.rpartition("@")[2] != IMAGE_DIGEST or importlib.metadata.version("vllm") != VLLM_VERSION:
        raise RuntimeError("DFlash2 patch requires the admitted amd64 image and vLLM build")
    bundle, work = Path(bundle).resolve(), Path(work).resolve()
    source = bundle / "speculation_qwen4" if (bundle / "speculation_qwen4").is_dir() else bundle
    helper_path, patch = source / "prepare_overlay.py", source / "qwen4_dflash2_taps.diff"
    for path, digest in ((helper_path, HELPER_SHA), (patch, PATCH_SHA), (source / "LICENSE-APACHE-2.0.txt", LICENSE_SHA)):
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"DFlash2 preparation bundle differs: {path.name}")
    work.mkdir(parents=True, exist_ok=True)
    overlay = work / "package"
    if overlay.exists():
        raise FileExistsError(overlay)
    stock = Path(importlib.util.find_spec("vllm").submodule_search_locations[0]).resolve()
    spec = importlib.util.spec_from_file_location("dflash2_frozen_overlay_helper", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    if shutil.which("patch"):
        helper.prepare(stock, overlay)
    else:
        apply_exact_diff(stock, overlay, patch, helper)
    complete_package(stock, overlay / "vllm")
    patched_env = dict(env, PYTHONPATH=os.pathsep.join(filter(None, (str(overlay), env.get("PYTHONPATH")))),
                       PYTHONDONTWRITEBYTECODE="1", QWEN4_DFLASH_TAP="mix")
    # The subprocess resolves the same module search path as the serving children.
    probe = (
        "import importlib.util,sys,pathlib\n"
        "base=pathlib.Path(sys.argv[1])\n"
        "for name in sys.argv[2:]:\n"
        " spec=importlib.util.find_spec('vllm.'+name[:-3].replace('/','.'))\n"
        " if spec is None or pathlib.Path(spec.origin).resolve() != (base/name):\n"
        "  raise RuntimeError('DFlash2 child did not resolve the patched '+name)\n"
    )
    subprocess.run([sys.executable, "-c", probe, str(overlay / "vllm"), *helper.FILES],
                   env=patched_env, cwd=work, check=True, timeout=80)
    event("dflash_overlay_verified", image=image, vllm_version=VLLM_VERSION, patch_sha256=PATCH_SHA,
          tensors_tap="mix", files={name: {"stock": pair[0], "patched": pair[1]} for name, pair in helper.FILES.items()})

    draft = work / "draft"
    draft.mkdir(mode=0o700)
    download_public_file(draft, "config.json")
    config = json.loads((draft / "config.json").read_bytes())
    if (config["architectures"] != ["DFlash2DraftModel"] or config["dtype"] != "bfloat16"
            or config["hidden_size"] != 2048 or config["vocab_size"] != 248320
            or config["dflash_config"]["target_layer_ids"] != [19, 23, 27, 31, 35]
            or config["dflash_config"]["block_size"] != 8):
        raise ValueError("Unexpected DFlash2 geometry")
    download_public_file(draft, "model.safetensors")
    with (draft / "model.safetensors").open("rb") as inp:
        header_bytes = struct.unpack("<Q", inp.read(8))[0]
        if header_bytes != 8776:
            raise ValueError("Unexpected DFlash2 safetensors header")
        header = json.loads(inp.read(header_bytes))
    tensors = {key: value for key, value in header.items() if key != "__metadata__"}
    if len(tensors) != 81 or any(value["dtype"] != "BF16" for value in tensors.values()):
        raise ValueError("Unexpected tensors in DFlash2 checkpoint")
    event("dflash_draft_ready", repo=DRAFT_REPO, revision=DRAFT_REV, tensor_count=len(tensors),
          dtype="bfloat16", target_layers=config["dflash_config"]["target_layer_ids"], speculative_tokens=7)
    return draft, patched_env

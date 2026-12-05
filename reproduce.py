#!/usr/bin/env python3
"""Verify the frozen public experiment payload or run it in an already provisioned GPU container."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
IMAGE = 'vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae'
QUALITY = ('bench.py', 'calibration.jsonl', 'expression.py', 'smoke.py', 'sql_runner.py', 'suite.py')
DFLASH = ('vllm_dflash_trial.py', 'speculation_qwen4/prepare_overlay.py',
          'speculation_qwen4/qwen4_dflash2_taps.diff', 'speculation_qwen4/LICENSE-APACHE-2.0.txt')
EXPECTED_COMMAND_SHA = 'c6d30dfcaa6961f0d7c01adcf0cacb5f60abdc01a4c54f4b6edc304c23a86219'
ENV = {'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1', 'VLLM_NO_USAGE_STATS': '1', 'DO_NOT_TRACK': '1',
       'PYTHONUNBUFFERED': '1', 'HF_JOB_IMAGE': IMAGE}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archive(folder, names):
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
        for name in names:
            entry = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o600 << 16
            bundle.writestr(entry, (folder / name).read_bytes())
    return out.getvalue()


def payload():
    metadata = json.loads((ROOT / 'model_metadata.json').read_bytes())
    wire = json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode()
    quality = archive(ROOT / 'quality_evaluation', QUALITY)
    dflash = archive(ROOT, DFLASH)
    worker = (ROOT / 'vllm_worker_prefix_long.py').read_bytes()
    cmd = ['python3', '-c', worker.decode('utf-8'), '--execute', '--metadata-b64', base64.b64encode(wire).decode('ascii'),
           '--quality-bundle-b64', base64.b64encode(quality).decode('ascii'), '--quality-bundle-sha256', digest(quality),
           '--dflash-bundle-b64', base64.b64encode(dflash).decode('ascii'), '--dflash-bundle-sha256', digest(dflash)]
    command_hash = digest(json.dumps(cmd, ensure_ascii=False, separators=(',', ':')).encode())
    if command_hash != EXPECTED_COMMAND_SHA:
        raise ValueError(f'The reconstructed command differs from the frozen run: {command_hash}')
    return cmd, {'worker_sha256': digest(worker), 'quality_zip_sha256': digest(quality), 'dflash_zip_sha256': digest(dflash),
                 'metadata_sha256': digest(wire), 'command_sha256': command_hash}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='run once inside the pinned, already provisioned GPU image')
    mode.add_argument('--print-job-spec', action='store_true', help='print portable HfApi.run_job arguments; no submission')
    mode.add_argument('--summarize', type=Path, metavar='LOG', help='validate a separately supplied worker log and print its summary')
    args = parser.parse_args()
    cmd, checks = payload()
    if args.execute:
        if os.environ.get('HF_JOB_IMAGE') != IMAGE:
            parser.error('set HF_JOB_IMAGE to the pinned image reference used to start this container')
        os.execvpe(cmd[0], cmd, {**os.environ, **ENV})
    if args.summarize:
        import vllm_dflash_trial as draft
        from vllm_followup_results import summary
        meta = json.loads((ROOT / 'model_metadata.json').read_bytes())
        meta['draft'] = {'repo': draft.DRAFT_REPO, 'revision': draft.DRAFT_REV,
                         'files': {name: {'bytes': size, 'sha256': sha} for name, (size, sha) in draft.DRAFT_FILES.items()},
                         'overlay_patch_sha256': draft.PATCH_SHA, 'vllm_build': draft.VLLM_VERSION}
        print(json.dumps(summary(args.summarize, meta), ensure_ascii=False, indent=2))
    elif args.print_job_spec:
        print(json.dumps({'image': IMAGE, 'command': cmd, 'flavor': 'rtx-pro-6000', 'timeout': 6000,
                          'attempts': 1, 'env': ENV}, ensure_ascii=False))
    else:
        print(json.dumps({'image': IMAGE, **checks}, indent=2))


if __name__ == '__main__':
    main()

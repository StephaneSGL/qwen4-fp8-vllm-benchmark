#!/usr/bin/env python3
"""Reconstruct the BF16 pair offline, run it in the pinned container, or summarize its log."""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import zipfile

import reproduce as historical

ROOT = Path(__file__).resolve().parent
EXPECTED_COMMAND_SHA = '81b9428c04aa55c917d6ad7ff3c6e078b8d6d455d698b6855e472a6b420c5dd9'


def payload():
    command, checks = historical.payload()
    worker = (ROOT / 'vllm_worker_dflash_pair.py').read_bytes()
    command[2] = worker.decode('utf-8')
    index = command.index('--dflash-bundle-b64') + 1
    old_zip = io.BytesIO(base64.b64decode(command[index], validate=True))
    new_zip = io.BytesIO()
    # The worker imports this module under its original name inside the archive.
    with zipfile.ZipFile(old_zip) as previous, zipfile.ZipFile(new_zip, 'w', compression=zipfile.ZIP_DEFLATED,
                                                             compresslevel=9) as corrected:
        for info in previous.infolist():
            contents = ((ROOT / 'vllm_dflash_trial_bf16.py').read_bytes()
                        if info.filename == 'vllm_dflash_trial.py' else previous.read(info))
            corrected.writestr(info, contents)
    extra = new_zip.getvalue()
    command[index] = base64.b64encode(extra).decode('ascii')
    command[command.index('--dflash-bundle-sha256') + 1] = historical.digest(extra)
    sha = historical.digest(json.dumps(command, ensure_ascii=False, separators=(',', ':')).encode())
    if sha != EXPECTED_COMMAND_SHA:
        raise ValueError(f'The reconstructed command differs from the frozen BF16 pair: {sha}')
    checks.update(worker_sha256=historical.digest(worker), dflash_zip_sha256=historical.digest(extra),
                  command_sha256=sha)
    return command, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='run once inside the pinned, provisioned GPU container')
    mode.add_argument('--print-job-spec', action='store_true', help='print portable job settings as JSON')
    mode.add_argument('--summarize', type=Path, metavar='LOG', help='validate an operator-supplied log')
    args = parser.parse_args()
    command, checks = payload()
    if args.execute:
        if os.environ.get('HF_JOB_IMAGE') != historical.IMAGE:
            parser.error('set HF_JOB_IMAGE to the pinned image reference used to start the container')
        os.execvpe(command[0], command, {**os.environ, **historical.ENV})
    elif args.print_job_spec:
        print(json.dumps({'image': historical.IMAGE, 'command': command, 'flavor': 'rtx-pro-6000',
                          'timeout': 2400, 'attempts': 1, 'env': historical.ENV}, ensure_ascii=False))
    elif args.summarize:
        import vllm_dflash_trial_bf16 as draft
        from vllm_pair_results import summary
        record = json.loads((ROOT / 'model_metadata.json').read_bytes())
        record['attention_block_size_tokens'] = 1152
        record['draft'] = {'repo': draft.DRAFT_REPO, 'revision': draft.DRAFT_REV,
                           'files': {name: {'bytes': size, 'sha256': sha} for name, (size, sha) in draft.DRAFT_FILES.items()},
                           'overlay_patch_sha256': draft.PATCH_SHA, 'vllm_build': draft.VLLM_VERSION}
        print(json.dumps(summary(args.summarize, record), ensure_ascii=False, indent=2))
    else:
        print(json.dumps({'image': historical.IMAGE, **checks}, indent=2))


if __name__ == '__main__':
    main()

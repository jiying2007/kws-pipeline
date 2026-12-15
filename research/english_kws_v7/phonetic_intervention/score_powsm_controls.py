"""Read-only private scorer for the frozen POWSM nine-onset-control run.

This script imports no neural runtime and performs no model inference. It verifies
saved native F32 logits, reconstructs CTC collapse, and applies the original strict
onset rule without changing phone identities, thresholds, samples, or denominators.
Only the two model-defined language/task prefix *frames* are excluded. All padded
audio frames and every other native token are retained.
"""
from __future__ import annotations

import argparse
from array import array
import gzip
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import sys
import wave


TASK_ID = 'KWS-PHONETIC-INTERVENTION-R1-20261211'
INPUT_SHA256 = 'd968442e15acde22e8b168429856694c832175d75a04dc4a579dbacf64ce77ff'
PRIVATE_SHA256 = '4d4961ebcaecd918bf299b8d3221ed3a01fdd4e1c814ac05187caff65c6c2dd1'
MODEL_REVISION = 'e51d1a0ac0ebcfec6b6e79f8924ee8c1bc4f572f'
WEIGHT_SHA256 = 'd9d56a166e5dfe3088ca2080c8c3e2eb8124827166a68cd41b673963f99c9ef8'
WEIGHT_BYTES = 1702754550
ESPNET_SOURCE_COMMIT = '05ad0c9925926da2a705435a6e09d2937124ec38'
PREFIX_FRAMES = 2
PADDED_SAMPLE_COUNT = 320000
DECODE_POLICY = 'full_vocab_argmax_merge_consecutive_remove_blank_only'
EXPECTED_IDS = [f'c{i:02d}' for i in range(1, 10)]
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_LOGIT_BYTES = 512 * 1024 * 1024


class EvidenceError(ValueError):
    pass


def need(ok: bool, reason: str) -> None:
    if not ok:
        raise EvidenceError(reason)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def is_digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def load_json(path: Path, expected_sha: str | None = None) -> tuple[object, str]:
    need(path.is_file(), 'JSON_MISSING')
    need(path.stat().st_size <= MAX_JSON_BYTES, 'JSON_TOO_LARGE')
    raw = path.read_bytes()
    value_sha = digest(raw)
    if expected_sha is not None:
        need(is_digest(expected_sha) and value_sha == expected_sha, 'JSON_SHA_MISMATCH')
    return json.loads(raw), value_sha


def member(root: Path, relative: object) -> Path:
    need(isinstance(relative, str) and relative != '', 'MEMBER_PATH_TYPE')
    path = Path(relative)
    need(not path.is_absolute() and '..' not in path.parts, 'MEMBER_PATH_ESCAPE')
    target = (root / path).resolve()
    need(target.is_relative_to(root.resolve()) and target.is_file(), 'MEMBER_PATH_NOT_FILE')
    return target


def counter(value: object) -> int:
    need(type(value) in (int, bool) and value in (0, 1), 'INVALID_SINGLE_ATTEMPT_COUNTER')
    return int(value)


def collapse(ids: list[int], blank_id: int) -> list[int]:
    return [value for value, _ in itertools.groupby(ids) if value != blank_id]


def native_onset_verdict(tokens: list[str], expected: str | None) -> dict:
    """No IPA normalization, confidence selection, or insertion removal."""
    first = tokens[0] if tokens else None
    if expected is None:
        passed = not tokens
        reason = 'EMPTY_NATIVE_SEQUENCE' if passed else 'SILENCE_NONEMPTY_NATIVE_SEQUENCE'
    else:
        passed = first == expected
        reason = 'EXACT_NATIVE_ONSET' if passed else ('MISSING_NATIVE_ONSET' if first is None else 'NATIVE_ONSET_MISMATCH')
        if any(not (len(t) > 2 and t.startswith('/') and t.endswith('/') and '/' not in t[1:-1]) for t in tokens):
            passed = False
            reason = 'NONPHONE_NATIVE_OUTPUT_UNRESOLVED'
    return {'pass': passed, 'expected_native_token': expected, 'observed_first_native_token': first,
            'reason': reason, 'native_tokens': tokens}


def read_logit_argmax(root: Path, spec: dict) -> list[int]:
    need(isinstance(spec, dict), 'LOGITS_SPEC_TYPE')
    need(spec.get('dtype') == 'float32' and spec.get('byte_order') == 'little' and spec.get('compression') == 'gzip', 'LOGITS_FORMAT')
    shape = spec.get('shape')
    need(isinstance(shape, list) and len(shape) == 2 and all(type(n) is int and n > 0 for n in shape), 'LOGITS_SHAPE')
    frames, vocab_size = shape
    need(frames > PREFIX_FRAMES and frames <= 4096 and vocab_size <= 100000, 'LOGITS_DIMENSION_BOUND')
    raw_bytes = frames * vocab_size * 4
    need(raw_bytes == spec.get('raw_bytes') and raw_bytes <= MAX_LOGIT_BYTES, 'LOGITS_RAW_BYTES')
    path = member(root, spec.get('path'))
    need(is_digest(spec.get('file_sha256')) and file_digest(path) == spec['file_sha256'], 'LOGITS_FILE_SHA')
    need(is_digest(spec.get('raw_sha256')), 'LOGITS_RAW_SHA_SHAPE')
    h, argmax = hashlib.sha256(), []
    with gzip.open(path, 'rb') as f:
        for _ in range(frames):
            raw = f.read(vocab_size * 4)
            need(len(raw) == vocab_size * 4, 'LOGITS_TRUNCATED')
            h.update(raw)
            values = array('f')
            values.frombytes(raw)
            if sys.byteorder != 'little':
                values.byteswap()
            need(values.itemsize == 4 and len(values) == vocab_size, 'F32_READER_GEOMETRY')
            need(all(math.isfinite(v) for v in values), 'LOGITS_NONFINITE')
            # Both PyTorch and this readback choose the first maximum on ties.
            argmax.append(max(range(vocab_size), key=values.__getitem__))
        need(f.read(1) == b'', 'LOGITS_TRAILING_BYTES')
    need(h.hexdigest() == spec['raw_sha256'], 'LOGITS_RAW_SHA')
    return argmax


def validate_result(root: Path, result: dict, inp: dict, reference: dict) -> dict:
    need(isinstance(result, dict), 'ROW_RESULT_TYPE')
    need(result.get('schema') == 'kws-powsm-control-native-v1', 'ROW_RESULT_SCHEMA')
    need(result.get('sample_id') == inp['sample_id'], 'ROW_RESULT_ID')
    need(result.get('input_file_sha256') == inp['file_sha256'] and result.get('input_pcm_sha256') == inp['pcm_sha256'], 'ROW_RESULT_INPUT_IDENTITY')
    need(result.get('prefix_frames') == PREFIX_FRAMES, 'PREFIX_FRAME_CONTRACT')
    need(result.get('decode_policy') == DECODE_POLICY, 'ROW_DECODE_POLICY')
    need(type(result.get('original_input_sample_count')) is int and result['original_input_sample_count'] == inp['sample_count'], 'ORIGINAL_SAMPLE_COUNT')
    need(type(result.get('padded_input_sample_count')) is int and result['padded_input_sample_count'] == PADDED_SAMPLE_COUNT, 'PADDED_SAMPLE_COUNT')
    token_ref = result.get('token_list')
    need(isinstance(token_ref, dict), 'TOKEN_LIST_REFERENCE')
    need(is_digest(token_ref.get('sha256')), 'TOKEN_LIST_REFERENCE_SHA')
    token_list, token_sha = load_json(member(root, token_ref.get('path')), token_ref.get('sha256'))
    need(isinstance(token_list, list) and token_list and all(isinstance(t, str) for t in token_list), 'TOKEN_LIST_TYPE')
    need(len(set(token_list)) == len(token_list), 'DUPLICATE_NATIVE_TOKEN')
    blank_id = result.get('blank_id')
    need(type(blank_id) is int and 0 <= blank_id < len(token_list) and token_list[blank_id] == '<blank>', 'BLANK_TOKEN_IDENTITY')
    need(all(t in token_list for t in ('<na>', '<unk>', '<pr>')), 'PINNED_REQUIRED_NATIVE_SYMBOLS')
    prefix_ids = result.get('prefix_token_ids')
    need(isinstance(prefix_ids, list) and all(type(i) is int for i in prefix_ids) and prefix_ids == [token_list.index('<unk>'), token_list.index('<pr>')], 'PREFIX_TOKEN_IDENTITY')
    spec = result.get('logits')
    need(isinstance(spec, dict), 'LOGITS_SPEC_TYPE')
    shape = spec.get('shape')
    need(isinstance(shape, list) and len(shape) == 2 and shape[1] == len(token_list), 'LOGITS_VOCAB_WIDTH')
    argmax = read_logit_argmax(root, spec)
    recorded = result.get('argmax_ids')
    need(isinstance(recorded, list) and all(type(v) is int for v in recorded) and argmax == recorded, 'SAVED_ARGMAX_MISMATCH')
    full_ids = collapse(argmax, blank_id)
    full_tokens = [token_list[i] for i in full_ids]
    need(result.get('greedy_native_ids') == full_ids and result.get('greedy_native_tokens') == full_tokens, 'SAVED_NATIVE_GREEDY_MISMATCH')
    # ESPnet model.frames() removes the 2 structural encoder prefix positions.
    # CTC collapsing must occur AFTER this frame slicing, not by dropping tokens.
    audio_ids = collapse(argmax[PREFIX_FRAMES:], blank_id)
    audio_tokens = [token_list[i] for i in audio_ids]
    expected = reference['expected_native_token']
    need(expected is None or expected in token_list, 'EXPECTED_NATIVE_SYMBOL_ABSENT')
    verdict = native_onset_verdict(audio_tokens, expected)
    return {**verdict, 'sample_id': inp['sample_id'], 'status': 'SCORED',
            'input_file_sha256': inp['file_sha256'], 'input_pcm_sha256': inp['pcm_sha256'],
            'token_list_sha256': token_sha, 'blank_id': blank_id, 'prefix_frames_removed': PREFIX_FRAMES,
            'acoustic_native_ids': audio_ids, 'full_greedy_native_ids': full_ids,
            'logits_file_sha256': spec['file_sha256'], 'logits_raw_sha256': spec['raw_sha256'],
            'logit_shape': spec['shape'], 'all_padded_audio_frames_kept': True,
            'phone_normalization': False, 'new_forward_calls': 0}


def validate_input_files(inference_path: Path, private_path: Path) -> tuple[dict, dict]:
    inputs, _ = load_json(inference_path, INPUT_SHA256)
    private, _ = load_json(private_path, PRIVATE_SHA256)
    need(isinstance(inputs, dict) and set(inputs) == {'schema', 'task_id', 'inputs'}, 'ANONYMOUS_MANIFEST_KEYS')
    need(inputs['schema'] == 'kws-powsm-nine-controls-v1' and inputs['task_id'] == TASK_ID, 'INPUT_MANIFEST_IDENTITY')
    rows = inputs['inputs']
    need(isinstance(rows, list) and [r.get('sample_id') for r in rows] == EXPECTED_IDS, 'INPUT_SET_ORDER')
    private_rows = private.get('rows')
    need(isinstance(private_rows, list) and [r.get('sample_id') for r in private_rows] == EXPECTED_IDS, 'PRIVATE_INPUT_SET_ORDER')
    labels = {}
    for i, (row, ref) in enumerate(zip(rows, private_rows)):
        need(set(row) == {'sample_id', 'path', 'file_sha256', 'pcm_sha256', 'sample_rate', 'sample_count', 'format'}, 'ANONYMOUS_INPUT_KEYS')
        need(row['sample_rate'] == 16000 and row['format'] == 'wav-pcm-s16le', 'ANONYMOUS_INPUT_FORMAT')
        need(all(ref.get(k) == v for k, v in row.items()), 'PRIVATE_ANONYMOUS_BINDING')
        raw = member(inference_path.parent, row['path']).read_bytes()
        need(digest(raw) == row['file_sha256'], 'INPUT_WAV_SHA')
        with wave.open(io.BytesIO(raw), 'rb') as w:
            need((w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getcomptype(), w.getnframes()) == (1, 2, 16000, 'NONE', row['sample_count']), 'INPUT_WAV_GEOMETRY')
            pcm = w.readframes(w.getnframes())
        need(digest(pcm) == row['pcm_sha256'], 'INPUT_PCM_SHA')
        need(isinstance(ref.get('expected'), str) and '/' not in ref['expected'], 'PRIVATE_EXPECTATION_FORMAT')
        expected = '/' + ref['expected'] + '/' if ref['expected'] else None
        need((i == 8) == (expected is None), 'FROZEN_EXPECTATION_ROLE_CHANGED')
        need((i == 8 and row['sample_count'] == 16000 and not any(pcm)) or (i < 8 and any(pcm)), 'CONTROL_SILENCE_IDENTITY')
        labels[row['sample_id']] = {'expected_native_token': expected, 'original_control': ref['control']}
    return inputs, labels


def validate_frozen_run(output_root: Path, receipt: dict, inputs: dict) -> str:
    expected = receipt.get('frozen_run_sha256')
    need(is_digest(expected), 'FROZEN_RUN_REFERENCE_SHA')
    frozen, value_sha = load_json(output_root / 'frozen-run.json', expected)
    need(isinstance(frozen, dict) and frozen.get('schema') == 'kws-powsm-frozen-run-v1', 'FROZEN_RUN_SCHEMA')
    need(frozen.get('task_id') == TASK_ID and frozen.get('input_manifest_sha256') == INPUT_SHA256 and frozen.get('input_manifest') == inputs, 'FROZEN_RUN_INPUT_BINDING')
    need(frozen.get('model_initializations_before_freeze') == 0 and frozen.get('observer_calls_before_freeze') == 0, 'FROZEN_RUN_ORDER')
    binding = frozen.get('binding')
    need(isinstance(binding, dict) and binding.get('task_id') == TASK_ID and binding.get('input_manifest_sha256') == INPUT_SHA256, 'FROZEN_RUNTIME_BINDING')
    need(binding.get('free_compute_verified') is True and binding.get('paid_compute_allowed') is False, 'FROZEN_RESOURCE_DECLARATION')
    need(is_digest(binding.get('runner_sha256')), 'FROZEN_RUNNER_IDENTITY')
    source_sha = binding.get('source_sha')
    need(isinstance(source_sha, str) and len(source_sha) == 40 and all(c in '0123456789abcdef' for c in source_sha), 'FROZEN_SOURCE_IDENTITY')
    policy = frozen.get('policy')
    wanted = {'device': 'cpu', 'dtype': 'float32', 'batch_size': 1, 'sample_rate': 16000,
              'window_samples': 320000, 'padding': 'right_zero_pad_to_20_seconds_no_crop_no_resample',
              'prompt_token': '<na>', 'language_token': '<unk>', 'task_token': '<pr>',
              'decode': 'full_vocab_argmax_merge_consecutive_remove_blank_only',
              'head': 'final_ctc', 'retain_prefix_frames': True,
              'max_model_initializations': 1, 'max_encoder_forwards': 9}
    need(isinstance(policy, dict) and all(policy.get(k) == v for k, v in wanted.items()), 'FROZEN_INFERENCE_POLICY')
    assets = frozen.get('assets')
    need(isinstance(assets, list) and len(assets) == 3 and {a.get('role') for a in assets} == {'weights', 'config', 'normalization'}, 'FROZEN_ASSET_ROLES')
    weights = next(a for a in assets if a['role'] == 'weights')
    need(weights.get('sha256') == WEIGHT_SHA256 and weights.get('bytes') == WEIGHT_BYTES, 'FROZEN_WEIGHT_IDENTITY')
    expected_config = frozen.get('resolved_config_sha256')
    need(is_digest(expected_config) and file_digest(member(output_root, 'resolved-config.yaml')) == expected_config, 'FROZEN_RESOLVED_CONFIG_IDENTITY')
    return value_sha


def score(inference_path: Path, private_path: Path, output_root: Path) -> tuple[dict, dict]:
    inputs, labels = validate_input_files(inference_path, private_path)
    receipt, receipt_sha = load_json(output_root / 'returned.json')
    need(isinstance(receipt, dict) and receipt.get('schema') == 'kws-powsm-run-return-v1', 'RUN_RECEIPT_SCHEMA')
    need(receipt.get('task_id') == TASK_ID and receipt.get('input_manifest_sha256') == INPUT_SHA256, 'RUN_RECEIPT_INPUT_IDENTITY')
    need(receipt.get('model_revision') == MODEL_REVISION and receipt.get('weight_sha256') == WEIGHT_SHA256, 'RUN_RECEIPT_MODEL_IDENTITY')
    run_status = receipt.get('status')
    need(run_status in ('COMPLETED', 'FAILED'), 'RUN_RECEIPT_STATUS')
    starts, returns = counter(receipt.get('started')), counter(receipt.get('returned'))
    need(starts == 1 and returns == 1, 'RUN_RECEIPT_NOT_TERMINAL')
    model_starts = counter(receipt.get('model_initialization_attempts'))
    model_returns = counter(receipt.get('model_initialization_returns'))
    need(model_returns <= model_starts, 'MODEL_COUNTERS')
    rows = receipt.get('rows')
    need(isinstance(rows, list) and [r.get('sample_id') for r in rows] == EXPECTED_IDS, 'NINE_RECEIPT_ROWS_REQUIRED')
    frozen_sha = validate_frozen_run(output_root, receipt, inputs) if any(r.get('status') == 'COMPLETED' for r in rows) else None
    scored, vocab_hashes, failures = [], set(), 0
    for inp, row in zip(inputs['inputs'], rows):
        sample_id = inp['sample_id']
        need(row.get('input_file_sha256') == inp['file_sha256'] and row.get('input_pcm_sha256') == inp['pcm_sha256'], 'RUN_ROW_INPUT_IDENTITY')
        f_start, f_return = counter(row.get('forward_started')), counter(row.get('forward_returned'))
        need(f_return <= f_start, 'FORWARD_COUNTERS')
        status = row.get('status')
        need(status in ('COMPLETED', 'FAILED', 'NOT_STARTED'), 'ROW_STATUS')
        if status != 'COMPLETED':
            need(status != 'NOT_STARTED' or (f_start == 0 and f_return == 0), 'NOT_STARTED_COUNTERS')
            scored.append({'sample_id': sample_id, 'status': status, 'pass': False, 'reason': 'NO_COMPLETE_NATIVE_RETURN', 'forward_started': f_start, 'forward_returned': f_return})
            failures += 1
            continue
        need(f_start == f_return == 1 and model_starts == model_returns == 1, 'RETURN_WITHOUT_NATIVE_CALL')
        ref = row.get('output')
        need(isinstance(ref, dict) and is_digest(ref.get('sha256')), 'OUTPUT_REFERENCE')
        result_path = member(output_root, ref.get('path'))
        result, result_sha = load_json(result_path, ref['sha256'])
        verdict = validate_result(output_root, result, inp, labels[sample_id])
        verdict.update({'row_result_sha256': result_sha, 'original_control': labels[sample_id]['original_control']})
        vocab_hashes.add(verdict['token_list_sha256'])
        scored.append(verdict)
    need(len(vocab_hashes) <= 1, 'CROSS_ROW_VOCAB_CHANGED')
    passes = sum(r['pass'] for r in scored)
    complete = failures == 0
    status = ('PASSED_NINE_ONSET_CONTROLS' if passes == 9 else 'FAILED_NINE_ONSET_CONTROLS') if complete else 'INCOMPLETE_NATIVE_RETURNS'
    if complete and run_status != 'COMPLETED':
        status = 'FAILED_NATIVE_RUN'
    public = {'schema': 'kws-powsm-nine-control-score-v1', 'task_id': TASK_ID,
              'status': status, 'planned': 9, 'complete_native_returns': 9 - failures, 'passed': passes,
              'native_run_status': run_status, 'native_run_completed': run_status == 'COMPLETED',
              'failed_or_unresolved': 9 - passes, 'input_manifest_sha256': INPUT_SHA256,
              'private_label_manifest_sha256': PRIVATE_SHA256, 'native_run_receipt_sha256': receipt_sha,
              'frozen_run_sha256': frozen_sha,
              'model_revision': MODEL_REVISION, 'weight_sha256': WEIGHT_SHA256,
              'token_list_sha256': next(iter(vocab_hashes)) if vocab_hashes else None,
              'scorer_sha256': file_digest(Path(__file__)), 'espnet_prefix_source_commit': ESPNET_SOURCE_COMMIT,
              'prefix_frames': PREFIX_FRAMES, 'all_padded_audio_frames_kept': True,
              'expected_onset_phone_normalization': False, 'new_model_initializations': 0,
              'new_forward_calls': 0, 'threshold_changes': 0, 'original_xlsr_passes': 6,
              'source_qualification': False, 'training_authority': False, 'promotion_allowed': False,
              'scope': 'Frozen one-voice ordinary-word onset controls only; not cross-source or word-medial qualification.'}
    private_report = {**public, 'rows': scored}
    return private_report, public


def public_error(exc: Exception) -> dict:
    # No raw exception message or argument is public, including EvidenceError.
    # Fixed reasons avoid leaking private paths or malformed data values.
    return {'schema': 'kws-powsm-nine-control-score-error-v1', 'status': 'EVIDENCE_REJECTED',
            'reason': 'EVIDENCE_INVARIANT_FAILED' if isinstance(exc, EvidenceError) else 'INVALID_EVIDENCE_OR_IO',
            'error_type': type(exc).__name__, 'planned': 9, 'promotion_allowed': False,
            'new_forward_calls': 0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--private-manifest', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    need(not args.out.exists(), 'OUTPUT_DIRECTORY_ALREADY_EXISTS')
    private, public = score(args.inputs, args.private_manifest, args.results)
    args.out.mkdir(parents=True)
    for name, obj in [('private-score.json', private), ('public-summary.json', public)]:
        with (args.out / name).open('x', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2)
            f.write('\n')
    print(json.dumps(public, ensure_ascii=False, sort_keys=True))
    return 0 if public['status'] == 'PASSED_NINE_ONSET_CONTROLS' else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (EvidenceError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        print(json.dumps(public_error(exc)), file=sys.stderr)
        raise SystemExit(3)

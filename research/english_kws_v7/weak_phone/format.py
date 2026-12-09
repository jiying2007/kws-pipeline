"""Independent weak-request phone model codec. No neural imports or calls.

KWSPH001 is deliberately incompatible with candidate-relative KWSV7C01.
The two hashes are exact frozen vocabulary-file and training-protocol-file hashes.
"""
from __future__ import annotations

import math
import struct

MAGIC = b"KWSPH001"
VERSION = 1
CLASSES = 26
BLANK = 0
HIDDEN_PARAMETERS = 43488
PARAMETERS = HIDDEN_PARAMETERS + 97 * CLASSES
MEL_FLOATS = 257 * 40
FLOAT_COUNT = PARAMETERS + MEL_FLOATS + 80
HEADER = struct.Struct("<8s15I32s32s28x")
HEADER_BYTES = 160
PACK_BYTES = HEADER_BYTES + 4 * FLOAT_COUNT
GEOMETRY = (CLASSES, BLANK, PARAMETERS, FLOAT_COUNT,
            16000, 512, 400, 160, 40, 96, 4, 4)
STATE_LAYOUT = [("input.weight", (96, 40)), ("input.bias", (96,))]
for _i in range(4):
    STATE_LAYOUT += [(f"layers.{_i}.linear.weight", (96, 96)),
                     (f"layers.{_i}.linear.bias", (96,)),
                     (f"layers.{_i}.memory.weight", (96, 1, 5)),
                     (f"layers.{_i}.memory.bias", (96,))]
STATE_LAYOUT += [("output.weight", (26, 96)), ("output.bias", (26,))]
STATE_LAYOUT = tuple(STATE_LAYOUT)
assert HEADER.size == HEADER_BYTES and PARAMETERS == 46010 and FLOAT_COUNT == 56370 and PACK_BYTES == 225640
assert sum(math.prod(shape) for _, shape in STATE_LAYOUT) == PARAMETERS


def need(ok, message):
    if not ok:
        raise ValueError(message)


def hash_bytes(value):
    need(isinstance(value, str) and len(value) == 64 and all(x in "0123456789abcdef" for x in value), "EXACT_LOWERCASE_SHA256")
    return bytes.fromhex(value)


def pack_arrays(state, bank, mean, scale, candidate_id, vocab_sha256, protocol_sha256, np):
    """Only serialize already supplied arrays; never construct or run a model."""
    need(type(candidate_id) is int and candidate_id in (1, 2), "EXPLICIT_NEW_LISTENER_CANDIDATE_ID")
    need(set(state) == {name for name, _ in STATE_LAYOUT}, "EXACT_NEW_26_PHONE_STATE_KEYS")
    arrays = []
    for name, shape in STATE_LAYOUT:
        value = np.asarray(state[name], dtype="<f4")
        need(value.shape == shape and np.isfinite(value).all(), "FINITE_ORIGINAL_STATE_SHAPE:" + name)
        arrays.append(value.reshape(-1))
    bank = np.asarray(bank, dtype="<f4")
    mean, scale = np.asarray(mean, dtype="<f4"), np.asarray(scale, dtype="<f4")
    need(bank.shape == (257, 40) and np.isfinite(bank).all() and (bank >= 0).all() and (bank <= 1).all()
         and (bank > 0).any(axis=0).all(), "VALID_PINNED_MEL_BANK")
    need(mean.shape == scale.shape == (40,) and np.isfinite(mean).all() and np.isfinite(scale).all()
         and (scale > 0).all(), "FINITE_TRAIN_ONLY_NORMALIZATION")
    arrays += [bank.reshape(-1), mean, scale]
    payload = np.concatenate(arrays).astype("<f4", copy=False)
    need(payload.size == FLOAT_COUNT, "EXACT_NEW_PHONE_PAYLOAD")
    result = HEADER.pack(MAGIC, VERSION, HEADER_BYTES, candidate_id, *GEOMETRY,
                         hash_bytes(vocab_sha256), hash_bytes(protocol_sha256)) + payload.tobytes()
    need(len(result) == PACK_BYTES, "EXACT_NEW_PHONE_PACK_SIZE")
    return result


def unpack_arrays(raw, candidate_id, vocab_sha256, protocol_sha256, np):
    """Strict parser for numerical/export tests; no acoustic execution."""
    need(isinstance(raw, bytes) and len(raw) == PACK_BYTES, "EXACT_NEW_PHONE_PACK_SIZE")
    fields = HEADER.unpack(raw[:HEADER_BYTES])
    need(type(candidate_id) is int and candidate_id in (1, 2), "EXPLICIT_NEW_LISTENER_CANDIDATE_ID")
    need(fields[0] == MAGIC and fields[1:4] == (VERSION, HEADER_BYTES, candidate_id)
         and fields[4:16] == GEOMETRY and raw[132:160] == bytes(28), "NEW_PHONE_PACK_MAGIC_CANDIDATE_AND_GEOMETRY")
    need(fields[16] == hash_bytes(vocab_sha256) and fields[17] == hash_bytes(protocol_sha256), "VOCABULARY_AND_PROTOCOL_BOUND_TO_PACK")
    values = np.frombuffer(raw, dtype="<f4", offset=HEADER_BYTES)
    need(values.size == FLOAT_COUNT and np.isfinite(values).all(), "FINITE_COMPLETE_PHONE_PACK")
    state, offset = {}, 0
    for name, shape in STATE_LAYOUT:
        count = math.prod(shape)
        state[name] = values[offset:offset + count].reshape(shape).copy()
        offset += count
    bank = values[offset:offset + MEL_FLOATS].reshape(257, 40).copy()
    offset += MEL_FLOATS
    mean, scale = values[offset:offset + 40].copy(), values[offset + 40:offset + 80].copy()
    need((bank >= 0).all() and (bank <= 1).all() and (bank > 0).any(axis=0).all() and (scale > 0).all(), "VALID_PACK_FRONTEND")
    return state, bank, mean, scale

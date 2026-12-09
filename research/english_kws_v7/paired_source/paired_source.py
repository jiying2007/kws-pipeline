"""Pure request-level controls for a prospectively registered source experiment.

No model, filesystem, random number generator or acoustic decision is used here.
Equal request fields establish an input intervention, not correct pronunciation.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import re


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _json_bytes(value):
    """Reject non-JSON values rather than coercing runtime parameters."""
    def check(item):
        if item is None or type(item) in (str, bool, int):
            return
        if type(item) is float:
            _need(math.isfinite(item), "nonfinite native parameter")
            return
        if type(item) is list:
            for child in item:
                check(child)
            return
        if type(item) is dict and all(type(key) is str for key in item):
            for child in item.values():
                check(child)
            return
        raise ValueError("native requests must contain exact JSON values")
    check(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()


def _digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _text(value, name):
    _need(type(value) is str and bool(value), name + " must be a nonempty string")


def _ids(value, size, *, allow_empty=False):
    _need(type(value) in (list, tuple), "native IDs must be a list or tuple")
    _need(allow_empty or bool(value), "empty native program")
    _need(all(type(token) is int and 0 <= token < size for token in value),
          "native token outside the pinned vocabulary")
    return tuple(value)


@dataclass(frozen=True)
class EnginePolicy:
    """One label-independent suffix for every request using an engine.

    checkpoint_sha256 pins a checkpoint or registered checkpoint-bundle manifest.
    token_joiner is None for token-only frontends, or the exact text rendering
    between vocabulary tokens (usually the empty string for explicit IPA).
    """
    engine: str
    checkpoint_sha256: str
    vocabulary: tuple
    suffix_ids: tuple = ()
    token_joiner: str | None = None

    def __post_init__(self):
        _text(self.engine, "engine")
        _need(type(self.checkpoint_sha256) is str and
              re.fullmatch(r"[0-9a-f]{64}", self.checkpoint_sha256) is not None,
              "checkpoint must have an exact SHA-256 pin")
        _need(type(self.vocabulary) is tuple and bool(self.vocabulary) and
              all(type(token) is str and bool(token) for token in self.vocabulary) and
              len(set(self.vocabulary)) == len(self.vocabulary),
              "vocabulary must be a nonempty tuple of unique nonempty tokens")
        _need(type(self.suffix_ids) is tuple, "suffix must be an immutable token tuple")
        _ids(self.suffix_ids, len(self.vocabulary), allow_empty=True)
        _need(self.token_joiner is None or type(self.token_joiner) is str,
              "token joiner must be a string or None")

    @property
    def vocabulary_sha256(self):
        return _digest(list(self.vocabulary))

    @property
    def sha256(self):
        return _digest(dict(engine=self.engine, checkpoint_sha256=self.checkpoint_sha256,
                            vocabulary_sha256=self.vocabulary_sha256,
                            suffix_ids=list(self.suffix_ids), token_joiner=self.token_joiner))


_RESERVED = frozenset(("engine", "checkpoint_sha256", "vocabulary_sha256",
                       "suffix_policy_sha256", "native_sid", "native_seed",
                       "input_ids", "tokens", "explicit_ipa"))
_PHONETIC = frozenset(("input_ids", "tokens", "explicit_ipa"))
_ENVELOPE = frozenset(("row_id", "role", "parent_id", "intervention_block",
                       "actual_native_request"))


def build_block(policy, *, role, parent_id, intervention_block, native_sid,
                native_seed, token_programs, parameters):
    """Compile one shared-seed block; token_programs maps independent row IDs to IDs.

    No class label is accepted. Every program, including a control, gets the same
    suffix. parameters contains every other actual native setting; none is ignored.
    """
    _need(type(policy) is EnginePolicy, "exact EnginePolicy required")
    for value, name in ((role, "role"), (parent_id, "parent_id"),
                        (intervention_block, "intervention_block")):
        _text(value, name)
    _need(type(native_sid) is int and native_sid >= 0, "invalid native speaker ID")
    _need(type(native_seed) is int and 0 < native_seed < 2**31, "invalid native seed")
    _need(type(token_programs) is dict and len(token_programs) >= 2,
          "a block must contain at least two independent row IDs")
    _need(type(parameters) is dict and not (set(parameters) & _RESERVED),
          "parameters cannot replace identity or phonetic fields")
    _json_bytes(parameters)
    rows = []
    for row_id, program in token_programs.items():
        _text(row_id, "row_id")
        body = _ids(program, len(policy.vocabulary))
        _need(not policy.suffix_ids or body[-len(policy.suffix_ids):] != policy.suffix_ids,
              "program already has the registered suffix; do not strip or append twice")
        ids = body + policy.suffix_ids
        request = json.loads(_json_bytes(parameters))
        request.update(engine=policy.engine, checkpoint_sha256=policy.checkpoint_sha256,
                       vocabulary_sha256=policy.vocabulary_sha256,
                       suffix_policy_sha256=policy.sha256, native_sid=native_sid,
                       native_seed=native_seed, input_ids=list(ids),
                       tokens=[policy.vocabulary[token] for token in ids])
        if policy.token_joiner is not None:
            request["explicit_ipa"] = policy.token_joiner.join(request["tokens"])
        rows.append(dict(row_id=row_id, role=role, parent_id=parent_id,
                         intervention_block=intervention_block, actual_native_request=request))
    return rows


def _request(row, policy):
    _need(type(row) is dict and set(row) == _ENVELOPE, "exact source-row envelope required")
    for key in _ENVELOPE - {"actual_native_request"}:
        _text(row[key], key)
    request = row["actual_native_request"]
    _need(type(request) is dict, "actual native request must be a JSON object")
    _json_bytes(request)
    for name, expected in (("engine", policy.engine),
                           ("checkpoint_sha256", policy.checkpoint_sha256),
                           ("vocabulary_sha256", policy.vocabulary_sha256),
                           ("suffix_policy_sha256", policy.sha256)):
        _need(request.get(name) == expected, "request differs from policy: " + name)
    _need(type(request.get("native_sid")) is int and request["native_sid"] >= 0,
          "invalid native speaker ID")
    _need(type(request.get("native_seed")) is int and 0 < request["native_seed"] < 2**31,
          "invalid native seed")
    _need(type(request.get("input_ids")) is list, "actual native IDs must be a JSON list")
    ids = _ids(request["input_ids"], len(policy.vocabulary))
    tokens = [policy.vocabulary[token] for token in ids]
    _need(request.get("tokens") == tokens, "native token IDs do not round-trip")
    if policy.token_joiner is None:
        _need("explicit_ipa" not in request, "unexpected derived native text")
    else:
        _need(request.get("explicit_ipa") == policy.token_joiner.join(tokens),
              "explicit native text does not round-trip")
    suffix = policy.suffix_ids
    _need(not suffix or (len(ids) > len(suffix) and ids[-len(suffix):] == suffix),
          "missing or changed uniform native suffix")
    _need(not suffix or ids[:-len(suffix)][-len(suffix):] != suffix,
          "uniform native suffix was appended more than once")
    return request, ids


def verify_minimal_pair(left, right, policy, *, changed_index, left_token, right_token):
    """Verify one declared token substitution in recorded actual native requests.

    Unknown non-phonetic fields are compared exactly, not silently discarded.
    Do not pass acquisition labels as native parameters; put them in an external
    design table. Invocation receipts must bind the requests this function checks.
    """
    _need(type(policy) is EnginePolicy, "exact EnginePolicy required")
    a, a_ids = _request(left, policy)
    b, b_ids = _request(right, policy)
    _need(left["row_id"] != right["row_id"], "pair rows must have independent IDs")
    for key in ("role", "parent_id", "intervention_block"):
        _need(left[key] == right[key], "pair changes " + key)
    _need(_json_bytes({k: v for k, v in a.items() if k not in _PHONETIC}) ==
          _json_bytes({k: v for k, v in b.items() if k not in _PHONETIC}),
          "pair changes a non-phonetic native parameter")
    _need(type(changed_index) is int and 0 <= changed_index < len(a_ids) - len(policy.suffix_ids),
          "intervention index must identify a body token")
    _ids((left_token, right_token), len(policy.vocabulary))
    _need(left_token != right_token and len(a_ids) == len(b_ids),
          "pair must have one distinct equal-length substitution")
    differences = [i for i, (x, y) in enumerate(zip(a_ids, b_ids)) if x != y]
    _need(differences == [changed_index] and a_ids[changed_index] == left_token and
          b_ids[changed_index] == right_token, "actual input differs from declared token intervention")
    return dict(schema="kws-source-minimal-pair-v1", request_control_verified=True,
                acoustic_causality_verified=False, pronunciation_verified=False,
                verification_scope="recorded_native_requests_only",
                left_request_sha256=_digest(a), right_request_sha256=_digest(b),
                changed_index=changed_index, left_token=left_token, right_token=right_token,
                suffix_policy_sha256=policy.sha256, training_authority=False)


def verify_design(rows, policies, *, reserved_parents=(), reserved_seeds=()):
    """Check shared-block seeds and disjoint parents/seeds across protected roles.

    A physical parent may appear in several blocks/engines within ONE role. Every
    block has its own global native seed; its paired rows share that seed. Names
    of roles have no special authority: the experiment's registration defines them.
    """
    _need(type(rows) in (list, tuple) and bool(rows), "nonempty design required")
    _need(type(policies) is dict and bool(policies) and
          all(type(p) is EnginePolicy and key == p.engine for key, p in policies.items()),
          "one frozen policy per engine required")
    forbidden_parents, forbidden_seeds = set(reserved_parents), set(reserved_seeds)
    _need(all(type(p) is str and p for p in forbidden_parents) and
          all(type(s) is int and 0 < s < 2**31 for s in forbidden_seeds),
          "invalid reserved identity")
    seen_rows, blocks, parent_roles, seed_blocks = set(), {}, {}, {}
    engine_sid_parents, parent_engine_sids = {}, {}
    for row in rows:
        _need(type(row) is dict and type(row.get("actual_native_request")) is dict,
              "source row with actual request required")
        engine = row["actual_native_request"].get("engine")
        _need(engine in policies, "unregistered source engine")
        request, _ = _request(row, policies[engine])
        rid, block, parent, role = (row[k] for k in ("row_id", "intervention_block", "parent_id", "role"))
        seed = request["native_seed"]
        _need(rid not in seen_rows, "duplicate source row ID")
        seen_rows.add(rid)
        _need(parent not in forbidden_parents and seed not in forbidden_seeds, "reserved identity reuse")
        _need(engine_sid_parents.setdefault((engine, request["native_sid"]), parent) == parent,
              "native engine/SID has conflicting canonical parent IDs")
        _need(parent_engine_sids.setdefault((parent, engine), request["native_sid"]) == request["native_sid"],
              "canonical parent changes native SID within one engine")
        _need(parent_roles.setdefault(parent, role) == role, "physical parent crosses roles")
        _need(seed_blocks.setdefault(seed, block) == block, "native seed crosses intervention blocks")
        identity = (role, parent, engine, request["native_sid"], seed,
                    _json_bytes({k: v for k, v in request.items() if k not in _PHONETIC}))
        entry = blocks.setdefault(block, [identity, 0])
        _need(entry[0] == identity, "intervention block changes source or native settings")
        entry[1] += 1
    _need(all(count >= 2 for _, count in blocks.values()), "incomplete intervention block")
    return dict(schema="kws-paired-source-design-v1", rows=len(rows), blocks=len(blocks),
                physical_parents=len(parent_roles), native_seeds=len(seed_blocks),
                request_partition_verified=True, all_pairs_verified=False,
                acoustic_causality_verified=False, training_authority=False)


def verify_reference_request_pair(left, right):
    """Compare two observed reference-conditioned E1 invocation boundaries.

    Reference cloning has no native speaker SID, so it must not invent one to
    use verify_design. Native BPE IDs may change at several positions for one
    phone recipe edit; this function deliberately makes no single-token claim.
    Output lengths, stop observations and upstream text caps are outcomes, not
    the common controls compared here.
    """
    fields = ("runtime_sha256", "reference_pcm_sha256", "prompt_text", "native_seed",
              "max_frames", "cfg_value", "inference_timesteps", "normalization",
              "denoise", "retry_badcase", "native_attempts", "stop_ignored")
    for row in (left, right):
        _need(type(row) is dict and row.get("schema") == "kws-e1-actual-native-request-v1",
              "observed E1 native boundary required")
        _json_bytes(row)
        _need(all(key in row for key in fields), "incomplete observed native controls")
        for key in ("input_ids", "conditioning_ids"):
            _need(type(row.get(key)) is list and bool(row[key]) and
                  all(type(n) is int and n >= 0 for n in row[key]), "actual native token IDs required")
    _need(_json_bytes({k: left[k] for k in fields}) == _json_bytes({k: right[k] for k in fields}),
          "reference pair changes an actual non-phonetic control")
    return dict(schema="kws-e1-reference-pair-v1", common_native_controls_verified=True,
                native_input_differs=left["input_ids"] != right["input_ids"],
                single_native_token_intervention_claimed=False, acoustic_causality_verified=False,
                pronunciation_verified=False, training_authority=False)

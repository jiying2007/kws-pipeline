"""Export evaluated shared-encoder compact coefficients as an SDK include."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export_greeting(receipt, output):
    fit = _read(receipt)
    if fit["proposal"][1:] != [-99.0, -99.0]:
        raise ValueError("Greeting SDK expects an unfiltered four-position nomination")

    def literal(value):
        if not math.isfinite(value):
            raise ValueError("Greeting coefficients must be finite")
        return float(value).hex() + "f"

    def array(name, values):
        if len(values) != 77:
            raise ValueError("Greeting confirmation requires 77 features")
        return f"constexpr float {name}[] = {{{','.join(map(literal, values))}}};"

    if len(fit["weights"]) != 78 or min(fit["scale"]) <= 0:
        raise ValueError("Greeting confirmation weights or scales do not match the evaluated model")
    lines = [
        f"constexpr float kGreetingNomination = {literal(fit['proposal'][0])};",
        f"constexpr float kGreetingThreshold = {literal(fit['threshold'])};",
        f"constexpr float kGreetingBias = {literal(fit['weights'][-1])};",
        array("kGreetingMean", fit["mean"]),
        array("kGreetingScale", fit["scale"]),
        array("kGreetingWeight", fit["weights"][:-1]),
    ]
    content = ("\n".join(lines) + "\n").encode("ascii")
    with output.open("xb") as stream:
        stream.write(content)
    return sha256(content).hexdigest()


def export(evaluation_dir, output):
    import numpy as np
    import torch

    position = evaluation_dir / "v323-position-ctc" / "context-5.pt"
    student = evaluation_dir / "v325-student.npz"
    position_config = _read(position.with_suffix(".json"))
    student_config = _read(student.with_suffix(".json"))
    launch = _read(evaluation_dir / "v325-causal-prelaunch-config.json")["selected"]["120"]
    if position_config["weights_sha256"] != _digest(position):
        raise ValueError("Position checkpoint identity does not match its evaluation record")
    if student_config["student_weights_sha256"] != _digest(student):
        raise ValueError("Confirmation checkpoint identity does not match its evaluation record")

    def float_literal(value):
        if not np.isfinite(value):
            raise ValueError("Compact coefficients must be finite float32 values")
        return float(value).hex() + "f"

    def array(name, values, shape):
        values = np.asarray(values, dtype=np.float32)
        if values.shape != shape:
            raise ValueError(f"{name} has shape {values.shape}, expected {shape}")
        literals = ",".join(float_literal(value) for value in values.ravel())
        return f"constexpr float {name}[] = {{{literals}}};"

    thresholds = {
        "kNominationThreshold": position_config["thresholds"][1],
        "kPrefixThreshold": launch["threshold"],
        "kStudentThreshold": student_config["heads"]["small"]["threshold"],
    }
    hold = launch["hold_samples"]
    if not isinstance(hold, int) or hold < 0:
        raise ValueError("The prefix hold must be a nonnegative sample count")
    lines = [f"constexpr float {key} = {float_literal(np.float32(value))};" for key, value in thresholds.items()]
    lines.append(f"constexpr uint64_t kPrefixHoldSamples = {hold};")
    position_weights = torch.load(position, weights_only=True, map_location="cpu")
    tensors = [
        ("kInputWeights", "input.weight", (48, 320)),
        ("kInputBias", "input.bias", (48,)),
        ("kTemporalWeights", "temporal.weight", (48, 1, 5)),
        ("kTemporalBias", "temporal.bias", (48,)),
        ("kOutputWeights", "output.weight", (9, 48)),
        ("kOutputBias", "output.bias", (9,)),
    ]
    lines.extend(array(name, position_weights[key].numpy(), shape) for name, key, shape in tensors)
    with np.load(student, allow_pickle=False) as student_weights:
        if np.any(student_weights["small_scale"] <= 0):
            raise ValueError("Confirmation feature scales must be positive")
        for key in ("mean", "scale", "weight", "bias"):
            shape = () if key == "bias" else (75,)
            lines.append(array(f"kStudent{key.title()}", student_weights[f"small_{key}"], shape))
    content = ("\n".join(lines) + "\n").encode("ascii")
    with output.open("xb") as stream:
        stream.write(content)
    return sha256(content).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--evaluation-dir", type=Path, help="Directory containing V323 and V325 evaluation files")
    source.add_argument("--greeting-receipt", type=Path, help="Evaluated compact greeting confirmation fit")
    parser.add_argument("--output", type=Path, required=True, help="New SDK coefficient include")
    args = parser.parse_args()
    if args.greeting_receipt:
        print(export_greeting(args.greeting_receipt, args.output))
    else:
        print(export(args.evaluation_dir, args.output))


if __name__ == "__main__":
    main()

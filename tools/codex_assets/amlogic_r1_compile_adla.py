"""Lower the pinned window or stateful R1 graph through Amlogic Compiler Core."""

import argparse
import ctypes as c
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


TARGET = b"c5_0"
ONNX_SHA256 = "187d53b2700c2228b09878e4abd51b63bb212623e2d3f5274129ee5c32cd8e8b"
STATEFUL_ONNX_SHA256 = "a67c63c455a9b5ffd4e5d52d13d326fd3dcbff793e8ccc675e4f4a167ddd0d45"
CORE_BACKEND_SHA256 = "e0a8e8367122c38c51e6a299de1f3a531f8bfc46677b982c487b890117f821a6"
CORE_WRAPPER_SHA256 = "f73af83d3bfeeaa619d29ea3e99e1c6cc5554211bcf1c7b59dbeee8b599190eb"
P = c.c_void_p
S = c.c_char_p
I = c.c_int
U = c.c_uint32
PP = c.POINTER(P)
NHWC = (0, 2, 3, 1)
OPS = {"Add": 0, "Conv": 3, "DepthwiseConv": 4, "Mul": 18, "Relu": 19, "Sub": 41, "Slice": 65}


class Options(c.Structure):
    _fields_ = [("compile_target", S), ("compile_subgraphs", c.c_size_t),
                ("embed_adla_in_result", I), ("external_options", P),
                ("external_options_size", c.c_size_t)]


def bind(core, name, types, result=I):
    function = getattr(core, name)
    function.argtypes = types
    function.restype = result
    return function


def require_hash(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected model or compiler identity: {path}")


def compile_model(model_path: Path, core_dir: Path, out_dir: Path, *, stateful: bool = False) -> None:
    require_hash(model_path, STATEFUL_ONNX_SHA256 if stateful else ONNX_SHA256)
    backend = core_dir / "libcompiler_adla.so"
    wrapper = core_dir / "libaml_compiler_core.so"
    require_hash(backend, CORE_BACKEND_SHA256)
    require_hash(wrapper, CORE_WRAPPER_SHA256)
    graph_model = onnx.shape_inference.infer_shapes(onnx.load_model(model_path))
    c.CDLL(str(backend.resolve()), mode=c.RTLD_GLOBAL)
    core = c.CDLL(str(wrapper.resolve()))
    graph = graph_model.graph
    shapes = {
        item.name: tuple(dim.dim_value for dim in item.type.tensor_type.shape.dim)
        for item in [*graph.input, *graph.value_info, *graph.output]
    }
    constants = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    if (out_dir / "r1-c5_0.adla").exists():
        raise FileExistsError(out_dir / "r1-c5_0.adla")
    out_dir.mkdir(parents=True, exist_ok=True)

    def call(name, types, *values):
        status = bind(core, name, types)(*values)
        if status:
            raise RuntimeError(f"{name} returned {status}")

    context = bind(core, "AmlContextCreate", [], P)()
    if not context:
        raise RuntimeError("Could not create AML compiler context")
    aml_graph = P()
    artifact = P()
    tensors = {}

    def tensor(name, array=None):
        if name in tensors:
            return tensors[name]
        value = P()
        dims = tuple(shapes[name][axis] for axis in NHWC) if array is None else array.shape
        dtype = 1 if array is None or array.dtype == np.float32 else 2
        call("AmlTensorCreate", [P, PP], aml_graph, c.byref(value))
        call("AmlTensorSetName", [P, S], value, name.encode())
        call("AmlTensorSetIndex", [P, I], value, len(tensors))
        call("AmlTensorSetDtype", [P, I], value, dtype)
        call("AmlTensorSetDims", [P, c.POINTER(I), U], value, (I * len(dims))(*dims), len(dims))
        if array is not None:
            contiguous = np.ascontiguousarray(array)
            call("AmlTensorSetConstData", [P, P, c.c_size_t], value,
                 contiguous.ctypes.data, contiguous.nbytes)
        tensors[name] = value
        return value

    try:
        call("AmlGraphCreate", [P, PP], context, c.byref(aml_graph))
        call("AmlGraphSetName", [P, S], aml_graph, b"r1_stateful" if stateful else b"r1_causal_window")
        call("AmlGraphSetTarget", [P, S], aml_graph, TARGET)
        for value in graph.input:
            call("AmlGraphAddInput", [P, P], aml_graph, tensor(value.name))

        for index, node in enumerate(graph.node):
            kind = node.op_type
            args = list(node.input)
            params = {}
            prepared = {}
            if kind == "Conv":
                weights = constants[args[1]]
                attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
                if attrs.get("group", 1) != 1:
                    kind = "DepthwiseConv"
                    prepared[args[1]] = weights.transpose(1, 2, 3, 0)
                    params["multiplier"] = 1
                else:
                    prepared[args[1]] = weights.transpose(0, 2, 3, 1)
                if len(args) == 2:
                    args.append(f"{node.name}_zero_bias")
                    prepared[args[2]] = np.zeros(weights.shape[0], dtype=np.float32)
                params.update(activation=0, padding=1, stride_h=1, stride_w=1,
                              dilation_h=1, dilation_w=1)
            elif kind == "Slice":
                data, start, stop, _axis = args
                begin = int(constants[start][0])
                width = int(constants[stop][0]) - begin
                args = [data, f"{node.name}_begin_nhwc", f"{node.name}_size_nhwc"]
                prepared[args[1]] = np.array([0, 0, begin, 0], dtype=np.int32)
                prepared[args[2]] = np.array([1, 1, width, 1], dtype=np.int32)
            elif kind in ("Add", "Sub", "Mul"):
                params["activation"] = 0
            op = P()
            call("AmlNodeCreate", [P, I, I, PP], aml_graph, OPS[kind], index, c.byref(op))
            for arg in args:
                data = prepared.get(arg)
                if data is None and arg in constants:
                    data = constants[arg]
                    if data.ndim == 4:
                        data = data.transpose(NHWC)
                call("AmlNodeAddInput", [P, P], op, tensor(arg, data))
            call("AmlNodeAddOutput", [P, P], op, tensor(node.output[0]))
            for name, value in params.items():
                call("AmlNodeSetParamI", [P, S, I], op, name.encode(), value)
        for value in graph.output:
            call("AmlGraphAddOutput", [P, P], aml_graph, tensor(value.name))
        options = Options()
        bind(core, "AmlCompilerCoreOptionsInitDefaults", [c.POINTER(Options)], None)(c.byref(options))
        options.compile_target = TARGET
        call("AmlContextCompile", [P, S, S, c.POINTER(Options), PP], context, b"r1-c5_0",
             str(out_dir.resolve()).encode(), c.byref(options), c.byref(artifact))
        path = S()
        call("AmlCompilerCoreGetCompiledArtifactAdlaPath", [P, c.POINTER(S)], artifact, c.byref(path))
        print(path.value.decode(), flush=True)
    finally:
        if artifact:
            bind(core, "AmlCompilerCoreDestroyCompiledArtifact", [P], None)(artifact)
        bind(core, "AmlContextDestroy", [P], None)(context)
        bind(core, "AmlCompilerCoreShutdown", [], None)()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--compiler-core", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stateful", action="store_true", help="Compile the pinned stateful R1 graph")
    args = parser.parse_args()
    compile_model(args.onnx, args.compiler_core, args.output_dir, stateful=args.stateful)


if __name__ == "__main__":
    main()

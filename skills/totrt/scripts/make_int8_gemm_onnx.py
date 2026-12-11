#!/usr/bin/env python3
"""One ONNX per linear shape of a model: X fp16 [M,K] -> Q/DQ (per-tensor int8) @ DQ(int8 W, per-channel) -> Y fp16 [M,N].
This is the pattern Edge-LLM exports for W8A8 SmoothQuant, which TensorRT fuses into an INT8 GEMM.
Each model holds G independent copies of the weight (G * N * K >= 300 MB) applied to the same X, so the
timed weights can't sit in cache the way one reused weight would; divide the run time by G (written to
<name>.g; K goes to <name>.k for trt_opt_shape_bench.sh). M is dynamic; build one engine per M.

    python3 make_int8_gemm_onnx.py <out dir> --from-onnx <trtedge export>/llm/model.onnx
    python3 make_int8_gemm_onnx.py <out dir>            # built-in Qwen3.8-27B shapes

--from-onnx reads every INT8 weight of the exported LLM (DequantizeLinear on an int8 initializer
feeding a MatMul/Gemm), so the shapes are the GEMMs Edge-LLM actually builds, fused projections
included. Only the graph is read (no external weight data), so it is quick even for a 27B export.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SHAPES = {  # name: (N, K); Qwen3.8-27B, used without --from-onnx
    "gdn_in_proj_qkv": (10240, 5120), "gdn_in_proj_z": (6144, 5120), "gdn_out_proj": (5120, 6144),
    "attn_q_proj": (12288, 5120), "attn_kv_proj": (1024, 5120), "attn_o_proj": (5120, 6144),
    "mlp_gate_up": (17408, 5120), "mlp_down": (5120, 17408),
}


def shapes_from_onnx(path):
    """{name: (N, K)} for each distinct INT8 GEMM in an exported graph; name = weight name minus layer index."""
    m = onnx.load(str(path), load_external_data=False)
    g = m.graph
    int8 = {i.name: tuple(i.dims) for i in g.initializer if i.data_type == TensorProto.INT8 and len(i.dims) == 2}
    producer = {o: n for n in g.node for o in n.output}
    found = {}
    for node in g.node:
        if node.op_type not in ("MatMul", "Gemm") or len(node.input) < 2:
            continue
        src, transposed = node.input[1], False
        if node.op_type == "Gemm":
            transposed = any(a.name == "transB" and a.i == 1 for a in node.attribute)
        p = producer.get(src)
        if p is not None and p.op_type == "Transpose":
            transposed, p = not transposed, producer.get(p.input[0])
        if p is None or p.op_type != "DequantizeLinear" or p.input[0] not in int8:
            continue
        rows, cols = int8[p.input[0]]
        n, k = (rows, cols) if transposed else (cols, rows)  # weight stored [N,K] then transposed, or [K,N]
        name = re.sub(r"\.?(weight|qweight|_quantized|_q)$", "", p.input[0])
        name = re.sub(r"(^|[._])(layers?|h|blocks?)[._]\d+[._]", r"\1", name).strip("._/") or p.input[0]
        name = re.sub(r"^(model|transformer|language_model)[._]", "", name)
        name = re.sub(r"[^A-Za-z0-9]+", "_", name)
        found.setdefault((n, k), name)
    if not found:
        raise SystemExit(f"no INT8 weight GEMMs in {path}; is it an int8_sq export?")
    out = {}
    for (n, k), name in sorted(found.items(), key=lambda x: x[1]):
        out[name if name not in out else f"{name}_{n}x{k}"] = (n, k)
    return out


def copies(n, k):
    return max(1, -(-300 * 2**20 // (n * k)))


def build(n, k):
    rng = np.random.default_rng(0)
    inits = [numpy_helper.from_array(np.array(0.02, np.float16), "x_scale"),
             numpy_helper.from_array(np.array(0, np.int8), "x_zp"),
             numpy_helper.from_array(np.zeros(n, np.int8), "w_zp")]
    nodes = [helper.make_node("QuantizeLinear", ["x", "x_scale", "x_zp"], ["xq"]),
             helper.make_node("DequantizeLinear", ["xq", "x_scale", "x_zp"], ["xdq"])]
    outs = []
    for i in range(copies(n, k)):
        inits += [numpy_helper.from_array(rng.integers(-127, 128, size=(n, k), dtype=np.int8), f"w_q{i}"),
                  numpy_helper.from_array((rng.random(n, np.float32) * 1e-3 + 1e-4).astype(np.float16), f"w_scale{i}")]
        nodes += [helper.make_node("DequantizeLinear", [f"w_q{i}", f"w_scale{i}", "w_zp"], [f"wdq{i}"], axis=0),
                  helper.make_node("Transpose", [f"wdq{i}"], [f"wt{i}"], perm=[1, 0]),
                  helper.make_node("MatMul", ["xdq", f"wt{i}"], [f"y{i}"])]
        outs.append(helper.make_tensor_value_info(f"y{i}", TensorProto.FLOAT16, ["M", n]))
    g = helper.make_graph(nodes, "int8_gemm", [helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["M", k])],
                          outs, inits)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 19)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--from-onnx", help="the exported LLM ONNX (e.g. <export>/llm/model.onnx); "
                    "default: the built-in Qwen3.8-27B shapes")
    a = ap.parse_args()
    shapes = shapes_from_onnx(a.from_onnx) if a.from_onnx else SHAPES
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, (n, k) in shapes.items():
        onnx.save(build(n, k), out / f"{name}.onnx", save_as_external_data=True, location=f"{name}.onnx.data")
        (out / f"{name}.g").write_text(str(copies(n, k)))
        (out / f"{name}.k").write_text(str(k))
        print(name, n, k, copies(n, k), flush=True)

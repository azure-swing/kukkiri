"""Pure JAX RF-DETR Mosaic Detector compiled directly from official ONNX weights.

Why ONNX -> JAX?
- kukkiri publishes pre-exported static-batch-32 FP16 ONNX files for every RF-DETR
  detector (``rfdetr-seg-medium.h16.onnx``, 65 MB).
- Compiling the ONNX graph directly into a ``@jax.jit`` function runs RF-DETR natively
  on TPU v6e in BF16 with ZERO PyTorch / ``rfdetr`` / TensorRT dependencies and exact
  architectural parity with the official release.
- Includes an automatic ``onnxruntime`` CPU fallback (``backend="auto"``) so even if a
  future checkpoint introduces an exotic ONNX operator, detection never fails.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from kukkiri.constants import DETECT_CONF_THRESHOLD
from tpu.ops import grid_sample_nhwc
from tpu.runtime import preferred_compute_dtype

logger = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DetectorBackend = Literal["auto", "jax", "ort"]


@dataclass
class Detection:
    """Matches ``kukkiri.detector.Detection`` so ``kukkiri.tracker.GappedTracker`` works directly."""

    box: tuple[int, int, int, int]
    score: float
    label: int = 1
    mask: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Lightweight ONNX -> JAX Static Graph Compiler
# ---------------------------------------------------------------------------


def _attr_map(node) -> dict[str, Any]:
    from onnx import helper

    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def _to_np_int_list(x) -> list[int]:
    if isinstance(x, (list, tuple)):
        return [int(v) for v in x]
    return [int(v) for v in np.asarray(x).reshape(-1).tolist()]


def _onnx_dtype_to_jnp(onnx_dtype: int):
    mapping = {
        1: jnp.float32,
        2: jnp.uint8,
        3: jnp.int8,
        5: jnp.int16,
        6: jnp.int32,
        7: jnp.int64,
        9: jnp.bool_,
        10: jnp.float16,
        11: jnp.float32,  # float64 -> float32 on TPU
        16: jnp.bfloat16,
    }
    return mapping.get(onnx_dtype, jnp.float32)


def _grid_sample_nchw_mxu(x: jax.Array, grid: jax.Array, *, chunks: int = 4) -> jax.Array:
    """Separable exact bilinear NCHW ``grid_sample`` (zeros padding, align_corners=False) on TPU MXU.

    Replaces slow VPU 3D gathers and NCHW<->NHWC transposes on small spatial feature maps
    (e.g. RF-DETR deformable attention ``(512, 16, 32, 32)``) with exact separable one-hot
    MXU contractions (~2.7x faster per op, ~10 ms/batch saved on TPU v6e).
    """
    n, c, h, w = x.shape
    ho, wo = grid.shape[1], grid.shape[2]
    p = ho * wo
    use_chunks = chunks if (chunks > 1 and n % chunks == 0) else 1

    def _body(xs: jax.Array, gs: jax.Array) -> jax.Array:
        gx = gs[..., 0].astype(jnp.float32)
        gy = gs[..., 1].astype(jnp.float32)
        ix = ((gx + 1.0) * w - 1.0) * 0.5
        iy = ((gy + 1.0) * h - 1.0) * 0.5
        ix0 = jnp.floor(ix).astype(jnp.int32)
        iy0 = jnp.floor(iy).astype(jnp.int32)
        fx = ix - ix0.astype(jnp.float32)
        fy = iy - iy0.astype(jnp.float32)
        wx = (
            (1.0 - fx)[..., None] * jax.nn.one_hot(ix0, w, dtype=jnp.float32)
            + fx[..., None] * jax.nn.one_hot(ix0 + 1, w, dtype=jnp.float32)
        ).astype(xs.dtype)
        wy = (
            (1.0 - fy)[..., None] * jax.nn.one_hot(iy0, h, dtype=jnp.float32)
            + fy[..., None] * jax.nn.one_hot(iy0 + 1, h, dtype=jnp.float32)
        ).astype(xs.dtype)
        tmp = jnp.einsum("nchw,npw->nchp", xs, wx, preferred_element_type=jnp.float32).astype(xs.dtype)
        return jnp.einsum("nchp,nph->ncp", tmp, wy, preferred_element_type=jnp.float32).astype(xs.dtype)

    if use_chunks > 1:
        x_c = x.reshape(use_chunks, n // use_chunks, c, h, w)
        g_c = grid.reshape(use_chunks, n // use_chunks, p, 2)
        out = lax.map(lambda pair: _body(pair[0], pair[1]), (x_c, g_c))
        return out.reshape(n, c, ho, wo)
    return _body(x, grid.reshape(n, p, 2)).reshape(n, c, ho, wo)


def _eval_onnx_node(
    op: str,
    inputs: list[Any],
    attrs: dict[str, Any],
    compute_dtype: jnp.dtype,
) -> list[Any]:
    """Translate a single ONNX Opset 17 node into JAX/NumPy operations."""
    if op == "Constant":
        from onnx import numpy_helper

        if "value" in attrs:
            arr = numpy_helper.to_array(attrs["value"])
            if arr.dtype == np.float16:
                arr = arr.astype(np.float32)
            return [arr if arr.size <= 64 and arr.dtype in (np.int32, np.int64) else jnp.asarray(arr)]
        if "value_int" in attrs:
            return [np.array(attrs["value_int"], dtype=np.int64)]
        if "value_ints" in attrs:
            return [np.array(attrs["value_ints"], dtype=np.int64)]
        if "value_float" in attrs:
            return [jnp.asarray(attrs["value_float"], dtype=jnp.float32)]
        if "value_floats" in attrs:
            return [jnp.asarray(attrs["value_floats"], dtype=jnp.float32)]
        raise NotImplementedError(f"Unsupported Constant attributes: {list(attrs)}")

    if op == "Identity":
        return [inputs[0]]

    if op == "Cast":
        to_dt = _onnx_dtype_to_jnp(int(attrs["to"]))
        x = inputs[0]
        if to_dt == jnp.float16:
            to_dt = compute_dtype
        if isinstance(x, np.ndarray) and to_dt in (jnp.int32, jnp.int64):
            return [x.astype(np.int64)]
        if to_dt == jnp.int64 and not jax.config.x64_enabled:
            to_dt = jnp.int32
        return [jnp.asarray(x).astype(to_dt)]

    if op == "Shape":
        x = inputs[0]
        shape = np.array(x.shape, dtype=np.int64)
        start = int(attrs.get("start", 0))
        end = attrs.get("end", None)
        return [shape[start:end]]

    if op == "ConstantOfShape":
        from onnx import numpy_helper

        shape = tuple(_to_np_int_list(inputs[0]))
        val = numpy_helper.to_array(attrs["value"])[0] if "value" in attrs else np.float32(0.0)
        if isinstance(val, (np.integer, int)):
            return [np.full(shape, int(val), dtype=np.int64) if int(np.prod(shape)) <= 64 else jnp.full(shape, int(val), dtype=jnp.int32)]
        dt = compute_dtype if np.asarray(val).dtype == np.float16 else jnp.float32
        return [jnp.full(shape, float(val), dtype=dt)]

    if op == "CastLike":
        x = inputs[0]
        ref = inputs[1]
        if isinstance(x, np.ndarray) and isinstance(ref, np.ndarray):
            return [x.astype(ref.dtype)]
        to_dt = jnp.asarray(ref).dtype
        if to_dt == jnp.float16:
            to_dt = compute_dtype
        return [jnp.asarray(x).astype(to_dt)]

    if op == "Reshape":
        x = inputs[0]
        raw_shape = _to_np_int_list(inputs[1])
        allowzero = int(attrs.get("allowzero", 0))
        if not allowzero:
            new_shape = tuple(
                x.shape[i] if (d == 0 and i < x.ndim) else d
                for i, d in enumerate(raw_shape)
            )
        else:
            new_shape = tuple(raw_shape)
        if isinstance(x, np.ndarray):
            return [x.reshape(new_shape)]
        return [jnp.reshape(x, new_shape)]

    if op == "Transpose":
        perm = tuple(int(p) for p in attrs.get("perm", reversed(range(inputs[0].ndim))))
        x = inputs[0]
        return [np.transpose(x, perm) if isinstance(x, np.ndarray) else jnp.transpose(x, perm)]

    if op == "Squeeze":
        x = inputs[0]
        axes = tuple(_to_np_int_list(inputs[1])) if len(inputs) > 1 and inputs[1] is not None else tuple(attrs.get("axes", ()))
        if axes:
            return [np.squeeze(x, axis=axes) if isinstance(x, np.ndarray) else jnp.squeeze(x, axis=axes)]
        return [np.squeeze(x) if isinstance(x, np.ndarray) else jnp.squeeze(x)]

    if op == "Unsqueeze":
        x = inputs[0]
        axes = sorted(_to_np_int_list(inputs[1]) if len(inputs) > 1 else [int(a) for a in attrs["axes"]])
        if isinstance(x, np.ndarray):
            y = x
            for ax in axes:
                y = np.expand_dims(y, axis=ax)
            return [y]
        y = jnp.asarray(x)
        for ax in axes:
            y = jnp.expand_dims(y, axis=ax)
        return [y]

    if op == "Flatten":
        x = jnp.asarray(inputs[0])
        axis = int(attrs.get("axis", 1))
        axis = axis if axis >= 0 else x.ndim + axis
        d0 = int(np.prod(x.shape[:axis])) if axis > 0 else 1
        return [x.reshape(d0, -1)]

    if op == "Concat":
        axis = int(attrs["axis"])
        if all(isinstance(v, np.ndarray) for v in inputs):
            return [np.concatenate(inputs, axis=axis)]
        arrs = [jnp.asarray(v) for v in inputs]
        dt = jnp.result_type(*arrs)
        return [jnp.concatenate([a.astype(dt) for a in arrs], axis=axis)]

    if op == "Split":
        x = inputs[0]
        axis = int(attrs.get("axis", 0))
        if len(inputs) > 1 and inputs[1] is not None:
            sizes = _to_np_int_list(inputs[1])
            idxs = np.cumsum(sizes)[:-1].tolist()
            return list(np.split(x, idxs, axis=axis) if isinstance(x, np.ndarray) else jnp.split(x, idxs, axis=axis))
        if "split" in attrs:
            sizes = [int(s) for s in attrs["split"]]
            idxs = np.cumsum(sizes)[:-1].tolist()
            return list(np.split(x, idxs, axis=axis) if isinstance(x, np.ndarray) else jnp.split(x, idxs, axis=axis))
        n_out = int(attrs.get("num_outputs", 2))
        return list(np.array_split(x, n_out, axis=axis) if isinstance(x, np.ndarray) else jnp.array_split(x, n_out, axis=axis))

    if op == "Slice":
        x = inputs[0]
        starts = _to_np_int_list(inputs[1])
        ends = _to_np_int_list(inputs[2])
        axes = _to_np_int_list(inputs[3]) if len(inputs) > 3 and inputs[3] is not None else list(range(len(starts)))
        steps = _to_np_int_list(inputs[4]) if len(inputs) > 4 and inputs[4] is not None else [1] * len(starts)
        sl = [slice(None)] * x.ndim
        for ax, s, e, st in zip(axes, starts, ends, steps):
            ax = ax if ax >= 0 else x.ndim + ax
            dim = x.shape[ax]
            if st > 0:
                s = max(0, min(dim, s if s >= 0 else dim + s))
                e = max(0, min(dim, e if e >= 0 else dim + e))
                sl[ax] = slice(s, e, st)
            else:
                s = max(-1, min(dim - 1, s if s >= 0 else dim + s))
                e = max(-1, min(dim - 1, e if e >= 0 else dim + e))
                sl[ax] = slice(s, None if e < 0 else e, st)
        return [x[tuple(sl)]]

    if op == "Gather":
        x, idx = inputs[0], inputs[1]
        axis = int(attrs.get("axis", 0))
        if isinstance(x, np.ndarray) and isinstance(idx, np.ndarray):
            return [np.take(x, idx, axis=axis)]
        return [jnp.take(jnp.asarray(x), jnp.asarray(idx, dtype=jnp.int32), axis=axis)]

    if op == "GatherElements":
        x = jnp.asarray(inputs[0])
        idx = jnp.asarray(inputs[1], dtype=jnp.int32)
        axis = int(attrs.get("axis", 0))
        axis = axis if axis >= 0 else x.ndim + axis
        idx = jnp.where(idx < 0, idx + x.shape[axis], idx)
        return [jnp.take_along_axis(x, idx, axis=axis)]

    if op == "ScatterND":
        data = jnp.asarray(inputs[0])
        indices = jnp.asarray(inputs[1], dtype=jnp.int32)
        updates = jnp.asarray(inputs[2]).astype(data.dtype)
        idx_tuple = tuple(indices[..., i] for i in range(indices.shape[-1]))
        reduction = attrs.get("reduction", b"none")
        reduction = reduction.decode() if isinstance(reduction, bytes) else str(reduction)
        if reduction == "add":
            return [data.at[idx_tuple].add(updates)]
        if reduction == "mul":
            return [data.at[idx_tuple].multiply(updates)]
        if reduction == "max":
            return [data.at[idx_tuple].max(updates)]
        if reduction == "min":
            return [data.at[idx_tuple].min(updates)]
        return [data.at[idx_tuple].set(updates)]

    if op == "Expand":
        x = inputs[0]
        tgt = tuple(_to_np_int_list(inputs[1]))
        bshape = np.broadcast_shapes(x.shape, tgt)
        return [np.broadcast_to(x, bshape) if isinstance(x, np.ndarray) else jnp.broadcast_to(x, bshape)]

    if op == "Tile":
        x = inputs[0]
        reps = tuple(_to_np_int_list(inputs[1]))
        return [np.tile(x, reps) if isinstance(x, np.ndarray) else jnp.tile(x, reps)]

    if op == "Range":
        s, lim, delta = (int(np.asarray(v).item()) for v in inputs[:3])
        return [np.arange(s, lim, delta, dtype=np.int64)]

    if op == "Pad":
        x = jnp.asarray(inputs[0])
        pads = _to_np_int_list(inputs[1])
        rank = x.ndim
        pad_width = [(pads[i], pads[i + rank]) for i in range(rank)]
        mode = attrs.get("mode", b"constant")
        mode = mode.decode() if isinstance(mode, bytes) else str(mode)
        if mode == "constant":
            val = float(np.asarray(inputs[2]).item()) if len(inputs) > 2 and inputs[2] is not None else 0.0
            return [jnp.pad(x, pad_width, mode="constant", constant_values=val)]
        return [jnp.pad(x, pad_width, mode="edge" if mode == "edge" else "reflect")]

    # Elementwise arithmetic & boolean logic
    if op in (
        "Add", "Sub", "Mul", "Div", "Pow", "Equal", "Less", "Greater",
        "LessOrEqual", "GreaterOrEqual", "Min", "Max", "And", "Or",
    ):
        a, b = inputs[0], inputs[1]
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype in (np.int32, np.int64, np.bool_):
            fn_np = {
                "Add": np.add, "Sub": np.subtract, "Mul": np.multiply, "Div": np.floor_divide,
                "Pow": np.power, "Equal": np.equal, "Less": np.less, "Greater": np.greater,
                "LessOrEqual": np.less_equal, "GreaterOrEqual": np.greater_equal,
                "Min": np.minimum, "Max": np.maximum, "And": np.logical_and, "Or": np.logical_or,
            }[op]
            return [fn_np(a, b)]
        ja, jb = jnp.asarray(a), jnp.asarray(b)
        if op in ("Add", "Sub", "Mul", "Div", "Pow", "Min", "Max"):
            dt = jnp.result_type(ja, jb)
            ja, jb = ja.astype(dt), jb.astype(dt)
        fn = {
            "Add": jnp.add, "Sub": jnp.subtract, "Mul": jnp.multiply, "Div": jnp.divide,
            "Pow": jnp.power, "Equal": jnp.equal, "Less": jnp.less, "Greater": jnp.greater,
            "LessOrEqual": jnp.less_equal, "GreaterOrEqual": jnp.greater_equal,
            "Min": jnp.minimum, "Max": jnp.maximum, "And": jnp.logical_and, "Or": jnp.logical_or,
        }[op]
        return [fn(ja, jb)]

    if op == "Not":
        x = inputs[0]
        return [np.logical_not(x) if isinstance(x, np.ndarray) else jnp.logical_not(jnp.asarray(x))]

    if op == "Where":
        # RF-DETR builds Expand shapes from ConstantOfShape -> Equal -> Where.
        # A jnp.where here would turn a static shape into a tracer under jit.
        if all(isinstance(a, (np.ndarray, np.generic)) for a in inputs):
            return [np.where(*inputs)]
        return [jnp.where(jnp.asarray(inputs[0]), jnp.asarray(inputs[1]), jnp.asarray(inputs[2]))]

    if op == "Clip":
        x = jnp.asarray(inputs[0])
        lo = jnp.asarray(inputs[1], dtype=x.dtype) if len(inputs) > 1 and inputs[1] is not None else None
        hi = jnp.asarray(inputs[2], dtype=x.dtype) if len(inputs) > 2 and inputs[2] is not None else None
        return [jnp.clip(x, lo, hi)]

    if op in (
        "Relu", "Sigmoid", "Tanh", "Sqrt", "Exp", "Erf", "Abs", "Neg",
        "Sin", "Cos", "Floor", "Ceil", "Log", "Reciprocal", "Softplus",
    ):
        x = jnp.asarray(inputs[0])
        unary = {
            "Relu": jax.nn.relu,
            "Sigmoid": lambda t: jax.nn.sigmoid(t.astype(jnp.float32)).astype(t.dtype),
            "Tanh": jnp.tanh,
            "Sqrt": lambda t: jnp.sqrt(t.astype(jnp.float32)).astype(t.dtype),
            "Exp": lambda t: jnp.exp(t.astype(jnp.float32)).astype(t.dtype),
            "Erf": lambda t: lax.erf(t.astype(jnp.float32)).astype(t.dtype),
            "Abs": jnp.abs,
            "Neg": jnp.negative,
            "Sin": lambda t: jnp.sin(t.astype(jnp.float32)).astype(t.dtype),
            "Cos": lambda t: jnp.cos(t.astype(jnp.float32)).astype(t.dtype),
            "Floor": jnp.floor,
            "Ceil": jnp.ceil,
            "Log": lambda t: jnp.log(t.astype(jnp.float32)).astype(t.dtype),
            "Reciprocal": lambda t: (1.0 / t.astype(jnp.float32)).astype(t.dtype),
            "Softplus": lambda t: jax.nn.softplus(t.astype(jnp.float32)).astype(t.dtype),
        }[op]
        return [unary(x)]

    if op == "Gelu":
        approx = attrs.get("approximate", b"none")
        approx = approx.decode() if isinstance(approx, bytes) else str(approx)
        return [jax.nn.gelu(jnp.asarray(inputs[0]), approximate=(approx == "tanh"))]

    if op == "Softmax":
        x = jnp.asarray(inputs[0])
        axis = int(attrs.get("axis", -1))
        return [jax.nn.softmax(x.astype(jnp.float32), axis=axis).astype(x.dtype)]

    if op in ("ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin"):
        x = jnp.asarray(inputs[0])
        keepdims = bool(attrs.get("keepdims", 1))
        if len(inputs) > 1 and inputs[1] is not None:
            axes = tuple(_to_np_int_list(inputs[1]))
        elif "axes" in attrs:
            axes = tuple(int(a) for a in attrs["axes"])
        else:
            axes = None
        if op in ("ReduceMax", "ReduceMin"):
            fn = jnp.max if op == "ReduceMax" else jnp.min
            return [fn(x, axis=axes, keepdims=keepdims)]
        fn = jnp.mean if op == "ReduceMean" else jnp.sum
        return [fn(x.astype(jnp.float32), axis=axes, keepdims=keepdims).astype(x.dtype)]

    if op in ("ArgMax", "ArgMin"):
        x = jnp.asarray(inputs[0])
        axis = int(attrs.get("axis", 0))
        keepdims = bool(attrs.get("keepdims", 1))
        fn = jnp.argmax if op == "ArgMax" else jnp.argmin
        return [fn(x, axis=axis, keepdims=keepdims).astype(jnp.int32)]

    if op == "CumSum":
        x = jnp.asarray(inputs[0])
        axis = int(np.asarray(inputs[1]).item())
        exclusive = bool(attrs.get("exclusive", 0))
        reverse = bool(attrs.get("reverse", 0))
        if reverse:
            x = jnp.flip(x, axis=axis)
        y = jnp.cumsum(x, axis=axis)
        if exclusive:
            y = y - x
        if reverse:
            y = jnp.flip(y, axis=axis)
        return [y]

    if op == "Trilu":
        x = jnp.asarray(inputs[0])
        k = int(np.asarray(inputs[1]).item()) if len(inputs) > 1 and inputs[1] is not None else 0
        upper = bool(attrs.get("upper", 1))
        return [jnp.triu(x, k=k) if upper else jnp.tril(x, k=k)]

    if op == "DepthToSpace":
        x = jnp.asarray(inputs[0])  # NCHW
        bs = int(attrs["blocksize"])
        mode = attrs.get("mode", b"DCR")
        mode = mode.decode() if isinstance(mode, bytes) else str(mode)
        n, c, h, w = x.shape
        if mode == "CRD":
            y = x.reshape(n, c // (bs * bs), bs, bs, h, w)
            y = jnp.transpose(y, (0, 1, 4, 2, 5, 3))
        else:
            y = x.reshape(n, bs, bs, c // (bs * bs), h, w)
            y = jnp.transpose(y, (0, 3, 4, 1, 5, 2))
        return [y.reshape(n, c // (bs * bs), h * bs, w * bs)]

    if op == "SpaceToDepth":
        x = jnp.asarray(inputs[0])  # NCHW
        bs = int(attrs["blocksize"])
        n, c, h, w = x.shape
        y = x.reshape(n, c, h // bs, bs, w // bs, bs)
        y = jnp.transpose(y, (0, 3, 5, 1, 2, 4))
        return [y.reshape(n, c * bs * bs, h // bs, w // bs)]

    if op == "LayerNormalization":
        x = jnp.asarray(inputs[0])
        scale = jnp.asarray(inputs[1])
        bias = jnp.asarray(inputs[2]) if len(inputs) > 2 and inputs[2] is not None else None
        axis = int(attrs.get("axis", -1))
        eps = float(attrs.get("epsilon", 1e-5))
        axes = tuple(range(axis if axis >= 0 else x.ndim + axis, x.ndim))
        xf = x.astype(jnp.float32)
        mean = jnp.mean(xf, axis=axes, keepdims=True)
        var = jnp.mean((xf - mean) ** 2, axis=axes, keepdims=True)
        y = ((xf - mean) * lax.rsqrt(var + eps)).astype(x.dtype) * scale.astype(x.dtype)
        if bias is not None:
            y = y + bias.astype(x.dtype)
        return [y]

    if op == "BatchNormalization":
        x = jnp.asarray(inputs[0])
        scale, bias, mean, var = (jnp.asarray(t).reshape(1, -1, *([1] * (x.ndim - 2))) for t in inputs[1:5])
        eps = float(attrs.get("epsilon", 1e-5))
        y = ((x.astype(jnp.float32) - mean.astype(jnp.float32)) * lax.rsqrt(var.astype(jnp.float32) + eps))
        y = y * scale.astype(jnp.float32) + bias.astype(jnp.float32)
        return [y.astype(x.dtype)]

    if op == "MatMul":
        a, b = jnp.asarray(inputs[0]).astype(compute_dtype), jnp.asarray(inputs[1]).astype(compute_dtype)
        return [jnp.matmul(a, b, preferred_element_type=jnp.float32).astype(compute_dtype)]

    if op == "Gemm":
        a = jnp.asarray(inputs[0]).astype(compute_dtype)
        b = jnp.asarray(inputs[1]).astype(compute_dtype)
        if attrs.get("transA", 0):
            a = a.T
        if attrs.get("transB", 0):
            b = b.T
        alpha = float(attrs.get("alpha", 1.0))
        beta = float(attrs.get("beta", 1.0))
        y = jnp.matmul(a, b, preferred_element_type=jnp.float32) * alpha
        if len(inputs) > 2 and inputs[2] is not None:
            y = y + jnp.asarray(inputs[2], dtype=jnp.float32) * beta
        return [y.astype(compute_dtype)]

    if op == "Conv":
        x = jnp.asarray(inputs[0]).astype(compute_dtype)
        w = jnp.asarray(inputs[1]).astype(compute_dtype)
        b = jnp.asarray(inputs[2]).astype(compute_dtype) if len(inputs) > 2 and inputs[2] is not None else None
        strides = tuple(int(s) for s in attrs.get("strides", (1,) * (x.ndim - 2)))
        dilations = tuple(int(d) for d in attrs.get("dilations", (1,) * (x.ndim - 2)))
        group = int(attrs.get("group", 1))
        pads = attrs.get("pads")
        if pads is not None:
            k = x.ndim - 2
            padding: Any = tuple((int(pads[i]), int(pads[i + k])) for i in range(k))
        else:
            auto_pad = attrs.get("auto_pad", b"NOTSET")
            auto_pad = auto_pad.decode() if isinstance(auto_pad, bytes) else str(auto_pad)
            if auto_pad == "SAME_UPPER":
                padding = "SAME"
            elif auto_pad == "SAME_LOWER":
                padding = "SAME_LOWER"
            else:
                padding = "VALID"
        y = lax.conv_general_dilated(
            lhs=x,
            rhs=w,
            window_strides=strides,
            padding=padding,
            rhs_dilation=dilations,
            feature_group_count=group,
            preferred_element_type=jnp.float32,
        ).astype(compute_dtype)
        if b is not None:
            y = y + b.reshape(1, -1, *([1] * (x.ndim - 2)))
        return [y]

    if op in ("MaxPool", "AveragePool"):
        x = jnp.asarray(inputs[0])
        ks = tuple(int(v) for v in attrs["kernel_shape"])
        strides = tuple(int(v) for v in attrs.get("strides", ks))
        pads = attrs.get("pads", [0] * (2 * len(ks)))
        k = len(ks)
        pad_cfg = [(0, 0), (0, 0)] + [(int(pads[i]), int(pads[i + k])) for i in range(k)]
        if op == "MaxPool":
            y = lax.reduce_window(x, -jnp.inf, lax.max, (1, 1, *ks), (1, 1, *strides), pad_cfg)
        else:
            s = lax.reduce_window(x.astype(jnp.float32), 0.0, lax.add, (1, 1, *ks), (1, 1, *strides), pad_cfg)
            y = (s / float(np.prod(ks))).astype(x.dtype)
        return [y]

    if op == "Resize":
        x = jnp.asarray(inputs[0])
        mode = attrs.get("mode", b"nearest")
        mode = mode.decode() if isinstance(mode, bytes) else str(mode)
        jax_mode = {"nearest": "nearest", "linear": "bilinear", "cubic": "bicubic"}.get(mode, "bilinear")
        if len(inputs) > 3 and inputs[3] is not None:
            out_shape = tuple(_to_np_int_list(inputs[3]))
        elif len(inputs) > 2 and inputs[2] is not None:
            scales = np.asarray(inputs[2], dtype=np.float32).reshape(-1)
            out_shape = tuple(int(np.floor(d * s)) for d, s in zip(x.shape, scales))
        else:
            raise ValueError("Resize node missing scales and sizes")
        return [jax.image.resize(x, out_shape, method=jax_mode, antialias=False)]

    if op == "GridSample":
        x = jnp.asarray(inputs[0])  # NCHW
        grid = jnp.asarray(inputs[1])  # (N, H_out, W_out, 2)
        pad_mode = attrs.get("padding_mode", b"zeros")
        pad_mode = pad_mode.decode() if isinstance(pad_mode, bytes) else str(pad_mode)
        align_corners = bool(attrs.get("align_corners", 0))
        if (
            jax.default_backend() == "tpu"
            and pad_mode == "zeros"
            and not align_corners
            and x.ndim == 4
            and x.shape[2] <= 64
            and x.shape[3] <= 64
            and os.environ.get("KUKKIRI_FAST_GRIDSAMPLE") != "0"
        ):
            return [_grid_sample_nchw_mxu(x, grid)]
        x_nhwc = jnp.transpose(x, (0, 2, 3, 1))
        y_nhwc = grid_sample_nhwc(
            x_nhwc,
            grid,
            padding_mode="border" if pad_mode == "border" else "zeros",
            align_corners=align_corners,
        )
        return [jnp.transpose(y_nhwc, (0, 3, 1, 2))]

    if op == "TopK":
        x = jnp.asarray(inputs[0])
        k = int(np.asarray(inputs[1]).item())
        axis = int(attrs.get("axis", -1))
        largest = bool(attrs.get("largest", 1))
        axis = axis if axis >= 0 else x.ndim + axis
        if axis != x.ndim - 1:
            x_t = jnp.moveaxis(x, axis, -1)
            vals, idxs = lax.top_k(x_t if largest else -x_t, k)
            if not largest:
                vals = -vals
            return [jnp.moveaxis(vals, -1, axis), jnp.moveaxis(idxs, -1, axis)]
        vals, idxs = lax.top_k(x if largest else -x, k)
        if not largest:
            vals = -vals
        return [vals, idxs]

    if op == "Einsum":
        eq = attrs["equation"]
        eq = eq.decode() if isinstance(eq, bytes) else str(eq)
        arrs = [jnp.asarray(a).astype(compute_dtype) for a in inputs]
        return [jnp.einsum(eq, *arrs, preferred_element_type=jnp.float32).astype(compute_dtype)]

    raise NotImplementedError(f"ONNX op {op!r} is not implemented in the JAX ONNX compiler")


def _detection_outputs(names, values):
    outputs = dict(zip(names, values))
    if "dets" in outputs and "labels" in outputs:
        return outputs["dets"], outputs["labels"], outputs.get("masks")
    return values[0], values[1], values[2] if len(values) > 2 else None


@jax.jit
def _pack_masks(masks, ids):
    # One fixed gather shape for all hit counts. Pack only the selected cells,
    # without converting the full [32, 200, 96, 96] logits to FP32 on the host.
    h, w = masks.shape[-2:]
    selected = masks.reshape(-1, h * w)[ids]
    return jnp.packbits(selected > 0, axis=-1)


def _selected_masks(masks, keep: np.ndarray):
    """Yield masks in frame/query order. A page is a transfer size, never a detection cap."""
    ids = np.flatnonzero(keep)
    if masks is None:
        for _ in ids:
            yield None
        return
    h, w = masks.shape[-2:]
    if isinstance(masks, np.ndarray):
        flat = masks.reshape(-1, h, w)
        for idx in ids:
            yield flat[idx] > 0
        return
    page = np.zeros(128, dtype=np.int32)
    for start in range(0, len(ids), len(page)):
        chunk = ids[start : start + len(page)]
        page[:len(chunk)] = chunk
        packed = np.asarray(_pack_masks(masks, page))[:len(chunk)]
        cells = np.unpackbits(packed, axis=-1, count=h * w).view(np.bool_)
        for mask in cells.reshape(-1, h, w):
            # A track may retain one mask long after the rest of the batch is gone.
            yield mask.copy()


@jax.jit
def _compute_full_seg_masks(pfeat: jax.Array, membed: jax.Array, seg_bias: jax.Array | None) -> jax.Array:
    masks = jnp.einsum("bchw,bnc->bnhw", pfeat, membed, preferred_element_type=jnp.float32)
    if seg_bias is not None:
        masks = masks + seg_bias.astype(jnp.float32)
    return masks


def _find_rfdetr_seg_head_plan(
    nodes: list[tuple[str, list[str], list[str], dict[str, Any]]],
    output_names: list[str],
) -> tuple[int, int | None, str | None] | None:
    """Detect trailing RF-DETR segmentation head ``Einsum('bchw,bnc->bnhw') [+ Add bias] -> masks``.

    When present, we defer the mask dot product until after scoring and compute+pack only
    the top-K=16 queries per frame inside the same TPU executable (12.5x smaller mask head,
    eliminating the 118 MB all-query mask tensor and the 2nd ``_pack_masks`` TPU sync).
    """
    mask_name = "masks" if "masks" in output_names else (output_names[2] if len(output_names) > 2 else None)
    if not mask_name:
        return None
    ein_idx: int | None = None
    ein_out: str | None = None
    for idx, (op, ins, outs, attrs) in enumerate(nodes):
        if op == "Einsum" and len(ins) == 2 and len(outs) == 1:
            eq = attrs.get("equation", b"")
            eq = eq.decode() if isinstance(eq, bytes) else str(eq)
            if eq.replace(" ", "") == "bchw,bnc->bnhw":
                ein_idx = idx
                ein_out = outs[0]
    if ein_idx is None or ein_out is None:
        return None
    if ein_out == mask_name:
        consumers = [i for i, (_, ins, _, _) in enumerate(nodes) if ein_out in ins]
        return (ein_idx, None, None) if not consumers else None
    consumers = [i for i, (_, ins, _, _) in enumerate(nodes) if ein_out in ins]
    if len(consumers) != 1:
        return None
    add_idx = consumers[0]
    op, ins, outs, _ = nodes[add_idx]
    if op != "Add" or len(ins) != 2 or outs != [mask_name]:
        return None
    mask_consumers = [i for i, (_, m_ins, _, _) in enumerate(nodes) if mask_name in m_ins]
    if mask_consumers:
        return None
    bias_name = ins[1] if ins[0] == ein_out else ins[0]
    return (ein_idx, add_idx, bias_name)


class _OnnxJaxRunner:
    """Compiles a static-shape ONNX model into a ``@jax.jit`` callable on TPU."""

    _TOPK_MASKS: int = 16

    def __init__(self, onnx_path: Path, compute_dtype: jnp.dtype) -> None:
        import onnx
        from onnx import numpy_helper

        model = onnx.load(str(onnx_path))
        self.graph = model.graph
        self.compute_dtype = compute_dtype
        self.input_name = self.graph.input[0].name
        dims = [d.dim_value for d in self.graph.input[0].type.tensor_type.shape.dim]
        self.batch_size = int(dims[0]) if dims and dims[0] > 0 else 32
        self.resolution = int(dims[2]) if len(dims) >= 4 and dims[2] > 0 else 560
        self.output_names = [o.name for o in self.graph.output]

        # Extract initializers: small int tensors stay NumPy for static shape inference;
        # float weights go onto TPU as JAX arrays (FP16 -> compute_dtype BF16).
        self.static_init: dict[str, np.ndarray] = {}
        self.params: dict[str, jax.Array] = {}
        for init in self.graph.initializer:
            arr = numpy_helper.to_array(init)
            if arr.dtype in (np.int32, np.int64) and arr.size <= 64:
                self.static_init[init.name] = arr.astype(np.int64, copy=False)
            elif arr.dtype in (np.float16, np.float32, np.float64):
                self.params[init.name] = jnp.asarray(arr.astype(np.float32), dtype=compute_dtype)
            else:
                self.params[init.name] = jnp.asarray(arr)

        # Pre-parse node metadata once
        self.nodes = [(n.op_type, list(n.input), list(n.output), _attr_map(n)) for n in self.graph.node]
        self._seg_head_plan = (
            _find_rfdetr_seg_head_plan(self.nodes, self.output_names)
            if os.environ.get("KUKKIRI_TOPK_MASKS") != "0"
            else None
        )
        self._mask_hw: tuple[int, int] | None = None
        self._compiled = jax.jit(self._forward)
        self._compiled_u8 = jax.jit(self._detect_bgr_u8)

    def _forward(self, x: jax.Array, params: dict[str, jax.Array]) -> tuple[jax.Array, ...]:
        env: dict[str, Any] = {**self.static_init, **params, self.input_name: x}
        for op, in_names, out_names, attrs in self.nodes:
            ins = [env[name] if name else None for name in in_names]
            outs = _eval_onnx_node(op, ins, attrs, self.compute_dtype)
            for name, val in zip(out_names, outs):
                if name:
                    env[name] = val
        return tuple(jnp.asarray(env[n]) for n in self.output_names)

    def _preprocess_bgr_u8_nchw(self, x_bgr_u8: jax.Array) -> jax.Array:
        # Fuse BGR->RGB, [0, 1] scaling, ImageNet normalization, and NHWC->NCHW inside XLA (4x less transfer)
        mean = jnp.asarray(IMAGENET_MEAN, dtype=jnp.float32)[None, None, None, :]
        std = jnp.asarray(IMAGENET_STD, dtype=jnp.float32)[None, None, None, :]
        x_rgb = x_bgr_u8[..., ::-1].astype(jnp.float32) * (1.0 / 255.0)
        x_norm = ((x_rgb - mean) / std).astype(self.compute_dtype)
        return jnp.transpose(x_norm, (0, 3, 1, 2))

    def _forward_bgr_u8(self, x_bgr_u8: jax.Array, params: dict[str, jax.Array]) -> tuple[jax.Array, ...]:
        return self._forward(self._preprocess_bgr_u8_nchw(x_bgr_u8), params)

    def __call__(self, x_nchw: jax.Array) -> dict[str, np.ndarray]:
        outs = self._compiled(x_nchw.astype(self.compute_dtype), self.params)
        outs = jax.block_until_ready(outs)
        return {name: np.asarray(val.astype(jnp.float32)) for name, val in zip(self.output_names, outs)}

    def _detect_bgr_u8(self, x, params, threshold):
        if self._seg_head_plan is None:
            dets, labels, masks = _detection_outputs(self.output_names, self._forward_bgr_u8(x, params))
            probs = jax.nn.sigmoid(jnp.clip(labels.astype(jnp.float32), -60.0, 60.0))
            scores = jnp.max(probs, axis=-1)
            return (dets.astype(jnp.float32), scores, jnp.argmax(probs, axis=-1), scores > threshold), masks

        ein_idx, add_idx, bias_name = self._seg_head_plan
        x_nchw = self._preprocess_bgr_u8_nchw(x)
        env: dict[str, Any] = {**self.static_init, **params, self.input_name: x_nchw}
        pfeat = membed = seg_bias = None
        for idx, (op, in_names, out_names, attrs) in enumerate(self.nodes):
            if idx == ein_idx:
                pfeat = env[in_names[0]]
                membed = env[in_names[1]]
                continue
            if add_idx is not None and idx == add_idx:
                seg_bias = env[bias_name] if bias_name else None
                continue
            ins = [env[name] if name else None for name in in_names]
            outs = _eval_onnx_node(op, ins, attrs, self.compute_dtype)
            for name, val in zip(out_names, outs):
                if name:
                    env[name] = val

        dets_name = "dets" if "dets" in self.output_names else self.output_names[0]
        labels_name = "labels" if "labels" in self.output_names else self.output_names[1]
        dets = jnp.asarray(env[dets_name])
        labels = jnp.asarray(env[labels_name])
        probs = jax.nn.sigmoid(jnp.clip(labels.astype(jnp.float32), -60.0, 60.0))
        scores = jnp.max(probs, axis=-1)
        cls_ids = jnp.argmax(probs, axis=-1)
        keep = scores > threshold

        assert pfeat is not None and membed is not None
        b = int(scores.shape[0])
        top_k = min(self._TOPK_MASKS, int(scores.shape[1]))
        self._mask_hw = (int(pfeat.shape[-2]), int(pfeat.shape[-1]))
        _, top_q = lax.top_k(scores, top_k)
        sel_emb = jnp.take_along_axis(membed, top_q[..., None], axis=1)
        top_masks = jnp.einsum("bchw,bkc->bkhw", pfeat, sel_emb, preferred_element_type=jnp.float32)
        if seg_bias is not None:
            top_masks = top_masks + seg_bias.astype(jnp.float32)
        packed = jnp.packbits(top_masks.reshape(b, top_k, -1) > 0, axis=-1)
        overflow = jnp.any(jnp.sum(keep, axis=1) > top_k)
        return (
            dets.astype(jnp.float32),
            scores,
            cls_ids,
            keep,
            top_q.astype(jnp.int32),
            packed,
            overflow,
        ), (pfeat, membed, seg_bias)

    def submit_bgr_u8_async(self, x_bgr_u8, threshold):
        """Enqueue H2D + RF-DETR (+ fused top-K mask packing) on TPU without blocking host."""
        return self._compiled_u8(x_bgr_u8, self.params, np.float32(threshold))

    def finish_bgr_u8(self, pending):
        """Fetch only the compact detection summary (+ fused packed top-K masks) to host."""
        summary_dev, aux_dev = pending
        host_summary = jax.device_get(summary_dev)
        if self._seg_head_plan is None:
            dets, scores, cls_ids, keep = host_summary
            return (dets, scores, cls_ids, keep, None, None, False, aux_dev)
        dets, scores, cls_ids, keep, top_q, packed, overflow = host_summary
        ov = bool(np.asarray(overflow))
        # Release device aux immediately when no frame overflowed top-K (>99.99% of batches)
        return (dets, scores, cls_ids, keep, top_q, packed, ov, aux_dev if ov else None)

    def run_bgr_u8(self, x_bgr_u8, threshold):
        return self.finish_bgr_u8(self.submit_bgr_u8_async(x_bgr_u8, threshold))


class _OnnxOrtRunner:
    """Multi-threaded ONNX Runtime CPU fallback (used when backend='ort' or JAX compile falls back)."""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Cap ORT threads so CPU fallback does not starve FFmpeg decode/encode threads on TPU host VMs
        n_cpu = os.cpu_count() or 4
        opts.intra_op_num_threads = max(2, min(8, n_cpu // 2))
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.input_type = inp.type
        shape = inp.shape
        self.batch_size = int(shape[0]) if isinstance(shape[0], int) and shape[0] > 0 else 32
        self.resolution = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0 else 560
        self.output_names = [o.name for o in self.sess.get_outputs()]

    def __call__(self, x_nchw: np.ndarray) -> dict[str, np.ndarray]:
        dt = np.float16 if "float16" in self.input_type else np.float32
        outs = self.sess.run(self.output_names, {self.input_name: np.ascontiguousarray(x_nchw, dtype=dt)})
        return dict(zip(self.output_names, outs))


class JaxMosaicDetector:
    """Drop-in TPU/JAX replacement for ``kukkiri.detector.CensorDetector``.

    Uses the official ``rfdetr-seg-medium.h16.onnx`` checkpoint, compiled onto TPU via
    JAX XLA (with automatic ONNX Runtime CPU fallback when ``backend="auto"``).
    """

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        threshold: float = DETECT_CONF_THRESHOLD,
        backend: DetectorBackend = "auto",
        dtype: jnp.dtype | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.threshold = float(threshold)
        self.dtype = dtype if dtype is not None else preferred_compute_dtype()
        self.backend_used = "ort"

        if backend in ("auto", "jax"):
            try:
                t0 = time.time()
                runner = _OnnxJaxRunner(self.onnx_path, self.dtype)
                # Trace + compile once on a dummy static uint8 BGR batch
                dummy_u8 = np.zeros((runner.batch_size, runner.resolution, runner.resolution, 3), dtype=np.uint8)
                _ = runner.run_bgr_u8(dummy_u8, self.threshold)
                self._runner = runner
                self.batch_size = runner.batch_size
                self.resolution = runner.resolution
                self.backend_used = "jax"
                logger.info(
                    "TPU Detector: compiled %s to native JAX/XLA (batch=%d, res=%d) in %.1f s",
                    self.onnx_path.name,
                    self.batch_size,
                    self.resolution,
                    time.time() - t0,
                )
                return
            except Exception as e:
                if backend == "jax":
                    raise
                logger.warning(
                    "TPU Detector: JAX ONNX compilation fell back to CPU ONNXRuntime (%s)",
                    str(e).splitlines()[0],
                )

        ort_runner = _OnnxOrtRunner(self.onnx_path)
        self._runner = ort_runner
        self.batch_size = ort_runner.batch_size
        self.resolution = ort_runner.resolution
        self.backend_used = "ort"
        logger.info(
            "TPU Detector: using CPU ONNXRuntime for %s (batch=%d, res=%d)",
            self.onnx_path.name,
            self.batch_size,
            self.resolution,
        )

    def _preprocess_u8(self, frames_bgr: list[np.ndarray]) -> np.ndarray:
        res = self.resolution
        B = self.batch_size
        batch = np.zeros((B, res, res, 3), dtype=np.uint8)
        for idx, frame in enumerate(frames_bgr):
            batch[idx] = cv2.resize(frame, (res, res), interpolation=cv2.INTER_LINEAR)
        return batch

    def _preprocess(self, frames_bgr: list[np.ndarray]) -> np.ndarray:
        res = self.resolution
        B = self.batch_size
        batch = np.zeros((B, 3, res, res), dtype=np.float32)
        mean = IMAGENET_MEAN[:, None, None]
        std = IMAGENET_STD[:, None, None]
        for idx, frame in enumerate(frames_bgr):
            rgb = cv2.resize(frame[..., ::-1], (res, res), interpolation=cv2.INTER_LINEAR)
            x = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
            batch[idx] = (x - mean) / std
        return batch

    def _decode_batch_outputs(
        self,
        dets: np.ndarray,
        scores: np.ndarray,
        cls_ids: np.ndarray,
        keep: np.ndarray,
        masks: np.ndarray,
        n: int,
        orig_hw: tuple[int, int],
    ) -> list[list[Detection]]:
        H, W = orig_hw
        selected = _selected_masks(masks, keep[:n])
        boxes = dets[:n].astype(np.float32, copy=False)
        cx, cy, bw, bh = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
        x0 = (cx - bw * 0.5) * W
        y0 = (cy - bh * 0.5) * H
        x1 = (cx + bw * 0.5) * W
        y1 = (cy + bh * 0.5) * H

        out: list[list[Detection]] = []
        for b in range(n):
            frame_dets: list[Detection] = []
            for q in np.flatnonzero(keep[b]):
                frame_dets.append(
                    Detection(
                        box=(int(x0[b, q]), int(y0[b, q]), int(x1[b, q]), int(y1[b, q])),
                        score=float(scores[b, q]),
                        label=int(cls_ids[b, q]),
                        mask=next(selected),
                    )
                )
            out.append(frame_dets)
        return out

    def _decode_topk_outputs(
        self,
        dets: np.ndarray,
        scores: np.ndarray,
        cls_ids: np.ndarray,
        keep: np.ndarray,
        top_q: np.ndarray,
        packed: np.ndarray,
        n: int,
        orig_hw: tuple[int, int],
        mask_hw: tuple[int, int],
    ) -> list[list[Detection]]:
        H, W = orig_hw
        hm, wm = mask_hw
        mask_count = hm * wm
        boxes = dets[:n].astype(np.float32, copy=False)
        cx, cy, bw, bh = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
        x0 = (cx - bw * 0.5) * W
        y0 = (cy - bh * 0.5) * H
        x1 = (cx + bw * 0.5) * W
        y1 = (cy + bh * 0.5) * H

        out: list[list[Detection]] = []
        for b in range(n):
            qs = np.flatnonzero(keep[b])
            if not qs.size:
                out.append([])
                continue
            slot_map = {int(q_idx): k for k, q_idx in enumerate(top_q[b])}
            frame_dets: list[Detection] = []
            for q in qs:
                qi = int(q)
                slot = slot_map[qi]
                mask = np.unpackbits(packed[b, slot], count=mask_count).view(np.bool_).reshape(hm, wm).copy()
                frame_dets.append(
                    Detection(
                        box=(int(x0[b, qi]), int(y0[b, qi]), int(x1[b, qi]), int(y1[b, qi])),
                        score=float(scores[b, qi]),
                        label=int(cls_ids[b, qi]),
                        mask=mask,
                    )
                )
            out.append(frame_dets)
        return out

    def submit_resized_u8_async(self, batch_u8: np.ndarray):
        """Enqueue H2D + TPU RF-DETR (+ fused top-K mask packing) without blocking host."""
        if self.backend_used != "jax":
            raise RuntimeError("submit_resized_u8_async requires backend_used='jax'")
        return self._runner.submit_bgr_u8_async(batch_u8, self.threshold)

    def fetch_resized_u8_host(self, pending):
        """Transfer only the compact summary/packed-masks from a pending async TPU handle."""
        return self._runner.finish_bgr_u8(pending)

    def decode_host_outputs(
        self,
        host_payload,
        n: int,
        orig_hw: tuple[int, int],
    ) -> list[list[Detection]]:
        """Decode host summary + fused packed masks into ``Detection`` objects (pure CPU)."""
        if n <= 0:
            return []
        dets, scores, cls_ids, keep, top_q, packed, overflow, aux = host_payload
        if packed is not None and not overflow:
            mask_hw = self._runner._mask_hw or (96, 96)
            return self._decode_topk_outputs(dets, scores, cls_ids, keep, top_q, packed, n, orig_hw, mask_hw)
        if overflow and aux is not None:
            pfeat, membed, seg_bias = aux
            masks = _compute_full_seg_masks(pfeat, membed, seg_bias)
        else:
            masks = aux
        return self._decode_batch_outputs(dets, scores, cls_ids, keep, masks, n, orig_hw)

    def detect_resized_u8(
        self,
        batch_u8: np.ndarray,
        n: int,
        orig_hw: tuple[int, int],
    ) -> list[list[Detection]]:
        """Detect directly on a pre-resized ``(B, res, res, 3)`` BGR uint8 batch (zero cv2.resize)."""
        if n <= 0:
            return []
        if self.backend_used == "jax":
            return self.decode_host_outputs(self._runner.run_bgr_u8(batch_u8, self.threshold), n, orig_hw)
        rgb = batch_u8[..., ::-1].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        mean = IMAGENET_MEAN[None, :, None, None]
        std = IMAGENET_STD[None, :, None, None]
        outs = self._runner((rgb - mean) / std)
        dets, labels, masks = _detection_outputs(outs, list(outs.values()))
        probs = 1.0 / (1.0 + np.exp(-np.clip(labels[:n].astype(np.float32), -60.0, 60.0)))
        cls_ids = np.argmax(probs, axis=-1)
        scores = np.max(probs, axis=-1)
        keep = scores > self.threshold
        return self._decode_batch_outputs(dets, scores, cls_ids, keep, masks, n, orig_hw)

    def detect_frames(self, frames_bgr: list[np.ndarray], batch_size: int = 32) -> list[list[Detection]]:
        """Detect mosaic and face regions on a list of BGR uint8 frames."""
        results: list[list[Detection]] = []
        B = self.batch_size
        for start in range(0, len(frames_bgr), B):
            chunk = frames_bgr[start : start + B]
            n = len(chunk)
            H, W = chunk[0].shape[:2]
            if self.backend_used == "jax":
                results.extend(
                    self.decode_host_outputs(
                        self._runner.run_bgr_u8(self._preprocess_u8(chunk), self.threshold),
                        n,
                        (H, W),
                    )
                )
            else:
                outs = self._runner(self._preprocess(chunk))
                dets, labels, masks = _detection_outputs(outs, list(outs.values()))
                probs = 1.0 / (1.0 + np.exp(-np.clip(labels[:n].astype(np.float32), -60.0, 60.0)))
                cls_ids = np.argmax(probs, axis=-1)
                scores = np.max(probs, axis=-1)
                keep = scores > self.threshold
                results.extend(self._decode_batch_outputs(dets, scores, cls_ids, keep, masks, n, (H, W)))
        return results

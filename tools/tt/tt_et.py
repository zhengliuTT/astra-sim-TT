"""Chakra ETs whose COMP nodes carry tt_op attributes, for ASTRA-sim's tt-cosim compute backend."""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(ROOT, "extern/graph_frontend/chakra/schema/protobuf"))
sys.path.insert(0, os.path.join(ROOT, "extern/graph_frontend/chakra/src/third_party/utils"))

from et_def_pb2 import COMP_NODE, AttributeProto, GlobalMetadata, Node  # noqa: E402
from protolib import encodeMessage  # noqa: E402


def matmul(blocks, cols, kt, a_bits, b_bits, b_mem):
    return dict(tt_op="matmul", tt_blocks=blocks, tt_cols=cols, tt_kt=kt, tt_a_bits=a_bits, tt_b_bits=b_bits,
                tt_b_mem=b_mem)


def parse_op(spec):
    """'<blocks>x<cols>x<kt>:<A bits>:<B bits>:<mem>' (moe_expert's --op) as matmul attributes."""
    shape, a, b, mem = spec.split(":")
    blocks, cols, kt = (int(v) for v in shape.split("x"))
    return matmul(blocks, cols, kt, int(a), int(b), mem)


def eltwise(kernel, vectors):
    return dict(tt_op="eltwise", tt_kernel=kernel, tt_vectors=vectors)


def _attr(name, value):
    if isinstance(value, bool):
        return AttributeProto(name=name, bool_val=value)
    if isinstance(value, int):
        return AttributeProto(name=name, int64_val=value)
    return AttributeProto(name=name, string_val=value)


def write_graph(prefix, nodes, npus):
    """nodes: (id, name, attrs, deps) on every rank, COMP nodes: tt_op ones priced by tt-cosim, the rest replayed
    (duration_ns; is_cpu_op True to run beside the GPU's, one at a time)."""
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    for rank in range(npus):
        with open(f"{prefix}.{rank}.et", "wb") as f:
            encodeMessage(f, GlobalMetadata(version="0.0.4"))
            for nid, name, attrs, deps in nodes:
                n = Node(id=nid, name=name, type=COMP_NODE)
                n.data_deps.extend(deps)
                attrs = dict({"is_cpu_op": False}, **attrs)
                for k, v in attrs.items():
                    n.attr.append(_attr(k, v))
                encodeMessage(f, n)


def write_chain(prefix, nodes, npus):
    """nodes: (name, attrs, duration_micros) run one after another on every rank; attrs without tt_op replay."""
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    for rank in range(npus):
        with open(f"{prefix}.{rank}.et", "wb") as f:
            encodeMessage(f, GlobalMetadata(version="0.0.4"))
            for i, (name, attrs, dur) in enumerate(nodes):
                n = Node(id=i, name=name, type=COMP_NODE, duration_micros=dur)
                if i:
                    n.data_deps.append(i - 1)
                n.attr.append(_attr("is_cpu_op", False))
                for k, v in attrs.items():
                    n.attr.append(_attr(k, v))
                encodeMessage(f, n)

#!/usr/bin/env python3
"""Write a small Chakra ET whose COMP nodes are timed by tt-cosim (tt_op attributes)."""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(ROOT, "extern/graph_frontend/chakra/schema/protobuf"))
sys.path.insert(0, os.path.join(ROOT, "extern/graph_frontend/chakra/src/third_party/utils"))

from et_def_pb2 import COMP_NODE, AttributeProto, GlobalMetadata, Node  # noqa: E402
from protolib import encodeMessage  # noqa: E402

# (name, attrs, duration_micros); a node without tt_op falls through to replay.
OPS = [
    ("mm_l1_3d", dict(tt_op="matmul", tt_blocks=7, tt_cols=4, tt_kt=28, tt_a_bits=16, tt_b_bits=4,
                      tt_b_mem="l1_3d"), 0),
    ("silumul", dict(tt_op="eltwise", tt_kernel="silumul", tt_vectors=512), 0),
    ("mm_hbm", dict(tt_op="matmul", tt_blocks=12, tt_cols=4, tt_kt=7, tt_a_bits=16, tt_b_bits=4,
                    tt_b_mem="hbm"), 0),
    ("mm_l1_3d_again", dict(tt_op="matmul", tt_blocks=7, tt_cols=4, tt_kt=28, tt_a_bits=16, tt_b_bits=4,
                            tt_b_mem="l1_3d"), 0),
    ("replay", {}, 1000),
]


def attr(name, value):
    if isinstance(value, bool):
        return AttributeProto(name=name, bool_val=value)
    if isinstance(value, int):
        return AttributeProto(name=name, int64_val=value)
    return AttributeProto(name=name, string_val=value)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prefix")
    p.add_argument("--npus", type=int, default=4)
    a = p.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.prefix)), exist_ok=True)
    for rank in range(a.npus):
        with open(f"{a.prefix}.{rank}.et", "wb") as f:
            encodeMessage(f, GlobalMetadata(version="0.0.4"))
            for i, (name, attrs, dur) in enumerate(OPS):
                n = Node(id=i, name=name, type=COMP_NODE, duration_micros=dur)
                if i:
                    n.data_deps.append(i - 1)
                n.attr.append(attr("is_cpu_op", False))
                for k, v in attrs.items():
                    n.attr.append(attr(k, v))
                encodeMessage(f, n)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Write a small Chakra ET whose COMP nodes are timed by tt-cosim (tt_op attributes)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tt_et import eltwise, matmul, write_chain  # noqa: E402

# a node without tt_op falls through to replay
NODES = [
    ("mm_l1_3d", matmul(7, 4, 28, 16, 4, "l1_3d"), 0),
    ("silumul", eltwise("silumul", 512), 0),
    ("mm_hbm", matmul(12, 4, 7, 16, 4, "hbm"), 0),
    ("mm_l1_3d_again", matmul(7, 4, 28, 16, 4, "l1_3d"), 0),
    ("replay", {}, 1000),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prefix")
    p.add_argument("--npus", type=int, default=4)
    a = p.parse_args()
    write_chain(a.prefix, NODES, a.npus)


if __name__ == "__main__":
    main()

from typing import NamedTuple
from zarr import Group, Array

type ZarrNode = Group | Array


def read_graph(node: ZarrNode):
    node.attrs

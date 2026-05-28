from __future__ import annotations

from collections.abc import Iterable
from typing import Any, NamedTuple, Self
import logging

from transformnd import Transform
from transformnd.transforms import (
    Affine,
    Identity,
    Translate,
    Scale,
    Bijection,
    ByDimension,
    MapAxis,
)
from transformnd.transforms.by_dimension import SubTransform
from transformnd.graph import TransformGraph, SimplifyConfig
from transformnd.base import TransformSequence
import numpy as np
from zarr import Group, Array

logger = logging.getLogger(__name__)


def join_path(arg: str, *args: str):
    for a in args:
        if a.startswith("/"):
            arg = a
        else:
            arg = arg.rstrip("/") + "/" + a
    return arg


class CoordinateSystemId(NamedTuple):
    path: str
    name: str | None

    @classmethod
    def from_metadata(cls, metadata: dict[str, str], node_prefix: str) -> Self:
        path = metadata.get("path")
        if path is None:
            path = node_prefix
        else:
            path = join_path(node_prefix, path)
        return cls(path, metadata.get("name"))


class OmeZarrTransform(Transform):
    def __init__(
        self,
        transform: Transform,
        node_prefix: str,
        metadata: dict[str, Any],
    ):
        super().__init__(spaces=transform.spaces)
        self.inner = transform
        self.ndim = transform.ndim
        self.node_prefix = node_prefix
        self.metadata = metadata

    @property
    def name(self) -> str | None:
        return self.metadata.get("name")

    @property
    def type(self) -> str:
        return self.metadata["type"]

    def apply(self, coords: Any) -> Any:
        return self.inner.apply(coords)

    def is_identity(self) -> bool:
        return self.inner.is_identity()

    def into_affine(self) -> Affine | None:
        return self.inner.to_affine()

    def invert(self) -> InvertedOmeZarrTransform | None:
        return InvertedOmeZarrTransform.from_inverse(self)

    def __str__(self) -> str:
        return f"{type(self).__name__}({self.inner})"

    @classmethod
    def from_metadata(cls, node: Group, metadata: dict[str, Any]) -> Self:
        """Performs limited validation of the metadata or group structure."""
        t: Transform | None = None
        tp = metadata["type"]

        input_id = None
        if inp := metadata.get("input"):
            input_id = CoordinateSystemId.from_metadata(inp, node.path)

        output_id = None
        if outp := metadata.get("output"):
            output_id = CoordinateSystemId.from_metadata(outp, node.path)

        spaces = (input_id, output_id)

        match tp:
            case "identity":
                t = Identity(spaces=spaces)
            case "mapAxis":
                t = MapAxis(metadata["mapAxis"], spaces=spaces)
            case "translation":
                t = Translate(np.array(metadata["translation"], float), spaces=spaces)
            case "scale":
                t = Scale(np.array(metadata["scale"], float), spaces=spaces)
            case "affine":
                if aff := metadata.get("affine"):
                    arr = np.array(aff, float)
                else:
                    p = metadata["path"]
                    full = join_path(node.path, p)
                    sub = node.get(join_path(node.path, p))
                    if sub is None or not isinstance(sub, Array):
                        raise ValueError(f"No array found at path {full}")
                    arr = np.array(sub)
                t = Affine(arr, spaces=spaces)
            case "rotation":
                if aff := metadata.get("rotation"):
                    arr = np.array(aff, float)
                else:
                    p = metadata["path"]
                    full = join_path(node.path, p)
                    sub = node.get(join_path(node.path, p))
                    if sub is None or not isinstance(sub, Array):
                        raise ValueError(f"No array found at path {full}")
                    arr = np.array(sub, float)
                outer = np.zeros((arr.shape[0], arr.shape[1] + 1))
                outer[:, :-1] = arr
                t = Affine(outer, spaces=spaces)
            case "sequence":
                ts = [cls.from_metadata(node, m) for m in metadata["transformations"]]
                t = TransformSequence(ts, spaces=spaces)
            case "displacements":
                raise NotImplementedError()
            case "coordinates":
                raise NotImplementedError()
            case "bijection":
                fwd = cls.from_metadata(node, metadata["forward"])
                bck = cls.from_metadata(node, metadata["inverse"])
                t = Bijection(fwd, bck, spaces=spaces)
            case "byDimension":
                sts = []
                for m in metadata["transformations"]:
                    st = SubTransform(
                        cls.from_metadata(node, m["transformation"]),
                        m["input_axes"],
                        m["output_axes"],
                    )
                    sts.append(st)
                t = ByDimension(sts, spaces=spaces)
            case _:
                raise ValueError(f'Metadata has unsupported "type": "{tp}"')

        assert t is not None
        return cls(t, node.path, metadata)


class OmeZarrTransformGraph:
    def __init__(self) -> None:
        self.coordinate_systems_metadata: dict[CoordinateSystemId, dict[str, Any]] = (
            dict()
        )
        self.coordinate_systems_by_name: dict[str, CoordinateSystemId] = dict()
        self.graph: TransformGraph = TransformGraph()

    def add_array_coordinate_system(self, node: Array):
        csid = CoordinateSystemId(node.path, None)
        self.coordinate_systems_metadata[csid] = dict()

    def add_named_coordinate_system(self, node_path: str, metadata: dict[str, Any]):
        name = metadata["name"]
        csid = CoordinateSystemId(node_path, name)
        if existing_system := self.coordinate_systems_metadata.get(csid):
            if metadata != existing_system:
                logger.warning(f"Overwriting metadata for coordinate system {csid}")
                self.coordinate_systems_metadata[csid] = metadata
            return
        elif existing_csid := self.coordinate_systems_by_name.get(name):
            raise ValueError(
                f"Non-unique coordinate system name '{name}' found at paths {existing_csid.path} and {node_path}"
            )

        self.coordinate_systems_by_name[name] = csid
        self.coordinate_systems_metadata[csid] = metadata

    def transform(
        self,
        source: CoordinateSystemId | str,
        target: CoordinateSystemId | str,
        coords: np.ndarray,
        *,
        simplify: SimplifyConfig = SimplifyConfig(drop_inverse=True),
    ) -> np.ndarray:
        """source and target may be coordinate system IDs or plain names"""
        source = self._normalise_id(source)
        target = self._normalise_id(target)
        return self.graph.transform(source, target, coords, simplify=simplify)

    def add_transforms(self, transforms: Iterable[OmeZarrTransform]):
        to_add: list[Transform] = []
        for t in transforms:
            to_add.append(t)
            if inv := t.invert():
                to_add.append(inv)

        return self.graph.add_transforms(to_add)

    def add_scene(self, group: Group) -> int:
        scene = group.attrs.get("ome", dict()).get("scene")  # type: ignore
        if scene is None:
            return 0

        systems: list[dict[str, Any]] = scene.get("coordinateSystems", [])  # type:ignore
        for system in systems:
            self.add_named_coordinate_system(group.path, system)

        transforms: list[dict[str, Any]] = scene.get("coordinateTransformations", [])  # type: ignore
        return self.add_transforms(
            (OmeZarrTransform.from_metadata(group, t) for t in transforms)
        )

    def add_multiscales(self, group: Group) -> int:
        total = 0
        ome: dict[str, Any] = group.attrs.get("ome", dict())  # type: ignore
        multiscales: list[dict[str, Any]] = ome.get("multiscales")  # type: ignore
        if not multiscales:
            return total

        for multiscale in multiscales:
            for cs in multiscale["coordinateSystems"]:
                self.add_named_coordinate_system(group.path, cs)

            transforms: list[dict[str, Any]] = multiscale.get(
                "coordinateTransformations", []
            )  # type: ignore
            total += self.add_transforms(
                (OmeZarrTransform.from_metadata(group, t) for t in transforms)
            )

            for dataset in multiscale["datasets"]:
                arr = group.get(dataset["path"])
                if arr is None or not isinstance(arr, Array):
                    raise ValueError(f"No array found at path {dataset['path']}")
                self.add_array_coordinate_system(arr)
                total += self.add_transforms(
                    (
                        OmeZarrTransform.from_metadata(group, t)
                        for t in dataset["coordinateTransformations"]
                    )
                )

        return total

    def add_group(self, group: Group, recursion: int = 0) -> int:
        """Add any coordinate transformations or systems found in this group.

        If `recursion > 0`, also looks in descendant groups to the given number of levels
        (1 for children, 2 for grandchildren etc.).
        If `recursion < 0`, looks in all descendant groups.
        """
        total = 0
        total += self.add_scene(group)
        total += self.add_multiscales(group)
        if not recursion:
            return total

        for _, grp in group.groups():
            total += self.add_group(grp, recursion - 1)

        return total

    def _normalise_id(self, key: str | CoordinateSystemId):
        if isinstance(key, str):
            key = self.coordinate_systems_by_name[key]
        return key


class InvertedOmeZarrTransform(Transform):
    def __init__(
        self,
        transform: Transform,
        original: OmeZarrTransform,
    ):
        """For internal use; prefer the `from_inverse()` constructor"""
        super().__init__(spaces=transform.spaces)
        self.inner = transform
        self.ndim = transform.ndim
        self.original = original

    def apply(self, coords: Any) -> Any:
        return self.inner.apply(coords)

    def is_identity(self) -> bool:
        return self.inner.is_identity()

    def into_affine(self) -> Affine | None:
        return self.inner.to_affine()

    def __str__(self) -> str:
        return f"Inverse({self.original})"

    def invert(self) -> Transform | None:
        return self.original

    @classmethod
    def from_inverse(cls, orig: OmeZarrTransform) -> Self | None:
        inv = orig.inner.invert()
        if inv is None:
            return inv

        return cls(inv, orig)

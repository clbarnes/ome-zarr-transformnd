from __future__ import annotations

from collections.abc import Iterable
from typing import Any, NamedTuple, Self
import logging

from transformnd import Transform, Spaces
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
from transformnd.transforms.vector_field import Coordinates, Displacements
from transformnd.graph import TransformGraph
from transformnd.base import TransformSequence
import numpy as np
import dask.array as da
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


EMPTY_CSID = CoordinateSystemId("", "")


def cs_with_ndim(ndim: int) -> dict[str, Any]:
    return {"axes": [{"name": f"_{i}"} for i in range(ndim)]}


def ndim_from_cs(metadata: dict[str, Any]) -> int:
    return len(metadata["axes"])


class OmeZarrTransform(Transform):
    def __init__(
        self,
        transform: Transform,
        node_prefix: str,
        metadata: dict[str, Any],
    ):
        super().__init__(ndims=transform.ndims, spaces=transform.spaces)
        self.inner = transform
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

    def to_affine(self) -> Affine | None:
        return self.inner.to_affine()

    def invert(self) -> InvertedOmeZarrTransform | None:
        return InvertedOmeZarrTransform.from_inverse(self)

    def __str__(self) -> str:
        return f"{type(self).__name__}({self.inner})"

    @classmethod
    def from_metadata(
        cls,
        node: Group,
        metadata: dict[str, Any],
        coordinate_systems: dict[CoordinateSystemId, dict[str, Any]] | None = None,
    ) -> Self:
        """Performs limited validation of the metadata or group structure.

        The `coordinate_systems` dict, a map from a coordinate system ID to its OME-Zarr metadata,
        is required to infer the dimensionality of an identity transformation if required.
        The special "empty coordinate system ID" key `EMPTY_CSID = CoordinateSystemId("", "")`
        is used for a "contextual" coordinate system where the dimensionality must be inferred from
        e.g. the dimensionality of the previous transform in a sequence.
        """
        if coordinate_systems is None:
            coordinate_systems = dict()
        t: Transform | None = None

        input_id = None
        if inp := metadata.get("input"):
            input_id = CoordinateSystemId.from_metadata(inp, node.path)

        output_id = None
        if outp := metadata.get("output"):
            output_id = CoordinateSystemId.from_metadata(outp, node.path)

        spaces = Spaces(input_id, output_id)

        tp = metadata["type"]
        match tp:
            case "identity":
                ndim = get_identity_ndim(coordinate_systems, input_id, output_id)
                t = Identity(ndim, spaces=spaces)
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
                t = Affine.from_linear_map(arr[:, :-1], arr[:, -1], spaces=spaces)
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
                t = Affine.from_linear_map(arr, spaces=spaces)
            case "sequence":
                ts: list[Transform] = []
                for m in metadata["transformations"]:
                    ts.append(cls.from_metadata(node, m, coordinate_systems).inner)
                    coordinate_systems[EMPTY_CSID] = cs_with_ndim(ts[-1].ndims.target)
                coordinate_systems.pop(EMPTY_CSID, None)
                t = TransformSequence(ts, spaces=spaces)
            case "displacements":
                idx_t, arr, order = parse_vector_field(
                    node, metadata, coordinate_systems
                )
                t = Displacements(arr, idx_t, order, spaces=spaces)
            case "coordinates":
                idx_t, arr, order = parse_vector_field(
                    node, metadata, coordinate_systems
                )
                t = Coordinates(arr, idx_t, order, spaces=spaces)
            case "bijection":
                fwd = cls.from_metadata(node, metadata["forward"], coordinate_systems)
                bck = cls.from_metadata(node, metadata["inverse"], coordinate_systems)
                t = Bijection(fwd.inner, bck.inner, spaces=spaces)
            case "byDimension":
                sts = []
                for m in metadata["transformations"]:
                    coordinate_systems[EMPTY_CSID] = cs_with_ndim(len(m["input_axes"]))
                    st = SubTransform(
                        cls.from_metadata(
                            node, m["transformation"], coordinate_systems
                        ).inner,
                        m["input_axes"],
                        m["output_axes"],
                    )
                    sts.append(st)
                coordinate_systems.pop(EMPTY_CSID, None)
                t = ByDimension(sts, spaces=spaces)
            case _:
                raise ValueError(f'Metadata has unsupported "type": "{tp}"')

        assert t is not None
        return cls(t, node.path, metadata)


def parse_vector_field(
    node: Group,
    d: dict[str, Any],
    coordinate_systems: dict[CoordinateSystemId, dict[str, Any]],
) -> tuple[Transform, da.Array, int]:
    """Get index transform, vector field dask array, and interpolation order.

    Index transform is in OME-Zarr direction (array index -> coordinate system).
    """
    p = d["path"]
    arr: Array | Group = node
    for child in p.split("/"):
        arr = node[child]

    if isinstance(arr, Group):
        raise ValueError(f"Node is not an array: {arr.path}")

    interp = d.get("interpolation")
    match interp:
        case "nearest":
            order = 0
        case "linear":
            order = 1
        case "bspline-cubic":
            order = 3
        case None:
            logger.info("No interpolation given, defaulting to bspline-cubic")
            order = 3
        case n:
            logger.warning(
                "Unknown interpolation '%s' given, defaulting to bspline-cubic", n
            )
            order = 3

    vector_field: da.Array = da.from_zarr(arr)

    # TODO: cover other ways of getting index transformation
    if inv_idx_t_metadata := d.get("indexTransformation"):
        inv_index_transform = OmeZarrTransform.from_metadata(
            node, inv_idx_t_metadata, coordinate_systems
        ).inner
        if index_transform := inv_index_transform.invert():
            return (index_transform, vector_field, order)
        raise ValueError(
            f"Index transformation is not invertible: {inv_idx_t_metadata}"
        )

    raise NotImplementedError(
        "Only indexTransformation form of vector field transformations is supported"
    )


def get_system_ndim(
    coordinate_systems: dict[CoordinateSystemId, dict[str, Any]],
    csid: CoordinateSystemId | None,
) -> int | None:
    if csid is None:
        csid = EMPTY_CSID
    if d := coordinate_systems.get(csid):
        return ndim_from_cs(d)
    return None


def get_identity_ndim(
    coordinate_systems: dict[CoordinateSystemId, dict[str, Any]],
    input_cs: CoordinateSystemId | None = None,
    output_cs: CoordinateSystemId | None = None,
) -> int:
    input_ndim = get_system_ndim(coordinate_systems, input_cs)
    output_ndim = get_system_ndim(coordinate_systems, output_cs)
    if input_ndim is None:
        if output_ndim is None:
            raise ValueError("Missing explicit or contextual dimensionality")
        return output_ndim
    elif output_ndim is None:
        return input_ndim
    elif input_ndim != output_ndim:
        raise ValueError(
            "Edge changing dimensionality is not valid for Identity transforms"
        )
    else:
        return input_ndim


class OmeZarrTransformGraph:
    def __init__(self) -> None:
        self.coordinate_systems_metadata: dict[CoordinateSystemId, dict[str, Any]] = (
            dict()
        )
        self.coordinate_systems_by_name: dict[str, CoordinateSystemId] = dict()
        self.graph: TransformGraph = TransformGraph()

    def _add_array_coordinate_system(self, node: Array):
        csid = CoordinateSystemId(node.path, None)
        self.coordinate_systems_metadata[csid] = cs_with_ndim(node.ndim)

    def add_coordinate_system(self, node_path: str, metadata: dict[str, Any]):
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
    ) -> np.ndarray:
        """source and target may be coordinate system IDs or plain names"""
        source = self._normalise_id(source)
        target = self._normalise_id(target)
        return self.graph.transform(source, target, coords)

    def add_transforms(self, transforms: Iterable[OmeZarrTransform]):
        to_add: list[Transform] = []
        for t in transforms:
            to_add.append(t)
            if inv := t.invert():
                to_add.append(inv)

        return len(self.graph.add_transforms(to_add))

    def add_scene(self, group: Group) -> int:
        scene = group.attrs.get("ome", dict()).get("scene")  # type: ignore
        if scene is None:
            return 0

        systems: list[dict[str, Any]] = scene.get("coordinateSystems", [])  # type:ignore
        for system in systems:
            self.add_coordinate_system(group.path, system)

        transforms: list[dict[str, Any]] = scene.get("coordinateTransformations", [])  # type: ignore
        return self.add_transforms(
            (
                OmeZarrTransform.from_metadata(
                    group, t, self.coordinate_systems_metadata
                )
                for t in transforms
            )
        )

    def add_multiscales(self, group: Group) -> int:
        total = 0
        ome: dict[str, Any] = group.attrs.get("ome", dict())  # type: ignore
        multiscales: list[dict[str, Any]] = ome.get("multiscales")  # type: ignore
        if not multiscales:
            return total

        for multiscale in multiscales:
            for cs in multiscale["coordinateSystems"]:
                self.add_coordinate_system(group.path, cs)

            for dataset in multiscale["datasets"]:
                arr = group.get(dataset["path"])
                if arr is None or not isinstance(arr, Array):
                    raise ValueError(f"No array found at path {dataset['path']}")
                self._add_array_coordinate_system(arr)
                total += self.add_transforms(
                    (
                        OmeZarrTransform.from_metadata(
                            group, t, self.coordinate_systems_metadata
                        )
                        for t in dataset["coordinateTransformations"]
                    )
                )

            # this is deferred so that we load all the coordinate systems before transforms
            transforms: list[dict[str, Any]] = multiscale.get(
                "coordinateTransformations", []
            )  # type: ignore
            total += self.add_transforms(
                (
                    OmeZarrTransform.from_metadata(
                        group, t, self.coordinate_systems_metadata
                    )
                    for t in transforms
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
        if int(recursion) == 0:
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
        super().__init__(ndims=transform.ndims, spaces=transform.spaces)
        self.inner = transform
        self.original = original

    def apply(self, coords: Any) -> Any:
        return self.inner.apply(coords)

    def is_identity(self) -> bool:
        return self.inner.is_identity()

    def to_affine(self) -> Affine | None:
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

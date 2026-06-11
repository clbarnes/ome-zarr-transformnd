from collections.abc import Sequence
from typing import Literal
import pytest
from zarr.abc.store import Store
import ome_zarr_transformnd as ozt
import transformnd as tnd
from ome_zarr_models.v06.scene import Scene
from ome_zarr_models.v06.coordinate_transforms import (
    CoordinateSystem,
    AnyTransform,
    Axis,
    Scale,
    Identity,
    Sequence as OzmSequence,
    CoordinateSystemIdentifier,
)


def make_and_read(
    store: Store,
    coord_systems: list[CoordinateSystem] | None = None,
    coord_transforms: list[AnyTransform] | None = None,
) -> ozt.OmeZarrTransformGraph:
    scene = Scene.new(
        images=dict(),
        coord_systems=coord_systems or [],
        coord_transforms=coord_transforms or [],
    )
    grp = scene.to_zarr(store, "")
    g = ozt.OmeZarrTransformGraph()
    g.add_group(grp)
    return g


type AxisName = Literal["t", "c", "z", "y", "x"]


def make_sys(suffix, dims: Sequence[AxisName]) -> CoordinateSystem:
    axes: list[Axis] = []
    for d in dims:
        dname = f"{d}{suffix}"
        match d:
            case "t":
                tp = "time"
            case "c":
                tp = "channel"
            case _:
                tp = "space"
        axes.append(Axis(name=dname, type=tp))
    return CoordinateSystem(name=f"system{suffix}", axes=tuple(axes))


def test_simple(store):
    systems = [
        make_sys(0, ["y", "x"]),
        make_sys(1, ["y", "x"]),
    ]
    transforms: list[AnyTransform] = [
        Scale(
            input=CoordinateSystemIdentifier(name=systems[0].name),
            output=CoordinateSystemIdentifier(name=systems[1].name),
            scale=(2, 3),
        )
    ]
    g = make_and_read(store, systems, transforms)
    out = g.transform(
        systems[0].name, systems[1].name, tnd.util.as_floats([[0, 0], [1, 1], [2, 2]])
    )
    expected = tnd.util.as_floats([[0, 0], [2, 3], [4, 6]])
    assert out == pytest.approx(expected)


def test_identity_context_sequence(store):
    systems = [
        make_sys(0, ["y", "x"]),
        make_sys(1, ["y", "x"]),
    ]
    transforms: list[AnyTransform] = [
        OzmSequence(
            input=CoordinateSystemIdentifier(name=systems[0].name),
            output=CoordinateSystemIdentifier(name=systems[1].name),
            transformations=(Scale(scale=(1, 2)), Identity(), Scale(scale=(1, 0.5))),
        )
    ]  # type:ignore
    g = make_and_read(store, systems, transforms)
    out = g.transform(
        systems[0].name, systems[1].name, tnd.util.as_floats([[0, 0], [1, 1], [2, 2]])
    )
    expected = tnd.util.as_floats([[0, 0], [1, 1], [2, 2]])
    assert out == pytest.approx(expected)


def make_csi(system: CoordinateSystem) -> CoordinateSystemIdentifier:
    return CoordinateSystemIdentifier(name=system.name)


def test_identity_context(store):
    systems = [
        make_sys(0, ["y", "x"]),
        make_sys(1, ["y", "x"]),
    ]
    transforms: list[AnyTransform] = [
        Identity(input=make_csi(systems[0]), output=make_csi(systems[1]))
    ]  # type:ignore
    g = make_and_read(store, systems, transforms)
    out = g.transform(
        systems[0].name, systems[1].name, tnd.util.as_floats([[0, 0], [1, 1], [2, 2]])
    )
    expected = tnd.util.as_floats([[0, 0], [1, 1], [2, 2]])
    assert out == pytest.approx(expected)

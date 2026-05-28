# ome-zarr-transformnd

Python implementation of OME-Zarr[^1] RFC-5[^2] Coordinate Transformations (as of specification 0.6.dev4[^3]),
using [transformnd](https://pypi.org/project/transformnd/).
Passes many of the [conformance tests](https://github.com/clbarnes/ome_zarr_transformations_conformance).

[^1]: <https://ngff.openmicroscopy.org/>
[^2]: <https://ngff.openmicroscopy.org/rfc/5/index.html>
[^3]: <https://ngff.openmicroscopy.org/specifications/dev/index.html>

## Contributing

- Use [`uv`](https://docs.astral.sh/uv/) for environment and dependency management.
  - `uv sync` to set up the environment.
- Use [`prek`](https://prek.j178.dev/) for running pre-commit hooks.
  - `prek install-hooks && prek run --all-files` to get started.
- Use [`just`](https://github.com/casey/just) for common development tasks (format, lint, test, generate docs, run benchmarks).
  - `just` to list commands.
- Docs are generated with `pdoc` (use `just doc`) and hosted on ReadTheDocs

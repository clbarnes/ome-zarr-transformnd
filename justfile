# List available targets.
default:
    just --list

# Generate documentation, by default under `./doc/html`.
doc docdir='doc/html':
    rm -rf {{docdir}}
    uv run --group doc pdoc \
        --output-directory {{docdir}} \
        --no-include-undocumented \
        --docformat numpy \
        --search \
        ome_zarr_transformnd

# Run linters and type checkers.
lint:
    uv run --group lint ruff check src tests
    uv run --group lint mypy src tests
    uv run --group lint ruff format --check src tests

# Auto-fix format and lints where possible.
fix:
    uv run --group lint ruff check --fix src tests
    uv run --group lint ruff format src tests

# Format python code.
format:
    uv run --group lint ruff format src tests

# Run unit tests.
test:
    uv run --all-groups --all-extras pytest -v

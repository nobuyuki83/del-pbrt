# del-pbrt

A Rust workspace for experimenting with rendering techniques.

- `del-pbrt-cpu/`: the CPU path tracer (experiment scenes in `examples/`). The pbrt-v4 scene parser is its module `pbrt4_parser`
- `del-pbrt-cuda/`: the CUDA path tracer (kernels in `cuda/`). It needs the CUDA Toolkit, so it is not in `default-members`;
  specify `-p del-pbrt-cuda` to build, lint and test it (e.g., `cargo run --release -p del-pbrt-cuda --example 02_cornell_box`)
- `asset/`: test scenes and reference images

## Code organization

- Primitive-level geometry operations (e.g., ray-sphere intersection, evaluation of a Bezier curve, sampling of a hemisphere) are implemented in `del-geo` (at `../del-geo`), not in this repository.

## Before committing

1. Check if there is no local external dependency specified by path outside this workspace.
   - Look at the `Cargo.toml` files of the workspace and its crates.
     A path dependency inside this workspace (e.g., `del-pbrt-cpu = { path = "../del-pbrt-cpu" }` in `del-pbrt-cuda`) is fine,
     and so is a commented-out line.
   - If there is any path dependency outside this workspace (e.g., `del-msh-cpu = { path = "../del-msh/del-msh-cpu" }`),
     abort the commit and tell the user which dependencies they are.
     Such a commit does not build on the CI or on other machines.
2. Run `cargo fmt` and `cargo clippy -- -D warnings`, and make sure both pass (the same checks as the CI in `.github/workflows/rust.yml`).

```sh
cargo fmt
cargo clippy -- -D warnings
```

- Include the changes made by `cargo fmt` in the commit.
- Do not use `cargo fmt --all`. With `--all`, it also formats the path dependencies (`../del-msh`, `../del-geo`) and rewrites work-in-progress files in those other repositories.
- Fix all clippy warnings before committing. Never commit with warnings remaining.

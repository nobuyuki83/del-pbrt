# del-pbrt

A Rust workspace for experimenting with rendering techniques.

- `del-pbrt-cpu/`: the CPU path tracer (experiment scenes in `examples/`)
- `del-pbrt-pbrt4-parser/`: the pbrt-v4 scene parser
- `asset/`: test scenes and reference images

## Before committing

Always run the following before committing, and make sure both pass (the same checks as the CI in `.github/workflows/rust.yml`).

```sh
cargo fmt
cargo clippy -- -D warnings
```

- Include the changes made by `cargo fmt` in the commit.
- Do not use `cargo fmt --all`. With `--all`, it also formats the path dependencies (`../del-msh`, `../del-geo`) and rewrites work-in-progress files in those other repositories.
- Fix all clippy warnings before committing. Never commit with warnings remaining.

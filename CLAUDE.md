# del-pbrt

レンダリング手法を実験するための Rust ワークスペース。

- `del-pbrt-cpu/`: CPU パストレーサー本体(`examples/` に実験シーン)
- `del-pbrt-pbrt4-parser/`: pbrt-v4 シーンパーサー
- `asset/`: テストシーンとリファレンス画像

## コミット前に必ず実行すること

コミットする前に、必ず以下を実行し、両方が通ることを確認する(CI の `.github/workflows/rust.yml` と同じチェック)。

```sh
cargo fmt
cargo clippy -- -D warnings
```

- `cargo fmt` で整形した結果もコミットに含める。
- `cargo fmt --all` は使わない。`--all` はパスで参照している依存先(`../del-msh`、`../del-geo`)まで整形してしまい、他のリポジトリの作業中のファイルを書き換えてしまう。
- clippy の警告はすべて直してからコミットする。警告が残ったままコミットしない。

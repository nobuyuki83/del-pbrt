# del-pbrt

レンダリング手法を実験するための Rust ワークスペース。

- `del-pbrt-cpu/`: CPU パストレーサー本体(`examples/` に実験シーン)
- `del-pbrt-pbrt4-parser/`: pbrt-v4 シーンパーサー
- `asset/`: テストシーンとリファレンス画像

## コミット前に必ず実行すること

コミットする前に、必ず以下を実行し、両方が通ることを確認する(CI の `.github/workflows/rust.yml` と同じチェック)。

```sh
cargo fmt --all
cargo clippy -- -D warnings
```

- `cargo fmt --all` で整形した結果もコミットに含める。
- clippy の警告はすべて直してからコミットする。警告が残ったままコミットしない。

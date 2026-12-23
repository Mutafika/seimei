# seimei

UI-agnostic 3D rendering library — wgpu + glam.

特定の UI フレームワーク（egui / winit など）に依存しない PBR レンダラー。

## Status

🚧 Work in progress — API は予告なく変更される可能性があります。

## Features

- PBR レンダリングパイプライン（シャドウマッピング、MSAA 対応）
- 周りの景色の映り込み（`QualitySettings::ibl`）: 金属・艶のある物・ガラスに空や地面が映り、環境光も面の向きで変わる。景色は `Environment::from_fn`（方向 → 明るさ）で作って `Renderer::set_environment` で入れ替える。入れなければ薄曇りの屋外
- 追加の描画ビュー（`RenderView`）: 同じシーンを別のカメラで、同じフレーム・同じ submit の中に描く（分割画面・別ウインドウのビュー用。影・空・ポストプロセスなし）。ビューだけの線（`update_view_lines`・面より手前・プレビュー線より下）も持てる
- glTF メッシュロード（`gltf` feature、デフォルト有効）
- プロシージャルメッシュ生成（terrain / water plane / rock）
- ポストプロセス（SSAO / Bloom / DOF / SSR / EdgeBevel）
- Gaussian Splatting（PLY ロード対応、`splat` feature）

## Usage

`Cargo.toml` に git 依存として追加してください:

```toml
[dependencies]
seimei = { git = "https://github.com/Mutafika/seimei", branch = "master" }
```

再現性を確保するなら `rev` を固定:

```toml
[dependencies]
seimei = { git = "https://github.com/Mutafika/seimei", rev = "<commit-hash>" }
```

### Features

```toml
seimei = { git = "...", default-features = false, features = ["gltf", "splat"] }
```

| Feature        | Default | 内容                                     |
| -------------- | ------- | ---------------------------------------- |
| `gltf`         | ✅      | glTF メッシュロード                      |
| `splat`        |         | Gaussian Splatting レンダリング          |
| `post-process` |         | ポストプロセスパス                       |

## Requirements

- Rust edition 2024
- wgpu 30（`Renderer::new` に渡す `Device` / `Queue` は、利用側でも同じ版の wgpu で作る）

## License

MIT

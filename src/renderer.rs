//! メインレンダラー
//!
//! UI非依存の3Dレンダラー。surface/windowは呼び出し側が管理する。
//! `render_to_view()` で外部のカラー/深度ビューに描画。

use std::collections::HashMap;
use std::sync::Arc;
use thiserror::Error;
use tracing::info;
use wgpu::util::DeviceExt;

use crate::{
    Camera, CameraUniform, Environment, GpuLight, GpuVertex, InstanceData,
    Light, LightHeader, LightKind, LightStorageData, LightUniform, LineVertex, TextureManager,
    RenderMesh, GaussianCloud,
    pipeline,
    shadow::{SHADOW_MAP_SIZE, POINT_SHADOW_ATLAS_SIZE, POINT_SHADOW_TILE_SIZE, MAX_POINT_SHADOW_CASTERS},
    splat::SplatCloudData,
    quality::QualitySettings,
    post_process::PostProcessPipeline,
};

/// レンダラーエラー
#[derive(Debug, Error)]
pub enum RendererError {
    #[error("GPUデバイスの取得に失敗: {0}")]
    DeviceCreation(String),

    #[error("サーフェス設定エラー: {0}")]
    SurfaceConfiguration(String),

    #[error("レンダリングエラー: {0}")]
    Rendering(String),

    #[error("パイプラインエラー: {0}")]
    Pipeline(#[from] pipeline::PipelineError),
}

/// メッシュインスタンス（GPUバッファ参照）
///
/// 頂点とインデックスは、ほかのメッシュと共有の大きなバッファ（ページ）の一部に置く（v0.5.0・描画命令を減らすため）。
/// このメッシュの範囲だけを使うときは [`Self::vertex_slice`] / [`Self::index_slice`]（インデックスはメッシュの中の
/// 番号なので、切り出した頂点の頭が 0 番になり、`draw_indexed(0..index_count, 0, ..)` で描ける）
pub struct MeshInstance {
    /// このメッシュのページの中の範囲
    slot: mesh_arena::Slot,
    /// ページのバッファ（共有）
    vertex_page: wgpu::Buffer,
    index_page: wgpu::Buffer,
    /// 頂点の数（`vertex_slice` の長さ）
    vertex_count: u32,
    pub index_count: u32,
    pub texture_id: Option<String>,
    /// 体表塗布マップの色id（group 3 で合成）。この id で「色+被覆 / 塗布時法線」を束ねた
    /// paint バインドグループを引く。None なら透明(__paint_none__)。
    pub paint_texture_id: Option<String>,
    /// モデルローカルの境界箱 [min, max]。視錐台カリングの判定に使う（頂点更新時に再計算）。
    pub aabb: [[f32; 3]; 2],
    /// 視錐台カリングの対象にするか。**compute シェーダが頂点を直接書き換えるメッシュ**
    /// （GPU布など）は CPU 側の AABB が古くなるので false にすること（画面端で消える）。
    pub cull: bool,
}

impl MeshInstance {
    /// このメッシュの頂点だけの切り出し（`set_vertex_buffer` に渡す）
    pub fn vertex_slice(&self) -> wgpu::BufferSlice<'_> {
        let b = mesh_arena::vertex_bytes();
        let start = self.slot.base_vertex as u64 * b;
        self.vertex_page.slice(start..start + self.vertex_count as u64 * b)
    }

    /// このメッシュのインデックスだけの切り出し（`set_index_buffer` に渡す・`Uint32`）。
    /// wgpu は空の範囲をつなぐと panic するので、隠してある（`index_count` が 0 の）間も 1 つぶんは含める
    pub fn index_slice(&self) -> wgpu::BufferSlice<'_> {
        let start = self.slot.first_index as u64 * 4;
        self.index_page.slice(start..start + self.index_count.max(1) as u64 * 4)
    }

    /// ページをつないだまま描くときの `draw_indexed` のインデックスの範囲と `base_vertex`
    pub(crate) fn page_draw(&self) -> (std::ops::Range<u32>, i32) {
        let f = self.slot.first_index;
        (f..f + self.index_count, self.slot.base_vertex as i32)
    }

    /// このメッシュの頂点の範囲をストレージとしてつなぐとき（compute で頂点を書き換える）。オフセットは 256 バイト境界
    pub fn vertex_binding(&self) -> wgpu::BufferBinding<'_> {
        let b = mesh_arena::vertex_bytes();
        wgpu::BufferBinding {
            buffer: &self.vertex_page,
            offset: self.slot.base_vertex as u64 * b,
            size: std::num::NonZeroU64::new(self.vertex_count as u64 * b),
        }
    }
}

/// Splatクラウドのレンダリングインスタンス
#[allow(dead_code)]
struct SplatInstance {
    splat_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    data: SplatCloudData,
}

/// ポイントライトシャドウキャスター情報
#[derive(Clone)]
pub struct PointShadowCaster {
    pub position: [f32; 3],
    pub view_projs: [[[f32; 4]; 4]; 6],
    pub atlas_offset: [u32; 2],
    pub tile_size: u32,
}

/// レンダラー
/// 深度パス用ライトVPの1スロット幅（wgpu の uniform dynamic offset は 256B 境界）。
const SHADOW_VP_SLOT: u64 = 256;

/// 境界箱に足す余裕（世界単位）。頂点アニメ/スキニングで CPU 側 AABB より膨らむぶんの保険。
/// ⚠ ここをケチると、画面端で腕や髪が消える。カリングの利得は「遠くの何百メッシュ」なので
///   1メッシュぶんの余裕は損にならない。
const CULL_MARGIN: f32 = 500.0;

/// `[i, j)` の中で「連続して可視」な区間を (開始index, 長さ) で列挙する。
/// カリングでインスタンシングのランが分断されても、見える塊ごとに1 draw で描けるようにする。
fn visible_runs(vis: &[bool], i: usize, j: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut k = i;
    while k < j {
        if !vis.get(k).copied().unwrap_or(true) {
            k += 1;
            continue;
        }
        let start = k;
        while k < j && vis.get(k).copied().unwrap_or(true) {
            k += 1;
        }
        out.push((start, k - start));
    }
    out
}

/// メッシュのローカル境界箱を求める。
fn mesh_aabb(mesh: &RenderMesh) -> [[f32; 3]; 2] {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for v in &mesh.vertices {
        let p = [v.position.x as f32, v.position.y as f32, v.position.z as f32];
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    if lo[0] > hi[0] {
        return [[0.0; 3]; 2]; // 空メッシュ
    }
    [lo, hi]
}

/// view-projection から視錐台6平面を取り出す（Gribb-Hartmann）。
/// 平面は正規化していない＝`n·c + d + r` の符号判定には影響しない（両辺が同じ倍率）。
/// z の範囲は wgpu の [0,1] なので near は row2 そのもの（OpenGL の w+z ではない）。
fn frustum_planes(vp: glam::Mat4) -> [glam::Vec4; 6] {
    let m = vp.to_cols_array_2d(); // m[列][行]
    let row = |r: usize| glam::Vec4::new(m[0][r], m[1][r], m[2][r], m[3][r]);
    let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
    [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2]
}

/// 一括描画に要るデバイスの機能。wgpu 30 で `MULTI_DRAW_INDIRECT` は無くなり、一括描画そのものは
/// 間接描画ができる所ならどこでも使える (ネイティブに無い所では wgpu が 1 命令ずつに展開する)。
/// 残る条件は、インスタンスの番号を間接描画の引数で渡せること。WebGL2 には無いので、そこでは使わない。
pub const MULTI_DRAW_FEATURES: wgpu::Features = wgpu::Features::INDIRECT_FIRST_INSTANCE;

/// `DrawIndexedIndirectArgs` と同じ並び（index_count, instance_count, first_index, base_vertex, first_instance）
type IndirectEntry = [u32; 5];
const INDIRECT_ENTRY_BYTES: u64 = std::mem::size_of::<IndirectEntry>() as u64;

/// 一括描画の一覧のバッファ（足りなければ作り直す）。
///
/// 間接描画の使えない所（WebGL2: `DownlevelFlags::INDIRECT_EXECUTION` が無い）では
/// `INDIRECT` 付きのバッファを作るだけで検証エラーになるので、一括描画を使うまで作らない。
struct IndirectArgs {
    buffer: Option<wgpu::Buffer>,
    /// 入る件数
    capacity: u64,
    label: &'static str,
}

impl IndirectArgs {
    /// 最初に作るときの件数
    const INITIAL: u64 = 64;

    fn new(label: &'static str) -> Self {
        Self { buffer: None, capacity: 0, label }
    }

    fn create(device: &wgpu::Device, label: &'static str, entries: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: entries * INDIRECT_ENTRY_BYTES,
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// `entries` 件が入るようにする（まだ無ければここで初めて作る）
    fn ensure(&mut self, device: &wgpu::Device, entries: u64) {
        if self.buffer.is_none() || entries > self.capacity {
            let cap = entries.max(Self::INITIAL).next_power_of_two();
            self.buffer = Some(Self::create(device, self.label, cap));
            self.capacity = cap;
        }
    }

    /// `ensure` の後に使う
    fn buffer(&self) -> &wgpu::Buffer {
        self.buffer.as_ref().expect("IndirectArgs::ensure を先に呼ぶ")
    }
}

/// 一括描画の 1 区間（同じページ・同じ bind group の描画が続く所）
struct DrawSegment<'a> {
    page: u32,
    tex: Option<&'a wgpu::BindGroup>,
    paint: Option<&'a wgpu::BindGroup>,
    /// 一覧の中の頭と件数
    first: u32,
    count: u32,
}

fn indirect_entry(mesh: &MeshInstance, base: usize, run: usize) -> IndirectEntry {
    let (indices, base_vertex) = mesh.page_draw();
    [indices.end - indices.start, run as u32, indices.start, base_vertex as u32, base as u32]
}

/// 影の深度パスを飛ばしてよいかの指紋（`Renderer::shadow_pass_key`）用の軽いハッシュ。FxHash と同じ混ぜ方
struct KeyHasher(u64);

impl KeyHasher {
    fn word(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }

    /// 長さも混ぜる（"ab"+"c" と "a"+"bc" を分ける）
    fn bytes(&mut self, b: &[u8]) {
        let mut chunks = b.chunks_exact(8);
        for c in &mut chunks {
            self.word(u64::from_le_bytes(c.try_into().unwrap_or([0; 8])));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut last = [0u8; 8];
            last[..rest.len()].copy_from_slice(rest);
            self.word(u64::from_le_bytes(last));
        }
        self.word(b.len() as u64);
    }
}

/// インスタンスが視錐台に掛かるか。model 行列でローカル AABB を世界へ移してから判定する。
fn instance_visible(planes: &[glam::Vec4; 6], model: &[[f32; 4]; 4], aabb: &[[f32; 3]; 2]) -> bool {
    let m = glam::Mat4::from_cols_array_2d(model);
    let lo = glam::Vec3::from(aabb[0]);
    let hi = glam::Vec3::from(aabb[1]);
    let center = m.transform_point3((lo + hi) * 0.5);
    // 回転付きでも安全な世界 extent = |3x3| * ローカル extent。
    let e = (hi - lo) * 0.5 + glam::Vec3::splat(CULL_MARGIN);
    let a = glam::Mat3::from_mat4(m);
    let ext = glam::Vec3::new(
        a.x_axis.x.abs() * e.x + a.y_axis.x.abs() * e.y + a.z_axis.x.abs() * e.z,
        a.x_axis.y.abs() * e.x + a.y_axis.y.abs() * e.y + a.z_axis.y.abs() * e.z,
        a.x_axis.z.abs() * e.x + a.y_axis.z.abs() * e.y + a.z_axis.z.abs() * e.z,
    );
    for p in planes {
        let n = p.truncate();
        let r = ext.x * n.x.abs() + ext.y * n.y.abs() + ext.z * n.z.abs();
        if n.dot(center) + p.w + r < 0.0 {
            return false; // この平面の外側に完全に居る
        }
    }
    true
}

/// 線バッファ 1 組: 1px の LineList と、太線（width > 1）の組。
/// `upload` が線分単位で振り分けるので、太線が無ければ従来とまったく同じ描画になる。
struct LineSet {
    thin: wgpu::Buffer,
    thin_count: u32,
    /// 太線が来るまで確保しない
    wide: Option<wgpu::Buffer>,
    wide_segments: u32,
    label: &'static str,
}

impl LineSet {
    fn new(device: &wgpu::Device, label: &'static str, capacity: u64) -> Self {
        let thin = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: std::mem::size_of::<LineVertex>() as u64 * capacity,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { thin, thin_count: 0, wide: None, wide_segments: 0, label }
    }

    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, vertices: &[LineVertex]) {
        let (thin, wide) = crate::vertex::split_line_widths(vertices);
        self.thin_count = thin.len() as u32;
        Renderer::update_vertex_buffer(device, queue, &mut self.thin, self.label, &thin);
        self.wide_segments = (wide.len() / 2) as u32;
        if !wide.is_empty() {
            let buf = self.wide.get_or_insert_with(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Wide Line Buffer"),
                    size: std::mem::size_of_val(wide.as_slice()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });
            Renderer::update_vertex_buffer(device, queue, buf, "Wide Line Buffer", &wide);
        }
    }

    /// camera の bind group は呼び出し側で設定済みであること
    fn draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        thin_pipeline: &'a wgpu::RenderPipeline,
        wide_pipeline: &'a wgpu::RenderPipeline,
    ) {
        if self.thin_count > 0 {
            pass.set_pipeline(thin_pipeline);
            pass.set_vertex_buffer(0, self.thin.slice(..));
            pass.draw(0..self.thin_count, 0..1);
        }
        if let (Some(buf), n @ 1..) = (&self.wide, self.wide_segments) {
            pass.set_pipeline(wide_pipeline);
            pass.set_vertex_buffer(0, buf.slice(..));
            pass.draw(0..4, 0..n);
        }
    }
}

/// 1 回の描画で「ビューごとに違うもの」。既定のビュー（`render_to_view`）は Renderer 自身のものを、
/// 追加のビュー（`render_view`）は [`RenderView`] のものを渡す。メッシュ・パイプライン・ライトは共有。
struct ViewBinding<'a> {
    camera_bind_group: &'a wgpu::BindGroup,
    instance_buffer: &'a wgpu::Buffer,
    /// 不透明の一括描画（`multi_draw_indexed_indirect`）の一覧を書くバッファ。None = 1 メッシュ 1 命令で描く
    /// （機能の無いデバイス・追加のビュー）。1 回の submit の中で同じバッファを 2 つのパスが使うと後に書いた一覧で
    /// 両方が描かれるので、パスごとに別のバッファ
    indirect: Option<&'a wgpu::Buffer>,
    /// このビューだけの線（[`Renderer::update_view_lines`]）。既定のビューは None
    view_lines: Option<&'a LineSet>,
    lines_depth_tested: bool,
    /// 描く線チャンクの id の範囲（None = 全部）
    line_chunks: Option<std::ops::Range<u32>>,
    static_lines: bool,
    preview_lines: bool,
    points: bool,
    splats: bool,
}

mod mesh_arena;
mod view;
pub use view::{RenderView, RenderViewOptions};

pub struct Renderer {
    // GPU resources
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    surface_format: wgpu::TextureFormat,
    // width/height は「内部レンダーターゲットの実サイズ」。render_scale<1.0 のとき base より小さい。
    width: u32,
    height: u32,
    // 実サーフェス（全解像度）。render_scale を掛けて width/height を出す基準。
    base_width: u32,
    base_height: u32,
    // 3D レンダ解像度スケール（0.5..=1.0）。<1.0 で内部を低解像度に描き FXAA で全解像度へ拡大。
    render_scale: f32,
    // Depth
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    // Group 0: Camera
    camera_buffer: wgpu::Buffer,
    /// 肌パラメータ [全身濡れ, 濡れ新A/B, SSS倍率, SSS新A/B]。毎フレーム camera uniform へ注入。
    skin_params: [f32; 4],
    /// レンダリングFX [髪異方性, 瞳角膜艶, グレード強度, 予備]。毎フレーム camera uniform へ注入。
    fx_params: [f32; 4],
    /// レンダリングFX2 [リムライト, DoF量, 濡れデバッグ, 使わない]。毎フレーム camera uniform へ注入。
    fx_params2: [f32; 4],
    /// 溶解の焼き点 [world x, y, z, 熱(0..1)]。毎フレーム camera uniform へ注入。
    melt: [f32; 4],
    /// 距離フォグ [密度, 開始距離, 太陽散乱, 最大濃度]。毎フレーム camera uniform へ注入。
    fog_params: [f32; 4],
    /// フォグ色（リニア RGB + 予備）。
    fog_color: [f32; 4],
    camera_bind_group: wgpu::BindGroup,
    pub camera_bind_group_layout: wgpu::BindGroupLayout,
    // Group 1: Lights
    light_uniform_buffer: wgpu::Buffer,
    light_bind_group: wgpu::BindGroup,
    pub light_bind_group_layout: wgpu::BindGroupLayout,
    /// 金属や艶のある物に映り込む周りの景色（group 1）と、もう景色を入れたか
    environment_texture: wgpu::Texture,
    environment_ready: bool,
    // Group 2: Textures
    pub texture_manager: TextureManager,
    // Pipelines
    main_pipeline: wgpu::RenderPipeline,
    transparent_pipeline: wgpu::RenderPipeline,
    /// 深度プリパス用(色なし・深度のみ書込)。透過メッシュを半透明色パス前に先書きしオーラ防止。
    depth_prepass_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    /// width > 1 の線分を画面上の四角形で描くパイプライン（LineSet::wide を描く）
    wide_line_pipeline: wgpu::RenderPipeline,
    /// 深さ判定ありの線（1px, 太線）。`lines_depth_tested` のとき静的線に使う
    depth_tested_line_pipelines: (wgpu::RenderPipeline, wgpu::RenderPipeline),
    /// 静的線（`update_lines` と線チャンク）を深さ判定ありで描くか。既定 false＝常に手前
    lines_depth_tested: bool,
    /// 既定のビュー（`render_to_view`）が描く線チャンクの id の範囲。None = 全部（従来どおり）
    default_line_chunks: Option<std::ops::Range<u32>>,
    point_pipeline: wgpu::RenderPipeline,
    // Buffers
    instance_buffer: wgpu::Buffer,
    lines: LineSet,
    /// プレビュー線（作図中のラバーバンド等）専用バッファ。静的線とは別に持つことで、
    /// プレビュー更新のたびに静的線を全再アップロードせずに済む（毎フレーム全再構築の根絶）。
    preview_lines: LineSet,
    /// 静的線のチャンク別バッファ（chunk_id → LineSet）。カテゴリ/サブチャンク
    /// 単位で部分更新できるため、1 要素の編集で変化したチャンクだけ再アップロードできる。
    /// 単一 `lines` と併存し、描画時は両方を描く。
    line_chunks: std::collections::HashMap<u32, LineSet>,
    point_vertex_buffer: wgpu::Buffer,
    point_vertex_count: u32,
    // Meshes
    meshes: HashMap<String, MeshInstance>,
    /// メッシュの頂点・インデックスを詰めるページ（`mesh_arena.rs`）
    mesh_arena: mesh_arena::MeshArena,
    /// 一括描画（`multi_draw_indexed_indirect`・first_instance つき）を使うか。デバイスに
    /// [`MULTI_DRAW_FEATURES`] があるときだけ true にできる（[`Self::set_multi_draw`]）
    multi_draw: bool,
    /// `draw_indexed` の `base_vertex` が使えるか (WebGL2 は使えない: `DownlevelFlags::BASE_VERTEX`)。
    /// 使えなければ、ページをつないだまま描かずにメッシュごとに範囲をつなぐ
    base_vertex: bool,
    /// 一括描画の一覧（既定のビューの不透明・影の深度パス）
    main_indirect: IndirectArgs,
    shadow_indirect: IndirectArgs,
    // State
    clear_color: wgpu::Color,
    /// trueの場合、render_to_viewでClearをスキップ（外部で事前描画済みの場合）
    skip_clear: bool,
    clip_min: [f32; 4],
    clip_max: [f32; 4],
    // === Shadow Map（方向光 light[0] 用。リソースは常設し、深度パスの実行だけを切る）===
    shadow_enabled: bool,
    #[allow(dead_code)] // view の裏付け（drop されるとバインドが無効になる）
    shadow_map: wgpu::Texture,
    shadow_map_view: wgpu::TextureView,
    shadow_vp_buffer: wgpu::Buffer,           // group1 binding3（本描画のサンプル用・全カスケード）
    shadow_cascade_vp_buffer: wgpu::Buffer,   // 深度パス用（256B刻み・dynamic offset で切替）
    shadow_pipeline: Option<wgpu::RenderPipeline>, // 深度のみのパス
    shadow_pass_bind_group: Option<wgpu::BindGroup>, // 深度パスの group0 = ライトVP(dynamic offset)
    /// 有効カスケード数（深度パスが回すタイル数）。
    shadow_cascade_count: usize,
    /// 各カスケードのライトVP（深度パスのカリング判定に使う）。
    shadow_cascade_vps: [[[f32; 4]; 4]; crate::shadow::SHADOW_CASCADES],
    /// 視錐台カリングの計測値（描いた数 / 全数）。draw は &self なので atomic で持つ。
    cull_visible: std::sync::atomic::AtomicUsize,
    cull_total: std::sync::atomic::AtomicUsize,
    light_view_proj: [[f32; 4]; 4],
    /// シャドウ深度パスから外すメッシュID。空ドーム・遠景板のような「常にカメラを包む巨大メッシュ」は
    /// ライト正射影の箱に必ず入るので、除外しないとシーン全体を覆う影を落とす（＝真っ暗になる）。
    shadow_exclude: std::collections::HashSet<String>,
    /// 影の深度に効くもの（メッシュの頂点・登録・削除と、影から外すメッシュ）を変えるたびに進める番号。
    /// 影の深度パスを飛ばしてよいか（[`Self::shadow_pass_key`]）の材料
    shadow_inputs_generation: u64,
    /// 直前に影の深度パスを描いたときの [`Self::shadow_pass_key`]（0 = まだ描いていない／描き直しが要る）。
    /// 同じなら影の深度は前のフレームと同じになるので描かない（2026-10-31・形が全部違う 2.4 万部材で
    /// 4 カスケードの深度パスが 1 フレーム 60ms）
    shadow_drawn_key: std::sync::atomic::AtomicU64,
    /// 空＋体積雲の背景（有効時のみ）。不透明メッシュより先に全画面へ描く。
    sky: Option<crate::sky::SkyPass>,
    // === Point Light Shadow Atlas ===
    point_shadow_atlas: Option<wgpu::Texture>,
    point_shadow_atlas_view: Option<wgpu::TextureView>,
    point_shadow_casters: Vec<PointShadowCaster>,
    // === Gaussian Splatting ===
    splat_pipeline: Option<wgpu::RenderPipeline>,
    splat_bind_group_layout: Option<wgpu::BindGroupLayout>,
    splat_clouds: HashMap<String, SplatInstance>,
    // === Quality Settings ===
    quality_settings: QualitySettings,
    msaa_texture: Option<wgpu::Texture>,
    msaa_view: Option<wgpu::TextureView>,
    // === Post Process ===
    post_process: Option<PostProcessPipeline>,
    // === Screen-Space Refraction (水専用) ===
    // 不透明描画後の HDR シーンカラーを copy_texture_to_texture でここへ複製し、
    // 半透明の屈折パスから group2 でサンプルする。屈折ON(has_pp==true)時のみ使う。
    scene_copy_texture: wgpu::Texture,
    scene_copy_view: wgpu::TextureView,
    scene_copy_sampler: wgpu::Sampler,
    scene_color_bind_group_layout: wgpu::BindGroupLayout,
    scene_color_bind_group: wgpu::BindGroup,
    refraction_pipeline: wgpu::RenderPipeline,
}

impl Renderer {
    /// 新しいレンダラーを作成
    ///
    /// surface/windowは呼び出し側が管理する。ここではパイプラインとバッファの初期化のみ。
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        surface_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<Self, RendererError> {
        let (depth_texture, depth_view) = Self::create_depth_texture_impl(&device, width, height, 1);

        // === Group 0: Camera ===
        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Camera Buffer"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let camera_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Camera Bind Group Layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Camera Bind Group"),
            layout: &camera_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        // === Group 1: Lights (Uniform, WebGL2互換) ===
        let initial_light = LightUniform::default_lighting();
        let light_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Light Uniform Buffer"),
            size: std::mem::size_of::<LightUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&light_uniform_buffer, 0, bytemuck::bytes_of(&initial_light));

        // 影（方向光シャドウマップ）は**ライトの一部**として group 1 に同居させる。
        // 別 group にしないのは max_bind_groups=4 の制限（0=camera/1=light/2=texture/3=paint で満杯）。
        // 常設なので「影ONで別シェーダへ切替」が不要になり、塗布/濡れ/SSS と影が両立する。
        // ライトVPが単位行列の間は uv が範囲外に落ちて影係数 1.0＝影なし（従来の見た目と一致）。
        let shadow_map = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Directional Shadow Map"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_map_view = shadow_map.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_cmp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Shadow Comparison Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let identity_vp: [[f32; 4]; 4] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        // 本描画のサンプル用: 全カスケードのVP＋分割距離＋バイアスを1本のUBOに束ねる。
        let shadow_vp_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Shadow Cascades"),
            size: std::mem::size_of::<crate::shadow::ShadowUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &shadow_vp_buffer,
            0,
            bytemuck::bytes_of(&crate::shadow::ShadowUniform::disabled()),
        );
        // 深度パス用: カスケードごとのVPを 256B 境界に並べ、dynamic offset で切り替える
        // （1パス内でタイルを描き分けるのに bind group を4つ作らずに済む）。
        let shadow_cascade_vp_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Shadow Cascade VP (depth pass)"),
            size: (SHADOW_VP_SLOT * crate::shadow::SHADOW_CASCADES as u64) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for i in 0..crate::shadow::SHADOW_CASCADES {
            queue.write_buffer(
                &shadow_cascade_vp_buffer,
                i as u64 * SHADOW_VP_SLOT,
                bytemuck::bytes_of(&identity_vp),
            );
        }

        // 周りの景色も、影と同じ理由で group 1 に同居させる。中身は `set_environment` で入れる
        let environment_texture = Environment::create_texture(&device);
        let environment_view = environment_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let environment_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Environment Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let light_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Light Bind Group Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::Cube,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let light_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Light Bind Group"),
            layout: &light_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: light_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_map_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_cmp_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: shadow_vp_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&environment_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&environment_sampler),
                },
            ],
        });

        // === Group 2: Textures ===
        let texture_manager = TextureManager::new(&device, &queue);

        // === Pipelines ===
        let main_pipeline = pipeline::create_main_pipeline(
            &device, surface_format,
            &camera_bind_group_layout, &light_bind_group_layout, &texture_manager.bind_group_layout,
            &texture_manager.paint_bind_group_layout,
        )?;
        let transparent_pipeline = pipeline::create_transparent_pipeline(
            &device, surface_format,
            &camera_bind_group_layout, &light_bind_group_layout, &texture_manager.bind_group_layout,
            &texture_manager.paint_bind_group_layout,
        )?;
        // 深度プリパス(has_pp の HDR は sample_count=1)。透過メッシュの深度先書き用。
        let depth_prepass_pipeline = pipeline::create_depth_prepass_pipeline(
            &device, &camera_bind_group_layout, 1,
        )?;
        let line_pipeline = pipeline::create_line_pipeline(
            &device, surface_format, &camera_bind_group_layout,
        )?;
        let wide_line_pipeline = pipeline::create_wide_line_pipeline(
            &device, surface_format, &camera_bind_group_layout,
        )?;
        let depth_tested_line_pipelines = pipeline::create_depth_tested_line_pipelines(
            &device, surface_format, &camera_bind_group_layout, 1,
        )?;
        let point_pipeline = pipeline::create_point_pipeline(
            &device, surface_format, &camera_bind_group_layout,
        )?;

        // === Gaussian Splatting (WebGL2非対応のためWASMではスキップ) ===
        #[cfg(not(target_arch = "wasm32"))]
        let (splat_bind_group_layout, splat_pipeline) = {
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Splat Bind Group Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let pipe = pipeline::create_splat_pipeline(
                &device, surface_format, &camera_bind_group_layout, &layout,
            )?;
            (Some(layout), Some(pipe))
        };
        #[cfg(target_arch = "wasm32")]
        let (splat_bind_group_layout, splat_pipeline): (Option<wgpu::BindGroupLayout>, Option<wgpu::RenderPipeline>) = (None, None);

        // === Buffers ===
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Instance Buffer"),
            size: std::mem::size_of::<InstanceData>() as u64 * 1000,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let lines = LineSet::new(&device, "Line Vertex Buffer", 10000);
        let preview_lines = LineSet::new(&device, "Preview Line Vertex Buffer", 1024);

        let point_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Point Vertex Buffer"),
            size: std::mem::size_of::<LineVertex>() as u64 * 10000,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // === Screen-Space Refraction ===
        // scene_copy は HDR(Rgba16Float)と同 format/同 size。usage=TEXTURE_BINDING|COPY_DST。
        let scene_color_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Scene Color Bind Group Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let scene_copy_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Scene Copy Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let (scene_copy_texture, scene_copy_view) =
            Self::create_scene_copy_texture_impl(&device, width, height);
        let scene_color_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Scene Color Bind Group"),
            layout: &scene_color_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&scene_copy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&scene_copy_sampler),
                },
            ],
        });
        let refraction_pipeline = pipeline::create_refraction_pipeline(
            &device, surface_format,
            &camera_bind_group_layout, &light_bind_group_layout,
            &scene_color_bind_group_layout, 1,
        )?;

        let multi_draw = device.features().contains(MULTI_DRAW_FEATURES);
        let main_indirect = IndirectArgs::new("Main Indirect Args");
        let shadow_indirect = IndirectArgs::new("Shadow Indirect Args");
        Ok(Self {
            device,
            queue,
            surface_format,
            width,
            height,
            base_width: width,
            base_height: height,
            render_scale: 1.0,
            depth_texture,
            depth_view,
            camera_buffer,
            skin_params: [0.0, 1.0, 1.0, 1.0],
            fx_params: [0.6, 4.0, 1.0, 0.0],
            fx_params2: [0.4, 0.0, 0.0, 0.0],
            melt: [0.0, 0.0, 0.0, 0.0],
            fog_params: [0.0, 0.0, 0.0, 0.0], // 既定OFF
            fog_color: [0.0, 0.0, 0.0, 0.0],
            camera_bind_group,
            camera_bind_group_layout,
            light_uniform_buffer,
            light_bind_group,
            light_bind_group_layout,
            environment_texture,
            environment_ready: false,
            texture_manager,
            main_pipeline,
            transparent_pipeline,
            depth_prepass_pipeline,
            line_pipeline,
            wide_line_pipeline,
            depth_tested_line_pipelines,
            lines_depth_tested: false,
            default_line_chunks: None,
            point_pipeline,
            instance_buffer,
            lines,
            preview_lines,
            line_chunks: std::collections::HashMap::new(),
            point_vertex_buffer,
            point_vertex_count: 0,
            meshes: HashMap::new(),
            mesh_arena: mesh_arena::MeshArena::new(),
            multi_draw,
            // デバイスからは下位互換の機能 (downlevel) が引けないので、web は安全側 (WebGL2 でも描ける) に倒す。
            // WebGPU だと分かっている呼び出し側は `set_base_vertex(true)` で戻せる
            base_vertex: !cfg!(target_arch = "wasm32"),
            main_indirect,
            shadow_indirect,
            clear_color: wgpu::Color { r: 0.1, g: 0.1, b: 0.15, a: 1.0 },
            skip_clear: false,
            clip_min: [0.0; 4],
            clip_max: [0.0; 4],
            shadow_enabled: false,
            shadow_map,
            shadow_map_view,
            shadow_vp_buffer,
            shadow_cascade_vp_buffer,
            shadow_pipeline: None,
            shadow_pass_bind_group: None,
            shadow_cascade_count: 0,
            shadow_cascade_vps: [identity_vp; crate::shadow::SHADOW_CASCADES],
            cull_visible: std::sync::atomic::AtomicUsize::new(0),
            cull_total: std::sync::atomic::AtomicUsize::new(0),
            light_view_proj: identity_vp,
            shadow_exclude: std::collections::HashSet::new(),
            shadow_inputs_generation: 0,
            shadow_drawn_key: std::sync::atomic::AtomicU64::new(0),
            sky: None,
            point_shadow_atlas: None,
            point_shadow_atlas_view: None,
            point_shadow_casters: Vec::new(),
            splat_pipeline,
            splat_bind_group_layout,
            splat_clouds: HashMap::new(),
            quality_settings: QualitySettings::default(),
            msaa_texture: None,
            msaa_view: None,
            post_process: None,
            scene_copy_texture,
            scene_copy_view,
            scene_copy_sampler,
            scene_color_bind_group_layout,
            scene_color_bind_group,
            refraction_pipeline,
        })
    }

    /// 屈折用 scene_copy テクスチャ生成（HDR と同 format/size、TEXTURE_BINDING|COPY_DST）。
    fn create_scene_copy_texture_impl(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Scene Copy (Refraction)"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    /// scene_copy テクスチャと bind group を再構築（解像度変更時）。
    fn rebuild_scene_copy(&mut self, width: u32, height: u32) {
        let (t, v) = Self::create_scene_copy_texture_impl(&self.device, width, height);
        self.scene_copy_texture = t;
        self.scene_copy_view = v;
        self.scene_color_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Scene Color Bind Group"),
            layout: &self.scene_color_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.scene_copy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.scene_copy_sampler),
                },
            ],
        });
    }

    // ── メッシュ管理 ──

    /// メッシュを追加。同じ id があれば置き換え（テクスチャは渡した物になり、塗布は外れる。カリングの設定は残る）。
    /// 空のメッシュは、登録済みの id なら前の形を隠し、そうでなければ何もしない
    pub fn add_mesh(&mut self, id: &str, mesh: &RenderMesh, texture_id: Option<String>) {
        if mesh.is_empty() {
            self.hide_mesh(id);
        } else {
            self.place_mesh(id, mesh, &mesh.gpu_vertices());
        }
        if let Some(m) = self.meshes.get_mut(id) {
            m.texture_id = texture_id;
            m.paint_texture_id = None;
        }
    }

    /// 新しい範囲を取ってメッシュを書く。同じ id の前の範囲は空きに戻し、設定（テクスチャ・塗布・カリング）は引き継ぐ
    fn place_mesh(&mut self, id: &str, mesh: &RenderMesh, vertices: &[GpuVertex]) {
        let old = self.meshes.remove(id);
        if let Some(old) = &old {
            self.mesh_arena.free(&old.slot);
        }
        let slot = self.mesh_arena.alloc(&self.device, vertices.len() as u32, mesh.indices.len() as u32);
        self.mesh_arena.write(&self.queue, &slot, vertices, &mesh.indices);
        let page = self.mesh_arena.page(slot.page);
        let (vertex_page, index_page) = (page.vertex_buffer.clone(), page.index_buffer.clone());
        self.shadow_inputs_generation += 1;
        self.meshes.insert(id.to_string(), MeshInstance {
            slot,
            vertex_page,
            index_page,
            vertex_count: vertices.len() as u32,
            index_count: mesh.indices.len() as u32,
            texture_id: old.as_ref().and_then(|m| m.texture_id.clone()),
            paint_texture_id: old.as_ref().and_then(|m| m.paint_texture_id.clone()),
            aabb: mesh_aabb(mesh),
            cull: old.as_ref().is_none_or(|m| m.cull),
        });
    }

    /// 登録済みの形を隠す。範囲と設定は残すので、形を渡し直せば戻る（描く側は [`Self::drawable`] で飛ばす）。
    /// もう隠れているなら何もしない（空の形を毎フレーム渡されても、影を描き直さない）
    fn hide_mesh(&mut self, id: &str) {
        if let Some(m) = self.meshes.get_mut(id).filter(|m| m.index_count > 0) {
            m.index_count = 0;
            self.shadow_inputs_generation += 1;
        }
    }

    /// 描く形。登録していない id と、隠してある形は `None`
    fn drawable(&self, id: &str) -> Option<&MeshInstance> {
        self.meshes.get(id).filter(|m| m.index_count > 0)
    }

    /// 視錐台カリングの対象から外す（compute で頂点を書き換えるメッシュ用）。
    /// 頂点更新をまたいでも保持される。
    pub fn set_mesh_cull(&mut self, id: &str, cull: bool) {
        self.shadow_inputs_generation += 1;
        if let Some(m) = self.meshes.get_mut(id) {
            m.cull = cull;
        }
    }

    /// 一括描画（`multi_draw_indexed_indirect`）を使うか。デバイスに [`MULTI_DRAW_FEATURES`] が無ければ常に使わない。
    /// 既定は使える限り使う（描画の結果は 1 メッシュ 1 命令と同じ。比べる試験で切り替える）
    pub fn set_multi_draw(&mut self, on: bool) {
        self.multi_draw = on && self.device.features().contains(MULTI_DRAW_FEATURES);
    }

    /// `draw_indexed` の `base_vertex` を使うか。アダプタの
    /// `get_downlevel_capabilities().flags.contains(DownlevelFlags::BASE_VERTEX)` を渡す
    /// (web の既定は false = WebGL2 でも描ける、native の既定は true)
    pub fn set_base_vertex(&mut self, supported: bool) {
        self.base_vertex = supported;
    }

    /// 一括描画を使っているか
    pub fn multi_draw(&self) -> bool {
        self.multi_draw
    }

    /// メッシュが登録済みか確認
    pub fn has_mesh(&self, id: &str) -> bool {
        self.meshes.contains_key(id)
    }

    /// メッシュインスタンスを取得（GPUバッファへの参照）
    pub fn get_mesh(&self, id: &str) -> Option<&MeshInstance> {
        self.meshes.get(id)
    }

    /// `render_to_view` の Clear 色をアルファ付きで設定する。アルファ 0 の透明
    /// クリアにすると、オフスクリーンに描いたジオメトリだけを後段で合成できる
    /// （ホスト UI の背景レイヤーとして埋め込む用途）。既存の `set_clear_color`
    /// は a=1.0 固定なので、透明にしたい場合はこちらを使う。
    pub fn set_clear_rgba(&mut self, color: wgpu::Color) {
        self.clear_color = color;
    }

    /// メッシュのテクスチャIDを設定/変更
    pub fn set_mesh_texture(&mut self, mesh_id: &str, texture_id: Option<String>) {
        if let Some(instance) = self.meshes.get_mut(mesh_id) {
            instance.texture_id = texture_id;
        }
    }

    /// メッシュの体表塗布マップを設定/変更。色テクスチャ(色+被覆)と法線テクスチャ(塗布時法線)を
    /// group 3 用の1バインドグループに束ねて color_id をキーに登録し、インスタンスへ割当てる。
    /// color_id が None なら透明（塗布なし）へ戻す。両テクスチャは事前に register 済みであること。
    pub fn set_mesh_paint(
        &mut self,
        mesh_id: &str,
        color_id: Option<String>,
        normal_id: Option<String>,
    ) {
        if let (Some(cid), Some(nid)) = (color_id.as_deref(), normal_id.as_deref()) {
            self.texture_manager.build_paint_bind_group(&self.device, cid, cid, nid);
        }
        if let Some(instance) = self.meshes.get_mut(mesh_id) {
            instance.paint_texture_id = color_id;
        }
    }

    /// 既存テクスチャの中身を差し替える（塗布マップの毎フレーム更新用。バインドグループは保持）。
    pub fn update_texture_rgba(&self, id: &str, width: u32, height: u32, rgba: &[u8]) {
        self.texture_manager.update_rgba(&self.queue, id, width, height, rgba);
    }

    /// メッシュの頂点データを更新。空のメッシュを渡すと前の形を隠す（形を渡し直せば戻る）
    pub fn update_mesh_vertices(&mut self, id: &str, mesh: &RenderMesh) {
        self.update_mesh_vertices_colored(id, mesh, None);
    }

    /// 頂点カラー付きでメッシュ頂点を更新（足りない分は白）。テクスチャ・塗布・カリングの設定は、形が大きくなっても残る
    pub fn update_mesh_vertices_colored(
        &mut self,
        id: &str,
        mesh: &RenderMesh,
        vertex_colors: Option<&[[f32; 4]]>,
    ) {
        if mesh.is_empty() {
            self.hide_mesh(id);
            return;
        }
        let mut gpu_vertices = mesh.gpu_vertices();
        for (v, color) in gpu_vertices.iter_mut().zip(vertex_colors.unwrap_or_default()) {
            v.vertex_color = *color;
        }
        // 取ってある範囲に頂点・インデックスとも収まるなら書き直すだけ（GPU 確保を避ける）。
        // 重要: 縮小時はインデックスと index_count も更新しないと、旧トポロジで古い頂点を
        // 描き続けてメッシュが消えない（潰しメッシュで隠せない）。
        let reuse = self
            .meshes
            .get(id)
            .is_some_and(|e| e.slot.fits(gpu_vertices.len() as u32, mesh.indices.len() as u32));
        if reuse {
            self.shadow_inputs_generation += 1;
            let slot = self.meshes[id].slot;
            self.mesh_arena.write(&self.queue, &slot, &gpu_vertices, &mesh.indices);
            let e = self.meshes.get_mut(id).unwrap();
            e.vertex_count = gpu_vertices.len() as u32;
            e.index_count = mesh.indices.len() as u32;
            e.aabb = mesh_aabb(mesh); // 形が変わったら境界箱も追随（古いままだと消える）
            return;
        }
        self.place_mesh(id, mesh, &gpu_vertices);
    }

    /// メッシュを削除
    pub fn remove_mesh(&mut self, id: &str) {
        self.shadow_inputs_generation += 1;
        if let Some(old) = self.meshes.remove(id) {
            self.mesh_arena.free(&old.slot);
        }
    }

    /// 全メッシュをクリア
    pub fn clear_meshes(&mut self) {
        self.shadow_inputs_generation += 1;
        self.meshes.clear();
        self.mesh_arena.clear();
    }

    // ── カメラ ──

    /// カメラユニフォームを更新
    pub fn update_camera(&self, camera: &Camera) {
        // スクリーンスペース屈折/HDRモードのフラグ。z>=0.5 = ポストプロセス有効(HDRテクスチャへ描画)。
        // このとき各シェーダは tonemap/gamma を行わず線形のまま出力し、合成シェーダが一括で
        // tonemap+gamma する（二重処理＝ピンクのwashoutを防ぐ）。屈折のシーンカラーtexも有効。
        let hdr_flag = if self.post_process.is_some() { 1.0 } else { 0.0 };
        let uniform = self.camera_uniform(
            camera,
            (self.clip_min, self.clip_max),
            [self.width as f32, self.height as f32, hdr_flag, 0.0],
        );
        self.queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&uniform));
    }

    /// カメラ uniform を組み立てる。`resolution` = [幅, 高さ, HDR(≥0.5), 影なし(≥0.5)]。
    /// 肌・FX・溶解・フォグは Renderer の設定をそのまま使う（ビューが違っても同じ）。
    fn camera_uniform(&self, camera: &Camera, clip: ([f32; 4], [f32; 4]), resolution: [f32; 4]) -> CameraUniform {
        let mut uniform = CameraUniform::from_camera(camera);
        uniform.clip_min = clip.0;
        uniform.clip_max = clip.1;
        uniform.resolution = resolution;
        uniform.skin_params = self.skin_params;
        uniform.fx_params = self.fx_params;
        uniform.fx_params2 = self.fx_params2;
        uniform.fx_params2[3] = f32::from(self.quality_settings.ibl);
        uniform.melt = self.melt;
        uniform.fog_params = self.fog_params;
        uniform.fog_color = self.fog_color;
        uniform
    }

    /// 距離フォグ（大気遠近）をセット。
    /// `params` = [密度(1/距離単位・0でOFF), 効き始める距離, 太陽方向の前方散乱強度, 最大濃度(0..1)]、
    /// `color` = フォグ色（リニア）。屋外なら空の地平線色に合わせると遠景が空へ溶ける。
    /// 距離の単位は呼び元の世界座標系そのまま（ticsim は mm）。
    pub fn set_fog(&mut self, params: [f32; 4], color: [f32; 3]) {
        self.fog_params = params;
        self.fog_color = [color[0], color[1], color[2], 0.0];
    }

    /// 溶解の焼き点をセット [world 座標 point, 熱(0..1)]。次の update_camera で反映。
    /// pbr がこの点の近傍かつ heat>0 の時だけ溶け縁を焦がして光らせる（古い穴は光らない）。
    pub fn set_melt(&mut self, point: [f32; 3], heat: f32) {
        self.melt = [point[0], point[1], point[2], heat];
    }

    /// 肌パラメータをセット [全身濡れ(0..1), 濡れ新A/B(0/1), SSS倍率, SSS新A/B(0/1)]。
    /// 次の update_camera で camera uniform に反映される。
    pub fn set_skin_params(&mut self, p: [f32; 4]) {
        self.skin_params = p;
    }

    /// レンダリングFXをセット [髪異方性強度, 瞳角膜艶倍率, カラーグレード強度, 予備]。
    /// 次の update_camera で camera uniform に反映される（pbr=髪/瞳, composite=グレード）。
    pub fn set_fx_params(&mut self, p: [f32; 4]) {
        self.fx_params = p;
    }

    /// レンダリングFX2をセット [リムライト強度, DoF量, 濡れデバッグ, 使わない（品質設定の `ibl` が入る）]。
    /// 次の update_camera で camera uniform に反映される（pbr=リム, composite=DoF）。
    pub fn set_fx_params2(&mut self, p: [f32; 4]) {
        self.fx_params2 = p;
    }

    /// クリップボックスを設定
    pub fn set_clip_box(&mut self, min: [f32; 3], max: [f32; 3]) {
        self.clip_min = [min[0], min[1], min[2], 1.0];
        self.clip_max = [max[0], max[1], max[2], 0.0];
    }

    /// クリップボックスを解除
    pub fn clear_clip_box(&mut self) {
        self.clip_min = [0.0; 4];
        self.clip_max = [0.0; 4];
    }

    // ── ライト ──

    /// ライトを更新（Uniform版、最大8ライト）
    pub fn update_lights(&mut self, ambient_color: [f32; 3], lights: &[Light], _dark_room: bool) {
        let uniform = LightUniform::from_lights(ambient_color, lights);
        self.queue.write_buffer(&self.light_uniform_buffer, 0, bytemuck::bytes_of(&uniform));
    }

    /// 金属や艶のある物に映り込む、周りの景色を入れ替える。品質設定の `ibl` が ON の間だけ効く。
    /// 明るさは `update_lights` の環境光に比例する（景色の側は、全方向の平均を 1 に揃えてある）。
    pub fn set_environment(&mut self, environment: &Environment) {
        environment.write(&self.queue, &self.environment_texture);
        self.environment_ready = true;
    }

    // ── シャドウマップ（方向光 light[0]）──
    // リソース（深度tex/比較sampler/ライトVP）は Renderer::new で常設し group1 に同居させている。
    // ここで切るのは「深度パスを走らせるか」だけ＝影ON/OFFでパイプラインを組み替えない
    // （旧実装は影ONで材質表現の劣る別シェーダへ切り替わり、塗布/濡れ/SSSが落ちていた）。

    /// シャドウ深度パスを有効化（初回に深度パス用パイプラインを作る）。
    pub fn setup_shadow_map(&mut self) -> Result<(), RendererError> {
        if self.shadow_pipeline.is_none() {
            let bgl = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Shadow Pass Bind Group Layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        // カスケードごとに 256B 刻みで VP を切り替える。
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(64),
                    },
                    count: None,
                }],
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Shadow Pass Bind Group"),
                layout: &bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.shadow_cascade_vp_buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(64),
                    }),
                }],
            });
            self.shadow_pipeline = Some(crate::create_shadow_pipeline(&self.device, &bgl)?);
            self.shadow_pass_bind_group = Some(bg);
        }
        self.shadow_enabled = true;
        self.shadow_drawn_key.store(0, std::sync::atomic::Ordering::Relaxed);
        info!("Shadow map enabled ({}x{})", SHADOW_MAP_SIZE, SHADOW_MAP_SIZE);
        Ok(())
    }

    /// シャドウ深度パスを止める。本描画も影を読まなくなる（古い深度が焼き付いたままにならない）。
    pub fn disable_shadow_map(&mut self) {
        self.shadow_enabled = false;
        self.shadow_drawn_key.store(0, std::sync::atomic::Ordering::Relaxed);
        self.clear_shadow_cascades();
    }

    /// 影なし（カスケード 0 枚）にする
    fn clear_shadow_cascades(&mut self) {
        self.update_shadow_cascades(&[], [0.0; 4], [0.0; 4]);
    }

    /// シャドウ深度パスが動いているか
    pub fn is_shadow_enabled(&self) -> bool {
        self.shadow_enabled
    }

    /// シャドウ深度パスから外すメッシュIDを設定（空ドーム等の「カメラを包む巨大メッシュ」用）。
    /// 呼ばなければ全メッシュが影を落とす。
    pub fn set_shadow_exclude<I, S>(&mut self, ids: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.shadow_exclude = ids.into_iter().map(Into::into).collect();
        self.shadow_inputs_generation += 1;
    }

    // ── 空＋体積雲の背景 ──

    /// 空の背景パスを有効化（既に有効なら何もしない）。屋外シーン用。
    pub fn enable_sky(&mut self) {
        if self.sky.is_none() {
            info!(
                "sky: fmt={:?} samples={} pp={} size={}x{}",
                self.scene_render_format(),
                self.scene_sample_count(),
                self.post_process.is_some(),
                self.width,
                self.height
            );
            self.sky = Some(crate::sky::SkyPass::new(
                &self.device,
                self.scene_render_format(),
                self.width,
                self.height,
            ));
        }
    }

    /// 空の背景パスを外す（屋内はクリア色に戻る）。
    pub fn disable_sky(&mut self) {
        self.sky = None;
    }

    pub fn is_sky_enabled(&self) -> bool {
        self.sky.is_some()
    }

    /// 空のパラメータを更新（カメラ/太陽/時刻）。毎フレーム呼ぶ。無効時は何もしない。
    pub fn update_sky(&mut self, u: &crate::sky::SkyUniform) {
        let (w, h) = (self.width, self.height);
        if let Some(s) = self.sky.as_mut() {
            s.resize(&self.device, w, h);
            s.update(&self.queue, u);
        }
    }

    /// 方向光のライトVP行列を更新（深度パスの投影＝本描画のサンプル座標の両方に効く）。
    /// 単位行列は「影なし」の印＝屋内プリセットの既定。
    pub fn update_shadow_matrix(&mut self, light_view_proj: [[f32; 4]; 4]) {
        // そのまま使うと世界座標 -1..1 が影の範囲になり、1 単位ほどの小さい場面に影が落ちる
        if light_view_proj == glam::Mat4::IDENTITY.to_cols_array_2d() {
            self.clear_shadow_cascades();
            return;
        }
        // 単一VP＝カスケード1枚（遠端は実質無限）。従来の呼び元をそのまま生かす。
        self.update_shadow_cascades(&[light_view_proj], [f32::MAX; 4], [0.0015; 4]);
    }

    /// カスケードシャドウを更新する。`vps` は手前のカスケードから順（最大 SHADOW_CASCADES）、
    /// `splits[i]` = カスケード i がカバーするカメラからの遠端距離、`biases[i]` = そのカスケードの
    /// 深度バイアス（箱が大きいほど1テクセルの実距離が伸びるので大きくする）。
    ///
    /// 空スライスを渡すと影なし（＝深度パスも本描画のサンプルも無効）に戻る。
    pub fn update_shadow_cascades(
        &mut self,
        vps: &[[[f32; 4]; 4]],
        splits: [f32; 4],
        biases: [f32; 4],
    ) {
        let n = vps.len().min(crate::shadow::SHADOW_CASCADES);
        let mut u = crate::shadow::ShadowUniform::disabled();
        for (i, vp) in vps.iter().take(n).enumerate() {
            u.view_proj[i] = *vp;
            // 深度パスはカスケードごとに dynamic offset で引く。
            self.queue.write_buffer(
                &self.shadow_cascade_vp_buffer,
                i as u64 * SHADOW_VP_SLOT,
                bytemuck::bytes_of(vp),
            );
        }
        u.splits = splits;
        u.biases = biases;
        u.params[0] = n as f32;
        self.shadow_cascade_count = n;
        self.shadow_cascade_vps = u.view_proj;
        self.light_view_proj = vps.first().copied().unwrap_or(u.view_proj[0]);
        self.queue.write_buffer(&self.shadow_vp_buffer, 0, bytemuck::bytes_of(&u));
    }

    /// ポイントライトシャドウアトラスを初期化
    pub fn setup_point_shadow_atlas(&mut self) {
        if self.point_shadow_atlas.is_some() {
            return;
        }

        let atlas = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Point Shadow Atlas"),
            size: wgpu::Extent3d {
                width: POINT_SHADOW_ATLAS_SIZE,
                height: POINT_SHADOW_ATLAS_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let atlas_view = atlas.create_view(&wgpu::TextureViewDescriptor::default());

        self.point_shadow_atlas = Some(atlas);
        self.point_shadow_atlas_view = Some(atlas_view);
    }

    /// ポイントライトシャドウアトラスを無効化
    pub fn disable_point_shadow_atlas(&mut self) {
        self.point_shadow_atlas = None;
        self.point_shadow_atlas_view = None;
        self.point_shadow_casters.clear();
    }

    /// ポイントライトシャドウキャスターを更新
    pub fn update_point_shadow_casters(&mut self, lights: &[Light], camera_pos: [f32; 3]) {
        self.point_shadow_casters.clear();

        let mut scored: Vec<(usize, f32)> = lights.iter().enumerate()
            .filter(|(_, l)| l.kind == LightKind::Point)
            .map(|(i, l)| {
                let dx = l.direction_or_position[0] - camera_pos[0];
                let dy = l.direction_or_position[1] - camera_pos[1];
                let dz = l.direction_or_position[2] - camera_pos[2];
                let dist_sq = dx * dx + dy * dy + dz * dz;
                let score = l.intensity / (1.0 + dist_sq * 0.000001);
                (i, score)
            })
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let tile = POINT_SHADOW_TILE_SIZE;
        for (slot, &(light_idx, _)) in scored.iter().take(MAX_POINT_SHADOW_CASTERS).enumerate() {
            let light = &lights[light_idx];
            let pos = light.direction_or_position;
            let near: f32 = 10.0;
            let far: f32 = if light.range > 0.0 { light.range } else { 20000.0 };
            let view_projs = Self::compute_cube_view_projs(pos, near, far);

            self.point_shadow_casters.push(PointShadowCaster {
                position: pos,
                view_projs,
                atlas_offset: [0, slot as u32 * tile],
                tile_size: tile,
            });
        }
    }

    // ── 線分 / ポイント ──

    /// 線分の頂点データを更新
    pub fn update_lines(&mut self, vertices: &[LineVertex]) {
        self.lines.upload(&self.device, &self.queue, vertices);
    }

    /// プレビュー線（作図中のラバーバンド等）の頂点データを更新。静的線とは独立に
    /// 更新できるため、プレビュー中も静的線バッファを再アップロードしない。
    pub fn update_preview_lines(&mut self, vertices: &[LineVertex]) {
        self.preview_lines.upload(&self.device, &self.queue, vertices);
    }

    /// 静的線チャンク `chunk_id` の頂点を更新する。空スライスはそのチャンクを削除する。
    /// バッファはチャンクごとに保持し、必要に応じて確保・拡張する。
    pub fn update_line_chunk(&mut self, chunk_id: u32, vertices: &[LineVertex]) {
        if vertices.is_empty() {
            self.line_chunks.remove(&chunk_id);
            return;
        }
        let device = &self.device;
        self.line_chunks
            .entry(chunk_id)
            .or_insert_with(|| LineSet::new(device, "Line Chunk Buffer", 256))
            .upload(&self.device, &self.queue, vertices);
    }

    /// 静的線（`update_lines` と線チャンク）を深さ判定ありで描くか。既定 false＝従来どおり
    /// 常に手前。true にすると手前の不透明メッシュに隠れる（3D ビューで壁の向こうの床記号を
    /// 隠す用途）。面と同一平面の線が欠けないよう、視線に沿ってわずかに手前へ寄せて描く。
    /// プレビュー線（`update_preview_lines`）には効かず、常に手前。
    pub fn set_lines_depth_tested(&mut self, on: bool) {
        self.lines_depth_tested = on;
    }

    /// 静的線を深さ判定ありで描いているか
    pub fn lines_depth_tested(&self) -> bool {
        self.lines_depth_tested
    }

    /// 既定のビュー（`render_to_view`・`render_offscreen*`）が描く線チャンクを id の範囲で絞る。
    /// None = 全部（既定・従来どおり）。追加のビュー（[`RenderView`]）だけが使う線の組
    /// （例: 3D の画面と並べて出す平面図の線）を、範囲の外の id に置いて既定のビューから隠す用途。
    /// `update_lines` の線とプレビュー線には効かない。
    pub fn set_default_line_chunks(&mut self, range: Option<std::ops::Range<u32>>) {
        self.default_line_chunks = range;
    }

    /// 静的線チャンクを削除する。
    pub fn remove_line_chunk(&mut self, chunk_id: u32) {
        self.line_chunks.remove(&chunk_id);
    }

    /// 全静的線チャンクを削除する。
    pub fn clear_line_chunks(&mut self) {
        self.line_chunks.clear();
    }

    /// ポイントの頂点データを更新
    pub fn update_points(&mut self, vertices: &[LineVertex]) {
        self.point_vertex_count = vertices.len() as u32;
        Self::update_vertex_buffer(
            &self.device, &self.queue, &mut self.point_vertex_buffer,
            "Point Vertex Buffer", vertices,
        );
    }

    fn update_vertex_buffer(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffer: &mut wgpu::Buffer,
        label: &str,
        vertices: &[LineVertex],
    ) {
        if vertices.is_empty() {
            return;
        }
        let required_size = std::mem::size_of_val(vertices) as u64;
        if required_size > buffer.size() {
            *buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: required_size,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(vertices));
    }

    // ── Gaussian Splatting ──

    /// Gaussian Splat CloudをGPUにアップロード
    pub fn upload_splat_cloud(&mut self, id: &str, cloud: &GaussianCloud) {
        let data = SplatCloudData::from_cloud(cloud);
        if data.count == 0 {
            return;
        }

        let splat_bind_group_layout = match &self.splat_bind_group_layout {
            Some(layout) => layout,
            None => return,
        };

        let splat_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("Splat Buffer {}", id)),
            contents: bytemuck::cast_slice(&data.splats),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let index_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("Splat Index Buffer {}", id)),
            contents: bytemuck::cast_slice(&data.sorted_indices),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("Splat Bind Group {}", id)),
            layout: splat_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: splat_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: index_buffer.as_entire_binding(),
                },
            ],
        });

        self.splat_clouds.insert(id.to_string(), SplatInstance {
            splat_buffer,
            index_buffer,
            bind_group,
            data,
        });
    }

    /// Splat Cloudの深度ソートを更新
    pub fn update_splat_sort(&mut self, id: &str, camera: &Camera) {
        let cam_pos = &camera.position;
        let cam_pos_arr = [cam_pos.x as f32, cam_pos.y as f32, cam_pos.z as f32];

        if let Some(instance) = self.splat_clouds.get_mut(id) {
            instance.data.sort_by_depth(cam_pos_arr);
            self.queue.write_buffer(
                &instance.index_buffer,
                0,
                bytemuck::cast_slice(&instance.data.sorted_indices),
            );
        }
    }

    /// Splat Cloudを削除
    pub fn remove_splat_cloud(&mut self, id: &str) {
        self.splat_clouds.remove(id);
    }

    // ── 描画 ──

    /// 外部encoder/viewに3Dシーンを描画
    ///
    /// instances は `[0..opaque_count)` が不透明、`[opaque_count..)` が半透明。
    /// シャドウパスは内部で別エンコーダを作成しsubmitする。
    pub fn render_to_view(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        camera: &Camera,
        instances: &[(String, InstanceData)],
        opaque_count: usize,
    ) {
        self.update_camera(camera);

        // インスタンスデータ書き込み
        let instance_size = std::mem::size_of::<InstanceData>() as u64;
        self.upload_instances(instances);
        // 一括描画の一覧は描画 1 つに 1 件（インスタンスの数を超えない）。影は 4 カスケードぶん
        if self.multi_draw {
            let n = instances.len() as u64;
            self.main_indirect.ensure(&self.device, n);
            self.shadow_indirect.ensure(&self.device, n * crate::shadow::SHADOW_CASCADES as u64);
        }

        // シャドウパス（有効時のみ、別エンコーダでsubmit）
        if self.shadow_enabled {
            self.render_shadow_pass(instances);
        }

        // 視錐台カリング: カメラに映らないインスタンスは draw ごと省く。
        // 校舎のように数百メッシュを置くと、全部を毎フレーム投げるだけで律速するので必須。
        let vis = self.visibility(instances, glam::Mat4::from_cols_array_2d(&crate::camera::dmat4_to_f32(
            camera.view_projection_matrix(),
        )));

        // ポストプロセス有効時は HDR テクスチャに描画
        let has_pp = self.post_process.is_some();
        let scene_target = if has_pp {
            self.post_process.as_ref().unwrap().scene_color_view()
        } else {
            color_view
        };

        // MSAA対応（ポストプロセス時は MSAA 無効 — HDR テクスチャは sample_count=1）
        let (render_view, resolve) = if !has_pp {
            if let Some(ref msaa_view) = self.msaa_view {
                (msaa_view as &wgpu::TextureView, Some(scene_target))
            } else {
                (scene_target, None)
            }
        } else {
            (scene_target, None)
        };

        // render_scale<1.0 かつ has_pp のときは内部 scaled 深度(self.depth_view)へ描く（色=scaled HDR と
        // サイズ一致＋SSAOのGBuffer深度と一致）。それ以外は従来どおり外部 depth_view（全解像度）。
        if std::env::var("KASANE_DEBUG").is_ok() {
            eprintln!("  [pass] has_pp={has_pp} render_scale={} samples={}", self.render_scale, self.scene_sample_count());
        }
        let scene_depth: &wgpu::TextureView = if has_pp && self.render_scale < 1.0 {
            &self.depth_view
        } else {
            depth_view
        };

        // 空(背景)パスを先に描く＝色は既に埋まっているのでメインパスは色を消さない（深度は消す）。
        // MSAA 経路では sky のパイプラインとサンプル数が食い違うので出さない（ticsim は PP 経路＝1)。
        let sky_drawn = if self.scene_sample_count() == 1 {
            if let Some(sky) = self.sky.as_ref() {
                sky.render(encoder, render_view);
                true
            } else {
                false
            }
        } else {
            false
        };
        let color_load = if self.skip_clear || sky_drawn {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(self.clear_color)
        };
        let depth_load = if self.skip_clear {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(1.0)
        };
        let b = self.default_binding();

        if has_pp {
            // === スクリーンスペース屈折 2パス描画 ===
            // パスA: 不透明 + splat/point/line を HDR に描く（半透明は描かない）。
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Main Render Pass (Opaque)"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: render_view,
                        resolve_target: resolve,
                        depth_slice: None,
                        ops: wgpu::Operations { load: color_load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: scene_depth,
                        depth_ops: Some(wgpu::Operations { load: depth_load, store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

                self.draw_opaque_meshes(&mut pass, &b, instances, opaque_count, &vis);
                self.draw_splats_points_lines(&mut pass, &b);
            }

            // HDR シーンカラー → scene_copy へコピー（屈折で背景としてサンプルする）。
            {
                let src = self.post_process.as_ref().unwrap();
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &src.scene_color_texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.scene_copy_texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
                );
            }

            // 深度プリパス: 透過(see-through)メッシュの深度を先に書き、後ろの髪等を遮蔽する
            // （半透明色パスは深度を書かないのでオーラが出る→ここで先書きして防ぐ）。色は描かない。
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Depth Prepass (see-through)"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: scene_depth,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                self.draw_depth_prepass(&mut pass, &b, instances, opaque_count, instance_size);
            }

            // パスB: 半透明（屈折ON）。HDR/深度は Load（clearしない）。
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Main Render Pass (Transparent/Refraction)"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: render_view,
                        resolve_target: resolve,
                        depth_slice: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: scene_depth,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                self.draw_transparent_meshes(&mut pass, &b, instances, opaque_count, instance_size, true);
            }
        } else {
            // === 従来の単一パス描画（屈折なし、MSAA直描き可） ===
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Main Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: render_view,
                    resolve_target: resolve,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: color_load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: depth_load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            self.draw_meshes(&mut render_pass, &b, instances, opaque_count, instance_size, &vis);
            self.draw_splats_points_lines(&mut render_pass, &b);
        }

        // ポストプロセス
        if let Some(pp) = &self.post_process {
            pp.execute(encoder, &self.camera_bind_group, &self.device, color_view);
        }
    }

    /// オフスクリーンレンダリング — RGBA バイト列を返す
    pub fn render_offscreen(
        &mut self,
        camera: &Camera,
        instances: &[(String, InstanceData)],
        opaque_count: usize,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, RendererError> {
        Ok(self
            .render_offscreen_impl(camera, instances, opaque_count, width, height, false)?
            .0)
    }

    /// 同じ描画から **カラーと深度グレースケール**を返す。
    ///
    /// ★用途: 画像生成側へ渡す ControlNet-depth の制御画像。深度なら遮蔽が正しく入るので、
    /// 腕が胴の手前を通れば腕が描かれ、後ろなら隠れる。関節をカプセルで描いて渡す方式は
    /// 遮蔽を持てず、腕が胴に飲まれて一塊になって破綻した。
    ///
    /// 深度は「近い＝明るい」。ControlNet がその向きで学習されている。
    ///
    /// **MSAA 有効時は使えない。**マルチサンプルの深度テクスチャはバッファへコピーできず、
    /// 深度には色のような resolve も無い。ポストプロセスが有効なら実サンプル数は 1 に
    /// なるのでそのまま通る。
    pub fn render_offscreen_with_depth(
        &mut self,
        camera: &Camera,
        instances: &[(String, InstanceData)],
        opaque_count: usize,
        width: u32,
        height: u32,
    ) -> Result<(Vec<u8>, Vec<u8>), RendererError> {
        let (rgba, linear) = self.render_offscreen_with_linear_depth(
            camera, instances, opaque_count, width, height,
        )?;
        Ok((rgba, depth_to_gray(&linear)))
    }

    /// 同じ描画から**カラーと線形深度**を返す。単位は視点からの距離、背景は `INFINITY`。
    ///
    /// ★グレースケール化を呼び出し側へ渡すため。階調は順位で配るので、床のように面積の
    /// 大きい物が画面に入ると床が階調を持って行き、人物が狭い帯に潰れる。どの画素を基準に
    /// 配るかを決められるのは、何が人物で何が背景かを知っているシーンの組み立て側だけ。
    /// [`depth_to_gray_over`] と組で使う。
    pub fn render_offscreen_with_linear_depth(
        &mut self,
        camera: &Camera,
        instances: &[(String, InstanceData)],
        opaque_count: usize,
        width: u32,
        height: u32,
    ) -> Result<(Vec<u8>, Vec<f32>), RendererError> {
        let (rgba, depth) =
            self.render_offscreen_impl(camera, instances, opaque_count, width, height, true)?;
        match depth {
            Some(d) => Ok((rgba, d)),
            None => Err(RendererError::Rendering(
                "depth readback needs a single-sampled scene; turn MSAA off or enable \
                 post-processing (which already forces 1 sample)".into(),
            )),
        }
    }

    fn render_offscreen_impl(
        &mut self,
        camera: &Camera,
        instances: &[(String, InstanceData)],
        opaque_count: usize,
        width: u32,
        height: u32,
        want_depth: bool,
    ) -> Result<(Vec<u8>, Option<Vec<f32>>), RendererError> {
        // render_scale<1.0 かつポストプロセス有効のとき、シーンの深度は**内部の縮小深度**へ
        // 描かれ、ここで渡す深度テクスチャは一度も書かれない。読み戻すと未初期化のまま
        // ＝全面が同じ値になり、真っ白な深度マップが出る（実際そうなった）。
        // 深度が要る間だけ等倍に戻す。色の見た目は変わらない。
        let saved_scale = self.render_scale;
        if want_depth && self.render_scale < 1.0 {
            self.set_render_scale(1.0);
        }
        let result = self.render_offscreen_inner(camera, instances, opaque_count, width, height, want_depth);
        if want_depth && saved_scale < 1.0 {
            self.set_render_scale(saved_scale);
        }
        result
    }

    fn render_offscreen_inner(
        &mut self,
        camera: &Camera,
        instances: &[(String, InstanceData)],
        opaque_count: usize,
        width: u32,
        height: u32,
        want_depth: bool,
    ) -> Result<(Vec<u8>, Option<Vec<f32>>), RendererError> {
        self.update_camera(camera);

        // シーンパスの実サンプル数（MSAA 有効なら 4 等・ポストプロセス時は 1）。
        // オフスクリーンの深度・MSAA カラーをこれに合わせないと、パイプラインや
        // レンダーパスとサンプル数が食い違って validation エラーで落ちる。
        let samples = self.scene_sample_count();

        let color_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Offscreen Color"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.surface_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Offscreen Depth"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            // MSAA 有効時、render_to_view は色ターゲットに self.msaa_view（実サンプル数）を
            // 使う。深度を 1 固定にすると「Attachments have differing sample counts」で
            // 落ちるため、シーンパスの実サンプル数に合わせる（MSAA 無効時は従来通り 1）。
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: if want_depth && samples == 1 {
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC
            } else {
                wgpu::TextureUsages::RENDER_ATTACHMENT
            },
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // MSAA 有効時、render_to_view は色を self.msaa_view へ描き color_view へ resolve する。
        // だが self.msaa_view はウィンドウ内部サイズで作られているため、オフスクリーン解像度
        // （例: 動画書き出し 1920x1080）が内部サイズと違うと resolve の src/dst サイズ不一致で
        // 落ちる。そこでオフスクリーン解像度・実サンプル数の一時 MSAA カラーへ差し替え、
        // 描画後（submit 後）に元へ戻す。samples==1（MSAA 無効/ポストプロセス）時は不要。
        let saved_msaa_texture = self.msaa_texture.take();
        let saved_msaa_view = self.msaa_view.take();
        if samples > 1 {
            let (mt, mv) = Self::create_msaa_texture_impl(
                &self.device,
                width,
                height,
                self.surface_format,
                samples,
            );
            self.msaa_texture = Some(mt);
            self.msaa_view = Some(mv);
        }

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Offscreen Encoder"),
        });

        self.render_to_view(&mut encoder, &color_view, &depth_view, camera, instances, opaque_count);

        // テクスチャ → バッファ転送
        let bytes_per_pixel = 4u32;
        let unpadded_row = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = unpadded_row.div_ceil(align) * align;
        let buffer_size = (padded_row * height) as u64;

        let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Offscreen Output"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        // 深度は f32 1ch。同じ encoder に載せて submit を 1 回で済ませる。
        let depth_row = (width * 4).div_ceil(align) * align;
        let depth_buffer = (want_depth && samples == 1).then(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Offscreen Depth Output"),
                size: (depth_row * height) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });

        if let Some(db) = &depth_buffer {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &depth_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: db,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(depth_row),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            );
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &output_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );

        self.queue.submit(std::iter::once(encoder.finish()));

        // 一時差し替えた MSAA カラーを元へ戻す（submit 済みなので描画に使ったテクスチャは
        // wgpu 側がコマンド完了まで保持する）。
        self.msaa_texture = saved_msaa_texture;
        self.msaa_view = saved_msaa_view;

        let slice = output_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| RendererError::Rendering(format!("GPU の完了待ちに失敗: {e}")))?;
        rx.recv()
            .map_err(|e| RendererError::Rendering(format!("Buffer map recv error: {e}")))?
            .map_err(|e| RendererError::Rendering(format!("Buffer map error: {e}")))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| RendererError::Rendering(format!("読み戻しの範囲を取れない: {e}")))?;
        let color_format = self.surface_format;
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height {
            let start = (row * padded_row) as usize;
            let end = start + unpadded_row as usize;
            let row_data = &data[start..end];
            let needs_swap = matches!(color_format,
                wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);
            for pixel in row_data.chunks_exact(4) {
                if needs_swap {
                    rgba.push(pixel[2]);
                    rgba.push(pixel[1]);
                    rgba.push(pixel[0]);
                } else {
                    rgba.push(pixel[0]);
                    rgba.push(pixel[1]);
                    rgba.push(pixel[2]);
                }
                rgba.push(pixel[3]);
            }
        }
        drop(data);
        output_buffer.unmap();

        let depth = match depth_buffer {
            None => None,
            Some(db) => Some(Self::read_depth_linear(
                &self.device, &db, width, height, depth_row, camera,
            )?),
        };
        Ok((rgba, depth))
    }

    /// 深度バッファを「近い＝明るい」8bit グレースケールへ。
    ///
    /// 二段階の変換が要る。深度バッファの値は透視除算後で非線形＝手前に精度が偏っており、
    /// そのまま画像にすると被写体が一色に潰れる。まず線形化して視点からの距離へ戻す。
    ///
    /// 次に正規化。near/far で割ると near=0.1 far=1000 のような設定では人体が全域の
    /// 0.1% しか占めず、やはり一色になる。**実際に描かれた範囲の最小/最大で伸ばす**ので、
    /// シーンのスケールを知らなくても体の凹凸が階調いっぱいに広がる。何も描かれなかった
    /// 画素(深度 1.0)は背景として 0＝黒。
    fn read_depth_linear(
        device: &wgpu::Device,
        buffer: &wgpu::Buffer,
        width: u32,
        height: u32,
        padded_row: u32,
        camera: &Camera,
    ) -> Result<Vec<f32>, RendererError> {
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| RendererError::Rendering(format!("GPU の完了待ちに失敗: {e}")))?;
        rx.recv()
            .map_err(|e| RendererError::Rendering(format!("深度の map 受信に失敗: {e}")))?
            .map_err(|e| RendererError::Rendering(format!("深度の map に失敗: {e}")))?;

        let distance = camera.depth_to_distance();
        let data = slice
            .get_mapped_range()
            .map_err(|e| RendererError::Rendering(format!("読み戻しの範囲を取れない: {e}")))?;
        let mut linear = Vec::with_capacity((width * height) as usize);
        for row in 0..height {
            let start = (row * padded_row) as usize;
            for px in data[start..start + (width * 4) as usize].chunks_exact(4) {
                let d = f32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                // wgpu のクリップ空間は 0..1。1.0 は何も描かれなかった画素。
                linear.push(if d >= 1.0 { f32::INFINITY } else { distance(d as f64) as f32 });
            }
        }
        drop(data);
        buffer.unmap();

        if std::env::var("KASANE_DEBUG").is_ok() {
            let raw_min = linear.iter().copied().fold(f32::INFINITY, f32::min);
            let n_inf = linear.iter().filter(|v| !v.is_finite()).count();
            eprintln!("  [depth] {} px, {} at far plane, nearest linear {raw_min}", linear.len(), n_inf);
        }
        Ok(linear)
    }

    // ── 品質設定 ──

    /// 品質設定を変更
    pub fn set_quality(&mut self, settings: QualitySettings) -> Result<(), RendererError> {
        let msaa_changed = self.quality_settings.msaa.count() != settings.msaa.count();
        let post_changed = self.quality_settings.needs_post_process() != settings.needs_post_process()
            || self.quality_settings.ssao != settings.ssao
            || self.quality_settings.bloom != settings.bloom
            || self.quality_settings.edge_bevel != settings.edge_bevel;

        self.quality_settings = settings.clone();

        if settings.ibl && !self.environment_ready {
            self.set_environment(Environment::shared_default());
        }

        // 影の ON/OFF を実際に反映する。従来は settings.shadow を保存するだけで深度パスが一度も
        // 走らず、品質設定の「影」が無効なノブになっていた（＝方向光の影が一枚も落ちない原因）。
        let want_shadow = settings.shadow != crate::ShadowQuality::Off;
        if want_shadow != self.shadow_enabled {
            if want_shadow {
                self.setup_shadow_map()?;
            } else {
                self.disable_shadow_map();
            }
        }

        // ポストプロセス再構築（パイプラインの対象フォーマット判定より先に行う＝scene_render_format が
        // post_process の有無で分岐するため）。
        if post_changed {
            if settings.needs_post_process() {
                self.post_process = Some(PostProcessPipeline::new(
                    &self.device,
                    &self.queue,
                    self.width,
                    self.height,
                    self.surface_format,
                    &self.camera_bind_group_layout,
                    &settings,
                ));
            } else {
                self.post_process = None;
            }
        }

        // MSAA かポストプロセスの切替でシーン描画ターゲット（フォーマット/サンプル数）が変わる。
        // MSAA色テクスチャ・深度テクスチャを実効サンプル数で作り直し、全パイプラインを再構築する。
        // ポストプロセス有効時は HDR(Rgba16Float, 単一サンプル)へ描くので、ここを誤ると
        // 「Render pipeline targets are incompatible with render pass」で落ちる。
        if msaa_changed || post_changed {
            self.rebuild_scene_targets();
            self.rebuild_pipelines()?;
        }

        info!("品質設定変更: {:?}", settings.preset);
        Ok(())
    }

    /// 現在の品質設定
    pub fn quality_settings(&self) -> &QualitySettings {
        &self.quality_settings
    }

    /// ドット絵ポストプロセスの ON/OFF。
    /// ポストプロセス経路が無効（ssao/bloom等が全てoff）の場合は何もせず false を返す。
    pub fn set_pixel_art_enabled(&mut self, on: bool) -> bool {
        if let Some(pp) = &mut self.post_process {
            pp.set_pixel_art_enabled(on);
            true
        } else {
            false
        }
    }

    /// ドット絵パラメータをライブ更新（パイプライン再構築なし）。CPU側 cell 同期のため &mut。
    pub fn set_pixel_art_params(&mut self, params: crate::post_process::PixelArtParams) {
        if let Some(pp) = &mut self.post_process {
            pp.set_pixel_art_params(&self.queue, params);
        }
    }

    /// #1 低解像度2パスの ON/OFF。ポストプロセス経路が無ければ false。
    pub fn set_pixel_art_lowres(&mut self, on: bool) -> bool {
        if let Some(pp) = &mut self.post_process {
            pp.set_pixel_art_lowres(on);
            true
        } else {
            false
        }
    }

    // ── リサイズ ──

    /// サイズ変更時に深度/MSAA/ポストプロセステクスチャを再作成。`width/height` は実サーフェス
    /// （全解像度）。render_scale を掛けた内部サイズで実テクスチャを作る。
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.base_width = width;
        self.base_height = height;
        self.apply_render_scale();
        self.rebuild_targets();
    }

    /// 3D レンダ解像度スケールを設定（0.5..=1.0）。<1.0 で内部を低解像度に描き、最終 FXAA が
    /// 全解像度サーフェスへ拡大（UI は後段で全解像度のまま乗るので鮮明）。1.0 は従来と完全同一。
    pub fn set_render_scale(&mut self, scale: f32) {
        let s = scale.clamp(0.5, 1.0);
        if (s - self.render_scale).abs() < 1e-4 {
            return;
        }
        self.render_scale = s;
        self.apply_render_scale();
        self.rebuild_targets();
    }

    /// 現在の 3D レンダ解像度スケール。
    pub fn render_scale(&self) -> f32 {
        self.render_scale
    }

    /// 内部レンダーターゲットの実サイズ = base * render_scale（最小16px）を self.width/height に入れる。
    fn apply_render_scale(&mut self) {
        let s = self.render_scale.clamp(0.5, 1.0);
        self.width = ((self.base_width as f32 * s).round() as u32).max(16);
        self.height = ((self.base_height as f32 * s).round() as u32).max(16);
    }

    /// シーンの描き先（深度と MSAA の色）を、今の大きさと [`Self::scene_sample_count`] で作り直す。
    /// 設定の MSAA の値をそのまま使わないこと: 後処理があると 1 サンプルの HDR へ描くので、サンプル数が食い違って落ちる。
    fn rebuild_scene_targets(&mut self) {
        let (width, height, samples) = (self.width, self.height, self.scene_sample_count());
        (self.depth_texture, self.depth_view) = Self::create_depth_texture_impl(&self.device, width, height, samples);
        (self.msaa_texture, self.msaa_view) = if samples > 1 {
            let (texture, view) =
                Self::create_msaa_texture_impl(&self.device, width, height, self.surface_format, samples);
            (Some(texture), Some(view))
        } else {
            (None, None)
        };
    }

    /// 内部レンダーターゲット（深度/MSAA/PP/scene_copy）を現在の self.width/height で作り直す。
    fn rebuild_targets(&mut self) {
        let (width, height) = (self.width, self.height);
        self.rebuild_scene_targets();

        if let Some(pp) = &mut self.post_process {
            let pp_depth_view = self.depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
            pp.resize(&self.device, width, height, pp_depth_view);
        }

        // 屈折用 scene_copy も同サイズで作り直す（copy_texture_to_texture のサイズ一致のため）。
        self.rebuild_scene_copy(width, height);
    }

    // ── アクセサ ──

    pub fn set_clear_color(&mut self, r: f64, g: f64, b: f64) {
        self.clear_color = wgpu::Color { r, g, b, a: 1.0 };
    }

    /// Clearをスキップするか設定（外部で事前パスを描画済みの場合にtrue）
    pub fn set_skip_clear(&mut self, skip: bool) {
        self.skip_clear = skip;
    }

    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn device_arc(&self) -> Arc<wgpu::Device> {
        self.device.clone()
    }

    pub fn queue_arc(&self) -> Arc<wgpu::Queue> {
        self.queue.clone()
    }

    pub fn surface_format(&self) -> wgpu::TextureFormat {
        self.surface_format
    }

    pub fn depth_view(&self) -> &wgpu::TextureView {
        &self.depth_view
    }

    pub fn texture_manager(&self) -> &TextureManager {
        &self.texture_manager
    }

    pub fn texture_manager_mut(&mut self) -> &mut TextureManager {
        &mut self.texture_manager
    }

    // ── 外部パス向けアクセサ ──

    /// カメラ bind group（Group 0）
    pub fn camera_bind_group(&self) -> &wgpu::BindGroup {
        &self.camera_bind_group
    }

    /// カメラ uniform バッファ
    pub fn camera_buffer(&self) -> &wgpu::Buffer {
        &self.camera_buffer
    }

    /// ライト bind group（Group 1）
    pub fn light_bind_group(&self) -> &wgpu::BindGroup {
        &self.light_bind_group
    }

    /// 方向光シャドウマップの深度ビュー（影は group1=light に同居するので専用 bind group は無い）。
    pub fn shadow_map_view(&self) -> &wgpu::TextureView {
        &self.shadow_map_view
    }

    /// テクスチャ読み込みヘルパー
    #[cfg(feature = "gltf")]
    pub fn load_texture_from_file(
        &mut self,
        id: &str,
        path: &std::path::Path,
    ) -> Result<(), crate::TextureError> {
        self.texture_manager.load_from_file(&self.device, &self.queue, id, path)
    }

    /// RGBAデータからテクスチャを登録
    pub fn register_texture_rgba(&mut self, id: &str, width: u32, height: u32, rgba: &[u8]) {
        self.texture_manager.create_from_rgba(&self.device, &self.queue, id, width, height, rgba);
    }

    /// RGBAデータからリニア(非sRGB)テクスチャを登録（法線マップ等の値テクスチャ用）。
    pub fn register_texture_rgba_linear(&mut self, id: &str, width: u32, height: u32, rgba: &[u8]) {
        self.texture_manager.create_from_rgba_linear(&self.device, &self.queue, id, width, height, rgba);
    }

    /// アルベドテクスチャ `id` に法線マップ / ARM マップ(r=AO,g=Rough,b=Metal) / エミッシブマップを
    /// 結び付ける。各枚を別々に register してから呼ぶ＝登録順に依存しない。
    /// 指定しない側は既定（平ら法線・白ARM・黒エミッシブ＝無効）のまま。
    pub fn set_texture_maps(
        &mut self,
        id: &str,
        normal_id: Option<&str>,
        arm_id: Option<&str>,
        emissive_id: Option<&str>,
    ) {
        self.texture_manager.set_material_maps(&self.device, id, normal_id, arm_id, emissive_id);
    }

    // ── 内部ヘルパー ──

    /// インスタンスデータをGPUに書き込み
    fn upload_instances(&mut self, instances: &[(String, InstanceData)]) {
        Self::write_instances(&self.device, &self.queue, &mut self.instance_buffer, instances);
    }

    /// 影の深度を決めるもの全部の指紋（0 は返さない）: 影に効くメッシュの変更の番号・カスケードのライト VP・
    /// インスタンスの形の id と配置の行列。色・材質は影の深度パスのシェーダが読まないので入れない（選択の強調で
    /// 描き直さない）。compute が頂点を書き換えるメッシュ（`cull == false`）があれば None（CPU から変化が
    /// 見えないので毎フレーム描く）
    fn shadow_pass_key(&self, instances: &[(String, InstanceData)]) -> Option<u64> {
        if self.meshes.values().any(|m| !m.cull) {
            return None;
        }
        // 毎フレーム全インスタンスを通すので軽いハッシュ（FxHash と同じ混ぜ方・8 バイトずつ）。標準の
        // SipHash だと 2.4 万インスタンスで数 ms かかった
        let mut h = KeyHasher(0);
        h.word(self.shadow_inputs_generation);
        h.word(self.shadow_cascade_count as u64);
        h.bytes(bytemuck::cast_slice(&self.shadow_cascade_vps));
        h.word(instances.len() as u64);
        for (id, inst) in instances {
            h.bytes(id.as_bytes());
            h.bytes(bytemuck::cast_slice(&inst.model));
        }
        Some(h.0.max(1))
    }

    /// シャドウ深度パスを実行。影の深度を決めるものが前に描いたときと同じなら描かない（影のテクスチャには
    /// 前の深度がそのまま残っていて、描いても同じ深度になる）
    fn render_shadow_pass(&self, instances: &[(String, InstanceData)]) {
        let key = self.shadow_pass_key(instances);
        let drawn = self.shadow_drawn_key.load(std::sync::atomic::Ordering::Relaxed);
        if key.is_some_and(|k| k == drawn) {
            return;
        }
        self.shadow_drawn_key.store(key.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
        if let (Some(shadow_depth_view), Some(shadow_pipeline), Some(shadow_light_vp_bg)) = (
            Some(&self.shadow_map_view),
            &self.shadow_pipeline,
            &self.shadow_pass_bind_group,
        ) {
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Shadow Render Encoder"),
            });
            // 一括描画の一覧（全カスケードぶん・submit の前に書く）
            let mut shadow_entries: Vec<IndirectEntry> = Vec::new();

            {
                let mut shadow_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Shadow Depth Pass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: shadow_depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

                shadow_pass.set_pipeline(shadow_pipeline);

                // 2x2 アトラス。カスケードごとにビューポート（＋念のためシザー）をタイルへ絞り、
                // dynamic offset でそのカスケードのライトVPへ切り替えて同じジオメトリを描く。
                // 1パスで済ませる＝深度クリアは最初の1回だけ（パスを分けると他タイルが消える）。
                let tile = crate::shadow::SHADOW_TILE_SIZE;
                let cascades = self.shadow_cascade_count.max(1);
                for c in 0..cascades {
                    // カスケードの箱の外にある物は影を落とさない＝タイルごとに間引く。
                    // 遠いカスケードほど箱が大きいので、近距離タイルほどよく効く。
                    let vis = self.visibility(
                        instances,
                        glam::Mat4::from_cols_array_2d(&self.shadow_cascade_vps[c]),
                    );
                    let (tx, ty) = ((c % 2) as u32 * tile, (c / 2) as u32 * tile);
                    shadow_pass.set_viewport(tx as f32, ty as f32, tile as f32, tile as f32, 0.0, 1.0);
                    shadow_pass.set_scissor_rect(tx, ty, tile, tile);
                    shadow_pass.set_bind_group(
                        0,
                        shadow_light_vp_bg,
                        &[(c as u64 * SHADOW_VP_SLOT) as u32],
                    );

                    // 深度のみのパス。連続同一 mesh_id をインスタンシングで 1 draw に統合する
                    // （深度出力は不変・約2倍だった影の draw call をランレングス分削減）。
                    // インスタンスのバッファはカスケードの頭で 1 回つなぎ、範囲で選ぶ（本描画と同じ）
                    shadow_pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
                    let mut bound_page: Option<u32> = None;
                    if self.multi_draw {
                        // 一括描画: このカスケードの一覧を積み（全カスケードぶんを submit の前にまとめて書く）、
                        // 同じページが続く区間ごとに 1 回で描く
                        let mut segments: Vec<(u32, u32, u32)> = Vec::new(); // (ページ, 頭, 件数)
                        let mut i = 0usize;
                        while i < instances.len() {
                            let mesh_id = &instances[i].0;
                            let mut j = i + 1;
                            while j < instances.len() && &instances[j].0 == mesh_id {
                                j += 1;
                            }
                            if !self.shadow_exclude.contains(mesh_id.as_str()) {
                                if let Some(mesh) = self.drawable(mesh_id) {
                                    for (base, run) in visible_runs(&vis, i, j) {
                                        match segments.last_mut() {
                                            Some(g) if g.0 == mesh.slot.page => g.2 += 1,
                                            _ => segments.push((mesh.slot.page, shadow_entries.len() as u32, 1)),
                                        }
                                        shadow_entries.push(indirect_entry(mesh, base, run));
                                    }
                                }
                            }
                            i = j;
                        }
                        for (page, first, count) in segments {
                            if bound_page != Some(page) {
                                let p = self.mesh_arena.page(page);
                                shadow_pass.set_vertex_buffer(0, p.vertex_buffer.slice(..));
                                shadow_pass.set_index_buffer(p.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                                bound_page = Some(page);
                            }
                            shadow_pass.multi_draw_indexed_indirect(
                                self.shadow_indirect.buffer(),
                                first as u64 * INDIRECT_ENTRY_BYTES,
                                count,
                            );
                        }
                        continue;
                    }
                    let mut i = 0usize;
                    while i < instances.len() {
                        let mesh_id = &instances[i].0;
                        let mut j = i + 1;
                        while j < instances.len() && &instances[j].0 == mesh_id {
                            j += 1;
                        }
                        // 除外指定(遠景板等)は影を落とさない＝シーン全体を覆う偽の影を防ぐ。
                        if !self.shadow_exclude.contains(mesh_id.as_str()) {
                            if let Some(mesh) = self.drawable(mesh_id) {
                                self.bind_mesh_page(&mut shadow_pass, mesh, &mut bound_page);
                                let (indices, base_vertex) = self.mesh_draw(mesh);
                                for (base, run) in visible_runs(&vis, i, j) {
                                    shadow_pass.draw_indexed(indices.clone(), base_vertex, base as u32..(base + run) as u32);
                                }
                            }
                        }
                        i = j;
                    }
                }
            }

            if !shadow_entries.is_empty() {
                self.queue.write_buffer(self.shadow_indirect.buffer(), 0, bytemuck::cast_slice(&shadow_entries));
            }
            self.queue.submit(std::iter::once(encoder.finish()));
        }
    }

    /// 既定のビュー（`render_to_view`）の描き方: Renderer 自身のカメラとインスタンスで、線チャンクは `default_line_chunks` の範囲・ほかの線と点は全部。
    fn default_binding(&self) -> ViewBinding<'_> {
        ViewBinding {
            camera_bind_group: &self.camera_bind_group,
            instance_buffer: &self.instance_buffer,
            indirect: if self.multi_draw { self.main_indirect.buffer.as_ref() } else { None },
            view_lines: None,
            lines_depth_tested: self.lines_depth_tested,
            line_chunks: self.default_line_chunks.clone(),
            static_lines: true,
            preview_lines: true,
            points: true,
            splats: true,
        }
    }

    /// メッシュ描画（シャドウなし）
    fn draw_meshes<'a>(
        &'a self,
        render_pass: &mut wgpu::RenderPass<'a>,
        b: &ViewBinding<'a>,
        instances: &[(String, InstanceData)],
        opaque_count: usize,
        instance_size: u64,
        vis: &[bool],
    ) {
        self.draw_opaque_meshes(render_pass, b, instances, opaque_count, vis);
        self.draw_transparent_meshes(render_pass, b, instances, opaque_count, instance_size, false);
    }

    /// Gaussian Splat / ポイント / 線分を描画（不透明寄りの補助ジオメトリ）。
    /// 屈折2パス描画ではパスA（不透明）側で描く＝屈折の背景に含める。
    fn draw_splats_points_lines<'a>(&'a self, render_pass: &mut wgpu::RenderPass<'a>, b: &ViewBinding<'a>) {
        if let Some(splat_pipeline) = &self.splat_pipeline {
            if b.splats && !self.splat_clouds.is_empty() {
                render_pass.set_pipeline(splat_pipeline);
                render_pass.set_bind_group(0, b.camera_bind_group, &[]);
                for instance in self.splat_clouds.values() {
                    render_pass.set_bind_group(1, &instance.bind_group, &[]);
                    render_pass.draw(0..4, 0..instance.data.count);
                }
            }
        }
        if b.points && self.point_vertex_count > 0 {
            render_pass.set_pipeline(&self.point_pipeline);
            render_pass.set_bind_group(0, b.camera_bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.point_vertex_buffer.slice(..));
            render_pass.draw(0..self.point_vertex_count, 0..1);
        }
        render_pass.set_bind_group(0, b.camera_bind_group, &[]);
        let (thin, wide) = (&self.line_pipeline, &self.wide_line_pipeline);
        let (static_thin, static_wide) = if b.lines_depth_tested {
            (&self.depth_tested_line_pipelines.0, &self.depth_tested_line_pipelines.1)
        } else {
            (thin, wide)
        };
        if b.static_lines {
            self.lines.draw(render_pass, static_thin, static_wide);
        }
        // 静的線チャンク（部分更新用）を同一パイプラインで描く。線は深度ソート不要なので
        // HashMap の順序で問題ない。チャンク数は数十で draw call は無害。
        for (id, set) in &self.line_chunks {
            if b.line_chunks.as_ref().is_none_or(|r| r.contains(id)) {
                set.draw(render_pass, static_thin, static_wide);
            }
        }
        // ビューだけの線（基準線など）。面に隠れない・プレビュー線よりは下
        if let Some(lines) = b.view_lines {
            lines.draw(render_pass, thin, wide);
        }
        // プレビュー線（作図中のラバーバンド等）は深さ判定の設定に関わらず常に手前に描く
        // （作図中の案内が面に隠れると困る）。
        if b.preview_lines {
            self.preview_lines.draw(render_pass, thin, wide);
        }
    }

    /// 不透明メッシュ `[0..opaque_count)` のみを main_pipeline で描画。
    /// 各インスタンスが `vp` の視錐台に掛かるかを一括判定する。
    /// `cull=false` のメッシュと未登録メッシュは常に true（消えるより描く方がマシ）。
    fn visibility(&self, instances: &[(String, InstanceData)], vp: glam::Mat4) -> Vec<bool> {
        let v = self.visibility_unrecorded(instances, vp);
        let visible = v.iter().filter(|b| **b).count();
        self.cull_visible.store(visible, std::sync::atomic::Ordering::Relaxed);
        self.cull_total.store(instances.len(), std::sync::atomic::Ordering::Relaxed);
        v
    }

    /// [`Self::visibility`] と同じ判定で、`cull_stats` を書き換えない。
    /// 追加のビューが既定のビューの計測値を上書きしないように使う。
    pub(crate) fn visibility_unrecorded(&self, instances: &[(String, InstanceData)], vp: glam::Mat4) -> Vec<bool> {
        let planes = frustum_planes(vp);
        instances
            .iter()
            .map(|(id, inst)| match self.meshes.get(id) {
                Some(m) if m.cull => instance_visible(&planes, &inst.model, &m.aabb),
                _ => true,
            })
            .collect()
    }

    /// 直近の視錐台カリング統計 (描いた数, 全数)。効いているかを実機で見るための計測口。
    pub fn cull_stats(&self) -> (usize, usize) {
        (
            self.cull_visible.load(std::sync::atomic::Ordering::Relaxed),
            self.cull_total.load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// メッシュのページ（頂点とインデックスのバッファ）をつなぐ。直前につないだページと同じなら何もしない
    fn bind_mesh_page<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, mesh: &'a MeshInstance, bound: &mut Option<u32>) {
        if !self.base_vertex {
            // base_vertex の無い所 (WebGL2) はメッシュの範囲だけをつなぎ、[`Self::mesh_draw`] が 0 から描く
            pass.set_vertex_buffer(0, mesh.vertex_slice());
            pass.set_index_buffer(mesh.index_slice(), wgpu::IndexFormat::Uint32);
            *bound = None;
            return;
        }
        if *bound != Some(mesh.slot.page) {
            let p = self.mesh_arena.page(mesh.slot.page);
            pass.set_vertex_buffer(0, p.vertex_buffer.slice(..));
            pass.set_index_buffer(p.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            *bound = Some(mesh.slot.page);
        }
    }

    /// [`Self::bind_mesh_page`] でつないだ後の `draw_indexed` のインデックスの範囲と `base_vertex`
    fn mesh_draw(&self, mesh: &MeshInstance) -> (std::ops::Range<u32>, i32) {
        if self.base_vertex { mesh.page_draw() } else { (0..mesh.index_count, 0) }
    }

    fn draw_opaque_meshes<'a>(
        &'a self,
        render_pass: &mut wgpu::RenderPass<'a>,
        b: &ViewBinding<'a>,
        instances: &[(String, InstanceData)],
        opaque_count: usize,
        vis: &[bool],
    ) {
        render_pass.set_pipeline(&self.main_pipeline);
        render_pass.set_bind_group(0, b.camera_bind_group, &[]);
        render_pass.set_bind_group(1, &self.light_bind_group, &[]);

        // 連続する同一 mesh_id をハードウェアインスタンシングで 1 draw に統合する。
        // 色・材質・finish 等の per-instance 属性は instance_buffer の連番スロットから
        // インスタンス単位の頂点属性で引かれるため、`base..base+run` の範囲描画で各インスタンスが
        // 正しい属性を得る（bamiri 側が不透明区間を mesh_id で安定グルーピング済みなら
        // n→1、未グルーピングでもラン長 1 で従来と同一挙動＝後方互換）。
        //
        // 描画命令を減らす（2026-10-31・形が全部違う 2.4 万部材で 1 フレームの描画命令に 100ms）:
        // - インスタンスのバッファはパスの頭で 1 回だけ全体をつなぎ、描く区間はインスタンスの範囲
        //   `base..base+run`（first_instance）で選ぶ。以前はランごとにバッファを `base` の位置から
        //   つなぎ直していた（同じ属性を読むので描画結果は同じ）
        // - group 2 / 3 は直前と同じ bind group なら設定し直さない（テクスチャの無いメッシュはどれも同じ組）
        render_pass.set_vertex_buffer(1, b.instance_buffer.slice(..));
        if let Some(indirect) = b.indirect {
            self.draw_opaque_indirect(render_pass, indirect, instances, opaque_count, vis);
            return;
        }
        let mut bound_tex: Option<*const wgpu::BindGroup> = None;
        let mut bound_paint: Option<*const wgpu::BindGroup> = None;
        // 頂点・インデックスのページも、直前と同じならつなぎ直さない（1 メッシュ 1 命令＝draw_indexed だけ）
        let mut bound_page: Option<u32> = None;
        let opaque = &instances[..opaque_count];
        let mut i = 0usize;
        while i < opaque.len() {
            let mesh_id = &opaque[i].0;
            let mut j = i + 1;
            while j < opaque.len() && &opaque[j].0 == mesh_id {
                j += 1;
            }
            if let Some(mesh) = self.drawable(mesh_id) {
                let tex_bind_group = self.texture_manager.get_bind_group(mesh.texture_id.as_deref());
                if bound_tex != Some(tex_bind_group as *const _) {
                    render_pass.set_bind_group(2, tex_bind_group, &[]);
                    bound_tex = Some(tex_bind_group as *const _);
                }
                // group 3 = 体表塗布(色+被覆 / 塗布時法線 を束ねた1グループ)。無ければ透明。
                let paint_bg = self.texture_manager.get_paint_bind_group(mesh.paint_texture_id.as_deref());
                if bound_paint != Some(paint_bg as *const _) {
                    render_pass.set_bind_group(3, paint_bg, &[]);
                    bound_paint = Some(paint_bg as *const _);
                }
                self.bind_mesh_page(render_pass, mesh, &mut bound_page);
                let (indices, base_vertex) = self.mesh_draw(mesh);
                // 視錐台外のインスタンスを飛ばす。ランの中で「連続して見える区間」だけを
                // まとめて描く＝インスタンシングの統合を保ったまま間引ける。
                for (base, run) in visible_runs(vis, i, j) {
                    render_pass.draw_indexed(indices.clone(), base_vertex, base as u32..(base + run) as u32);
                }
            }
            i = j;
        }
    }

    /// [`Self::draw_opaque_meshes`] の一括描画版: 描く物の一覧（インデックスの範囲・base_vertex・インスタンスの範囲）を
    /// 作ってバッファへ書き、同じページ・同じ bind group が続く区間ごとに `multi_draw_indexed_indirect` 1 回で描く。
    /// 描く物と順番は 1 メッシュ 1 命令の経路と同じ（絵も同じ）。wgpu の検証が呼び出し 1 回で済む
    fn draw_opaque_indirect<'a>(
        &'a self,
        render_pass: &mut wgpu::RenderPass<'a>,
        indirect: &'a wgpu::Buffer,
        instances: &[(String, InstanceData)],
        opaque_count: usize,
        vis: &[bool],
    ) {
        let opaque = &instances[..opaque_count];
        let mut entries: Vec<IndirectEntry> = Vec::new();
        let mut segments: Vec<DrawSegment<'a>> = Vec::new();
        let mut i = 0usize;
        while i < opaque.len() {
            let mesh_id = &opaque[i].0;
            let mut j = i + 1;
            while j < opaque.len() && &opaque[j].0 == mesh_id {
                j += 1;
            }
            if let Some(mesh) = self.drawable(mesh_id) {
                let tex = self.texture_manager.get_bind_group(mesh.texture_id.as_deref());
                let paint = self.texture_manager.get_paint_bind_group(mesh.paint_texture_id.as_deref());
                for (base, run) in visible_runs(vis, i, j) {
                    let same = segments.last().is_some_and(|g| {
                        g.page == mesh.slot.page
                            && g.tex.is_some_and(|t| std::ptr::eq(t, tex))
                            && g.paint.is_some_and(|p| std::ptr::eq(p, paint))
                    });
                    if same {
                        segments.last_mut().unwrap().count += 1;
                    } else {
                        segments.push(DrawSegment {
                            page: mesh.slot.page,
                            tex: Some(tex),
                            paint: Some(paint),
                            first: entries.len() as u32,
                            count: 1,
                        });
                    }
                    entries.push(indirect_entry(mesh, base, run));
                }
            }
            i = j;
        }
        if entries.is_empty() {
            return;
        }
        self.queue.write_buffer(indirect, 0, bytemuck::cast_slice(&entries));
        let mut bound: Option<&DrawSegment<'a>> = None;
        for g in &segments {
            let (tex, paint) = (g.tex.expect("本描画の区間"), g.paint.expect("本描画の区間"));
            if !bound.is_some_and(|b| b.tex.is_some_and(|t| std::ptr::eq(t, tex))) {
                render_pass.set_bind_group(2, tex, &[]);
            }
            if !bound.is_some_and(|b| b.paint.is_some_and(|p| std::ptr::eq(p, paint))) {
                render_pass.set_bind_group(3, paint, &[]);
            }
            if !bound.is_some_and(|b| b.page == g.page) {
                let p = self.mesh_arena.page(g.page);
                render_pass.set_vertex_buffer(0, p.vertex_buffer.slice(..));
                render_pass.set_index_buffer(p.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            }
            render_pass.multi_draw_indexed_indirect(indirect, g.first as u64 * INDIRECT_ENTRY_BYTES, g.count);
            bound = Some(g);
        }
    }

    /// 不透明区間の draw call 数（＝連続同一 mesh_id ランの数・描く形があるメッシュのみ）。
    /// bamiri 側が mesh_id で安定グルーピングすると共有 def が n→1 に統合されることを
    /// ヘッドレスで検証するための stats。描画ロジックと同じラン走査を通す。
    pub fn opaque_draw_call_count(&self, instances: &[(String, InstanceData)], opaque_count: usize) -> usize {
        let opaque = &instances[..opaque_count.min(instances.len())];
        let mut count = 0usize;
        let mut i = 0usize;
        while i < opaque.len() {
            let mesh_id = &opaque[i].0;
            let mut j = i + 1;
            while j < opaque.len() && &opaque[j].0 == mesh_id {
                j += 1;
            }
            if self.drawable(mesh_id).is_some() {
                count += 1;
            }
            i = j;
        }
        count
    }

    /// 半透明メッシュ `[opaque_count..)` を描画。
    /// `use_refraction==true` のとき、model_id が水/濃い液のインスタンスは屈折パイプライン
    /// (group2=scene_copy)で、それ以外は従来 transparent_pipeline で描く。
    /// `use_refraction==false` のときは全て従来 transparent_pipeline（屈折なし）。
    /// 透過(see-through)メッシュ(model_id==Glass)の深度だけを先書きする。半透明色パスの前に呼び、
    /// 後ろの髪等を深度で遮蔽して半透明ソートのオーラを消す。色は描かない。
    fn draw_depth_prepass<'a>(
        &'a self,
        render_pass: &mut wgpu::RenderPass<'a>,
        b: &ViewBinding<'a>,
        instances: &[(String, InstanceData)],
        opaque_count: usize,
        instance_size: u64,
    ) {
        if opaque_count >= instances.len() {
            return;
        }
        render_pass.set_pipeline(&self.depth_prepass_pipeline);
        render_pass.set_bind_group(0, b.camera_bind_group, &[]);
        let mut bound_page: Option<u32> = None;
        for (i, (mesh_id, inst)) in instances[opaque_count..].iter().enumerate() {
            if inst.model_id != crate::MODEL_GLASS {
                continue; // ガラス(誘電体透過)メッシュのみ深度先書き
            }
            let idx = opaque_count + i;
            if let Some(mesh) = self.drawable(mesh_id) {
                let offset = idx as u64 * instance_size;
                self.bind_mesh_page(render_pass, mesh, &mut bound_page);
                render_pass.set_vertex_buffer(1, b.instance_buffer.slice(offset..));
                let (indices, base_vertex) = self.mesh_draw(mesh);
                render_pass.draw_indexed(indices, base_vertex, 0..1);
            }
        }
    }

    fn draw_transparent_meshes<'a>(
        &'a self,
        render_pass: &mut wgpu::RenderPass<'a>,
        b: &ViewBinding<'a>,
        instances: &[(String, InstanceData)],
        opaque_count: usize,
        instance_size: u64,
        use_refraction: bool,
    ) {
        if opaque_count >= instances.len() {
            return;
        }
        // パイプライン切り替えコストを抑えるため、直前のモードを覚えておく。
        // 0=未設定 / 1=transparent / 2=refraction
        let mut cur_mode = 0u8;
        let mut bound_page: Option<u32> = None;

        for (i, (mesh_id, _)) in instances[opaque_count..].iter().enumerate() {
            let idx = opaque_count + i;
            if let Some(mesh) = self.drawable(mesh_id) {
                let m = instances[idx].1.model_id;
                let is_refr = use_refraction && (m == crate::MODEL_WATER || m == crate::MODEL_FLUID);
                let want_mode = if is_refr { 2u8 } else { 1u8 };
                if want_mode != cur_mode {
                    if is_refr {
                        render_pass.set_pipeline(&self.refraction_pipeline);
                        render_pass.set_bind_group(0, b.camera_bind_group, &[]);
                        render_pass.set_bind_group(1, &self.light_bind_group, &[]);
                        // group2 = 不透明描画済みシーンカラーのコピー。
                        render_pass.set_bind_group(2, &self.scene_color_bind_group, &[]);
                    } else {
                        render_pass.set_pipeline(&self.transparent_pipeline);
                        render_pass.set_bind_group(0, b.camera_bind_group, &[]);
                        render_pass.set_bind_group(1, &self.light_bind_group, &[]);
                    }
                    cur_mode = want_mode;
                }

                if is_refr {
                    // 屈折パイプラインは group2 を scene_color に占有済み。group3 は使わない。
                    let offset = idx as u64 * instance_size;
                    self.bind_mesh_page(render_pass, mesh, &mut bound_page);
                    render_pass.set_vertex_buffer(1, b.instance_buffer.slice(offset..));
                    let (indices, base_vertex) = self.mesh_draw(mesh);
                    render_pass.draw_indexed(indices, base_vertex, 0..1);
                } else {
                    let tex_bind_group = self.texture_manager.get_bind_group(mesh.texture_id.as_deref());
                    render_pass.set_bind_group(2, tex_bind_group, &[]);
                    let paint_bg = self.texture_manager.get_paint_bind_group(mesh.paint_texture_id.as_deref());
                    render_pass.set_bind_group(3, paint_bg, &[]);
                    let offset = idx as u64 * instance_size;
                    self.bind_mesh_page(render_pass, mesh, &mut bound_page);
                    render_pass.set_vertex_buffer(1, b.instance_buffer.slice(offset..));
                    let (indices, base_vertex) = self.mesh_draw(mesh);
                    render_pass.draw_indexed(indices, base_vertex, 0..1);
                }
            }
        }
    }

    /// パイプラインを再構築（MSAA変更時）
    /// シーン描画パイプラインの対象カラーフォーマット。ポストプロセス有効時は HDR テクスチャ
    /// (Rgba16Float) へ描くのでそれに合わせる。無効時はサーフェスフォーマット直描き。
    fn scene_render_format(&self) -> wgpu::TextureFormat {
        if self.quality_settings.needs_post_process() {
            wgpu::TextureFormat::Rgba16Float
        } else {
            self.surface_format
        }
    }

    /// シーン描画の MSAA サンプル数。ポストプロセス有効時は HDR テクスチャが単一サンプルなので 1。
    ///
    /// これは深度テクスチャ・MSAA カラーテクスチャ・全シーンパイプラインを作る基準値
    /// （`set_quality` 参照）。外部パス（例: bamiri の FinishPass）をシーン深度と共有して
    /// 重ねる場合、そのパイプラインのサンプル数をこの値に合わせる必要がある。
    pub fn scene_sample_count(&self) -> u32 {
        if self.quality_settings.needs_post_process() {
            1
        } else {
            self.quality_settings.msaa.count()
        }
    }

    /// MSAA 有効（かつポストプロセス無効）時のシーン用マルチサンプルカラービュー。
    /// シーンはここへ描き surface へ resolve される（`StoreOp::Store` で保持済み）。
    /// 外部パスを resolve 前に重ねたい場合、このビューへ `LoadOp::Load` で描き
    /// resolve_target に surface を指定する。MSAA 無効/ポストプロセス時は `None`。
    pub fn msaa_view(&self) -> Option<&wgpu::TextureView> {
        self.msaa_view.as_ref()
    }

    fn rebuild_pipelines(&mut self) -> Result<(), RendererError> {
        let fmt = self.scene_render_format();
        let msaa_samples = self.scene_sample_count();
        self.main_pipeline = pipeline::create_main_pipeline_msaa(
            &self.device, fmt,
            &self.camera_bind_group_layout, &self.light_bind_group_layout,
            &self.texture_manager.bind_group_layout,
            &self.texture_manager.paint_bind_group_layout, msaa_samples,
        )?;

        self.transparent_pipeline = pipeline::create_transparent_pipeline_msaa(
            &self.device, fmt,
            &self.camera_bind_group_layout, &self.light_bind_group_layout,
            &self.texture_manager.bind_group_layout,
            &self.texture_manager.paint_bind_group_layout, msaa_samples,
        )?;

        // 屈折パイプラインもシーンと同 format/同サンプル数で再構築（HDR時は Rgba16Float）。
        self.refraction_pipeline = pipeline::create_refraction_pipeline(
            &self.device, fmt,
            &self.camera_bind_group_layout, &self.light_bind_group_layout,
            &self.scene_color_bind_group_layout, msaa_samples,
        )?;

        self.line_pipeline = pipeline::create_line_pipeline_msaa(
            &self.device, fmt,
            &self.camera_bind_group_layout, msaa_samples,
        )?;

        self.wide_line_pipeline = pipeline::create_wide_line_pipeline_msaa(
            &self.device, fmt,
            &self.camera_bind_group_layout, msaa_samples,
        )?;

        self.depth_tested_line_pipelines = pipeline::create_depth_tested_line_pipelines(
            &self.device, fmt,
            &self.camera_bind_group_layout, msaa_samples,
        )?;

        self.point_pipeline = pipeline::create_point_pipeline_msaa(
            &self.device, fmt,
            &self.camera_bind_group_layout, msaa_samples,
        )?;

        // 影はメイン/半透明パイプラインに常設（group1 同居）なので、ここで別途組み直すものは無い。

        info!("パイプライン再構築完了 (format: {:?}, MSAA: {}x)", fmt, msaa_samples);
        Ok(())
    }

    // ── テクスチャ生成ヘルパー ──

    fn create_depth_texture_impl(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        sample_count: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Depth Texture"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    fn create_msaa_texture_impl(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("MSAA Texture"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    // ── シャドウ数学ヘルパー ──

    /// キューブマップの6面のビュー射影行列を計算
    fn compute_cube_view_projs(pos: [f32; 3], near: f32, far: f32) -> [[[f32; 4]; 4]; 6] {
        let faces: [([f32; 3], [f32; 3]); 6] = [
            ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
        ];

        let mut result = [[[0.0f32; 4]; 4]; 6];
        let proj = Self::perspective_90(near, far);

        for (i, (dir, up)) in faces.iter().enumerate() {
            let target = [pos[0] + dir[0], pos[1] + dir[1], pos[2] + dir[2]];
            let view = Self::look_at(pos, target, *up);
            result[i] = Self::mat4_mul(&proj, &view);
        }

        result
    }

    /// 90° FOV 正方形 perspective 行列
    fn perspective_90(near: f32, far: f32) -> [[f32; 4]; 4] {
        let r = far - near;
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -far / r, -1.0],
            [0.0, 0.0, -far * near / r, 0.0],
        ]
    }

    /// look_at 行列 (column-major)
    fn look_at(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> [[f32; 4]; 4] {
        let fx = target[0] - eye[0];
        let fy = target[1] - eye[1];
        let fz = target[2] - eye[2];
        let fl = (fx * fx + fy * fy + fz * fz).sqrt();
        if fl < 1e-10 {
            return [[1.0,0.0,0.0,0.0],[0.0,1.0,0.0,0.0],[0.0,0.0,1.0,0.0],[0.0,0.0,0.0,1.0]];
        }
        let (fx, fy, fz) = (fx / fl, fy / fl, fz / fl);

        let rx = fy * up[2] - fz * up[1];
        let ry = fz * up[0] - fx * up[2];
        let rz = fx * up[1] - fy * up[0];
        let rl = (rx * rx + ry * ry + rz * rz).sqrt();
        if rl < 1e-10 {
            return [[1.0,0.0,0.0,0.0],[0.0,1.0,0.0,0.0],[0.0,0.0,1.0,0.0],[0.0,0.0,0.0,1.0]];
        }
        let (rx, ry, rz) = (rx / rl, ry / rl, rz / rl);

        let ux = ry * fz - rz * fy;
        let uy = rz * fx - rx * fz;
        let uz = rx * fy - ry * fx;

        [
            [rx, ux, -fx, 0.0],
            [ry, uy, -fy, 0.0],
            [rz, uz, -fz, 0.0],
            [
                -(rx * eye[0] + ry * eye[1] + rz * eye[2]),
                -(ux * eye[0] + uy * eye[1] + uz * eye[2]),
                fx * eye[0] + fy * eye[1] + fz * eye[2],
                1.0,
            ],
        ]
    }

    /// 4x4 行列乗算 (column-major)
    fn mat4_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
        let mut result = [[0.0f32; 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                let mut sum = 0.0f32;
                for k in 0..4 {
                    sum += a[k][r] * b[c][k];
                }
                result[c][r] = sum;
            }
        }
        result
    }
}

/// 線形深度を 8bit のグレースケールへ。手前が明るく、背景は 0。
///
/// 最小値と最大値で線形に割り当てると、カメラを向いた部位が階調を独占する。
/// 正座なら膝から下だけで奥行きの大半を使い切り、面積では多数派の胴体が
/// 輝度 40 前後に潰れて、深度画像としてはほぼ平面になってしまう。外れ値の
/// 切り捨てでは足りない ── 飛び出しているのは数画素ではなく、シルエットの
/// 四分の一だからだ。
///
/// そこで割り当てを値ではなく順位で決める。描かれた画素の累積分布を通すと、
/// どの姿勢でも階調を使い切り、面積の大きい部分ほど広い幅を得る。前後関係は
/// 単調写像なので保たれる ── ControlNet が構造として読むのはそこだけで、
/// 絶対距離ではない。
pub fn depth_to_gray(linear: &[f32]) -> Vec<u8> {
    depth_to_gray_over(linear, None)
}

/// 同じ変換を、**階調の配分を `sample` の画素だけで決めて**行う。
///
/// 順位で配る方式は面積の大きい物ほど広い階調を得る。人物しか写っていない間はそれが
/// 正しいが、床を1枚入れた途端に床が画面の多数派になり、床が階調のほとんどを取って
/// 人物が輝度20ぶんの帯に潰れる ── 実際そうなって `--floor` は使い物にならなかった。
///
/// `sample` に人物の画素を渡すと、累積分布は人物だけから作られ、床にはその写像が
/// そのまま当たる（人物より奥なので暗い側へ出る）。`None` なら描画された全画素が
/// 対象＝従来と同じ。長さは `linear` と同じでなければならない。
pub fn depth_to_gray_over(linear: &[f32], sample: Option<&[bool]>) -> Vec<u8> {
    /// 累積分布の分解能。8bit 出力に対して充分に細かい。
    const BINS: usize = 4096;

    // sample の長さが合わなければ無視する。呼び出し側の取り違えで深度が壊れるより、
    // 従来どおりの絵が出た方がまだ気付ける。
    let sample = sample.filter(|s| s.len() == linear.len());
    let finite = || {
        linear
            .iter()
            .enumerate()
            .filter(|(i, v)| v.is_finite() && sample.map(|s| s[*i]).unwrap_or(true))
            .map(|(_, v)| *v)
    };
    let lo = finite().fold(f32::INFINITY, f32::min);
    let hi = finite().fold(f32::NEG_INFINITY, f32::max);
    let span = hi - lo;
    if !span.is_finite() || span <= 1e-6 {
        // sample が空だった場合は全画素でやり直す。人物が完全に隠れている構図で
        // 真っ白な深度を返すより、床基準でも奥行きのある絵の方がまだ使える。
        if sample.is_some() {
            return depth_to_gray_over(linear, None);
        }
        // 何も描かれていないか、完全に平らな深度。順位に意味がない。
        return linear
            .iter()
            .map(|v| if v.is_finite() { 255 } else { 0 })
            .collect();
    }

    let bin_of = |v: f32| (((v - lo) / span * (BINS - 1) as f32) as usize).min(BINS - 1);
    let mut hist = vec![0u32; BINS];
    for v in finite() {
        hist[bin_of(v)] += 1;
    }
    // cdf[b] = そのビンの中央までの累積割合。両端が 0 と 1 に張り付かないよう、
    // ビン内の半分を足してから割る。
    let total = hist.iter().sum::<u32>() as f32;
    let mut cdf = vec![0.0f32; BINS];
    let mut acc = 0u32;
    for b in 0..BINS {
        cdf[b] = (acc as f32 + hist[b] as f32 * 0.5) / total;
        acc += hist[b];
    }

    linear
        .iter()
        .map(|&v| {
            if v.is_finite() {
                // 最遠面でも 1 を残し、背景の 0 と区別できるようにする。
                (255.0 - cdf[bin_of(v)] * 254.0).round().clamp(1.0, 255.0) as u8
            } else {
                0
            }
        })
        .collect()
}

#[cfg(test)]
mod depth_gray_tests {
    use super::{depth_to_gray, depth_to_gray_over};

    /// 背景は 0、体は 1 以上。両者が混ざらない。
    #[test]
    fn background_is_zero_and_body_is_not() {
        let g = depth_to_gray(&[f32::INFINITY, 10.0, 20.0, f32::INFINITY]);
        assert_eq!((g[0], g[3]), (0, 0));
        assert!(g[1] >= 1 && g[2] >= 1);
    }

    /// 手前ほど明るい。
    #[test]
    fn nearer_is_brighter() {
        let g = depth_to_gray(&[10.0, 20.0, 30.0]);
        assert!(g[0] > g[1] && g[1] > g[2], "{g:?}");
    }

    /// 面積の四分の一が手前へ突き出しても、残りが潰れない ── 直した不具合。
    ///
    /// 線形割り当てだと胴体は輝度 40 前後まで落ちる。順位で割り当てれば、
    /// 面積の多数派である胴体が階調の多数派を取る。
    #[test]
    fn protruding_limb_does_not_flatten_the_body() {
        let mut d: Vec<f32> = (0..750).map(|i| 100.0 + i as f32 / 749.0).collect(); // 胴体
        d.extend((0..250).map(|i| 90.0 + i as f32 / 249.0)); // 手前へ出た脚
        let g = depth_to_gray(&d);
        let body = &g[..750];
        let (min, max) = (*body.iter().min().unwrap(), *body.iter().max().unwrap());
        assert!(max - min > 120, "胴体の階調幅が {} しかない", max - min);
    }

    /// 平坦な深度でもゼロ除算にならず、体は背景と区別できる。
    #[test]
    fn flat_depth_is_safe() {
        let g = depth_to_gray(&[7.0, 7.0, f32::INFINITY]);
        assert_eq!(g, vec![255, 255, 0]);
    }

    /// 描かれた画素が一つもなくても落ちない。
    #[test]
    fn empty_is_safe() {
        assert_eq!(depth_to_gray(&[f32::INFINITY; 4]), vec![0; 4]);
    }

    /// 床を1枚入れると人物の階調が潰れる ── `--floor` が使えなかった理由。
    ///
    /// 人物 40px の後ろに 960px の床を敷く。全画素で順位を配ると床が階調を持って行く。
    #[test]
    fn a_floor_flattens_the_figure_when_everything_is_sampled() {
        let (body, floor) = figure_and_floor();
        let d = [body.clone(), floor].concat();
        let g = depth_to_gray(&d);
        let f = &g[..body.len()];
        let spread = *f.iter().max().unwrap() - *f.iter().min().unwrap();
        assert!(spread < 40, "床込みでも人物が {spread} 階調あるなら前提が違う");
    }

    /// 人物だけを基準にすれば、床が何画素あろうと人物は階調を使い切る。
    #[test]
    fn sampling_the_figure_keeps_its_full_range() {
        let (body, floor) = figure_and_floor();
        let d = [body.clone(), floor].concat();
        let sample: Vec<bool> = (0..d.len()).map(|i| i < body.len()).collect();
        let g = depth_to_gray_over(&d, Some(&sample));
        let f = &g[..body.len()];
        let spread = *f.iter().max().unwrap() - *f.iter().min().unwrap();
        assert!(spread > 200, "人物の階調幅が {spread} しかない");
    }

    /// 床は人物より奥なので、人物の写像を当てると人物の最暗部より暗く出る。
    /// 前後関係が壊れていれば ControlNet は床を手前の壁として読む。
    #[test]
    fn the_floor_lands_behind_the_figure() {
        let (body, floor) = figure_and_floor();
        let d = [body.clone(), floor].concat();
        let sample: Vec<bool> = (0..d.len()).map(|i| i < body.len()).collect();
        let g = depth_to_gray_over(&d, Some(&sample));
        let darkest_body = *g[..body.len()].iter().min().unwrap();
        let brightest_floor = *g[body.len()..].iter().max().unwrap();
        assert!(
            brightest_floor <= darkest_body,
            "床 {brightest_floor} が人物の最暗 {darkest_body} より明るい"
        );
    }

    /// sample が空でも真っ白にはならない ── 全画素へ落ちるだけ。
    #[test]
    fn an_empty_sample_falls_back_rather_than_flattening() {
        let d = [10.0f32, 20.0, 30.0];
        assert_eq!(depth_to_gray_over(&d, Some(&[false; 3])), depth_to_gray(&d));
    }

    /// 長さの合わない sample は無視する。
    #[test]
    fn a_mismatched_sample_is_ignored() {
        let d = [10.0f32, 20.0, 30.0];
        assert_eq!(depth_to_gray_over(&d, Some(&[true, false])), depth_to_gray(&d));
    }

    /// 人物 40px、その奥に床 960px。床の方が面積で 24 倍ある。
    fn figure_and_floor() -> (Vec<f32>, Vec<f32>) {
        let body: Vec<f32> = (0..40).map(|i| 100.0 + i as f32 * 0.5).collect();
        let floor: Vec<f32> = (0..960).map(|i| 130.0 + i as f32 * 2.0).collect();
        (body, floor)
    }
}

#[cfg(test)]
mod shadow_math_tests {
    use super::*;

    #[test]
    fn test_perspective_90_identity_at_fov90() {
        let proj = Renderer::perspective_90(10.0, 20000.0);
        assert!((proj[0][0] - 1.0).abs() < 1e-6);
        assert!((proj[1][1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_perspective_90_clip_w() {
        let proj = Renderer::perspective_90(1.0, 100.0);
        assert!((proj[2][3] - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn test_look_at_no_nan() {
        let view = Renderer::look_at([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]);
        for col in &view {
            for &val in col {
                assert!(val.is_finite());
            }
        }
    }

    #[test]
    fn test_look_at_orthogonality() {
        let view = Renderer::look_at([100.0, 200.0, 300.0], [500.0, 0.0, 100.0], [0.0, 0.0, 1.0]);
        let dot01 = view[0][0] * view[1][0] + view[0][1] * view[1][1] + view[0][2] * view[1][2];
        let dot02 = view[0][0] * view[2][0] + view[0][1] * view[2][1] + view[0][2] * view[2][2];
        let dot12 = view[1][0] * view[2][0] + view[1][1] * view[2][1] + view[1][2] * view[2][2];
        assert!(dot01.abs() < 1e-4);
        assert!(dot02.abs() < 1e-4);
        assert!(dot12.abs() < 1e-4);
    }

    #[test]
    fn test_mat4_mul_identity() {
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let a = [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0],
            [1.0, 2.0, 3.0, 1.0],
        ];
        let result = Renderer::mat4_mul(&a, &identity);
        for c in 0..4 {
            for r in 0..4 {
                assert!((result[c][r] - a[c][r]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_cube_view_projs_6_faces() {
        let vps = Renderer::compute_cube_view_projs([0.0, 0.0, 0.0], 10.0, 20000.0);
        assert_eq!(vps.len(), 6);
    }

    #[test]
    fn test_cube_view_projs_all_different() {
        let vps = Renderer::compute_cube_view_projs([0.0, 0.0, 0.0], 10.0, 20000.0);
        for i in 0..6 {
            for j in (i + 1)..6 {
                let mut same = true;
                'outer: for c in 0..4 {
                    for r in 0..4 {
                        if (vps[i][c][r] - vps[j][c][r]).abs() > 1e-6 {
                            same = false;
                            break 'outer;
                        }
                    }
                }
                assert!(!same, "VP[{i}] and VP[{j}] should be different");
            }
        }
    }
}

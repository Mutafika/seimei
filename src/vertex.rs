//! GPU 頂点データ定義

use bytemuck::{Pod, Zeroable};

/// GPU頂点データ
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// タンジェント (xyz=tangent direction, w=bitangent sign)
    pub tangent: [f32; 4],
    /// 頂点カラー (RGBA) — デフォルト白
    pub vertex_color: [f32; 4],
}

impl GpuVertex {
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 6]>() as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 8]>() as wgpu::BufferAddress,
                    shader_location: 9,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 12]>() as wgpu::BufferAddress,
                    shader_location: 10,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        }
    }
}

/// シェーディングモデルID。材質チャネルの値から特殊シェーディングを推定していた旧 sentinel 方式
/// （material.w を発光と髪/瞳/水タグに兼用・material.z の符号で肌/透過を判定）を廃し、この明示IDで
/// 分岐する。pbr.wgsl の M_* 定数と必ず一致させること。
pub const MODEL_STANDARD: f32 = 0.0; // 革/金属/ゴム/布/石/木/プラ/環境（metallic+roughness+albedo+emissive のみ）
pub const MODEL_SKIN: f32 = 1.0; // 肌（SSS＋全身濡れfloor＋clearcoat）
pub const MODEL_HAIR: f32 = 2.0; // 髪（異方性ハイライト）
pub const MODEL_EYE: f32 = 3.0; // 瞳（角膜＝低roughの鋭い反射）
pub const MODEL_WATER: f32 = 4.0; // 水（material.x=粘性。視線依存の薄い透過）
pub const MODEL_FLUID: f32 = 5.0; // 濃い液(スライム/霧/ガラス壁など)。透過度=color.a直結
pub const MODEL_GLASS: f32 = 6.0; // 誘電体ガラス（material.z=transmission量・正値）
pub const MODEL_JELLY: f32 = 7.0; // ゼリー/肉触手（SSS半透明・全身濡れfloorは無し）
pub const MODEL_GEL: f32 = 8.0; // ゲル/スライム体（柔らかい半透明カラーゲル・低スペキュラ・色付きフレネル縁・屈折なし）
/// 薄膜干渉（シャボン玉/油膜/貝殻/チタンの焼き色/曜変天目の暈）。
///
/// 色が「そこに在る」のではなく「**見た角度に生まれる**」材質。顔料ではないので、
/// ⚠ albedo をいくら虹色にしても再現できない（動かしても色が変わらない＝一目で嘘と分かる）。
///
/// チャンネルの意味（seimei の作法どおり、モデルごとに変わる）:
/// - `material.z` = 膜厚のスケール。0 なら干渉なし＝ただの標準材に落ちる
/// - `albedo テクスチャの a` = 膜厚マップ。「どこに膜が乗っているか」をここで描く
///   （全面へ一律に乗せると油膜、斑に乗せると曜変、縁だけなら貝殻）。
///   透け具合ではないので、0 の所も本体は不透明のまま残る。透かすなら `color` の a
pub const MODEL_IRIDESCENT: f32 = 9.0;

/// 焼き込み済み照明。vertex_color に事前計算した輝度（ラジオシティの焼き込み等）を
/// 持たせ、ランタイムの光・影・環境・リムを一切掛けずにそのまま出す unlit 経路。
///
/// ⚠ 掛けると二重照明になる。焼いた絵をそのまま見せるための材質なので、
/// ライトを足しても「明るくならない」のが正しい振る舞い。
pub const MODEL_BAKED: f32 = 10.0;

/// アニメ調（VRM の MToon 相当）。明るい側と影の側の2色を、主光との角度で塗り分ける。
/// 最後に ACES を掛けない＝作者が塗った色（白は白）がそのまま出る。
///
/// チャンネルの意味（seimei の作法どおり、このモデルだけ変わる）:
/// - `color` = 明るい側の色（テクスチャに掛ける）。a は不透明度
/// - `material.xyz` = 影の側の色（テクスチャに掛ける）
/// - `material.w` = 影の境目 [lo, hi] を [`pack_toon_band`] で詰めた値。主光との内積 N·L が lo 以下で影、
///   hi 以上で明るい側、間はなめらかに移る（lo == hi ならくっきり）
///
/// 影の境目は最初の平行光（主光）で決める。他の平行光は明るい側の色を足すだけ、環境光は明るい側の色に掛けて足す。
pub const MODEL_TOON: f32 = 11.0;

/// [`MODEL_TOON`] の影の境目が取れる範囲（N·L の上で。区間は N·L の範囲 [-1, 1] をはみ出してよい）。
pub const TOON_BAND_RANGE: (f32, f32) = (-2.0, 2.0);
/// 影の境目の lo・hi を何段に刻むか。★pbr.wgsl の `TOON_BAND_LEVELS` と同じ値にする（テストで確かめる）。
/// 2 つを `lo の段 × 段数 + hi の段` で 1 つの f32 に詰める＝段数の 2 乗が 2^24（f32 が整数を正確に持てる上限）以下。
pub const TOON_BAND_LEVELS: f32 = 1024.0;

/// 影の境目 [lo, hi] を `material.w` に詰める（[`MODEL_TOON`] 用）。範囲外は端で止める。
pub fn pack_toon_band(lo: f32, hi: f32) -> f32 {
    let (min, max) = TOON_BAND_RANGE;
    let step = |v: f32| (((v.clamp(min, max) - min) / (max - min)) * (TOON_BAND_LEVELS - 1.0)).round();
    step(lo) * TOON_BAND_LEVELS + step(hi)
}

/// [`pack_toon_band`] の逆（pbr.wgsl の `unpack_toon_band` と同じ計算。テスト用）。
#[cfg(test)]
fn unpack_toon_band(w: f32) -> (f32, f32) {
    let (min, max) = TOON_BAND_RANGE;
    let lo = (w / TOON_BAND_LEVELS).floor();
    let hi = w - lo * TOON_BAND_LEVELS;
    let back = |q: f32| min + q / (TOON_BAND_LEVELS - 1.0) * (max - min);
    (back(lo), back(hi))
}

/// インスタンスデータ（要素ごとの変換・色・マテリアル）
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct InstanceData {
    /// モデル行列
    pub model: [[f32; 4]; 4],
    /// 色（RGBA）
    pub color: [f32; 4],
    /// マテリアル [metallic(水/粘液は粘性), roughness, sss(肌/ゼリー)又はtransmission(ガラス), emissive]
    pub material: [f32; 4],
    /// シェーディングモデルID（MODEL_* 定数。各シェーダの switch と一致させる）
    pub model_id: f32,
}

impl InstanceData {
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<InstanceData>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 4]>() as wgpu::BufferAddress,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 8]>() as wgpu::BufferAddress,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 12]>() as wgpu::BufferAddress,
                    shader_location: 6,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[[f32; 4]; 4]>() as wgpu::BufferAddress,
                    shader_location: 7,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: (std::mem::size_of::<[[f32; 4]; 4]>() + std::mem::size_of::<[f32; 4]>()) as wgpu::BufferAddress,
                    shader_location: 8,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    // model + color + material の直後（64 + 16 + 16 = 96B）
                    offset: (std::mem::size_of::<[[f32; 4]; 4]>() + std::mem::size_of::<[f32; 8]>()) as wgpu::BufferAddress,
                    shader_location: 11,
                    format: wgpu::VertexFormat::Float32,
                },
            ],
        }
    }

    pub fn identity(color: [f32; 4]) -> Self {
        Self {
            model: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            color,
            material: [0.0, 0.5, 0.0, 0.0],
            model_id: MODEL_STANDARD,
        }
    }

    pub fn identity_with_material(color: [f32; 4], metallic: f32, roughness: f32) -> Self {
        Self {
            model: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            color,
            material: [metallic, roughness, 0.0, 0.0],
            model_id: MODEL_STANDARD,
        }
    }

    pub fn from_transform(
        position: [f32; 3],
        rotation_deg: f32,
        scale: [f32; 3],
        color: [f32; 4],
    ) -> Self {
        let r = rotation_deg.to_radians();
        let (sin_r, cos_r) = r.sin_cos();
        let [sx, sy, sz] = scale;
        let [tx, ty, tz] = position;
        Self {
            model: [
                [sx * cos_r,  sx * sin_r,  0.0, 0.0],
                [-sy * sin_r, sy * cos_r,  0.0, 0.0],
                [0.0,         0.0,         sz,  0.0],
                [tx,          ty,          tz,  1.0],
            ],
            color,
            material: [0.0, 0.5, 0.0, 0.0],
            model_id: MODEL_STANDARD,
        }
    }

    pub fn from_transform_with_material(
        position: [f32; 3],
        rotation_deg: f32,
        scale: [f32; 3],
        color: [f32; 4],
        metallic: f32,
        roughness: f32,
    ) -> Self {
        let mut inst = Self::from_transform(position, rotation_deg, scale, color);
        inst.material = [metallic, roughness, 0.0, 0.0];
        inst
    }
}

/// 線分用GPU頂点データ
///
/// `width` は線幅（画面 px）。0 または 1 以下は従来どおり 1px の LineList で描く。
/// 1 を超える線分（2 頂点のどちらかが 1 を超える）は、画面上の四角形に展開して描く
/// （[`LineVertex::wide_layout`]）。幅はズームに依らず一定の px（CAD の線幅表示と同じ）。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LineVertex {
    pub position: [f32; 3],
    pub color: [f32; 4],
    pub width: f32,
}

impl LineVertex {
    /// 1px の線の頂点
    pub fn new(position: [f32; 3], color: [f32; 4]) -> Self {
        Self { position, color, width: 1.0 }
    }

    /// 線幅（px）を指定した頂点
    pub fn with_width(position: [f32; 3], color: [f32; 4], width: f32) -> Self {
        Self { position, color, width }
    }

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<LineVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 7]>() as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32,
                },
            ],
        }
    }

    /// 太線用: LineList と同じ並びのバッファを、**2 頂点 = 1 インスタンス**として読む。
    /// 始点が location 0..2、終点が location 3..5。頂点数は増えない。
    pub fn wide_layout() -> wgpu::VertexBufferLayout<'static> {
        const V: u64 = std::mem::size_of::<LineVertex>() as u64;
        const P: u64 = std::mem::size_of::<[f32; 3]>() as u64;
        const W: u64 = std::mem::size_of::<[f32; 7]>() as u64;
        wgpu::VertexBufferLayout {
            array_stride: V * 2,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute { offset: 0, shader_location: 0, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: P, shader_location: 1, format: wgpu::VertexFormat::Float32x4 },
                wgpu::VertexAttribute { offset: W, shader_location: 2, format: wgpu::VertexFormat::Float32 },
                wgpu::VertexAttribute { offset: V, shader_location: 3, format: wgpu::VertexFormat::Float32x3 },
                wgpu::VertexAttribute { offset: V + P, shader_location: 4, format: wgpu::VertexFormat::Float32x4 },
                wgpu::VertexAttribute { offset: V + W, shader_location: 5, format: wgpu::VertexFormat::Float32 },
            ],
        }
    }
}

/// LineList の頂点列を「1px の線」と「太線」に振り分ける。線分（2 頂点）単位で、
/// どちらかの端の `width` が 1 を超えれば太線。太線が無ければコピーせず元を返す。
/// 端数の 1 頂点は LineList と同じく描かれないが、細線側に残す。
pub fn split_line_widths(vertices: &[LineVertex]) -> (std::borrow::Cow<'_, [LineVertex]>, Vec<LineVertex>) {
    let is_wide = |s: &[LineVertex]| s.len() == 2 && (s[0].width > 1.0 || s[1].width > 1.0);
    if !vertices.chunks(2).any(is_wide) {
        return (std::borrow::Cow::Borrowed(vertices), Vec::new());
    }
    let (mut thin, mut wide) = (Vec::new(), Vec::new());
    for seg in vertices.chunks(2) {
        if is_wide(seg) { wide.extend_from_slice(seg) } else { thin.extend_from_slice(seg) }
    }
    (std::borrow::Cow::Owned(thin), wide)
}

#[cfg(test)]
mod line_width_tests {
    use super::*;
    use std::borrow::Cow;

    fn v(width: f32) -> LineVertex {
        LineVertex::with_width([width, 0.0, 0.0], [1.0; 4], width)
    }

    #[test]
    fn thin_only_is_borrowed_as_is() {
        let lines = [v(0.0), v(1.0), LineVertex::new([0.0; 3], [1.0; 4]), v(0.5)];
        let (thin, wide) = split_line_widths(&lines);
        assert!(matches!(thin, Cow::Borrowed(_)));
        assert!(wide.is_empty());
    }

    /// 片端でも 1 を超えれば線分ごと太線へ。順序は保つ。端数の 1 頂点は細線側。
    #[test]
    fn splits_per_segment_keeping_order() {
        let lines = [v(1.0), v(1.0), v(3.0), v(1.0), v(0.0), v(0.0), v(1.0), v(2.0), v(9.0)];
        let (thin, wide) = split_line_widths(&lines);
        assert_eq!(&*thin, &[v(1.0), v(1.0), v(0.0), v(0.0), v(9.0)]);
        assert_eq!(wide, vec![v(3.0), v(1.0), v(1.0), v(2.0)]);
    }

    #[test]
    fn wide_layout_reads_two_vertices_per_instance() {
        let l = LineVertex::wide_layout();
        assert_eq!(l.array_stride, 2 * std::mem::size_of::<LineVertex>() as u64);
        assert_eq!(std::mem::size_of::<LineVertex>(), 32);
    }
}

#[cfg(test)]
mod toon_band_tests {
    use super::*;

    /// 詰めて戻すと、段の幅（4/1023 ≒ 0.004）の半分以内で元に戻る。端・逆順・同じ値でも。
    #[test]
    fn round_trips_within_half_a_step() {
        let half = (TOON_BAND_RANGE.1 - TOON_BAND_RANGE.0) / (TOON_BAND_LEVELS - 1.0) / 2.0 + 1e-6;
        for (lo, hi) in [(-0.1, 0.1), (-1.0, 1.0), (0.3, 0.3), (-2.0, 2.0), (0.8, -0.8), (0.0, 0.73)] {
            let (a, b) = unpack_toon_band(pack_toon_band(lo, hi));
            assert!((a - lo).abs() <= half && (b - hi).abs() <= half, "({lo}, {hi}) -> ({a}, {b})");
        }
        assert_eq!(unpack_toon_band(pack_toon_band(-9.0, 9.0)), TOON_BAND_RANGE, "範囲外は端で止める");
    }

    /// 詰めた値は f32 が正確に持てる整数に収まる（はみ出すと hi の段が丸めで隣へずれる）。
    #[test]
    fn packed_value_is_an_exact_integer() {
        let top = pack_toon_band(TOON_BAND_RANGE.1, TOON_BAND_RANGE.1);
        assert!(top < (1u32 << 24) as f32);
        assert_eq!(top, top.round());
    }

    /// シェーダの段数と範囲が Rust 側と同じ（片方だけ変えると影の境目が化ける）。
    #[test]
    fn shader_uses_the_same_band_constants() {
        let src = crate::pipeline::SHADER_SOURCE;
        assert!(src.contains(&format!("const TOON_BAND_LEVELS: f32 = {:.1};", TOON_BAND_LEVELS)), "TOON_BAND_LEVELS");
        assert!(src.contains(&format!("const TOON_BAND_MIN: f32 = {:.1};", TOON_BAND_RANGE.0)), "TOON_BAND_MIN");
        assert!(src.contains(&format!("const TOON_BAND_MAX: f32 = {:.1};", TOON_BAND_RANGE.1)), "TOON_BAND_MAX");
        assert!(src.contains(&format!("const M_TOON: i32 = {};", MODEL_TOON as i32)), "M_TOON");
    }
}

//! 周りの景色（金属や艶のある物に映り込む空・地面・部屋）。
//!
//! 方向ごとの明るさを立方体の 6 面に焼き、粗い面ほどぼけて映るぶんを段ごとに先にぼかしておく。
//! 描く側（`shaders/pbr.wgsl` の `environment`）は、映る向きと粗さで 1 回引くだけで済む。
//!
//! - 明るさは全方向の平均が 1 になるように揃える。実際の明るさは `update_lights` の環境光が決める。
//! - 粗さ 1 の段は「面の向きへ余弦で集めた明るさ」と同じ式になる。つや消しの面が受ける環境光にも使う。
//! - 焼くのは CPU。浮動小数のテクスチャへ描けない WebGL2 でも同じ絵になる。

use glam::{Vec2, Vec3};
use half::f16;
use std::f32::consts::PI;
use std::sync::OnceLock;

/// 一番細かい段の、1 面の辺（px）
const SIZE: usize = 128;
/// 段の数。粗さ 0（鏡）から 1 までを等分する。`pbr.wgsl` の `ENV_LAST_LOD` はこれより 1 小さい
const LEVELS: usize = 6;
/// 立方体の面の数。並びはテクスチャの層の順（+X −X +Y −Y +Z −Z）
const FACES: usize = 6;
/// 1 画素をぼかすのに集める向きの数
const RAYS: usize = 64;
/// 明るさを揃えるときの RGB の重み
const LUMINANCE: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);

/// 周りの景色。[`Renderer::set_environment`](crate::Renderer::set_environment) に渡すと、
/// `QualitySettings::ibl` が ON の間、金属や艶のある物に映り込む。
///
/// ```no_run
/// # let mut renderer: seimei::Renderer = todo!();
/// // 天井に明かりのある部屋
/// let room = seimei::Environment::from_fn(|[_, _, up]| if up > 0.8 { [5.0, 4.8, 4.5] } else { [0.4; 3] });
/// renderer.set_environment(&room);
/// ```
#[derive(Clone)]
pub struct Environment {
    /// 粗さの段（0 = 鏡に映る絵、最後 = 粗さ 1）
    levels: Vec<Cube>,
}

impl Environment {
    /// 方向（Z が上の単位ベクトル）ごとの明るさ（リニア）から作る。
    ///
    /// 太陽のような小さくて強い光は入れず、`update_lights` の光源で渡すこと。平均に引きずられて
    /// 景色のほかの所が暗くなり、光源のハイライトとも二重になる。
    pub fn from_fn(radiance: impl Fn([f32; 3]) -> [f32; 3]) -> Self {
        Self::bake(SIZE, radiance)
    }

    /// `size` = 一番細かい段の、1 面の辺（px）
    fn bake(size: usize, radiance: impl Fn([f32; 3]) -> [f32; 3]) -> Self {
        let mut sharp = Cube::from_fn(size, |d| {
            // max / min は NaN も受け止める
            Vec3::from(radiance(d.to_array()).map(|c| c.max(0.0).min(f16::MAX.to_f32())))
        });
        sharp.normalize();
        // 元の絵を半分ずつ縮めた列。広くぼかす段ほど縮めた方から拾う（少ない向きでもざらつかない）
        let mut shrunk = vec![sharp];
        while let Some(half) = shrunk.last().and_then(Cube::half) {
            shrunk.push(half);
        }
        let blurred: Vec<Cube> = (1..LEVELS)
            .map(|level| blur(&shrunk, size >> level, level as f32 / (LEVELS - 1) as f32))
            .collect();
        shrunk.truncate(1);
        shrunk.extend(blurred);
        Self { levels: shrunk }
    }

    /// 既定の景色。焼くのは 1 回だけ
    pub(crate) fn shared_default() -> &'static Self {
        static DEFAULT: OnceLock<Environment> = OnceLock::new();
        DEFAULT.get_or_init(Self::default)
    }

    /// 景色を入れるテクスチャ（中身は [`Self::write`] で入れる）
    pub(crate) fn create_texture(device: &wgpu::Device) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Environment Cube"),
            size: Self::extent(SIZE),
            mip_level_count: LEVELS as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    pub(crate) fn write(&self, queue: &wgpu::Queue, texture: &wgpu::Texture) {
        for (level, cube) in self.levels.iter().enumerate() {
            let texels: Vec<[u16; 4]> =
                cube.texels.iter().map(|c| c.extend(1.0).to_array().map(|v| f16::from_f32(v).to_bits())).collect();
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { mip_level: level as u32, ..texture.as_image_copy() },
                bytemuck::cast_slice(&texels),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some((cube.size * size_of::<[u16; 4]>()) as u32),
                    rows_per_image: Some(cube.size as u32),
                },
                Self::extent(cube.size),
            );
        }
    }

    fn extent(size: usize) -> wgpu::Extent3d {
        wgpu::Extent3d { width: size as u32, height: size as u32, depth_or_array_layers: FACES as u32 }
    }
}

impl Default for Environment {
    /// 薄曇りの屋外
    fn default() -> Self {
        Self::from_fn(overcast)
    }
}

/// 薄曇りの屋外の明るさ: 地平ほど明るい空、少し明るい日の側、地平の街並み、暗い地面。
///
/// 街並みは、縦の円柱や柱に明暗の筋を出すために置く。空と地面だけだと横を向いた面に変化が無く、
/// 金属の配管がのっぺりした灰色になる。
fn overcast(d: [f32; 3]) -> [f32; 3] {
    const ZENITH: Vec3 = Vec3::new(0.70, 0.74, 0.80);
    const HORIZON: Vec3 = Vec3::new(1.55, 1.54, 1.52);
    const GLOW: Vec3 = Vec3::new(1.10, 1.045, 0.945);
    /// 日の側（単位ベクトル）。既定の光源と同じ方角
    const SUN_SIDE: Vec3 = Vec3::new(0.62, -0.62, 0.48);
    const TOWN: Vec3 = Vec3::splat(0.46);
    const GROUND_FAR: Vec3 = Vec3::new(0.34, 0.33, 0.31);
    const GROUND_NEAR: Vec3 = Vec3::new(0.10, 0.10, 0.095);
    /// 地平線と屋根の輪郭のぼけ幅（向きの Z）
    const SOFTNESS: f32 = 0.05;

    let d = Vec3::from(d);
    let edge = |above: f32| {
        let t = ((above / SOFTNESS + 1.0) * 0.5).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let sky = HORIZON.lerp(ZENITH, d.z.max(0.0).sqrt()) + GLOW * d.dot(SUN_SIDE).max(0.0).powi(4);
    let ground = GROUND_FAR.lerp(GROUND_NEAR, (-d.z).max(0.0).sqrt());
    // 屋根の高さ（向きの Z）は、方角ごとに緩く変える
    let turn = d.y.atan2(d.x);
    let wave = |waves: f32, shift: f32| (turn * waves + shift).sin();
    let roof = (0.10 + 0.08 * wave(2.0, 0.6) + 0.06 * wave(3.0, 2.1) + 0.03 * wave(7.0, 4.0)).max(0.0);
    ground.lerp(TOWN.lerp(sky, edge(d.z - roof)), edge(d.z)).to_array()
}

/// 立方体 6 面ぶんの明るさ
#[derive(Clone)]
struct Cube {
    size: usize,
    texels: Vec<Vec3>,
}

impl Cube {
    fn from_fn(size: usize, color: impl Fn(Vec3) -> Vec3) -> Self {
        let texels = centers(size).map(|(face, p)| color(direction(face, p).normalize())).collect();
        Self { size, texels }
    }

    /// 縦横を半分にした物（2x2 の平均）。1 px の物はもう縮まない
    fn half(&self) -> Option<Self> {
        let size = self.size / 2;
        (size > 0).then(|| Self {
            size,
            texels: (0..FACES * size * size)
                .map(|i| {
                    let (face, y, x) = (i / (size * size), i / size % size, i % size);
                    let at = |dx, dy| self.texels[self.index(face, x * 2 + dx, y * 2 + dy)];
                    (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) / 4.0
                })
                .collect(),
        })
    }

    /// 全方向の平均の明るさを 1 にする（色みは残す）。真っ黒ならそのまま
    fn normalize(&mut self) {
        let (mut sum, mut area) = (0.0, 0.0);
        for ((face, p), color) in centers(self.size).zip(&self.texels) {
            // 面の端の画素ほど、受け持つ向きの広さが小さい
            let a = direction(face, p).length().powi(-3);
            sum += color.dot(LUMINANCE) * a;
            area += a;
        }
        if sum > 0.0 {
            self.texels.iter_mut().for_each(|c| *c = (*c * (area / sum)).min(Vec3::splat(f16::MAX.to_f32())));
        }
    }

    fn index(&self, face: usize, x: usize, y: usize) -> usize {
        (face * self.size + y) * self.size + x
    }

    /// 向き `d` の明るさ（面の中だけで隣の画素と混ぜる）
    fn sample(&self, d: Vec3) -> Vec3 {
        let (face, p) = face_of(d);
        let last = (self.size - 1) as f32;
        let p = ((p + 1.0) * 0.5 * self.size as f32 - 0.5).clamp(Vec2::ZERO, Vec2::splat(last));
        let (x, y) = (p.x as usize, p.y as usize);
        let (x1, y1) = ((x + 1).min(self.size - 1), (y + 1).min(self.size - 1));
        let f = p.fract();
        let at = |x, y| self.texels[self.index(face, x, y)];
        at(x, y).lerp(at(x1, y), f.x).lerp(at(x, y1).lerp(at(x1, y1), f.x), f.y)
    }
}

/// 全画素の（面, 面の中の位置 −1..1）。並びは [`Cube::texels`] と同じ
fn centers(size: usize) -> impl Iterator<Item = (usize, Vec2)> {
    let at = move |i: usize| (i as f32 + 0.5) / size as f32 * 2.0 - 1.0;
    (0..FACES * size * size).map(move |i| (i / (size * size), Vec2::new(at(i % size), at(i / size % size))))
}

/// 面 `face` の位置 `p` が指す向き（長さは 1 以上）。立方体テクスチャの約束に合わせる
fn direction(face: usize, p: Vec2) -> Vec3 {
    match face {
        0 => Vec3::new(1.0, -p.y, -p.x),
        1 => Vec3::new(-1.0, -p.y, p.x),
        2 => Vec3::new(p.x, 1.0, p.y),
        3 => Vec3::new(p.x, -1.0, -p.y),
        4 => Vec3::new(p.x, -p.y, 1.0),
        _ => Vec3::new(-p.x, -p.y, -1.0),
    }
}

/// [`direction`] の逆
fn face_of(d: Vec3) -> (usize, Vec2) {
    let a = d.abs();
    let (face, x, y, depth) = if a.x >= a.y && a.x >= a.z {
        if d.x > 0.0 { (0, -d.z, -d.y, a.x) } else { (1, d.z, -d.y, a.x) }
    } else if a.y >= a.z {
        if d.y > 0.0 { (2, d.x, d.z, a.y) } else { (3, d.x, -d.z, a.y) }
    } else if d.z > 0.0 {
        (4, d.x, -d.y, a.z)
    } else {
        (5, -d.x, -d.y, a.z)
    };
    (face, Vec2::new(x, y) / depth)
}

/// 粗さ `roughness` の面に映るぶんへぼかす。`source` は元の絵と、それを半分ずつ縮めた列
fn blur(source: &[Cube], size: usize, roughness: f32) -> Cube {
    let rays = rays(roughness, source[0].size);
    Cube::from_fn(size, |d| {
        let (x, y) = d.any_orthonormal_pair();
        rays.iter().map(|r| source[r.level].sample(x * r.to.x + y * r.to.y + d * r.to.z) * r.weight).sum()
    })
}

/// 集める向き 1 本
struct Ray {
    /// 映る向きを Z とした向き
    to: Vec3,
    /// 重み（全部で 1）
    weight: f32,
    /// 元の絵をどこまで縮めた物から拾うか
    level: usize,
}

/// 粗さ `roughness` の面（GGX）が明るさを集める向き。見る人は映る向きの正面に居るとみなす。
/// `size` = 元の絵の、1 面の辺（px）
fn rays(roughness: f32, size: usize) -> Vec<Ray> {
    let a2 = roughness.powi(4);
    // 元の絵の 1 画素が受け持つ広さ（立体角）
    let texel = 4.0 * PI / (FACES * size * size) as f32;
    let mut rays: Vec<Ray> = (0..RAYS)
        .filter_map(|i| {
            // 面の細かい凹凸の向きを、広がりに沿ってむらなく選ぶ
            let u = (i as f32 + 0.5) / RAYS as f32;
            let turn = 2.0 * PI * ((i as u32).reverse_bits() as f32 / u32::MAX as f32);
            let cos2 = (1.0 - u) / (1.0 + (a2 - 1.0) * u);
            let (cos, sin) = (cos2.sqrt(), (1.0 - cos2).sqrt());
            let to = 2.0 * cos * Vec3::new(sin * turn.cos(), sin * turn.sin(), cos) - Vec3::Z;
            // 向きの選ばれやすさ（GGX の密度 / 4）から、1 本が受け持つ広さを出す
            let spread = cos2 * (a2 - 1.0) + 1.0;
            let area = 4.0 * PI * spread * spread / (a2 * RAYS as f32);
            let level = (0.5 * (area / texel).log2()).round().clamp(0.0, size.ilog2() as f32) as usize;
            (to.z > 0.0).then_some(Ray { to, weight: to.z, level })
        })
        .collect();
    let total: f32 = rays.iter().map(|r| r.weight).sum();
    rays.iter_mut().for_each(|r| r.weight /= total);
    rays
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 段の数だけ縮められる一番小さい絵。テストを軽くする
    const SMALL: usize = 1 << LEVELS;

    fn texels(e: &Environment) -> impl Iterator<Item = Vec3> {
        e.levels.iter().flat_map(|c| c.texels.iter().copied())
    }

    #[test]
    fn face_and_direction_are_inverse() {
        for (face, p) in centers(8) {
            let (f, q) = face_of(direction(face, p).normalize());
            assert_eq!(f, face);
            assert!(p.distance(q) < 1e-5, "面 {face}: {p} → {q}");
        }
    }

    /// 明るさは景色の描き方（単位）によらず平均 1。一様な景色はどの段でもちょうど 1
    #[test]
    fn brightness_is_normalized() {
        let flat = Environment::bake(SMALL, |_| [250.0; 3]);
        assert!(texels(&flat).all(|c| (c - Vec3::ONE).abs().max_element() < 1e-3));
        let black = Environment::bake(SMALL, |_| [0.0; 3]);
        assert!(texels(&black).all(|c| c == Vec3::ZERO));
    }

    /// 上半分だけ明るい景色なら、つや消しの面が受ける明るさは (1 + 上向きの度合い) になる
    #[test]
    fn roughest_level_is_diffuse_light() {
        let sky = Environment::bake(SMALL, |d| [if d[2] > 0.0 { 1.0 } else { 0.0 }; 3]);
        let last = &sky.levels[LEVELS - 1];
        for ((face, p), got) in centers(last.size).zip(&last.texels) {
            let want = 1.0 + direction(face, p).normalize().z;
            assert!((got.x - want).abs() < 0.07, "面 {face} {p}: {} / {want}", got.x);
        }
    }

    /// 粗い面ほどぼけて映る（明暗の差が段ごとに縮む）
    #[test]
    fn rougher_levels_are_blurrier() {
        let stripes = Environment::bake(SMALL, |d| [if (d[0] * 12.0).sin() > 0.0 { 1.0 } else { 0.0 }; 3]);
        let contrast: Vec<f32> = stripes
            .levels
            .iter()
            .map(|c| {
                let reds = || c.texels.iter().map(|t| t.x);
                reds().fold(f32::MIN, f32::max) - reds().fold(f32::MAX, f32::min)
            })
            .collect();
        assert!(contrast.windows(2).all(|w| w[1] < w[0]), "{contrast:?}");
    }

    /// 壊れた値が混じっても、半精度に収まる 0 以上の値だけが残る
    #[test]
    fn broken_values_are_cleaned() {
        let e = Environment::bake(SMALL, |d| if d[0] > 0.9 { [f32::NAN, f32::INFINITY, -1.0] } else { [1.0; 3] });
        assert!(texels(&e).all(|c| c.min_element() >= 0.0 && c.max_element() <= f16::MAX.to_f32()));
    }

    /// シェーダの段の番号は、焼く段の数と揃っていること
    #[test]
    fn shader_knows_the_last_level() {
        let line = format!("const ENV_LAST_LOD: f32 = {:.1};", (LEVELS - 1) as f32);
        assert!(crate::SHADER_SOURCE.contains(&line), "pbr.wgsl に `{line}` が無い");
    }
}

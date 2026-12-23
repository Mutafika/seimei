//! 周りの景色の映り込み（品質設定の `ibl`）を、実 GPU で描いて確かめる。

mod common;

use common::{camera, center, differ, draw, gpu, plain, renderer, Gpu, N, WHITE};
use glam::{Mat4, Vec3};
use seimei::math::Point3;
use seimei::{
    Camera, Environment, InstanceData, QualityPreset, QualitySettings, Renderer, MODEL_BAKED, MODEL_EYE, MODEL_FLUID,
    MODEL_GEL, MODEL_HAIR, MODEL_JELLY, MODEL_SKIN, MODEL_STANDARD, MODEL_TOON, MODEL_WATER,
};

const MIRROR: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
/// 光源を消したときの環境光の明るさ
const AMBIENT: f32 = 0.25;

fn reflective() -> QualitySettings {
    QualitySettings { ibl: true, ..plain() }
}

/// 向き `dir` から原点を見るカメラ
fn from(dir: Vec3) -> Camera {
    let p = dir.normalize().as_dvec3() * 400.0;
    Camera { position: Point3::new(p.x, p.y, p.z), ..camera(400.0) }
}

/// 環境光だけの場面。球と箱を登録してある
fn scene(g: &Gpu, quality: QualitySettings) -> Renderer {
    let mut r = renderer(g, quality);
    r.update_lights([AMBIENT; 3], &[], false);
    r.add_mesh("ball", &seimei::procedural::sphere(100.0, 64, 48), None);
    r.add_mesh("box", &seimei::procedural::cube(200.0), None);
    r
}

/// 原点に置いた物 1 つを `view` から描く
fn shot(r: &mut Renderer, view: Vec3, mesh: &str, model: Mat4, material: [f32; 4], model_id: f32) -> Vec<u8> {
    let instance = InstanceData { model: model.to_cols_array_2d(), material, model_id, ..InstanceData::identity(WHITE) };
    draw(r, &from(view), &[(mesh.to_string(), instance)])
}

fn ball(r: &mut Renderer, material: [f32; 4], model_id: f32) -> Vec<u8> {
    shot(r, Vec3::NEG_Y, "ball", Mat4::IDENTITY, material, model_id)
}

/// 真ん中の列の、行 `rows` の明るさの平均
fn brightness(img: &[u8], rows: std::ops::Range<u32>) -> f32 {
    let n = rows.len() as f32;
    rows.map(|y| img[((y * N + N / 2) * 4 + 1) as usize] as f32).sum::<f32>() / n
}

/// 一番大きい画素の差
fn max_difference(a: &[u8], b: &[u8]) -> u8 {
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap()
}

/// 明るさ `v`（リニア）が画面に出るときの値（`pbr.wgsl` の ACES とガンマ）
fn shown(v: f32) -> f32 {
    ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0
}

/// 向きをそのまま色にした景色で、鏡に正しい向きが映ること（面の並び・左右・上下の取り違えを見張る）
#[test]
fn mirrors_show_the_right_direction() {
    let Some(g) = gpu() else { return };
    let mut r = scene(&g, reflective());
    // 平均の明るさが 1 に揃うので、向き d には 1 + d が見える
    r.set_environment(&Environment::from_fn(|d| d.map(|c| 0.5 + 0.5 * c)));
    let mut check = |view: Vec3, mesh: &str, model: Mat4, seen: Vec3| {
        let got = center(&shot(&mut r, view, mesh, model, MIRROR, MODEL_STANDARD));
        let want = ((Vec3::ONE + seen.normalize()) * AMBIENT).to_array().map(shown);
        let near = got.iter().zip(want).all(|(g, w)| (*g as f32 - w).abs() < 5.0);
        assert!(near, "{view} から見た {mesh} に {seen} が映らない: {got:?} / {want:?}");
    };
    // 球の真ん中には、見ている自分の向きが映る
    for x in [-1.0, 0.2, 1.0] {
        for y in [-1.0, 0.3, 1.0] {
            for z in [-1.0, 0.1, 1.0] {
                let view = Vec3::new(x, y, z);
                check(view, "ball", Mat4::IDENTITY, view);
            }
        }
    }
    // 45 度に傾けた板は、上と右を映す
    let slant = std::f32::consts::FRAC_PI_4;
    check(Vec3::NEG_Y, "box", Mat4::from_rotation_x(slant) * Mat4::from_scale(Vec3::new(1.0, 1.0, 0.01)), Vec3::Z);
    check(Vec3::NEG_Y, "box", Mat4::from_rotation_z(slant) * Mat4::from_scale(Vec3::new(1.0, 0.01, 1.0)), Vec3::X);
}

/// 金属が黒く沈まず、上に空・下に地面が映る。後処理（HDR）を通しても同じ
#[test]
fn metal_shows_sky_and_ground() {
    let Some(g) = gpu() else { return };
    for quality in [plain(), QualitySettings::from_preset(QualityPreset::High)] {
        let shot = |ibl| ball(&mut scene(&g, QualitySettings { ibl, ..quality.clone() }), [1.0, 0.3, 0.0, 0.0], MODEL_STANDARD);
        let (off, on) = (shot(false), shot(true));
        let (top, bottom) = (N * 3 / 8..N / 2, N / 2..N * 5 / 8);
        let name = quality.preset;
        assert!(brightness(&on, top.clone()) > brightness(&off, top.clone()) + 50.0, "{name:?}: 金属が暗いまま");
        assert!(brightness(&on, top) > brightness(&on, bottom) + 30.0, "{name:?}: 空と地面の差が無い");
    }
}

/// どの向きも同じ明るさの景色なら、つや消しの物と、自前の艶を持つ材（肌・髪・瞳・ゼリー）は ON でも OFF でも変わらない
#[test]
fn even_surroundings_change_nothing_but_gloss() {
    let Some(g) = gpu() else { return };
    let (mut off, mut on) = (scene(&g, plain()), scene(&g, reflective()));
    on.set_environment(&Environment::from_fn(|_| [3.0; 3]));
    let mut pair = |model_id| {
        let material = [0.0, 1.0, 0.0, 0.0];
        (ball(&mut off, material, model_id), ball(&mut on, material, model_id))
    };
    // 縁は見ない: OFF の標準材は、縁へ寄るほど環境光が消えて黒ずむ（ON では黒ずまない）
    let (a, b) = pair(MODEL_STANDARD);
    assert!(max_difference(&center(&a), &center(&b)) <= 6, "つや消しの明るさが変わる: {:?} → {:?}", center(&a), center(&b));
    for model_id in [MODEL_SKIN, MODEL_HAIR, MODEL_EYE, MODEL_JELLY] {
        let (a, b) = pair(model_id);
        let d = max_difference(&a, &b);
        assert!(d <= 1, "モデル {model_id}: 最大 {d} 階調違う");
    }
}

/// 照明を自前で決める材（アニメ調・焼き込み・水・濃い液・ゲル）には映り込みも向きの付いた環境光も掛けない
#[test]
fn self_lit_models_are_untouched() {
    let Some(g) = gpu() else { return };
    let (mut off, mut on) = (scene(&g, plain()), scene(&g, reflective()));
    for model_id in [MODEL_TOON, MODEL_BAKED, MODEL_WATER, MODEL_FLUID, MODEL_GEL] {
        let material = [0.3, 0.3, 0.3, 0.0];
        let d = differ(&ball(&mut off, material, model_id), &ball(&mut on, material, model_id));
        assert_eq!(d, 0, "モデル {model_id} の絵が変わる");
    }
}

/// 切れば元の絵に戻る。切ってある間に景色を入れても絵は変わらない
#[test]
fn switching_off_restores_the_picture() {
    let Some(g) = gpu() else { return };
    let metal = |r: &mut Renderer| ball(r, [1.0, 0.3, 0.0, 0.0], MODEL_STANDARD);
    let mut r = scene(&g, plain());
    let before = metal(&mut r);
    r.set_environment(&Environment::default());
    assert_eq!(differ(&before, &metal(&mut r)), 0, "OFF なのに景色が映る");
    r.set_quality(reflective()).unwrap();
    assert!(differ(&before, &metal(&mut r)) > 0, "ON にしても映らない");
    r.set_quality(plain()).unwrap();
    assert_eq!(differ(&before, &metal(&mut r)), 0, "OFF に戻しても元の絵にならない");
}

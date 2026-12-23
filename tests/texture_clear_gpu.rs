//! `TextureManager` の片付け（`clear` / `remove`）が、seimei が自分で使う既定のテクスチャを巻き込まないか。
//!
//! 既定（白・塗布なし・平らな法線・白い ARM・黒い発光）は、マップを持たないテクスチャを登録するたびに束ねられる。
//! 消えると、以後に登録したテクスチャは自分の絵を法線・ARM・発光として読み、暗い部屋で光って見える。

mod common;

use common::{at, camera, differ, draw, gpu, plain, renderer, WHITE};
use seimei::texture::{DEFAULT_ARM_ID, DEFAULT_EMISSIVE_ID, DEFAULT_NORMAL_ID, PAINT_NONE_ID};
use seimei::{TextureManager, DEFAULT_TEXTURE_ID};

const BUILTIN: [&str; 5] = [DEFAULT_TEXTURE_ID, PAINT_NONE_ID, DEFAULT_NORMAL_ID, DEFAULT_ARM_ID, DEFAULT_EMISSIVE_ID];

#[test]
fn textures_registered_after_cleanup_look_the_same() {
    let Some(g) = gpu() else { return };
    let gray = [128u8, 128, 128, 255].repeat(16);
    let shot = |cleanup: &dyn Fn(&mut TextureManager)| {
        let mut r = renderer(&g, plain());
        r.update_lights([0.05; 3], &[], false); // ほぼ真っ暗。光っていなければ暗いまま
        cleanup(r.texture_manager_mut());
        r.register_texture_rgba("gray", 4, 4, &gray);
        r.add_mesh("cube", &seimei::procedural::cube(150.0), Some("gray".into()));
        draw(&mut r, &camera(200.0), &[at("cube", [0.0; 3], WHITE)])
    };
    let untouched = shot(&|_| {});
    assert_eq!(differ(&untouched, &shot(&|t| t.clear())), 0, "clear の後に登録したテクスチャの絵が変わる");
    let removed = shot(&|t| BUILTIN.iter().for_each(|id| t.remove(id)));
    assert_eq!(differ(&untouched, &removed), 0, "既定のテクスチャを remove できてしまう");
}

/// `clear` は利用側の物を全部消す（塗布の組も残さない）
#[test]
fn clear_forgets_everything_the_app_registered() {
    let Some(g) = gpu() else { return };
    let mut r = renderer(&g, plain());
    r.register_texture_rgba("mine", 1, 1, &[255; 4]);
    r.add_mesh("m", &seimei::procedural::cube(10.0), Some("mine".into()));
    r.set_mesh_paint("m", Some("mine".into()), Some("mine".into()));
    let t = r.texture_manager_mut();
    assert!(t.get_paint_bind_group(Some("mine")) != t.get_paint_bind_group(None), "塗布の組が登録されていない");
    t.clear();
    assert!(!t.has("mine"));
    assert!(t.get_paint_bind_group(Some("mine")) == t.get_paint_bind_group(None), "消したテクスチャの塗布が残る");
}

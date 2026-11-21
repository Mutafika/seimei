//! MToon（VRM のアニメ調の塗り）の値を読んで、seimei の `MODEL_TOON` で描ける形に直す。
//!
//! - VRM 1.0: 素材ごとの拡張 `VRMC_materials_mtoon`。影なしは `KHR_materials_unlit`。
//! - VRM 0.x: モデル全体の拡張 `VRM.materialProperties`（素材の番号で並ぶ。`shader` が `VRM/MToon` の物。
//!   `VRM/Unlit*` は影なし）。
//!
//! 影の境目は、1.0 と 0.x で式が違う。どちらも「主光との内積 N·L の上で、影から明るい側へ移る区間
//! [lo, hi]」に直して持つ（seimei の `pack_toon_band` に渡す形）:
//! - 1.0: `linearstep(-1 + toony, 1 - toony, N·L + shift)` → lo = -1 + toony - shift、hi = 1 - toony - shift
//! - 0.x: `saturate((N·L - shift) / (lerp(1, shift, toony) - shift))` → lo = shift、hi = lerp(1, shift, toony)
//!
//! 影の色に掛けるテクスチャ（1.0 の shadeMultiplyTexture / 0.x の _ShadeTexture）は読まず、明るい側と
//! 同じテクスチャを掛ける（ほとんどのモデルで同じ絵）。

use serde_json::Value;

/// 1.0 の `shadingToonyFactor` / 0.x の `_ShadeToony` の既定。
const DEFAULT_TOONY: f32 = 0.9;
/// 1.0 の `shadingShiftFactor` / 0.x の `_ShadeShift` の既定。
const DEFAULT_SHIFT: f32 = 0.0;
/// MToon を持たない素材をアニメ調で塗る時の、影の側の色（明るい側の色に掛ける）。
const FALLBACK_SHADE: f32 = 0.7;
/// 0.x の `_OutlineWidthMode` で「ワールドの長さ」を表す値。
const VRM0_OUTLINE_WORLD: f32 = 1.0;
/// 0.x の `_OutlineWidth` は cm。
const CM_TO_M: f32 = 0.01;

/// アニメ調の塗りの値。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Toon {
    /// 影の側の色（線形。テクスチャに掛ける）。影なしの素材は明るい側の色と同じ。
    pub shade_color: [f32; 3],
    /// 主光との内積 N·L がこの区間で影から明るい側へ移る [lo, hi]。
    pub band: [f32; 2],
    /// 輪郭線の太さ（m、ワールドの長さ）。0 は線なし。
    /// ★画面の高さに対する割合で書く方（1.0 の screenCoordinates / 0.x の _OutlineWidthMode 2）はまだ読まない（0）。
    pub outline_width: f32,
    /// 輪郭線の色（線形）。
    pub outline_color: [f32; 3],
}

impl Toon {
    /// 影なし（どの向きでも明るい側の色）。
    fn unlit(base: [f32; 4]) -> Self {
        Self { shade_color: [base[0], base[1], base[2]], band: [-2.0, -2.0], outline_width: 0.0, outline_color: [0.0; 3] }
    }

    /// MToon を持たない素材（ふつうの glTF の PBR）をアニメ調で塗る時の既定。影は明るい側の色を暗くした物、
    /// 境目は MToon 1.0 の既定（toony 0.9 / shift 0）。
    pub fn fallback(base: [f32; 4]) -> Self {
        Self {
            shade_color: [base[0], base[1], base[2]].map(|c| c * FALLBACK_SHADE),
            band: vrm1_band(DEFAULT_TOONY, DEFAULT_SHIFT),
            outline_width: 0.0,
            outline_color: [0.0; 3],
        }
    }
}

/// 1.0 の影の境目（linearstep(-1 + toony, 1 - toony, N·L + shift)）を N·L の区間に。
fn vrm1_band(toony: f32, shift: f32) -> [f32; 2] {
    [-1.0 + toony - shift, 1.0 - toony - shift]
}

/// 1 つの素材の MToon。`material_ext` はその素材の拡張、`vrm0_props` は VRM 0.x の
/// `materialProperties` の、この素材に当たる 1 件。`base` は明るい側の色（glTF の baseColorFactor）。
/// MToon でない素材（ふつうの glTF の PBR）は None。
pub fn read(material_ext: Option<&Value>, vrm0_props: Option<&Value>, base: [f32; 4]) -> Option<Toon> {
    if let Some(ext) = material_ext {
        if let Some(m) = ext.get("VRMC_materials_mtoon") {
            return Some(from_vrm1(m));
        }
        if ext.get("KHR_materials_unlit").is_some() {
            return Some(Toon::unlit(base));
        }
    }
    let p = vrm0_props?;
    let shader = p.get("shader").and_then(Value::as_str).unwrap_or("");
    if shader == "VRM/MToon" {
        Some(from_vrm0(p))
    } else if shader.starts_with("VRM/Unlit") {
        Some(Toon::unlit(base))
    } else {
        None
    }
}

fn from_vrm1(m: &Value) -> Toon {
    let toony = number(m, "shadingToonyFactor").unwrap_or(DEFAULT_TOONY);
    let shift = number(m, "shadingShiftFactor").unwrap_or(DEFAULT_SHIFT);
    Toon {
        // glTF の色の係数は線形。既定は黒（影の色を書かないモデルは影が黒）。
        shade_color: rgb(m.get("shadeColorFactor")).unwrap_or([0.0; 3]),
        band: vrm1_band(toony, shift),
        outline_width: match m.get("outlineWidthMode").and_then(Value::as_str) {
            Some("worldCoordinates") => number(m, "outlineWidthFactor").unwrap_or(0.0).max(0.0),
            _ => 0.0,
        },
        outline_color: rgb(m.get("outlineColorFactor")).unwrap_or([0.0; 3]),
    }
}

fn from_vrm0(p: &Value) -> Toon {
    let floats = p.get("floatProperties");
    let float = |k: &str| floats.and_then(|f| number(f, k));
    let toony = float("_ShadeToony").unwrap_or(DEFAULT_TOONY);
    let shift = float("_ShadeShift").unwrap_or(DEFAULT_SHIFT);
    // ★0.x の色は sRGB（Unity の素材の値のまま）。1.0 と同じ線形へ直す（UniVRM の移行と同じ）。
    let vectors = p.get("vectorProperties");
    let color = |k: &str| rgb(vectors.and_then(|v| v.get(k))).unwrap_or([0.0; 3]).map(srgb_to_linear);
    // 輪郭線は _OutlineWidthMode 1（ワールド）の時だけ。太さは cm で書いてある（MToon 0.x の `0.01 * _OutlineWidth`）。
    let outline_width = if float("_OutlineWidthMode") == Some(VRM0_OUTLINE_WORLD) {
        float("_OutlineWidth").unwrap_or(0.0).max(0.0) * CM_TO_M
    } else {
        0.0
    };
    Toon {
        shade_color: color("_ShadeColor"),
        band: [shift, 1.0 + toony * (shift - 1.0)],
        outline_width,
        outline_color: color("_OutlineColor"),
    }
}

/// VRM 0.x の `materialProperties` から、glTF の素材（番号・名前）に当たる 1 件を探す。
/// UniVRM は素材と同じ順に書くので番号で引き、名前が書いてあって食い違う時だけ名前で探し直す。
pub fn vrm0_props<'a>(root_ext: Option<&'a Value>, index: Option<usize>, name: Option<&str>) -> Option<&'a Value> {
    let list = root_ext?.get("VRM")?.get("materialProperties")?.as_array()?;
    let name_of = |p: &Value| p.get("name").and_then(Value::as_str).map(str::to_owned);
    let by_index = index.and_then(|i| list.get(i));
    match (by_index, name) {
        (Some(p), Some(n)) if name_of(p).is_some_and(|pn| pn != n) => list.iter().find(|p| name_of(p).as_deref() == Some(n)),
        (Some(p), _) => Some(p),
        (None, Some(n)) => list.iter().find(|p| name_of(p).as_deref() == Some(n)),
        (None, None) => None,
    }
}

fn number(v: &Value, key: &str) -> Option<f32> {
    v.get(key).and_then(Value::as_f64).map(|x| x as f32)
}

fn rgb(v: Option<&Value>) -> Option<[f32; 3]> {
    let a = v?.as_array()?;
    let c = |i: usize| a.get(i).and_then(Value::as_f64).map(|x| x as f32);
    Some([c(0)?, c(1)?, c(2)?])
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const BASE: [f32; 4] = [0.9, 0.8, 0.7, 1.0];

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    /// 1.0: 影の境目は linearstep(-1 + toony, 1 - toony, N·L + shift) を N·L の区間に直した物。
    #[test]
    fn reads_vrm1_mtoon() {
        let ext = json!({ "VRMC_materials_mtoon": {
            "shadeColorFactor": [0.2, 0.3, 0.4], "shadingToonyFactor": 0.95, "shadingShiftFactor": -0.1 } });
        let t = read(Some(&ext), None, BASE).unwrap();
        assert_eq!(t.shade_color, [0.2, 0.3, 0.4]);
        assert!(close(t.band[0], -1.0 + 0.95 + 0.1) && close(t.band[1], 1.0 - 0.95 + 0.1), "{:?}", t.band);
        // 書いていない値は仕様の既定（影は黒、toony 0.9、shift 0）。
        let t = read(Some(&json!({ "VRMC_materials_mtoon": {} })), None, BASE).unwrap();
        assert_eq!(t.shade_color, [0.0; 3]);
        assert!(close(t.band[0], -0.1) && close(t.band[1], 0.1));
    }

    /// 0.x: lo = shift、hi = lerp(1, shift, toony)。色は sRGB なので線形へ直す。
    #[test]
    fn reads_vrm0_mtoon() {
        let p = json!({ "name": "Body", "shader": "VRM/MToon",
            "floatProperties": { "_ShadeToony": 0.8, "_ShadeShift": -0.2 },
            "vectorProperties": { "_ShadeColor": [0.5, 1.0, 0.0, 1.0] } });
        let t = read(None, Some(&p), BASE).unwrap();
        assert!(close(t.band[0], -0.2) && close(t.band[1], 1.0 + 0.8 * (-0.2 - 1.0)), "{:?}", t.band);
        assert!(close(t.shade_color[0], 0.21404114) && close(t.shade_color[1], 1.0) && close(t.shade_color[2], 0.0));
    }

    /// 0.x と 1.0 で同じ見た目になる値（toony 1 = くっきり、shift 0）は同じ区間になる。
    #[test]
    fn both_versions_agree_on_a_hard_edge() {
        let v1 = read(Some(&json!({ "VRMC_materials_mtoon": { "shadingToonyFactor": 1.0 } })), None, BASE).unwrap();
        let v0 = read(None, Some(&json!({ "shader": "VRM/MToon", "floatProperties": { "_ShadeToony": 1.0 } })), BASE).unwrap();
        assert!(close(v1.band[0], 0.0) && close(v1.band[1], 0.0));
        assert!(close(v0.band[0], 0.0) && close(v0.band[1], 0.0));
    }

    /// 影なしの素材は、影の側も明るい側の色（どの向きでも同じ色）。MToon でない素材は None。
    #[test]
    fn unlit_and_plain_materials() {
        let unlit = read(Some(&json!({ "KHR_materials_unlit": {} })), None, BASE).unwrap();
        assert_eq!(unlit.shade_color, [0.9, 0.8, 0.7]);
        let unlit0 = read(None, Some(&json!({ "shader": "VRM/UnlitCutout" })), BASE).unwrap();
        assert_eq!(unlit0, unlit);
        assert_eq!(read(None, Some(&json!({ "shader": "Standard" })), BASE), None);
        assert_eq!(read(None, None, BASE), None);
        assert_eq!(read(Some(&json!({})), None, BASE), None);
    }

    /// 輪郭線: ワールドの長さで書いた物だけ読む（1.0 は m、0.x は cm）。画面に対する割合の物と「なし」は 0。
    #[test]
    fn reads_world_outlines_only() {
        let v1 = |mode: &str| {
            let ext = json!({ "VRMC_materials_mtoon": {
                "outlineWidthMode": mode, "outlineWidthFactor": 0.002, "outlineColorFactor": [0.1, 0.0, 0.2] } });
            read(Some(&ext), None, BASE).unwrap()
        };
        assert_eq!((v1("worldCoordinates").outline_width, v1("worldCoordinates").outline_color), (0.002, [0.1, 0.0, 0.2]));
        assert_eq!(v1("screenCoordinates").outline_width, 0.0);
        assert_eq!(v1("none").outline_width, 0.0);
        let v0 = |mode: f32| {
            let p = json!({ "shader": "VRM/MToon",
                "floatProperties": { "_OutlineWidthMode": mode, "_OutlineWidth": 0.15 },
                "vectorProperties": { "_OutlineColor": [1.0, 0.0, 0.0, 1.0] } });
            read(None, Some(&p), BASE).unwrap()
        };
        assert!(close(v0(1.0).outline_width, 0.0015) && v0(1.0).outline_color == [1.0, 0.0, 0.0], "{:?}", v0(1.0));
        assert_eq!(v0(2.0).outline_width, 0.0);
        assert_eq!(v0(0.0).outline_width, 0.0);
        assert_eq!(Toon::fallback(BASE).outline_width, 0.0, "MToon の無い素材は線なし");
    }

    /// MToon の無い素材の既定は、影が明るい側より暗く、境目は MToon 1.0 の既定と同じ。
    #[test]
    fn fallback_is_a_darker_shade_with_the_default_edge() {
        let f = Toon::fallback(BASE);
        assert!(f.shade_color.iter().zip(BASE).all(|(s, b)| *s < b && *s > 0.0), "{:?}", f.shade_color);
        assert_eq!(f.band, read(Some(&json!({ "VRMC_materials_mtoon": {} })), None, BASE).unwrap().band);
    }

    /// 0.x の素材の値は番号で引き、名前が食い違う時だけ名前で探す。
    #[test]
    fn finds_vrm0_props_by_index_then_name() {
        let root = json!({ "VRM": { "materialProperties": [ { "name": "Face" }, { "name": "Body" } ] } });
        let name = |p: Option<&Value>| p.and_then(|p| p.get("name")).and_then(Value::as_str).map(str::to_owned);
        assert_eq!(name(vrm0_props(Some(&root), Some(1), Some("Body"))).as_deref(), Some("Body"));
        assert_eq!(name(vrm0_props(Some(&root), Some(0), Some("Body"))).as_deref(), Some("Body"), "名前が違えば名前で");
        assert_eq!(name(vrm0_props(Some(&root), Some(1), None)).as_deref(), Some("Body"));
        assert_eq!(name(vrm0_props(Some(&root), None, Some("Face"))).as_deref(), Some("Face"));
        assert_eq!(vrm0_props(Some(&root), Some(5), None), None);
        assert_eq!(vrm0_props(Some(&json!({})), Some(0), None), None);
    }
}

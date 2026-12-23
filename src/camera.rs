//! カメラ制御（glam ベース）

use crate::math::{Point3, Vec3D};
use crate::ray::Ray;
use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3, DVec4};

/// `fit_to_bounds` で画面の縁に残す余白（収まる範囲 = 画面の半幅 × この値）
pub const FIT_FILL: f64 = 0.9;

/// カメラ
pub struct Camera {
    pub position: Point3,
    pub target: Point3,
    pub up: Vec3D,
    /// 視野角（度）
    pub fov: f64,
    pub aspect: f64,
    pub near: f64,
    pub far: f64,
    pub is_orthographic: bool,
    /// 正投影の表示幅（ワールド単位）
    pub ortho_width: f64,
    /// レンズシフト（主点オフセット, NDC 単位 x, y）。投影像を NDC 上で平行移動する。
    /// UI のドックパネルで隠れる分だけ可視ビューポート中心へ寄せる用途。
    /// (0, 0) で従来どおり（無効）。view 行列には影響しない＝ピッキングと一貫。
    pub lens_shift: (f64, f64),
}

impl Camera {
    pub fn new() -> Self {
        Self {
            position: Point3::new(10000.0, -10000.0, 10000.0),
            target: Point3::new(0.0, 0.0, 0.0),
            up: Vec3D::new(0.0, 0.0, 1.0),
            fov: 45.0,
            aspect: 16.0 / 9.0,
            near: 10.0,
            far: 1000000.0,
            is_orthographic: false,
            ortho_width: 30000.0,
            lens_shift: (0.0, 0.0),
        }
    }

    /// ビュー行列
    pub fn view_matrix(&self) -> DMat4 {
        let eye = self.position.to_dvec3();
        let target = self.target.to_dvec3();
        let up = self.up.to_dvec3();
        DMat4::look_at_rh(eye, target, up)
    }

    /// プロジェクション行列（wgpu の NDC: 奥行き 0..1）。
    /// 透視は `near` の面が 0・`far` の面が 1。正投影は `near` より手前も写す（[`orthographic`]）
    pub fn projection_matrix(&self) -> DMat4 {
        let base = if self.is_orthographic {
            let half_w = self.ortho_width / 2.0;
            orthographic(half_w, half_w / self.aspect, self.near, self.far)
        } else {
            // glam の perspective_rh は wgpu と同じ 0..1（-1..1 は perspective_rh_gl の方）。補正は要らない
            DMat4::perspective_rh(self.fov.to_radians(), self.aspect, self.near, self.far)
        };

        // レンズシフト: クリップ空間で平行移動 T を左から掛けると
        // T*clip = (x + sx*w, y + sy*w, z, w) となり、NDC が (sx, sy) ずれる。
        // 主点をずらすだけで投影の形（FOV/アス比）は変えない。
        let (sx, sy) = self.lens_shift;
        if sx == 0.0 && sy == 0.0 {
            base
        } else {
            let shift = DMat4::from_cols_array(&[
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                sx, sy, 0.0, 1.0,
            ]);
            shift * base
        }
    }

    /// 深度バッファの値（0..1）を、視点からの奥行き（視線方向の距離・世界単位）へ戻す関数を作る。
    /// 描いた行列そのものの逆で戻すので、透視でも正投影でも描画と食い違わない
    pub fn depth_to_distance(&self) -> impl Fn(f64) -> f64 + use<> {
        let inverse = self.projection_matrix().inverse();
        move |depth| {
            let p = inverse * DVec4::new(0.0, 0.0, depth, 1.0);
            -p.z / p.w
        }
    }

    /// ビュー・プロジェクション行列
    pub fn view_projection_matrix(&self) -> DMat4 {
        self.projection_matrix() * self.view_matrix()
    }

    pub fn set_aspect(&mut self, width: u32, height: u32) {
        if height > 0 {
            self.aspect = width as f64 / height as f64;
        }
    }

    /// オービット回転 — 極点を自由に通過
    pub fn orbit(&mut self, delta_x: f64, delta_y: f64) {
        let sensitivity = 0.01;
        let yaw = -delta_x * sensitivity;
        let pitch = -delta_y * sensitivity;

        let target = self.target.to_dvec3();
        let mut offset = self.position.to_dvec3() - target;
        let radius = offset.length();

        let forward = (-offset).normalize();
        let up = self.up.to_dvec3();

        let right_raw = forward.cross(up);
        let right = if right_raw.length() > 1e-6 {
            right_raw.normalize()
        } else {
            let alt = if forward.z.abs() < 0.9 {
                DVec3::Z
            } else {
                DVec3::Y
            };
            forward.cross(alt).normalize()
        };

        // 回転: upで yaw、rightで pitch
        let rot_yaw = DMat4::from_axis_angle(up.normalize(), yaw);
        let rot_pitch = DMat4::from_axis_angle(right, pitch);

        offset = (rot_pitch * rot_yaw).transform_vector3(offset);

        let new_norm = offset.length();
        if new_norm > 1e-10 {
            offset *= radius / new_norm;
        }

        // up ベクトル導出
        let rotated_up = (rot_pitch * rot_yaw).transform_vector3(up);
        let fwd = (-offset).normalize();
        let up_orth = rotated_up - fwd * fwd.dot(rotated_up);
        let base_up = if up_orth.length() > 1e-6 {
            up_orth.normalize()
        } else {
            let alt = if fwd.z.abs() < 0.9 { DVec3::Z } else { DVec3::Y };
            let r = fwd.cross(alt);
            r.cross(fwd).normalize()
        };

        let new_right = fwd.cross(DVec3::Z);
        let final_up = if new_right.length() > 1e-6 {
            let nr = new_right.normalize();
            let mut turntable_up = nr.cross(fwd).normalize();
            if turntable_up.dot(base_up) < 0.0 {
                turntable_up = -turntable_up;
            }
            turntable_up
        } else {
            base_up
        };

        let new_pos = target + offset;
        self.position = Point3::from_dvec3(new_pos);
        self.up = Vec3D::from_dvec3(final_up);
    }

    /// パン（平行移動）
    pub fn pan(&mut self, delta_x: f64, delta_y: f64, screen_height: u32) {
        let world_per_pixel = if self.is_orthographic {
            let half_h = (self.ortho_width / 2.0) / self.aspect;
            2.0 * half_h / screen_height as f64
        } else {
            let distance = self.position.distance(&self.target);
            let fov_rad = self.fov.to_radians();
            2.0 * distance * (fov_rad / 2.0).tan() / screen_height as f64
        };

        let forward = Vec3D::new(
            self.target.x - self.position.x,
            self.target.y - self.position.y,
            self.target.z - self.position.z,
        ).normalize();
        let right = forward.cross(&self.up).normalize();
        let up = Vec3D::from_dvec3(right.to_dvec3().cross(forward.to_dvec3()));

        let move_x = delta_x * world_per_pixel;
        let move_y = delta_y * world_per_pixel;
        let dx = right.x * move_x + up.x * move_y;
        let dy = right.y * move_x + up.y * move_y;
        let dz = right.z * move_x + up.z * move_y;

        self.position.x -= dx;
        self.position.y -= dy;
        self.position.z -= dz;
        self.target.x -= dx;
        self.target.y -= dy;
        self.target.z -= dz;
    }

    /// ズーム
    pub fn zoom(&mut self, delta: f64) {
        let sensitivity = 0.001;
        let factor = 1.0 + delta * sensitivity;

        if self.is_orthographic {
            self.ortho_width = (self.ortho_width * factor).clamp(100.0, 500000.0);
        } else {
            let offset = self.position.to_dvec3() - self.target.to_dvec3();
            let current_distance = offset.length();
            let new_distance = (current_distance * factor).max(100.0);
            if current_distance > 1e-10 {
                let scale = new_distance / current_distance;
                let new_pos = self.target.to_dvec3() + offset * scale;
                self.position = Point3::from_dvec3(new_pos);
            }
        }
    }

    /// 全体表示 — 今の視線方向・画角・縦横比を保ったまま、箱の 8 頂点が画面の
    /// `FIT_FILL` 以内に収まる最小の距離（正投影なら `ortho_width`）に合わせる。
    /// 向きは変えないので、`set_*_view` → `fit_to_bounds` の順で使う。
    pub fn fit_to_bounds(&mut self, min: Point3, max: Point3) {
        let center = min.midpoint(&max).to_dvec3();
        let fwd = (self.target.to_dvec3() - self.position.to_dvec3())
            .try_normalize()
            .unwrap_or(DVec3::new(-1.0, 1.0, -1.0).normalize()); // 初期状態（position == target）だけ既定の斜め上
        // up が視線と平行（真上から見ている等）なら、画面上方向を +Y とみなす
        let up_hint = self
            .up
            .to_dvec3()
            .try_normalize()
            .filter(|u| u.cross(fwd).length() > 1e-6)
            .unwrap_or(DVec3::Y);
        let right = fwd.cross(up_hint).normalize();
        let up = right.cross(fwd).normalize();
        let aspect = if self.aspect.is_finite() && self.aspect > 0.0 { self.aspect } else { 16.0 / 9.0 };

        let (lo, hi) = (min.to_dvec3(), max.to_dvec3());
        let corners = (0..8).map(|i| {
            DVec3::new(
                if i & 1 == 0 { lo.x } else { hi.x },
                if i & 2 == 0 { lo.y } else { hi.y },
                if i & 4 == 0 { lo.z } else { hi.z },
            )
        });

        let dist = if self.is_orthographic {
            // 正投影は距離で大きさが変わらない。表示幅を合わせ、距離は箱の外に出る分だけ取る
            let (mut half_w, mut half_h, mut depth) = (0.0f64, 0.0f64, 0.0f64);
            for c in corners {
                let r = c - center;
                half_w = half_w.max(r.dot(right).abs());
                half_h = half_h.max(r.dot(up).abs());
                depth = depth.max(r.dot(fwd).abs());
            }
            self.ortho_width = ((half_w * 2.0).max(half_h * 2.0 * aspect) / FIT_FILL).max(1.0);
            self.position.distance(&self.target).max(depth * 2.0 + 1000.0)
        } else {
            let ty = (self.fov.to_radians() / 2.0).tan() * FIT_FILL;
            let tx = ty * aspect;
            // 頂点の奥行きは (d + z)。画面に収まる条件 |x| ≤ (d+z)·tx, |y| ≤ (d+z)·ty を
            // 全頂点で満たす最小の d
            let (mut d, mut nearest) = (0.0f64, f64::MIN);
            for c in corners {
                let r = c - center;
                let (x, y, z) = (r.dot(right), r.dot(up), r.dot(fwd));
                d = d.max(x.abs() / tx - z).max(y.abs() / ty - z);
                nearest = nearest.max(-z);
            }
            // 箱の手前の面より後ろに立つ（near 面で切れないように少し下がる）
            d.max(nearest + self.near.max(1.0) * 2.0).max(1.0)
        };
        self.target = Point3::from_dvec3(center);
        self.position = Point3::from_dvec3(center - fwd * dist);
        self.up = Vec3D::from_dvec3(up);
    }

    pub fn set_top_view(&mut self) {
        let distance = self.position.distance(&self.target);
        self.position = Point3::new(self.target.x, self.target.y, self.target.z + distance);
        self.up = Vec3D::new(0.0, 1.0, 0.0);
    }

    pub fn set_front_view(&mut self) {
        let distance = self.position.distance(&self.target);
        self.position = Point3::new(self.target.x, self.target.y - distance, self.target.z);
        self.up = Vec3D::new(0.0, 0.0, 1.0);
    }

    pub fn set_right_view(&mut self) {
        let distance = self.position.distance(&self.target);
        self.position = Point3::new(self.target.x + distance, self.target.y, self.target.z);
        self.up = Vec3D::new(0.0, 0.0, 1.0);
    }

    /// ウォークスルー: 前後移動（水平面のみ）
    pub fn move_forward(&mut self, distance: f64) {
        let dx = self.target.x - self.position.x;
        let dy = self.target.y - self.position.y;
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-10 { return; }
        let fx = dx / len * distance;
        let fy = dy / len * distance;
        self.position.x += fx;
        self.position.y += fy;
        self.target.x += fx;
        self.target.y += fy;
    }

    /// ウォークスルー: 左右移動
    pub fn strafe(&mut self, distance: f64) {
        let dx = self.target.x - self.position.x;
        let dy = self.target.y - self.position.y;
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-10 { return; }
        let rx = dy / len * distance;
        let ry = -dx / len * distance;
        self.position.x += rx;
        self.position.y += ry;
        self.target.x += rx;
        self.target.y += ry;
    }

    /// ウォークスルー: マウスルック
    pub fn look(&mut self, delta_x: f64, delta_y: f64) {
        let sensitivity = 0.003;
        let yaw = -delta_x * sensitivity;
        let pitch = -delta_y * sensitivity;

        let mut dx = self.target.x - self.position.x;
        let mut dy = self.target.y - self.position.y;
        let mut dz = self.target.z - self.position.z;
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();

        let cos_y = yaw.cos();
        let sin_y = yaw.sin();
        let nx = dx * cos_y - dy * sin_y;
        let ny = dx * sin_y + dy * cos_y;
        dx = nx;
        dy = ny;

        let horiz = (dx * dx + dy * dy).sqrt();
        let current_pitch = dz.atan2(horiz);
        let max_pitch = 80.0_f64.to_radians();
        let new_pitch = (current_pitch + pitch).clamp(-max_pitch, max_pitch);
        dz = horiz * new_pitch.tan();

        let new_dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if new_dist > 1e-10 {
            let scale = dist / new_dist;
            dx *= scale;
            dy *= scale;
            dz *= scale;
        }

        self.target.x = self.position.x + dx;
        self.target.y = self.position.y + dy;
        self.target.z = self.position.z + dz;
        self.up = Vec3D::new(0.0, 0.0, 1.0);
    }

    /// スクリーン座標からワールド空間のレイを生成
    pub fn screen_to_ray(&self, screen_x: f64, screen_y: f64, screen_width: u32, screen_height: u32) -> Ray {
        let ndc_x = (2.0 * screen_x / screen_width as f64) - 1.0;
        let ndc_y = 1.0 - (2.0 * screen_y / screen_height as f64);

        let vp = self.view_projection_matrix();
        let inv_vp = vp.inverse();

        // wgpu NDC: z = 0..1
        let near_ndc = DVec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_ndc = DVec4::new(ndc_x, ndc_y, 1.0, 1.0);

        let near_world = inv_vp * near_ndc;
        let far_world = inv_vp * far_ndc;

        let near_pos = Point3::new(
            near_world.x / near_world.w,
            near_world.y / near_world.w,
            near_world.z / near_world.w,
        );
        let far_pos = Point3::new(
            far_world.x / far_world.w,
            far_world.y / far_world.w,
            far_world.z / far_world.w,
        );

        let dir = Vec3D::new(
            far_pos.x - near_pos.x,
            far_pos.y - near_pos.y,
            far_pos.z - near_pos.z,
        );

        Ray::new(near_pos, dir)
    }

    /// ワールド座標をスクリーン座標に変換
    pub fn world_to_screen(&self, point: &Point3, screen_width: u32, screen_height: u32) -> (f64, f64) {
        let vp = self.view_projection_matrix();
        let p = DVec4::new(point.x, point.y, point.z, 1.0);
        let clip = vp * p;

        if clip.w.abs() < 1e-10 {
            return (0.0, 0.0);
        }

        let ndc_x = clip.x / clip.w;
        let ndc_y = clip.y / clip.w;

        let screen_x = (ndc_x + 1.0) * 0.5 * screen_width as f64;
        let screen_y = (1.0 - ndc_y) * 0.5 * screen_height as f64;

        (screen_x, screen_y)
    }

    /// カメラ補間
    pub fn lerp(&self, other: &Camera, t: f64) -> Camera {
        let t = t.clamp(0.0, 1.0);
        let inv = 1.0 - t;
        let up = DVec3::new(
            self.up.x * inv + other.up.x * t,
            self.up.y * inv + other.up.y * t,
            self.up.z * inv + other.up.z * t,
        );
        let up = if up.length() > 1e-10 { up.normalize() } else { DVec3::Z };
        Camera {
            position: Point3::new(
                self.position.x * inv + other.position.x * t,
                self.position.y * inv + other.position.y * t,
                self.position.z * inv + other.position.z * t,
            ),
            target: Point3::new(
                self.target.x * inv + other.target.x * t,
                self.target.y * inv + other.target.y * t,
                self.target.z * inv + other.target.z * t,
            ),
            up: Vec3D::from_dvec3(up),
            fov: self.fov * inv + other.fov * t,
            aspect: self.aspect,
            near: self.near,
            far: self.far,
            is_orthographic: if t < 0.5 { self.is_orthographic } else { other.is_orthographic },
            ortho_width: self.ortho_width * inv + other.ortho_width * t,
            lens_shift: (
                self.lens_shift.0 * inv + other.lens_shift.0 * t,
                self.lens_shift.1 * inv + other.lens_shift.1 * t,
            ),
        }
    }

    /// ライト視点のビュー・プロジェクション行列（シャドウマップ用）
    pub fn compute_light_view_proj(
        &self,
        light_direction: &Vec3D,
        scene_center: &Point3,
        scene_radius: f64,
    ) -> DMat4 {
        let dir = light_direction.to_dvec3().normalize();
        let light_pos = scene_center.to_dvec3() - dir * scene_radius * 2.0;
        let target = scene_center.to_dvec3();

        let world_z = DVec3::Z;
        let right = dir.cross(world_z);
        let up = if right.length() > 1e-6 {
            right.normalize().cross(dir).normalize()
        } else {
            let alt = DVec3::Y;
            let right = dir.cross(alt).normalize();
            right.cross(dir).normalize()
        };

        let view = DMat4::look_at_rh(light_pos, target, up);
        orthographic(scene_radius, scene_radius, 0.1, scene_radius * 4.0) * view
    }
}

/// 正投影の行列（wgpu の NDC: 奥行き 0..1）。`near` から `far` までと同じだけ、`near` より手前も写す。
///
/// 正投影は視点までの距離で大きさが変わらないので、視点が形の中に入ることも、影の光源より後ろに部材が
/// あることも普通に起きる。`near` で切ると、それが黙って欠ける。
fn orthographic(half_w: f64, half_h: f64, near: f64, far: f64) -> DMat4 {
    DMat4::orthographic_rh(-half_w, half_w, -half_h, half_h, near - (far - near), far)
}

impl Default for Camera {
    fn default() -> Self {
        Self::new()
    }
}

/// GPU用のカメラユニフォーム
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],
    pub view: [[f32; 4]; 4],
    pub position: [f32; 4],
    pub clip_min: [f32; 4],
    pub clip_max: [f32; 4],
    /// スクリーンスペース屈折用の補助値。
    /// xy = 描画ターゲットの解像度(px)、z = 屈折有効フラグ(1=シーンカラーtexが有効)、w = 予備。
    /// `@builtin(position).xy / resolution.xy` でフラグメントのスクリーンUVを得る。
    pub resolution: [f32; 4],
    /// 肌パラメータ（評価/制御）: x=全身濡れ floor(0..1), y=濡れ新方式A/B(1=新/0=旧),
    /// z=SSS強度倍率(1=既定), w=SSS新方式A/B(1=新/0=旧)。レンダラ側(update_camera)で上書き。
    pub skin_params: [f32; 4],
    /// レンダリングFX（実機操作盤で調整）: x=髪 異方性強度(0=OFF), y=瞳 角膜艶倍率(1=通常),
    /// z=カラーグレード強度(0=OFF/1=全) w=予備。pbr(髪/瞳)と composite(グレード)が参照。
    pub fx_params: [f32; 4],
    /// レンダリングFX 第2系: x=リムライト強度(0=OFF), y=被写界深度量(0=OFF/1=最大), z=濡れデバッグ,
    /// w=周りの景色を映すか(1/0。レンダラが品質設定の `ibl` から入れる)。pbr と composite(DoF)が参照。
    pub fx_params2: [f32; 4],
    /// 溶解の「焼き点」: xyz=world座標の現在の溶解中心, w=熱(0..1)。pbr が溶け縁の焦げ発光を
    /// この点の近傍かつ w>0 の時だけ出す（古い穴が光らないよう局所化）。update_camera で上書き。
    pub melt: [f32; 4],
    /// 距離フォグ（大気遠近）: x=密度(1/距離単位・**0でOFF**), y=効き始める距離,
    /// z=太陽方向の前方散乱強度(0=無効), w=最大濃度(1=遠方は完全にフォグ色)。
    pub fog_params: [f32; 4],
    /// フォグ色（リニアHDR）。屋外は空の地平線色、屋内は空気/照明の色に合わせる。w=予備。
    pub fog_color: [f32; 4],
}

impl CameraUniform {
    pub fn from_camera(camera: &Camera) -> Self {
        let view_proj = camera.view_projection_matrix();
        let view = camera.view_matrix();

        Self {
            view_proj: dmat4_to_f32(view_proj),
            view: dmat4_to_f32(view),
            position: [
                camera.position.x as f32,
                camera.position.y as f32,
                camera.position.z as f32,
                1.0,
            ],
            clip_min: [0.0; 4],
            clip_max: [0.0; 4],
            // 解像度/屈折フラグはレンダラ側(update_camera)で上書きする。
            resolution: [0.0; 4],
            // 肌パラメータの既定（dry / 新方式ON / SSS既定 / SSS新ON）。update_camera で上書き。
            skin_params: [0.0, 1.0, 1.0, 1.0],
            // FX既定（髪0.6 / 瞳4.0 / グレード1.0）。update_camera で上書き。
            fx_params: [0.6, 4.0, 1.0, 0.0],
            // FX2既定（リム0.4 / DoF OFF）。update_camera で上書き。
            fx_params2: [0.4, 0.0, 0.0, 0.0],
            // 溶解の焼き点（既定=熱0で無効）。update_camera で上書き。
            melt: [0.0, 0.0, 0.0, 0.0],
            // フォグ既定=密度0＝OFF（既存シーンの見た目を一切変えない）。update_camera で上書き。
            fog_params: [0.0, 0.0, 0.0, 0.0],
            fog_color: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// DMat4 → [[f32; 4]; 4]（列優先）
pub fn dmat4_to_f32(m: DMat4) -> [[f32; 4]; 4] {
    let cols = m.to_cols_array_2d();
    [
        [cols[0][0] as f32, cols[0][1] as f32, cols[0][2] as f32, cols[0][3] as f32],
        [cols[1][0] as f32, cols[1][1] as f32, cols[1][2] as f32, cols[1][3] as f32],
        [cols[2][0] as f32, cols[2][1] as f32, cols[2][2] as f32, cols[2][3] as f32],
        [cols[3][0] as f32, cols[3][1] as f32, cols[3][2] as f32, cols[3][3] as f32],
    ]
}

#[cfg(test)]
mod lens_shift_tests {
    use super::*;

    /// ワールド点を NDC（クリップ /w）へ投影
    fn ndc_of(cam: &Camera, p: Point3) -> (f64, f64) {
        let clip = cam.view_projection_matrix() * DVec4::new(p.x, p.y, p.z, 1.0);
        (clip.x / clip.w, clip.y / clip.w)
    }

    #[test]
    fn lens_shift_translates_ndc_by_exact_amount() {
        let mut cam = Camera::new();
        // target は光軸上 → 無シフトでは NDC 中心(0,0)
        let (x0, y0) = ndc_of(&cam, cam.target);
        assert!(x0.abs() < 1e-9 && y0.abs() < 1e-9, "無シフトで中心: {x0} {y0}");

        // シフトすると NDC がちょうど (sx, sy) ずれる（FOV/アス比は不変）
        cam.lens_shift = (-0.3, 0.1);
        let (x1, y1) = ndc_of(&cam, cam.target);
        assert!((x1 - (-0.3)).abs() < 1e-9, "x が -0.3 ずれる: {x1}");
        assert!((y1 - 0.1).abs() < 1e-9, "y が 0.1 ずれる: {y1}");
    }

    #[test]
    fn lens_shift_preserves_relative_geometry() {
        // シフトは平行移動なので、2 点間の NDC 差は不変（拡大縮小しない）
        let mut cam = Camera::new();
        let p = Point3::new(5000.0, 0.0, 0.0);
        let q = Point3::new(0.0, 5000.0, 0.0);
        let d0 = {
            let a = ndc_of(&cam, p);
            let b = ndc_of(&cam, q);
            (a.0 - b.0, a.1 - b.1)
        };
        cam.lens_shift = (0.4, -0.2);
        let d1 = {
            let a = ndc_of(&cam, p);
            let b = ndc_of(&cam, q);
            (a.0 - b.0, a.1 - b.1)
        };
        assert!((d0.0 - d1.0).abs() < 1e-9 && (d0.1 - d1.1).abs() < 1e-9, "相対配置は不変");
    }
}

#[cfg(test)]
mod depth_tests {
    use super::*;

    /// 視点から視線方向に `d` 離れた点の、深度バッファでの値
    fn depth_at(cam: &Camera, d: f64) -> f64 {
        let clip = cam.projection_matrix() * DVec4::new(0.0, 0.0, -d, 1.0);
        clip.z / clip.w
    }

    /// 透視は near..far で wgpu の奥行き 0..1 を使い切る（ずれると near より手前が写る）
    #[test]
    fn perspective_fills_the_wgpu_depth_range() {
        let cam = Camera::new();
        assert!(depth_at(&cam, cam.near).abs() < 1e-9, "near: {}", depth_at(&cam, cam.near));
        assert!((depth_at(&cam, cam.far) - 1.0).abs() < 1e-9, "far: {}", depth_at(&cam, cam.far));
    }

    /// 正投影は視点より後ろの形も写す（視点が形の中に入っても手前が欠けない）
    #[test]
    fn orthographic_keeps_what_is_behind_the_eye() {
        let cam = Camera { is_orthographic: true, ..Camera::new() };
        for d in [-cam.far * 0.9, -1000.0, 0.0, cam.near, cam.far] {
            assert!((0.0..=1.0).contains(&depth_at(&cam, d)), "{d} 先: {}", depth_at(&cam, d));
        }
    }

    /// 深度の値は、どちらの投影でも・レンズシフトがあっても、視点からの奥行きに戻る
    #[test]
    fn depth_turns_back_into_distance() {
        for is_orthographic in [false, true] {
            let cam = Camera { is_orthographic, lens_shift: (0.3, -0.2), ..Camera::new() };
            let distance = cam.depth_to_distance();
            for d in [cam.near, 950.0, 12_345.0, cam.far * 0.5] {
                let got = distance(depth_at(&cam, d));
                assert!((got - d).abs() < d * 1e-6, "正投影={is_orthographic}: {d} が {got} に戻った");
            }
        }
    }

    /// 影の行列は、光源より後ろの部材も箱に入れる（外れると、その部材の影だけ落ちない）
    #[test]
    fn light_matrix_keeps_casters_behind_the_light() {
        let radius = 1000.0;
        let down = Vec3D::new(0.0, 0.0, -1.0);
        let vp = Camera::new().compute_light_view_proj(&down, &Point3::new(0.0, 0.0, 0.0), radius);
        // 光源は中心から radius * 2 上に置かれる
        for z in [-radius, 0.0, radius, radius * 2.5, radius * 5.0] {
            let clip = vp * DVec4::new(0.0, 0.0, z, 1.0);
            assert!((0.0..=1.0).contains(&(clip.z / clip.w)), "高さ {z}: {}", clip.z / clip.w);
        }
    }
}

#[cfg(test)]
mod fit_tests {
    use super::*;

    fn corners(min: Point3, max: Point3) -> impl Iterator<Item = DVec3> {
        (0..8).map(move |i| {
            DVec3::new(
                if i & 1 == 0 { min.x } else { max.x },
                if i & 2 == 0 { min.y } else { max.y },
                if i & 4 == 0 { min.z } else { max.z },
            )
        })
    }

    /// オラクル = 描画と同じ view_projection_matrix。収まっている・引きすぎていない・向きを保つ（#18, #19）
    #[test]
    fn fit_is_tight_and_keeps_direction_for_any_view() {
        let (min, max) = (Point3::new(0.0, 0.0, 0.0), Point3::new(48000.0, 9000.0, 9000.0));
        let dirs = [
            DVec3::new(-1.0, 1.0, -1.0), // 斜め上
            DVec3::new(0.0, 0.0, -1.0),  // 真上
            DVec3::new(0.0, 1.0, 0.0),   // 正面
            DVec3::new(-1.0, 0.0, 0.0),  // 右側面
            DVec3::new(0.3, 0.8, -0.2),  // 適当
        ];
        for ortho in [false, true] {
            for aspect in [16.0 / 9.0, 1.0, 0.6] {
                for dir in dirs {
                    let mut cam = Camera::new();
                    cam.aspect = aspect;
                    cam.is_orthographic = ortho;
                    cam.target = Point3::new(0.0, 0.0, 0.0);
                    cam.position = Point3::from_dvec3(-dir.normalize() * 5000.0);
                    if dir.x == 0.0 && dir.y == 0.0 {
                        cam.up = Vec3D::new(0.0, 1.0, 0.0);
                    }
                    cam.fit_to_bounds(min, max);

                    let got = (cam.target.to_dvec3() - cam.position.to_dvec3()).normalize();
                    assert!((got - dir.normalize()).length() < 1e-9, "向きが変わった dir={dir:?}");
                    let mut reach = 0.0f64;
                    for c in corners(min, max) {
                        let v = cam.view_projection_matrix() * DVec4::new(c.x, c.y, c.z, 1.0);
                        let (x, y) = (v.x / v.w, v.y / v.w);
                        assert!(
                            x.abs() <= FIT_FILL + 1e-6 && y.abs() <= FIT_FILL + 1e-6,
                            "はみ出し ortho={ortho} aspect={aspect} dir={dir:?} ({x}, {y})"
                        );
                        reach = reach.max(x.abs()).max(y.abs());
                    }
                    assert!(reach > FIT_FILL - 0.02, "引きすぎ ortho={ortho} aspect={aspect} dir={dir:?} reach={reach}");
                }
            }
        }
    }

    /// #18: 視点プリセット → 全体表示 で、プリセットの向きと up が残る
    #[test]
    fn top_view_survives_fit() {
        let mut cam = Camera::new();
        cam.set_top_view();
        cam.fit_to_bounds(Point3::new(-5000.0, -3000.0, 0.0), Point3::new(5000.0, 3000.0, 6000.0));
        let fwd = (cam.target.to_dvec3() - cam.position.to_dvec3()).normalize();
        assert!((fwd - DVec3::new(0.0, 0.0, -1.0)).length() < 1e-9, "真上のまま: {fwd:?}");
        assert!((cam.up.to_dvec3() - DVec3::Y).length() < 1e-9, "up は +Y のまま: {:?}", cam.up);
    }

    /// 初期状態（position == target）でも NaN にならず既定の斜め上に置く
    #[test]
    fn fit_from_degenerate_camera_is_finite() {
        let mut cam = Camera::new();
        cam.position = cam.target;
        cam.fit_to_bounds(Point3::new(0.0, 0.0, 0.0), Point3::new(1000.0, 1000.0, 1000.0));
        let p = cam.position.to_dvec3();
        assert!(p.is_finite() && cam.up.to_dvec3().is_finite());
        assert!(cam.position.distance(&cam.target) > 0.0);
    }
}

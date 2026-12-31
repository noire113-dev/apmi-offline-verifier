#![allow(dead_code)]
//! Dependency-free `f64` math for the offline rig/physics solver.
//!
//! Convention: row-major 4x4 with row vectors (`p_out = p * M`, translation in `r[3]`),
//! byte-identical to the 64B/bone palettes the game binds as `cs-t2`.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

const EPS_LEN: f64 = 1e-12;

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Vec3(pub [f64; 3]);

impl Vec3 {
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Vec3([x, y, z])
    }

    pub const fn zero() -> Self {
        Vec3([0.0; 3])
    }

    pub fn add(self, o: Vec3) -> Vec3 {
        Vec3::new(self.0[0] + o.0[0], self.0[1] + o.0[1], self.0[2] + o.0[2])
    }

    pub fn sub(self, o: Vec3) -> Vec3 {
        Vec3::new(self.0[0] - o.0[0], self.0[1] - o.0[1], self.0[2] - o.0[2])
    }

    pub fn mul_scalar(self, s: f64) -> Vec3 {
        Vec3::new(self.0[0] * s, self.0[1] * s, self.0[2] * s)
    }

    pub fn dot(self, o: Vec3) -> f64 {
        self.0[0] * o.0[0] + self.0[1] * o.0[1] + self.0[2] * o.0[2]
    }

    pub fn cross(self, o: Vec3) -> Vec3 {
        let ([ax, ay, az], [bx, by, bz]) = (self.0, o.0);
        Vec3::new(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)
    }

    pub fn len_sq(self) -> f64 {
        self.dot(self)
    }

    pub fn len(self) -> f64 {
        self.len_sq().sqrt()
    }

    /// Unit vector, or `fallback` verbatim when the length is ~0 or non-finite.
    pub fn normalize_or(self, fallback: Vec3) -> Vec3 {
        let l = self.len();
        if l.is_finite() && l > EPS_LEN {
            self.mul_scalar(1.0 / l)
        } else {
            fallback
        }
    }

    /// Exact at both endpoints (`t = 0` and `t = 1`).
    pub fn lerp(self, o: Vec3, t: f64) -> Vec3 {
        self.mul_scalar(1.0 - t).add(o.mul_scalar(t))
    }

    pub fn clamp_len(self, max_len: f64) -> Vec3 {
        if !self.is_finite() || max_len.is_nan() || max_len <= 0.0 {
            return Vec3::zero();
        }
        if !max_len.is_finite() {
            return self;
        }
        let m = self.0[0].abs().max(self.0[1].abs()).max(self.0[2].abs());
        if m == 0.0 {
            return self;
        }
        let scaled = self.mul_scalar(1.0 / m);
        let unit_len = scaled.len();
        let l = m * unit_len;
        if !l.is_finite() || l > max_len {
            scaled.mul_scalar(max_len / unit_len)
        } else {
            self
        }
    }

    pub fn is_finite(self) -> bool {
        self.0.iter().all(|c| c.is_finite())
    }

    pub fn to_f32_arr(self) -> [f32; 3] {
        self.0.map(|c| c as f32)
    }

    pub fn from_f32_arr(a: [f32; 3]) -> Vec3 {
        Vec3(a.map(f64::from))
    }

    /// Any unit vector orthogonal to unit `self` (crossed with the least-aligned basis axis).
    fn any_orthogonal(self) -> Vec3 {
        let [x, y, z] = self.0.map(f64::abs);
        let basis = if x <= y && x <= z {
            Vec3::new(1.0, 0.0, 0.0)
        } else if y <= z {
            Vec3::new(0.0, 1.0, 0.0)
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        self.cross(basis).normalize_or(Vec3::new(1.0, 0.0, 0.0))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quat {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub w: f64,
}

impl Default for Quat {
    fn default() -> Self {
        Quat::identity()
    }
}

impl Quat {
    pub const fn identity() -> Self {
        Quat {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 1.0,
        }
    }

    fn from_vec_w(v: Vec3, w: f64) -> Self {
        let [x, y, z] = v.0;
        Quat { x, y, z, w }
    }

    fn vec(self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z)
    }

    fn dot(self, o: Quat) -> f64 {
        self.vec().dot(o.vec()) + self.w * o.w
    }

    /// Identity when `axis` is ~0 or `rad` is non-finite.
    pub fn from_axis_angle(axis: Vec3, rad: f64) -> Self {
        if !rad.is_finite() {
            return Quat::identity();
        }
        let axis = axis.normalize_or(Vec3::zero());
        if axis == Vec3::zero() {
            return Quat::identity();
        }
        let (s, c) = (rad * 0.5).sin_cos();
        Quat::from_vec_w(axis.mul_scalar(s), c)
    }

    /// Minimal rotation taking direction `from` onto direction `to` (inputs need not be unit).
    /// Exactly/nearly antiparallel inputs rotate 180 deg about an arbitrary orthogonal axis.
    pub fn shortest_arc(from: Vec3, to: Vec3) -> Self {
        let a = from.normalize_or(Vec3::zero());
        let b = to.normalize_or(Vec3::zero());
        if a == Vec3::zero() || b == Vec3::zero() {
            return Quat::identity();
        }
        let c = a.cross(b);
        let c_len = c.len();
        if a.dot(b) < 0.0 {
            // Below 1e-8 the cross product direction is mostly rounding noise.
            if c_len < 1e-8 {
                return Quat::from_vec_w(a.any_orthogonal(), 0.0);
            }
        } else if c_len < 1e-15 {
            return Quat::identity();
        }
        // Half-angle sin/cos from |a-b|, |a+b|: no cancellation near 0 or 180 deg.
        let axis = c.mul_scalar(1.0 / c_len);
        Quat::from_vec_w(
            axis.mul_scalar(a.sub(b).len() * 0.5),
            a.add(b).len() * 0.5,
        )
        .normalize()
    }

    /// Hamilton product: `a.mul(b)` rotates by `b` first, then `a`
    /// (row matrices compose the other way: `b.to_mat4_row().mul(&a.to_mat4_row())`).
    pub fn mul(self, o: Quat) -> Quat {
        let (a, b) = (self.vec(), o.vec());
        let v = a
            .cross(b)
            .add(b.mul_scalar(self.w))
            .add(a.mul_scalar(o.w));
        Quat::from_vec_w(v, self.w * o.w - a.dot(b))
    }

    pub fn conjugate(self) -> Quat {
        Quat::from_vec_w(self.vec().mul_scalar(-1.0), self.w)
    }

    /// Unit quaternion, or identity when the length is ~0 or non-finite.
    pub fn normalize(self) -> Quat {
        let l = self.dot(self).sqrt();
        if l.is_finite() && l > EPS_LEN {
            Quat::from_vec_w(self.vec().mul_scalar(1.0 / l), self.w / l)
        } else {
            Quat::identity()
        }
    }

    /// Shortest-path spherical interpolation.
    pub fn slerp(self, other: Quat, t: f64) -> Quat {
        let a = self.normalize();
        let mut b = other.normalize();
        let mut d = a.dot(b);
        if d < 0.0 {
            b = Quat::from_vec_w(b.vec().mul_scalar(-1.0), -b.w);
            d = -d;
        }
        let (ka, kb) = if d > 0.9995 {
            (1.0 - t, t)
        } else {
            let theta = d.min(1.0).acos();
            let inv_sin = 1.0 / theta.sin();
            (
                ((1.0 - t) * theta).sin() * inv_sin,
                (t * theta).sin() * inv_sin,
            )
        };
        Quat::from_vec_w(
            a.vec().mul_scalar(ka).add(b.vec().mul_scalar(kb)),
            a.w * ka + b.w * kb,
        )
        .normalize()
    }

    /// Row-vector rotation matrix: `q.to_mat4_row().transform_dir(v) == q.rotate_vec3(v)`.
    pub fn to_mat4_row(self) -> Mat4 {
        let Quat { x, y, z, w } = self.normalize();
        let (xx, yy, zz) = (x * x, y * y, z * z);
        let (xy, xz, yz) = (x * y, x * z, y * z);
        let (wx, wy, wz) = (w * x, w * y, w * z);
        Mat4 {
            r: [
                [1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy), 0.0],
                [2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx), 0.0],
                [2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy), 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Shepperd's method on the orthonormalized upper 3x3 (scale/shear is discarded).
    pub fn from_mat4_upper3x3(m: &Mat4) -> Quat {
        let [Vec3(a), Vec3(b), Vec3(c)] = m.orthonormal_rows();
        let trace = a[0] + b[1] + c[2];
        let q = if trace > 0.0 {
            let s = (trace + 1.0).sqrt() * 2.0;
            Quat {
                x: (b[2] - c[1]) / s,
                y: (c[0] - a[2]) / s,
                z: (a[1] - b[0]) / s,
                w: 0.25 * s,
            }
        } else if a[0] >= b[1] && a[0] >= c[2] {
            let s = (1.0 + a[0] - b[1] - c[2]).sqrt() * 2.0;
            Quat {
                x: 0.25 * s,
                y: (a[1] + b[0]) / s,
                z: (a[2] + c[0]) / s,
                w: (b[2] - c[1]) / s,
            }
        } else if b[1] >= c[2] {
            let s = (1.0 + b[1] - a[0] - c[2]).sqrt() * 2.0;
            Quat {
                x: (a[1] + b[0]) / s,
                y: 0.25 * s,
                z: (b[2] + c[1]) / s,
                w: (c[0] - a[2]) / s,
            }
        } else {
            let s = (1.0 + c[2] - a[0] - b[1]).sqrt() * 2.0;
            Quat {
                x: (a[2] + c[0]) / s,
                y: (b[2] + c[1]) / s,
                z: 0.25 * s,
                w: (a[1] - b[0]) / s,
            }
        };
        q.normalize()
    }

    pub fn rotate_vec3(self, v: Vec3) -> Vec3 {
        let q = self.normalize();
        let u = q.vec();
        let t = u.cross(v).mul_scalar(2.0);
        v.add(t.mul_scalar(q.w)).add(u.cross(t))
    }

    /// Unsigned rotation angle in `[0, PI]` (`q` and `-q` agree).
    pub fn angle_rad(self) -> f64 {
        2.0 * self.vec().len().atan2(self.w.abs())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat4 {
    pub r: [[f64; 4]; 4],
}

impl Default for Mat4 {
    fn default() -> Self {
        Mat4::identity()
    }
}

impl Mat4 {
    pub const fn identity() -> Self {
        Mat4 {
            r: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// First three components of row `i`.
    pub fn row3(&self, i: usize) -> Vec3 {
        Vec3::new(self.r[i][0], self.r[i][1], self.r[i][2])
    }

    fn from_rows3(rows: [Vec3; 3], t: Vec3) -> Mat4 {
        let row = |v: Vec3, w: f64| [v.0[0], v.0[1], v.0[2], w];
        Mat4 {
            r: [
                row(rows[0], 0.0),
                row(rows[1], 0.0),
                row(rows[2], 0.0),
                row(t, 1.0),
            ],
        }
    }

    /// Row-vector composition: `(p * A) * B == p * A.mul(B)` (`self` applies first).
    pub fn mul(&self, rhs: &Mat4) -> Mat4 {
        let mut r = [[0.0; 4]; 4];
        for (out, a) in r.iter_mut().zip(&self.r) {
            for (j, o) in out.iter_mut().enumerate() {
                *o = (0..4).map(|k| a[k] * rhs.r[k][j]).sum();
            }
        }
        Mat4 { r }
    }

    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        self.transform_dir(p).add(self.row3(3))
    }

    pub fn transform_dir(&self, v: Vec3) -> Vec3 {
        self.row3(0)
            .mul_scalar(v.0[0])
            .add(self.row3(1).mul_scalar(v.0[1]))
            .add(self.row3(2).mul_scalar(v.0[2]))
    }

    pub fn translation(t: Vec3) -> Mat4 {
        let mut m = Mat4::identity();
        m.r[3] = [t.0[0], t.0[1], t.0[2], 1.0];
        m
    }

    /// Rotation that keeps `pivot` fixed.
    pub fn rot_about_pivot(axis: Vec3, rad: f64, pivot: Vec3) -> Mat4 {
        let m = Quat::from_axis_angle(axis, rad).to_mat4_row();
        let t = pivot.sub(m.transform_dir(pivot));
        Mat4::from_rows3([m.row3(0), m.row3(1), m.row3(2)], t)
    }

    /// Gram-Schmidt basis of the upper 3x3. Always a proper rotation, so a mirrored
    /// input loses its reflection.
    fn orthonormal_rows(&self) -> [Vec3; 3] {
        let x = self.row3(0).normalize_or(Vec3::new(1.0, 0.0, 0.0));
        let y = self.row3(1);
        let y = y
            .sub(x.mul_scalar(x.dot(y)))
            .normalize_or(x.any_orthogonal());
        [x, y, x.cross(y)]
    }

    /// Inverse of a rotation + translation (scale/shear is discarded).
    pub fn rigid_inverse(&self) -> Mat4 {
        let [Vec3(a), Vec3(b), Vec3(c)] = self.orthonormal_rows();
        let rows_t = [
            Vec3::new(a[0], b[0], c[0]),
            Vec3::new(a[1], b[1], c[1]),
            Vec3::new(a[2], b[2], c[2]),
        ];
        let inv = Mat4::from_rows3(rows_t, Vec3::zero());
        let t = inv.transform_dir(self.row3(3)).mul_scalar(-1.0);
        Mat4::from_rows3(rows_t, t)
    }

    /// General affine inverse (last column assumed `[0,0,0,1]`). `None` when singular/non-finite.
    pub fn affine_inverse(&self) -> Option<Mat4> {
        let (a, b, c, tr) = (self.row3(0), self.row3(1), self.row3(2), self.row3(3));
        if !(a.is_finite() && b.is_finite() && c.is_finite() && tr.is_finite()) {
            return None;
        }
        let max_abs = |v: Vec3| v.0[0].abs().max(v.0[1].abs()).max(v.0[2].abs());
        let (sa, sb, sc) = (max_abs(a), max_abs(b), max_abs(c));
        if sa <= 0.0 || sb <= 0.0 || sc <= 0.0 {
            return None;
        }
        // Row-normalize before cofactors/determinant so extreme scales (>1e103 or <1e-103)
        // cannot overflow or underflow `det` and `scale`.
        let (an, bn, cn) = (
            a.mul_scalar(1.0 / sa),
            b.mul_scalar(1.0 / sb),
            c.mul_scalar(1.0 / sc),
        );
        let (bc, ca, ab) = (bn.cross(cn), cn.cross(an), an.cross(bn));
        let det_n = an.dot(bc);
        let scale_n = an.len() * bn.len() * cn.len();
        if !det_n.is_finite() || !scale_n.is_finite() || det_n.abs() <= 1e-12 * scale_n {
            return None;
        }
        let ka = 1.0 / (det_n * sa);
        let kb = 1.0 / (det_n * sb);
        let kc = 1.0 / (det_n * sc);
        let rows = [
            Vec3::new(bc.0[0] * ka, ca.0[0] * kb, ab.0[0] * kc),
            Vec3::new(bc.0[1] * ka, ca.0[1] * kb, ab.0[1] * kc),
            Vec3::new(bc.0[2] * ka, ca.0[2] * kb, ab.0[2] * kc),
        ];
        if !rows.iter().all(|r| r.is_finite()) {
            return None;
        }
        let inv = Mat4::from_rows3(rows, Vec3::zero());
        let t = inv.transform_dir(tr).mul_scalar(-1.0);
        t.is_finite().then(|| Mat4::from_rows3(rows, t))
    }

    /// Character root matrix, matching the `phys_spring*.hlsl` yaw convention:
    /// local +Z maps to `(sin yaw, 0, cos yaw)`.
    pub fn from_root(world_pos: Vec3, facing_yaw: f64) -> Mat4 {
        let (fx, fz) = facing_yaw.sin_cos();
        Mat4::from_rows3(
            [
                Vec3::new(fz, 0.0, -fx),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(fx, 0.0, fz),
            ],
            world_pos,
        )
    }

    /// Parses a tightly packed `f32` LE bone palette (64B/bone).
    pub fn from_bytes_le(bytes: &[u8]) -> Result<Vec<Mat4>> {
        if bytes.len() % 64 != 0 {
            bail!(
                "Bone palette size {} is not a multiple of 64 bytes",
                bytes.len()
            );
        }
        Ok(bytes
            .chunks_exact(64)
            .map(|bone| {
                let mut m = Mat4 { r: [[0.0; 4]; 4] };
                for (i, f) in bone.chunks_exact(4).enumerate() {
                    m.r[i / 4][i % 4] = f64::from(f32::from_le_bytes([f[0], f[1], f[2], f[3]]));
                }
                m
            })
            .collect())
    }

    pub fn to_bytes_le(mats: &[Mat4]) -> Vec<u8> {
        mats.iter()
            .flat_map(|m| m.r.iter().flatten())
            .flat_map(|&v| (v as f32).to_le_bytes())
            .collect()
    }
}

/// Minimizes `sum((a . x - b)^2) + ridge * |x|^2` over rows `(a, b)`.
/// `None` when the system is rank-deficient (e.g. every row lies in one plane).
pub fn solve_3x3_least_squares(rows: &[([f64; 3], f64)], ridge: f64) -> Option<Vec3> {
    // Augmented normal equations [A^T A + ridge I | A^T b].
    let mut m = [[0.0f64; 4]; 3];
    for (a, b) in rows {
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += a[i] * a[j];
            }
            m[i][3] += a[i] * b;
        }
    }
    for (i, row) in m.iter_mut().enumerate() {
        row[i] += ridge;
    }
    let scale = m[0][0].max(m[1][1]).max(m[2][2]);
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }

    for col in 0..3 {
        let piv = (col..3).max_by(|&i, &j| m[i][col].abs().total_cmp(&m[j][col].abs()))?;
        m.swap(col, piv);
        if !m[col][col].is_finite() || m[col][col].abs() <= scale * 1e-12 {
            return None;
        }
        for r in col + 1..3 {
            let f = m[r][col] / m[col][col];
            for k in col..4 {
                m[r][k] -= f * m[col][k];
            }
        }
    }

    let mut x = [0.0f64; 3];
    for i in (0..3).rev() {
        let tail: f64 = (i + 1..3).map(|k| m[i][k] * x[k]).sum();
        x[i] = (m[i][3] - tail) / m[i][i];
    }
    let x = Vec3(x);
    x.is_finite().then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, PI};

    fn assert_vec(a: Vec3, b: Vec3, eps: f64) {
        assert!(a.sub(b).len() < eps, "{a:?} != {b:?}");
    }

    fn assert_mat(a: &Mat4, b: &Mat4, eps: f64) {
        for (x, y) in a.r.iter().flatten().zip(b.r.iter().flatten()) {
            assert!((x - y).abs() < eps, "{a:?} != {b:?}");
        }
    }

    #[test]
    fn vec3_helpers() {
        let v = Vec3::new(3.0, 0.0, 4.0);
        assert_eq!(v.len(), 5.0);
        assert_vec(v.clamp_len(1.0), Vec3::new(0.6, 0.0, 0.8), 1e-12);
        assert_eq!(v.clamp_len(10.0), v);
        let up = Vec3::new(0.0, 1.0, 0.0);
        assert_eq!(Vec3::zero().normalize_or(up), up);
        assert_eq!(Vec3::new(f64::NAN, 0.0, 0.0).normalize_or(up), up);
        assert_eq!(v.lerp(up, 0.0), v);
        assert_eq!(v.lerp(up, 1.0), up);
        assert_eq!(Vec3::from_f32_arr(v.to_f32_arr()), v);
        assert_eq!(serde_json::to_string(&v).unwrap(), "[3.0,0.0,4.0]");
        // Non-finite and extreme-magnitude guards for clamp_len / from_axis_angle.
        assert_eq!(v.clamp_len(f64::INFINITY), v);
        assert_eq!(v.clamp_len(f64::NAN), Vec3::zero());
        assert_eq!(v.clamp_len(-1.0), Vec3::zero());
        assert_eq!(Vec3::new(f64::INFINITY, 0.0, 0.0).clamp_len(1.0), Vec3::zero());
        assert_eq!(Vec3::new(f64::INFINITY, 0.0, 0.0).clamp_len(f64::INFINITY), Vec3::zero());
        assert_vec(Vec3::new(1e200, 0.0, 0.0).clamp_len(2.0), Vec3::new(2.0, 0.0, 0.0), 1e-12);
        assert_eq!(Quat::from_axis_angle(up, f64::NAN), Quat::identity());
        assert_eq!(Quat::from_axis_angle(up, f64::INFINITY), Quat::identity());
    }

    #[test]
    fn rot_about_pivot_fixes_pivot_and_composes() {
        let pivot = Vec3::new(-0.054, 1.285, 0.068);
        let m = Mat4::rot_about_pivot(Vec3::new(0.0, 2.0, 0.0), FRAC_PI_2, pivot);
        assert_vec(m.transform_point(pivot), pivot, 1e-12);
        assert_vec(
            m.transform_point(pivot.add(Vec3::new(0.0, 0.0, 1.0))),
            pivot.add(Vec3::new(1.0, 0.0, 0.0)),
            1e-12,
        );

        let b = Mat4::from_root(Vec3::new(1.0, 2.0, 3.0), 0.7);
        let p = Vec3::new(0.3, -0.2, 0.9);
        assert_vec(
            b.transform_point(m.transform_point(p)),
            m.mul(&b).transform_point(p),
            1e-12,
        );
        assert_eq!(
            Mat4::rot_about_pivot(Vec3::zero(), 1.0, pivot),
            Mat4::identity()
        );
    }

    #[test]
    fn quat_matrix_and_product_agree() {
        let v = Vec3::new(0.3, -1.2, 0.7);
        // Angles near PI exercise all three non-trace Shepperd branches.
        for axis in [
            Vec3::new(1.0, 0.1, 0.2),
            Vec3::new(0.1, 1.0, -0.2),
            Vec3::new(-0.1, 0.2, 1.0),
        ] {
            for rad in [0.0, 0.4, -1.9, 3.1] {
                let q = Quat::from_axis_angle(axis, rad);
                let m = q.to_mat4_row();
                assert_vec(m.transform_dir(v), q.rotate_vec3(v), 1e-12);
                assert_vec(
                    Quat::from_mat4_upper3x3(&m).rotate_vec3(v),
                    q.rotate_vec3(v),
                    1e-12,
                );
                assert_vec(q.conjugate().rotate_vec3(q.rotate_vec3(v)), v, 1e-12);
                assert!((q.angle_rad() - rad.abs()).abs() < 1e-12);
            }
        }
        let a = Quat::from_axis_angle(Vec3::new(1.0, 0.0, 0.0), 0.8);
        let b = Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), -0.5);
        assert_vec(
            a.mul(b).rotate_vec3(v),
            a.rotate_vec3(b.rotate_vec3(v)),
            1e-12,
        );
        assert_mat(
            &a.mul(b).to_mat4_row(),
            &b.to_mat4_row().mul(&a.to_mat4_row()),
            1e-12,
        );
    }

    #[test]
    fn slerp_takes_shortest_path() {
        let y = Vec3::new(0.0, 1.0, 0.0);
        let a = Quat::from_axis_angle(y, 0.2);
        let b = Quat::from_axis_angle(y, 1.2);
        let neg_b = Quat::from_vec_w(b.vec().mul_scalar(-1.0), -b.w);
        for target in [b, neg_b] {
            assert!((a.slerp(target, 0.5).angle_rad() - 0.7).abs() < 1e-12);
            assert!((a.slerp(target, 1.0).angle_rad() - 1.2).abs() < 1e-12);
        }
        assert!((a.slerp(a, 0.3).angle_rad() - 0.2).abs() < 1e-12);
    }

    #[test]
    fn shortest_arc_0_90_180() {
        let x = Vec3::new(1.0, 0.0, 0.0);
        let y = Vec3::new(0.0, 1.0, 0.0);
        assert_eq!(Quat::shortest_arc(x, x.mul_scalar(3.0)), Quat::identity());
        assert_eq!(Quat::shortest_arc(Vec3::zero(), x), Quat::identity());

        let q = Quat::shortest_arc(x, y.mul_scalar(2.0));
        assert!((q.angle_rad() - FRAC_PI_2).abs() < 1e-12);
        assert_vec(q.rotate_vec3(x), y, 1e-12);

        for d in [x, y, Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.3, -0.5, 0.8)] {
            let d = d.normalize_or(x);
            let q = Quat::shortest_arc(d, d.mul_scalar(-1.0));
            assert!((q.angle_rad() - PI).abs() < 1e-7);
            assert_vec(q.rotate_vec3(d), d.mul_scalar(-1.0), 1e-12);

            let side = d.any_orthogonal();
            for eps in [1e-12, 1e-9, 1e-7, 1e-5, 1e-2] {
                for sign in [1.0, -1.0] {
                    let to = d
                        .mul_scalar(sign)
                        .add(side.mul_scalar(eps))
                        .normalize_or(x);
                    let r = Quat::shortest_arc(d, to).rotate_vec3(d);
                    assert!(r.is_finite());
                    assert_vec(r, to, 5e-8);
                }
            }
        }
    }

    #[test]
    fn inverses() {
        let m = Mat4::rot_about_pivot(Vec3::new(0.3, 1.0, -0.4), 1.1, Vec3::new(0.1, 1.2, 0.3))
            .mul(&Mat4::translation(Vec3::new(4.0, -2.0, 7.0)));
        assert_mat(&m.mul(&m.rigid_inverse()), &Mat4::identity(), 1e-12);
        assert_mat(&m.rigid_inverse().mul(&m), &Mat4::identity(), 1e-12);

        let mut scaled = m;
        for (row, s) in scaled.r.iter_mut().zip([2.0, 0.5, -3.0]) {
            for c in row.iter_mut() {
                *c *= s;
            }
        }
        let inv = scaled.affine_inverse().unwrap();
        assert_mat(&scaled.mul(&inv), &Mat4::identity(), 1e-12);

        assert!(Mat4 { r: [[0.0; 4]; 4] }.affine_inverse().is_none());
        let mut flat = m;
        flat.r[2] = flat.r[1];
        assert!(flat.affine_inverse().is_none());

        // Extreme uniform scales beyond 1e103 must not overflow det/scale.
        for s in [1e150_f64, 1e-150_f64] {
            let mut big = Mat4::identity();
            for i in 0..3 {
                big.r[i][i] = s;
            }
            let inv = big.affine_inverse().expect("extreme-scale affine_inverse");
            assert_mat(&big.mul(&inv), &Mat4::identity(), 1e-12);
        }
    }

    #[test]
    fn from_root_basis_and_inverse() {
        let pos = Vec3::new(10.0, 0.5, -3.0);
        for yaw in [0.0f64, 0.6, -2.3, PI] {
            let (fx, fz) = (yaw.sin(), yaw.cos());
            let m = Mat4::from_root(pos, yaw);
            assert_vec(
                m.transform_dir(Vec3::new(0.0, 0.0, 1.0)),
                Vec3::new(fx, 0.0, fz),
                1e-15,
            );
            assert_vec(
                m.transform_dir(Vec3::new(1.0, 0.0, 0.0)),
                Vec3::new(fz, 0.0, -fx),
                1e-15,
            );
            assert_eq!(m.transform_point(Vec3::zero()), pos);
            let p = Vec3::new(0.2, 1.3, 0.4);
            assert_vec(
                m.rigid_inverse().transform_point(m.transform_point(p)),
                p,
                1e-12,
            );
        }
    }

    #[test]
    fn bytes_roundtrip() {
        let mats = [
            Mat4::from_root(Vec3::new(1.5, -2.25, 3.0), 0.9),
            Mat4::translation(Vec3::new(0.5, 0.25, -8.0)),
        ];
        let bytes = Mat4::to_bytes_le(&mats);
        assert_eq!(bytes.len(), 128);
        // Translation lives in the last 16 bytes of each bone.
        assert_eq!(&bytes[48..52], &1.5f32.to_le_bytes());
        let back = Mat4::from_bytes_le(&bytes).unwrap();
        assert_eq!(back.len(), 2);
        for (a, b) in mats.iter().zip(&back) {
            assert_mat(a, b, 1e-6);
        }
        assert_eq!(Mat4::to_bytes_le(&back), bytes);
        assert!(Mat4::from_bytes_le(&bytes[..100]).is_err());
    }

    #[test]
    fn least_squares_recovers_pivot() {
        let pivot = Vec3::new(-0.054, 1.285, 0.068);
        let rows_for = |axis: Vec3, rad: f64| {
            let m = Mat4::rot_about_pivot(axis, rad, pivot);
            (0..3).map(move |j| {
                let d = |i: usize| m.r[i][j] - if i == j { 1.0 } else { 0.0 };
                ([d(0), d(1), d(2)], -m.r[3][j])
            })
        };
        let hinge: Vec<_> = rows_for(Vec3::new(1.0, 0.0, 0.0), 0.3).collect();
        assert!(solve_3x3_least_squares(&hinge, 0.0).is_none());
        assert!(solve_3x3_least_squares(&hinge, 1e-6).is_some());
        assert!(solve_3x3_least_squares(&[], 0.0).is_none());

        let mut rows = hinge;
        rows.extend(rows_for(Vec3::new(0.0, 1.0, 0.2), -0.2));
        rows.extend(rows_for(Vec3::new(0.3, 0.0, 1.0), 0.15));
        assert_vec(solve_3x3_least_squares(&rows, 0.0).unwrap(), pivot, 1e-6);
    }
}

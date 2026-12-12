use crate::{NativeCameraPayload, NativeCameraProjection, NativeMediaPayloadError};
pub(crate) type Matrix3 = [[f32; 3]; 3];

pub(crate) fn quaternion_product([w, x, y, z]: [f32; 4], [a, b, c, d]: [f32; 4]) -> [f32; 4] {
    [
        w * a - x * b - y * c - z * d,
        w * b + x * a + y * d - z * c,
        w * c - x * d + y * a + z * b,
        w * d + x * c - y * b + z * a,
    ]
}

pub(crate) fn normalize_quaternion(value: [f32; 4]) -> [f32; 4] {
    let length = value.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    value.map(|component| component / length)
}

pub(crate) fn rotation_matrix(rotation: [f32; 4]) -> Matrix3 {
    let [w, x, y, z] = normalize_quaternion(rotation);
    [
        [
            1. - 2. * (y * y + z * z),
            2. * (x * y - w * z),
            2. * (x * z + w * y),
        ],
        [
            2. * (x * y + w * z),
            1. - 2. * (x * x + z * z),
            2. * (y * z - w * x),
        ],
        [
            2. * (x * z - w * y),
            2. * (y * z + w * x),
            1. - 2. * (x * x + y * y),
        ],
    ]
}

pub(crate) fn axes_to_rotation(mut axes: [f32; 9]) -> [f32; 4] {
    let [a, b, c, d, e, f, g, h, i] = axes;
    if a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g) < 0. {
        axes = axes.map(|value| -value);
    }
    let [a, b, c, d, e, f, g, h, i] = axes;
    // The largest quaternion component gives the best-conditioned reconstruction near a half turn.
    let diagonal = [
        1. + a + e + i,
        1. + a - e - i,
        1. - a + e - i,
        1. - a - e + i,
    ];
    let largest = (1..4).fold(0, |best, index| {
        if diagonal[index] > diagonal[best] {
            index
        } else {
            best
        }
    });
    normalize_quaternion(match largest {
        0 => [diagonal[0], h - f, c - g, d - b],
        1 => [h - f, diagonal[1], b + d, c + g],
        2 => [c - g, b + d, diagonal[2], f + h],
        _ => [d - b, c + g, f + h, diagonal[3]],
    })
}

pub(crate) fn dot([a, b, c]: [f32; 3], [x, y, z]: [f32; 3]) -> f32 {
    a * x + b * y + c * z
}

pub enum NativeCameraPose {
    Orbit {
        yaw: f64,
        pitch: f64,
        distance: f64,
    },
    LookAt {
        position: [f64; 3],
    },
    Quaternion {
        position: [f64; 3],
        orientation_wxyz: [f64; 4],
    },
}

pub(crate) fn difference(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|axis| left[axis] - right[axis])
}

pub(crate) fn cross([x, y, z]: [f32; 3], [a, b, c]: [f32; 3]) -> [f32; 3] {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}

pub(crate) fn normalized(vector: [f32; 3], epsilon: f32) -> [f32; 3] {
    let norm = dot(vector, vector).sqrt().max(epsilon);
    vector.map(|value| value / norm)
}

pub(crate) fn look_at_rotation(position: [f32; 3], target: [f32; 3], roll: f64) -> [f32; 4] {
    let backward = normalized(difference(position, target), 1e-8);
    let up = if backward[1].abs() > 0.999 {
        [0., 0., 1.]
    } else {
        [0., 1., 0.]
    };
    let right = normalized(cross(up, backward), 1e-8);
    let axes = [right, cross(backward, right), backward];
    let rotation = axes_to_rotation(std::array::from_fn(|index| axes[index % 3][index / 3]));
    let (sine, cosine) = (roll.to_radians() / 2.).sin_cos();
    quaternion_product(rotation, [cosine as f32, 0., 0., sine as f32])
}

impl NativeCameraPayload {
    pub fn from_view(
        pose: NativeCameraPose,
        target: [f64; 3],
        roll: f64,
        fov_degrees: f64,
        zoom: f64,
        orthographic: bool,
    ) -> Result<Self, NativeMediaPayloadError> {
        let point = |vector: [f64; 3]| vector.map(|component| component as f32);
        let aim = |position| {
            let position = point(position);
            let target = point(target);
            (position, target, look_at_rotation(position, target, roll))
        };
        let (position, target, orientation) = match pose {
            NativeCameraPose::Orbit {
                yaw,
                pitch,
                distance,
            } => {
                let (sy, cy) = yaw.to_radians().sin_cos();
                let (sp, cp) = pitch.to_radians().sin_cos();
                aim([
                    target[0] + distance * cp * sy,
                    target[1] + distance * sp,
                    target[2] + distance * cp * cy,
                ])
            }
            NativeCameraPose::LookAt { position } => aim(position),
            NativeCameraPose::Quaternion {
                position,
                orientation_wxyz,
            } => {
                let position = point(position);
                let orientation =
                    normalize_quaternion(orientation_wxyz.map(|component| component as f32));
                let target = difference(position, rotation_matrix(orientation).map(|axis| axis[2]));
                (position, target, orientation)
            }
        };
        // The render dimensions set the viewport. Keep the source FOV even for an orthographic camera.
        Self::viewer(
            position,
            target,
            orientation,
            zoom,
            fov_degrees,
            orthographic,
        )
    }

    pub fn viewer_info(&self) -> Option<serde_json::Value> {
        let NativeCameraProjection::Viewer {
            fov_degrees,
            orthographic,
        } = self.projection()
        else {
            return None;
        };
        let point = |[x, y, z]: [f32; 3]| serde_json::json!({"x":f64::from(x),"y":f64::from(y),"z":f64::from(z)});
        let [w, x, y, z] = self.orientation_wxyz()?.map(f64::from);
        let camera_type = if orthographic {
            "orthographic"
        } else {
            "perspective"
        };
        Some(serde_json::json!({
            "position":point(*self.position()),"target":point(*self.target()),
            "quaternion":{"x":x,"y":y,"z":z,"w":w},"fov":fov_degrees,
            "cameraType":camera_type,"zoom":self.zoom()
        }))
    }
}

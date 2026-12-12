use crate::{
    NativeCameraPayload, NativeCameraProjection, NativeMediaPayloadError, NativeMeshBatch,
    PngError, png::encode_rgb_texture,
};
use serde_json::{Map, Value, json};
use sim_tensor::{CpuBackend, DType, ExecutionContext, Tensor, TensorBackend, TensorError};
use thiserror::Error;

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

#[derive(Debug, Error)]
pub enum GlbError {
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error(transparent)]
    Texture(#[from] PngError),
    #[error("GLB exceeds the output size limit")]
    Size,
    #[error("Expected a nonempty mesh with CPU tensors and 32-bit vertex indices")]
    InvalidMesh,
    #[error("Cannot serialize GLB header: {0}")]
    Json(String),
}

fn mesh_floats(tensor: &Tensor) -> Result<impl Iterator<Item = f32> + '_, GlbError> {
    Ok(tensor
        .contiguous_bytes()?
        .chunks_exact(4)
        .map(|bytes| f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])))
}

fn glb_texture(
    texture: &Tensor,
    maximum_bytes: u64,
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<Vec<u8>, GlbError> {
    let &[height, width, 3] = texture.descriptor().shape() else {
        return Err(GlbError::InvalidMesh);
    };
    Ok(encode_rgb_texture(
        backend,
        context,
        mesh_floats(texture)?,
        width,
        height,
        maximum_bytes,
    )?)
}

struct GlbLayout {
    views: Vec<Value>,
    accessors: Vec<Value>,
    attributes: Map<String, Value>,
    length: usize,
}

impl GlbLayout {
    fn add(&mut self, name: Option<&str>, count: u64, channels: usize) -> Result<(), GlbError> {
        let index = self.views.len();
        let size = usize::try_from(count)
            .ok()
            .and_then(|count| count.checked_mul(channels * 4))
            .ok_or(GlbError::Size)?;
        let (target, component) = if let Some(name) = name {
            self.attributes.insert(name.to_owned(), json!(index));
            (34962, 5126)
        } else {
            (34963, 5125)
        };
        let kind = match channels {
            1 => "SCALAR",
            2 => "VEC2",
            3 => "VEC3",
            4 => "VEC4",
            _ => return Err(GlbError::InvalidMesh),
        };
        self.views
            .push(json!({"buffer":0,"byteOffset":self.length,"byteLength":size,"target":target}));
        self.accessors.push(json!({"bufferView":index,"byteOffset":0,"componentType":component,"count":count,"type":kind}));
        self.length = self.length.checked_add(size).ok_or(GlbError::Size)?;
        Ok(())
    }
}

pub fn encode_mesh_glb(
    mesh: &NativeMeshBatch,
    unlit: bool,
    extras: &Map<String, Value>,
    maximum_bytes: u64,
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
    serialize: impl FnOnce(&Value) -> Result<String, String>,
) -> Result<Vec<u8>, GlbError> {
    context.check()?;
    backend.validate_scratch_reservation(&context.scratch)?;
    let vertices = mesh.vertices();
    let faces = mesh.faces();
    let &[count, 3] = vertices.descriptor().shape() else {
        return Err(GlbError::InvalidMesh);
    };
    if count == 0
        || [
            Some(vertices),
            Some(faces),
            mesh.uvs(),
            mesh.colors(),
            mesh.texture(),
        ]
        .into_iter()
        .flatten()
        .any(|tensor| tensor.descriptor().device() != backend.device())
    {
        return Err(GlbError::InvalidMesh);
    }
    let mut layout = GlbLayout {
        views: vec![],
        accessors: vec![],
        attributes: Map::new(),
        length: 0,
    };
    layout.add(Some("POSITION"), count, 3)?;
    layout.add(None, faces.descriptor().element_count()?, 1)?;
    if mesh.uvs().is_some() {
        layout.add(Some("TEXCOORD_0"), count, 2)?;
    }
    if let Some(colors) = mesh.colors() {
        let &[_, channels] = colors.descriptor().shape() else {
            return Err(GlbError::InvalidMesh);
        };
        layout.add(Some("COLOR_0"), count, channels as usize)?;
    }
    if layout.length as u64 > maximum_bytes {
        return Err(GlbError::Size);
    }
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    for (index, value) in mesh_floats(vertices)?.enumerate() {
        if index.is_multiple_of(4096) {
            context.check()?;
        }
        let axis = index % 3;
        if value <= low[axis] {
            low[axis] = value;
        }
        if value >= high[axis] {
            high[axis] = value;
        }
    }
    let position = layout.accessors.first_mut().ok_or(GlbError::InvalidMesh)?;
    position["max"] = json!(high.map(f64::from));
    position["min"] = json!(low.map(f64::from));
    let texture = mesh
        .texture()
        .map(|tensor| {
            glb_texture(
                tensor,
                maximum_bytes - layout.length as u64,
                backend,
                context,
            )
        })
        .transpose()?
        .unwrap_or_default();
    let mut primitive = json!({"attributes":layout.attributes,"indices":1,"mode":4});
    let textured = !texture.is_empty() && mesh.uvs().is_some();
    let flat = unlit && texture.is_empty();
    let image_view = layout.views.len();
    if flat || textured {
        primitive["material"] = json!(0);
    }
    if textured {
        layout
            .views
            .push(json!({"buffer":0,"byteOffset":layout.length,"byteLength":texture.len()}));
    }
    let binary_size = layout
        .length
        .checked_add(texture.len())
        .and_then(|size| size.checked_next_multiple_of(4))
        .ok_or(GlbError::Size)?;
    let mut document = json!({
        "asset":{"version":"2.0","generator":"ComfyUI"},
        "buffers":[{"byteLength":binary_size}],
        "bufferViews":layout.views,
        "accessors":layout.accessors,
        "meshes":[{"primitives":[primitive]}],
        "nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0
    });
    if textured {
        document["images"] = json!([{"bufferView":image_view,"mimeType":"image/png"}]);
        document["samplers"] =
            json!([{"magFilter":9729,"minFilter":9729,"wrapS":33071,"wrapT":33071}]);
        document["textures"] = json!([{"source":0,"sampler":0}]);
        document["materials"] = json!([{"pbrMetallicRoughness":{"baseColorTexture":{"index":0,"texCoord":0},"metallicFactor":0.0,"roughnessFactor":1.0},"doubleSided":true}]);
    } else if flat {
        document["materials"] = json!([{"pbrMetallicRoughness":{"baseColorFactor":[1.0,1.0,1.0,1.0],"metallicFactor":0.0,"roughnessFactor":1.0},"extensions":{"KHR_materials_unlit":{}},"doubleSided":true}]);
        document["extensionsUsed"] = json!(["KHR_materials_unlit"]);
    }
    if !extras.is_empty() {
        document["asset"]["extras"] = Value::Object(extras.clone());
    }
    let header = serialize(&document).map_err(GlbError::Json)?;
    let json_size = header
        .len()
        .checked_next_multiple_of(4)
        .ok_or(GlbError::Size)?;
    let total = json_size
        .checked_add(binary_size)
        .and_then(|length| length.checked_add(28))
        .ok_or(GlbError::Size)?;
    if total as u64 > maximum_bytes || total > u32::MAX as usize {
        return Err(GlbError::Size);
    }
    context.check()?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(total)
        .map_err(|_| GlbError::Size)?;
    output.extend_from_slice(b"glTF");
    for field in [2u32, total as u32, json_size as u32] {
        output.extend_from_slice(&field.to_le_bytes());
    }
    output.extend_from_slice(b"JSON");
    output.extend_from_slice(header.as_bytes());
    output.resize(20 + json_size, b' ');
    output.extend_from_slice(&(binary_size as u32).to_le_bytes());
    output.extend_from_slice(b"BIN\0");
    let append = |output: &mut Vec<u8>, tensor: &Tensor, clip: bool| -> Result<(), GlbError> {
        for (index, value) in mesh_floats(tensor)?.enumerate() {
            if index.is_multiple_of(4096) {
                context.check()?;
            }
            let value = if clip { value.clamp(0., 1.) } else { value };
            output.extend_from_slice(&value.to_le_bytes());
        }
        Ok(())
    };
    append(&mut output, vertices, false)?;
    let width = if faces.descriptor().dtype() == DType::I32 {
        4
    } else {
        8
    };
    for (index, bytes) in faces.contiguous_bytes()?.chunks_exact(width).enumerate() {
        if index.is_multiple_of(4096) {
            context.check()?;
        }
        let value = if width == 4 {
            u32::from_ne_bytes(bytes.try_into().map_err(|_| GlbError::InvalidMesh)?)
        } else {
            u32::try_from(i64::from_ne_bytes(
                bytes.try_into().map_err(|_| GlbError::InvalidMesh)?,
            ))
            .map_err(|_| GlbError::InvalidMesh)?
        };
        output.extend_from_slice(&value.to_le_bytes());
    }
    if let Some(uvs) = mesh.uvs() {
        append(&mut output, uvs, false)?;
    }
    if let Some(colors) = mesh.colors() {
        append(&mut output, colors, true)?;
    }
    output.extend_from_slice(&texture);
    output.resize(total, 0);
    context.check()?;
    Ok(output)
}

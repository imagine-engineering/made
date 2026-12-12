use crate::{
    NativeCameraPayload, NativeCameraProjection, NativeMediaPayloadError, NativeMeshBatch,
    NativeMeshPayload, NativeVoxelPayload, PngError, png::encode_rgb_texture,
};
use serde_json::{Map, Value, json};
use sim_tensor::{
    CpuBackend, CpuWorkspaceVec, DType, ExecutionContext, Tensor, TensorBackend, TensorDescriptor,
    TensorError,
    generated_sim_operator_indirection_01::{
        OperatorIndirectionError, tensor_from_f32_with_context_exact_native,
    },
};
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
        if let Some(info) = self.source_info() {
            return serde_json::from_str(info).ok();
        }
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

fn mesh_floats(tensor: &Tensor) -> Result<impl Iterator<Item = f32> + '_, TensorError> {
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

#[derive(Debug, Error)]
pub enum MeshBuildError {
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error(transparent)]
    Operator(#[from] OperatorIndirectionError),
    #[error(transparent)]
    Payload(#[from] NativeMediaPayloadError),
    #[error("Expected a finite voxel threshold in [-1, 1] and a grid on the active CPU device")]
    InvalidGrid,
    #[error("Surface net requires at least 26 active cells for a nonempty grid")]
    InsufficientActiveCells,
}

pub(crate) type Triangle = [u32; 3];

pub(crate) fn grid_corner(index: usize, axis: usize) -> usize {
    (index >> axis) & 1
}

pub(crate) fn surface_net_vertex(
    density: [f32; 8],
    inside: [bool; 8],
    level: f32,
    minimum_delta: f32,
) -> Option<(usize, [f32; 3])> {
    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (0, 2),
        (0, 4),
        (1, 3),
        (1, 5),
        (2, 3),
        (2, 6),
        (3, 7),
        (4, 5),
        (4, 6),
        (5, 7),
        (6, 7),
    ];
    let mut local = [0.; 3];
    let mut count = 0.;
    let mut first = None;
    for (edge, (start, end)) in EDGES.into_iter().enumerate() {
        if inside[start] == inside[end] {
            continue;
        }
        first.get_or_insert(edge);
        let delta = density[end] - density[start];
        let t = if delta.abs() > minimum_delta {
            ((level - density[start]) / delta).clamp(0., 1.)
        } else {
            0.5
        };
        for (axis, sum) in local.iter_mut().enumerate() {
            *sum += if grid_corner(start, axis) == grid_corner(end, axis) {
                grid_corner(start, axis) as f32
            } else {
                t
            };
        }
        count += 1.;
    }

    first.map(|edge| (edge, local.map(|value| value / count)))
}
pub(crate) fn filled_workspace<T: Copy>(
    count: usize,
    value: T,
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<CpuWorkspaceVec<T>, TensorError> {
    let mut workspace = backend.workspace_vec(context, count)?;
    for index in 0..count {
        if index.is_multiple_of(4096) {
            context.check()?;
        }
        workspace.try_push(value)?;
    }
    Ok(workspace)
}

pub(crate) fn mesh_batch(
    vertices: &[[f32; 3]],
    faces: &[Triangle],
    colors: Option<&[[f32; 3]]>,
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<NativeMeshBatch, MeshBuildError> {
    let points = |values: &[[f32; 3]]| {
        tensor_from_f32_with_context_exact_native(
            backend,
            &[values.len() as u64, 3],
            values.as_flattened(),
            DType::F32,
            backend.device(),
            context,
        )
    };
    let descriptor = TensorDescriptor::contiguous(
        vec![faces.len() as u64, 3],
        DType::I64,
        backend.device(),
        context.stream,
    )?;
    let (mut indices, event) = backend.allocate(descriptor, context)?;
    backend.wait_event(event, context)?;
    {
        let mut write = indices.write()?;
        for (index, (bytes, value)) in write
            .bytes_mut()?
            .chunks_exact_mut(8)
            .zip(faces.as_flattened())
            .enumerate()
        {
            if index.is_multiple_of(4096) {
                context.check()?;
            }
            bytes.copy_from_slice(&i64::from(*value).to_ne_bytes());
        }
    }
    Ok(NativeMeshBatch::checked(
        points(vertices)?,
        indices,
        None,
        None,
        colors.map(points).transpose()?,
        None,
    )?)
}

#[derive(Clone, Copy)]
pub enum VoxelMeshAlgorithm {
    Basic,
    SurfaceNet,
}

struct VoxelGrid<'a> {
    size: [usize; 3],
    stride: [usize; 3],
    density: &'a [f32],
    colors: Option<&'a [[f32; 3]]>,
    world: &'a [f32; 16],
    threshold: f32,
}

impl VoxelGrid<'_> {
    fn point(&self, index: usize) -> [usize; 3] {
        std::array::from_fn(|axis| (index / self.stride[axis]) % self.size[axis])
    }

    fn position(&self, point: [f32; 3]) -> [f32; 3] {
        let [depth, height, width] = self.size;
        let half = depth.max(height).max(width) as f32 / 2.;
        let [z, y, x] = point.map(|value| (value - half) / half);
        std::array::from_fn(|axis| {
            let row = axis * 4;
            self.world[row] * x
                + self.world[row + 1] * y
                + self.world[row + 2] * z
                + self.world[row + 3]
        })
    }

    fn exposed(&self, index: usize, direction: usize) -> bool {
        let axis = 2 - direction / 2;
        let coordinate = (index / self.stride[axis]) % self.size[axis];
        if direction.is_multiple_of(2) {
            coordinate + 1 == self.size[axis]
                || self.density[index + self.stride[axis]] <= self.threshold
        } else {
            coordinate == 0 || self.density[index - self.stride[axis]] <= self.threshold
        }
    }

    fn basic(
        &self,
        backend: &CpuBackend,
        context: &ExecutionContext<'_>,
    ) -> Result<NativeMeshBatch, MeshBuildError> {
        const CORNERS: [[usize; 4]; 6] = [
            [4, 6, 7, 5],
            [0, 1, 3, 2],
            [2, 3, 7, 6],
            [0, 4, 5, 1],
            [5, 7, 3, 1],
            [2, 6, 4, 0],
        ];
        let mut counts = [0usize; 6];
        for (index, value) in self.density.iter().enumerate() {
            if index.is_multiple_of(4096) {
                context.check()?;
            }
            if *value > self.threshold {
                for (direction, count) in counts.iter_mut().enumerate() {
                    *count += usize::from(self.exposed(index, direction));
                }
            }
        }
        let quads = counts.iter().sum::<usize>();
        if quads == 0 {
            // The basic converter emits a single degenerate triangle for an empty grid.
            let color = [[0.; 3]];
            return mesh_batch(
                &[self.position([0.; 3])],
                &[[0; 3]],
                self.colors.map(|_| color.as_slice()),
                backend,
                context,
            );
        }
        let capacity = quads
            .checked_mul(4)
            .filter(|count| *count <= u32::MAX as usize)
            .ok_or(TensorError::ShapeOverflow)?;
        let mut vertices = backend.workspace_vec(context, capacity)?;
        let mut colors = self
            .colors
            .map(|_| backend.workspace_vec(context, capacity))
            .transpose()?;
        let mut faces = filled_workspace(quads * 2, [0u32; 3], backend, context)?;
        let mut next = 0;
        for (direction, corners) in CORNERS.into_iter().enumerate() {
            if counts[direction] == 0 {
                continue;
            }
            for (index, value) in self.density.iter().enumerate() {
                if index.is_multiple_of(4096) {
                    context.check()?;
                }
                if *value <= self.threshold || !self.exposed(index, direction) {
                    continue;
                }
                let point = self.point(index);
                let base = vertices.len() as u32;
                for corner in corners {
                    vertices.try_push(self.position(std::array::from_fn(|axis| {
                        (point[axis] + grid_corner(corner, axis)) as f32
                    })))?;
                    if let (Some(source), Some(colors)) = (self.colors, &mut colors) {
                        colors.try_push(source[index])?;
                    }
                }
                faces[next] = [base, base + 1, base + 2];
                faces[next + counts[direction]] = [base, base + 2, base + 3];
                next += 1;
            }
            next += counts[direction];
        }
        mesh_batch(&vertices, &faces, colors.as_deref(), backend, context)
    }

    fn corners(&self, index: usize) -> [f32; 8] {
        let point = self.point(index);
        std::array::from_fn(|corner| {
            let mut offset = index;
            for (axis, value) in point.iter().enumerate() {
                if grid_corner(corner, axis) == 0 {
                    if *value == 0 {
                        return 0.;
                    }
                    offset -= self.stride[axis];
                }
            }
            self.density[offset]
        })
    }

    fn surface_net(
        &self,
        backend: &CpuBackend,
        context: &ExecutionContext<'_>,
    ) -> Result<NativeMeshBatch, MeshBuildError> {
        let mut lookup = filled_workspace(self.density.len(), u32::MAX, backend, context)?;
        let mut counts = [0usize; 12];
        for (index, entry) in lookup.iter_mut().enumerate() {
            if index.is_multiple_of(1024) {
                context.check()?;
            }
            let density = self.corners(index);
            let inside = density.map(|value| value > self.threshold);
            if inside.iter().all(|value| *value == inside[0]) {
                continue;
            }
            if let Some((edge, _)) = surface_net_vertex(density, inside, self.threshold, 0.) {
                counts[edge] += 1;
                *entry = edge as u32;
            }
        }
        // The pinned progress loop divides by round(active / 50), which is zero through 25.
        let count = counts.iter().sum::<usize>();
        if (1..=25).contains(&count) {
            return Err(MeshBuildError::InsufficientActiveCells);
        }
        if count > u32::MAX as usize {
            return Err(TensorError::ShapeOverflow.into());
        }
        // The first crossing edge determines insertion order; quads still iterate in grid order.
        let mut cursor = 0;
        let mut next = counts.map(|number| {
            let start = cursor;
            cursor += number;
            start
        });
        let mut vertices = filled_workspace(count, [0.; 3], backend, context)?;
        let mut colors = self
            .colors
            .map(|_| filled_workspace(count, [0.; 3], backend, context))
            .transpose()?;
        let mut gradients = filled_workspace(count, [0.; 3], backend, context)?;
        for (index, entry) in lookup.iter_mut().enumerate() {
            if index.is_multiple_of(1024) {
                context.check()?;
            }
            if *entry == u32::MAX {
                continue;
            }
            let density = self.corners(index);
            let inside = density.map(|value| value > self.threshold);
            let (edge, local) = surface_net_vertex(density, inside, self.threshold, 0.)
                .ok_or(MeshBuildError::InvalidGrid)?;
            let vertex = next[edge];
            next[edge] += 1;
            *entry = vertex as u32;
            let point = self.point(index);
            vertices[vertex] =
                self.position(std::array::from_fn(|axis| point[axis] as f32 + local[axis]));
            if let (Some(source), Some(colors)) = (self.colors, &mut colors) {
                colors[vertex] = source[index];
            }
            let solid = inside.iter().filter(|value| **value).count() as f32;
            gradients[vertex] = std::array::from_fn(|axis| {
                let positive = inside
                    .iter()
                    .enumerate()
                    .filter(|(corner, value)| **value && grid_corner(*corner, axis) != 0)
                    .count() as f32;
                positive / solid - (4. - positive) / (8. - solid)
            });
        }
        let mut faces = backend.workspace_vec(
            context,
            count.checked_mul(6).ok_or(TensorError::ShapeOverflow)?,
        )?;
        for (first, second, normal, sign) in [(0, 1, 2, 1.), (0, 2, 1, -1.), (1, 2, 0, 1.)] {
            for (index, &base) in lookup.iter().enumerate() {
                if index.is_multiple_of(4096) {
                    context.check()?;
                }
                if base == u32::MAX {
                    continue;
                }
                let point = self.point(index);
                if point[first] + 1 >= self.size[first] || point[second] + 1 >= self.size[second] {
                    continue;
                }
                let [a, b, c] = [
                    self.stride[first],
                    self.stride[second],
                    self.stride[first] + self.stride[second],
                ]
                .map(|offset| lookup[index + offset]);
                if [a, b, c].contains(&u32::MAX) {
                    continue;
                }
                if gradients[base as usize][normal] * sign > 0. {
                    faces.try_push([base, a, c])?;
                    faces.try_push([base, c, b])?;
                } else {
                    faces.try_push([base, c, a])?;
                    faces.try_push([base, b, c])?;
                }
            }
        }
        mesh_batch(&vertices, &faces, colors.as_deref(), backend, context)
    }
}

pub fn voxel_to_mesh(
    voxel: &NativeVoxelPayload,
    algorithm: VoxelMeshAlgorithm,
    threshold: f32,
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<NativeMeshPayload, MeshBuildError> {
    context.check()?;
    backend.validate_scratch_reservation(&context.scratch)?;
    let density = voxel.density();
    if !(-1.0..=1.0).contains(&threshold)
        || density.descriptor().device() != backend.device()
        || voxel
            .colors()
            .is_some_and(|tensor| tensor.descriptor().device() != backend.device())
    {
        return Err(MeshBuildError::InvalidGrid);
    }
    let &[batches, depth, height, width] = density.descriptor().shape() else {
        return Err(MeshBuildError::InvalidGrid);
    };
    let size = [depth as usize, height as usize, width as usize];
    let count = size
        .iter()
        .try_fold(1usize, |acc, value| acc.checked_mul(*value))
        .ok_or(TensorError::ShapeOverflow)?;
    let mut result = Vec::new();
    let mut values = mesh_floats(density)?;
    let mut rgb = voxel.colors().map(mesh_floats).transpose()?;
    for _ in 0..batches {
        context.check()?;
        let mut density = backend.workspace_vec(context, count)?;
        let mut colors = rgb
            .as_ref()
            .map(|_| backend.workspace_vec(context, count))
            .transpose()?;
        for index in 0..count {
            if index.is_multiple_of(4096) {
                context.check()?;
            }
            density.try_push(values.next().ok_or(MeshBuildError::InvalidGrid)?)?;
            if let (Some(source), Some(colors)) = (&mut rgb, &mut colors) {
                let mut channel = || source.next().ok_or(MeshBuildError::InvalidGrid);
                colors.try_push([channel()?, channel()?, channel()?])?;
            }
        }
        let grid = VoxelGrid {
            size,
            stride: [size[1] * size[2], size[2], 1],
            density: &density,
            colors: colors.as_deref(),
            world: voxel.world_from_grid(),
            threshold,
        };
        result.push(match algorithm {
            VoxelMeshAlgorithm::Basic => grid.basic(backend, context)?,
            VoxelMeshAlgorithm::SurfaceNet => grid.surface_net(backend, context)?,
        });
    }
    context.check()?;
    Ok(NativeMeshPayload::checked(result, false)?)
}

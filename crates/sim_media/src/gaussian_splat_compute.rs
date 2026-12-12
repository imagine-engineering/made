use crate::three_d::{
    Matrix3, axes_to_rotation, cross, difference, dot, look_at_rotation, normalize_quaternion,
    normalized, quaternion_product, rotation_matrix,
};
use crate::{
    GaussianSplatCodecError, GaussianSplatCodecLimits, GaussianSplatData, GaussianSplatRecord,
    NativeCameraPayload, NativeCameraProjection, NativeCameraRole, NativeFile3DFormat,
    NativeFile3DPayload, NativeFile3DRole, NativeMediaPayloadError, NativeMeshBatch,
    NativeMeshPayload, NativeSplatPayload, encode_gaussian_ksplat, encode_gaussian_ply,
    encode_gaussian_spz, gaussian_splat::decode_gaussian_splat_as,
};
use sim_tensor::{
    CpuBackend, CpuWorkspaceVec, DType, ExecutionContext, ImageTensor, ResizeCrop, ResizeMode,
    Tensor, TensorBackend, TensorDescriptor, TensorError,
    generated_elementwise_or_runtime_operation_13::{
        ElementwiseRuntimePartThirteenError, quantile_with_context_exact_native,
    },
    generated_linear_algebra_01::{
        LinearAlgebraPartOneError, eigh_with_context_exact_native,
        inverse_with_context_exact_native,
    },
    generated_sim_operator_indirection_01::{
        OperatorIndirectionError, tensor_from_f32_with_context_exact_native,
    },
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum GaussianSplatComputeError {
    #[error(transparent)]
    Codec(#[from] GaussianSplatCodecError),
    #[error(transparent)]
    Tensor(#[from] TensorError),
    #[error(transparent)]
    Operator(#[from] OperatorIndirectionError),
    #[error(transparent)]
    Payload(#[from] NativeMediaPayloadError),
    #[error(transparent)]
    LinearAlgebra(#[from] LinearAlgebraPartOneError),
    #[error(transparent)]
    Quantile(#[from] ElementwiseRuntimePartThirteenError),
    #[error("Invalid splat transform")]
    InvalidTransform,
    #[error("Invalid splat render parameters or projection")]
    InvalidRender,
    #[error("Invalid splat mesh parameters or density grid")]
    InvalidMesh,
    #[error("Splat tensors must be resident on the active CPU device")]
    DeviceMismatch,
    #[error("MergeSplat inputs must have the same batch size")]
    BatchMismatch,
}

pub fn splat_from_file(
    file: &NativeFile3DPayload,
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<NativeSplatPayload, GaussianSplatComputeError> {
    context.check()?;
    let mut limits = GaussianSplatCodecLimits::default();
    let available = context
        .scratch
        .bytes()
        .saturating_sub(context.scratch.in_use_bytes());
    // Bound record storage separately from the inflated SPZ stream and tensor staging.
    let budget = usize::try_from(available / 4)
        .unwrap_or(usize::MAX)
        .min(limits.maximum_decoded_bytes);
    let bytes = file.bytes();
    let (minimum_stride, coefficients, decoded_bytes) = match file.format() {
        NativeFile3DFormat::Splat => (32, 1, bytes.len()),
        NativeFile3DFormat::Ksplat => (24, 1, bytes.len()),
        NativeFile3DFormat::Ply => (3, 16, bytes.len()),
        NativeFile3DFormat::Spz => {
            // The gzip trailer only constrains the reservation. The decoder enforces the bound and verifies the stream.
            let size = bytes
                .last_chunk::<4>()
                .ok_or(GaussianSplatCodecError::InvalidLength)?;
            let decoded = usize::try_from(u32::from_le_bytes(*size))
                .map_err(|_| GaussianSplatCodecError::DecodedTooLarge)?;
            if decoded > budget {
                return Err(GaussianSplatCodecError::DecodedTooLarge.into());
            }
            limits.maximum_decoded_bytes = decoded;
            (16, 1, decoded)
        }
        _ => return Err(GaussianSplatCodecError::InvalidFormat.into()),
    };
    let record_bytes = size_of::<GaussianSplatRecord>() + coefficients * size_of::<[f32; 3]>();
    limits.maximum_splats = limits
        .maximum_splats
        .min(budget / record_bytes)
        .min(decoded_bytes / minimum_stride);
    if limits.maximum_splats == 0 {
        return Err(GaussianSplatCodecError::InvalidCount.into());
    }
    let records_workspace =
        backend.reserve_workspace(context, (limits.maximum_splats * record_bytes) as u64)?;
    let data = {
        let _inflated = if file.format() == NativeFile3DFormat::Spz {
            Some(backend.reserve_workspace(context, 2 * decoded_bytes as u64)?)
        } else {
            None
        };
        // Raw SPLAT positions can begin with the same bytes as a KSPLAT header.
        decode_gaussian_splat_as(file.bytes(), file.format(), limits, context.cancellation)?
    };
    let count = data.splats().len();
    let coefficients = data.spherical_harmonic_coefficient_count();
    let tensor = |shape: &[u64], values: &[f32]| {
        tensor_from_f32_with_context_exact_native(
            backend,
            shape,
            values,
            DType::F32,
            backend.device(),
            context,
        )
    };
    let field = |channels: usize,
                 select: fn(&GaussianSplatRecord) -> &[f32]|
     -> Result<Tensor, GaussianSplatComputeError> {
        let mut values = backend.workspace_vec::<f32>(context, count * channels)?;
        for (index, record) in data.splats().iter().enumerate() {
            if index.is_multiple_of(1024) {
                context.check()?;
            }
            for value in select(record) {
                values.try_push(*value)?;
            }
        }
        Ok(tensor(&[1, count as u64, channels as u64], &values)?)
    };
    let harmonics = {
        let mut values = backend.workspace_vec::<f32>(context, count * coefficients * 3)?;
        for (index, record) in data.splats().iter().enumerate() {
            if index.is_multiple_of(1024) {
                context.check()?;
            }
            for value in record.spherical_harmonics.iter().flatten() {
                values.try_push(*value)?;
            }
        }
        tensor(&[1, count as u64, coefficients as u64, 3], &values)?
    };
    let positions = field(3, |record| &record.position)?;
    let scales = field(3, |record| &record.scale)?;
    let rotations = field(4, |record| &record.rotation_wxyz)?;
    let opacity = field(1, |record| std::slice::from_ref(&record.opacity))?;
    drop(data);
    drop(records_workspace);
    let _validation = backend.reserve_workspace(
        context,
        (count * (11 + coefficients * 3) * size_of::<f32>()) as u64,
    )?;
    let payload =
        NativeSplatPayload::checked(positions, scales, rotations, opacity, harmonics, None)?;
    context.check()?;
    Ok(payload)
}

fn read_vector<const N: usize>(
    bytes: &[u8],
    row: usize,
) -> Result<[f32; N], GaussianSplatCodecError> {
    let start = row
        .checked_mul(size_of::<[f32; N]>())
        .ok_or(GaussianSplatCodecError::InvalidLength)?;
    let bytes = bytes
        .get(start..)
        .and_then(|bytes| bytes.get(..size_of::<[f32; N]>()))
        .ok_or(GaussianSplatCodecError::InvalidLength)?;
    let mut values = [0.; N];
    for (value, bytes) in values.iter_mut().zip(bytes.chunks_exact(4)) {
        *value = f32::from_ne_bytes(
            bytes
                .try_into()
                .map_err(|_| GaussianSplatCodecError::InvalidLength)?,
        );
    }
    Ok(values)
}

pub fn splat_to_file(
    splat: &NativeSplatPayload,
    format: NativeFile3DFormat,
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<NativeFile3DPayload, GaussianSplatComputeError> {
    context.check()?;
    let limits = GaussianSplatCodecLimits::default();
    let count = splat
        .active_splat_count(0)
        .ok_or(GaussianSplatCodecError::InvalidCount)?;
    let count = usize::try_from(count).map_err(|_| GaussianSplatCodecError::InvalidCount)?;
    if count == 0 || count > limits.maximum_splats {
        return Err(GaussianSplatCodecError::InvalidCount.into());
    }
    let coefficients = usize::try_from(
        *splat
            .spherical_harmonics()
            .descriptor()
            .shape()
            .get(2)
            .ok_or(GaussianSplatCodecError::InvalidRecord)?,
    )
    .map_err(|_| GaussianSplatCodecError::InvalidCount)?;
    let record_bytes = size_of::<GaussianSplatRecord>() + coefficients * size_of::<[f32; 3]>();
    let encoded_bytes = match format {
        NativeFile3DFormat::Ply => 4096 + count * (14 + coefficients * 3) * size_of::<f32>(),
        NativeFile3DFormat::Ksplat => 5120 + count * 44,
        NativeFile3DFormat::Spz => 512 * 1024 + count * 64,
        _ => return Err(GaussianSplatCodecError::InvalidFormat.into()),
    };
    let _workspace =
        backend.reserve_workspace(context, (count * record_bytes + encoded_bytes) as u64)?;
    check_splat_device(splat, backend)?;
    let positions = splat.positions().contiguous_bytes()?;
    let scales = splat.scales().contiguous_bytes()?;
    let rotations = splat.rotations().contiguous_bytes()?;
    let opacity = splat.opacity().contiguous_bytes()?;
    let harmonics = splat.spherical_harmonics().contiguous_bytes()?;
    let mut records = Vec::new();
    records
        .try_reserve_exact(count)
        .map_err(|_| GaussianSplatCodecError::AllocationFailed)?;
    for index in 0..count {
        if index.is_multiple_of(1024) {
            context.check()?;
        }
        let mut coefficients_for_item = Vec::with_capacity(coefficients);
        for coefficient in 0..coefficients {
            coefficients_for_item.push(read_vector(harmonics, index * coefficients + coefficient)?);
        }
        let [alpha] = read_vector(opacity, index)?;
        records.push(GaussianSplatRecord::checked(
            read_vector(positions, index)?,
            read_vector(scales, index)?,
            read_vector(rotations, index)?,
            alpha,
            coefficients_for_item,
        )?);
    }
    let data = GaussianSplatData::checked(records, limits)?;
    let bytes = match format {
        NativeFile3DFormat::Ply => encode_gaussian_ply(&data, limits, context.cancellation)?,
        NativeFile3DFormat::Ksplat => encode_gaussian_ksplat(&data, limits, context.cancellation)?,
        NativeFile3DFormat::Spz => encode_gaussian_spz(&data, limits, context.cancellation)?,
        _ => return Err(GaussianSplatCodecError::InvalidFormat.into()),
    };
    context.check()?;
    Ok(NativeFile3DPayload::checked(
        NativeFile3DRole::SplatAny,
        format,
        bytes,
    )?)
}

pub fn merge_splats(
    sources: &[&NativeSplatPayload],
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<NativeSplatPayload, GaussianSplatComputeError> {
    context.check()?;
    let batch = sources
        .first()
        .ok_or(GaussianSplatCodecError::InvalidCount)?
        .batch_count();
    let batch_size = usize::try_from(batch).map_err(|_| TensorError::ShapeOverflow)?;
    let _counts = backend.reserve_workspace(
        context,
        batch.checked_mul(8).ok_or(TensorError::ShapeOverflow)?,
    )?;
    let mut counts = vec![0u64; batch_size];
    let mut degree_size = 0;
    for source in sources {
        if source.batch_count() != batch {
            return Err(GaussianSplatComputeError::BatchMismatch);
        }
        let coefficients = *source
            .spherical_harmonics()
            .descriptor()
            .shape()
            .get(2)
            .ok_or(GaussianSplatCodecError::InvalidRecord)?;
        degree_size = degree_size.max(coefficients);
        for (index, total) in counts.iter_mut().enumerate() {
            if index.is_multiple_of(1024) {
                context.check()?;
            }
            let active = source
                .active_splat_count(index)
                .ok_or(GaussianSplatCodecError::InvalidCount)?;
            *total = total
                .checked_add(active)
                .ok_or(TensorError::ShapeOverflow)?;
        }
    }
    let padded = counts
        .iter()
        .copied()
        .max()
        .ok_or(GaussianSplatCodecError::InvalidCount)?;
    let items = batch
        .checked_mul(padded)
        .ok_or(TensorError::ShapeOverflow)?;
    let merge = |select: fn(&NativeSplatPayload) -> &Tensor,
                 tail: &[u64]|
     -> Result<Tensor, GaussianSplatComputeError> {
        let channels = tail.iter().product::<u64>();
        let capacity = usize::try_from(
            items
                .checked_mul(channels)
                .ok_or(TensorError::ShapeOverflow)?,
        )
        .map_err(|_| TensorError::ShapeOverflow)?;
        let mut values = backend.workspace_vec::<f32>(context, capacity)?;
        for (batch_index, active) in counts.iter().copied().enumerate() {
            for source in sources {
                context.check()?;
                let tensor = select(source);
                if tensor.descriptor().device() != backend.device() {
                    return Err(GaussianSplatComputeError::DeviceMismatch);
                }
                let shape = tensor.descriptor().shape();
                let width = shape
                    .get(1)
                    .copied()
                    .ok_or(GaussianSplatCodecError::InvalidRecord)?;
                let stride = shape
                    .get(2..)
                    .ok_or(GaussianSplatCodecError::InvalidRecord)?
                    .iter()
                    .product::<u64>();
                let bytes = tensor.contiguous_bytes()?;
                let count = source
                    .active_splat_count(batch_index)
                    .ok_or(GaussianSplatCodecError::InvalidCount)?;
                for row in 0..count {
                    if row.is_multiple_of(1024) {
                        context.check()?;
                    }
                    let start = (batch_index as u64 * width + row) * stride;
                    for index in start..start + stride {
                        let [value] = read_vector(
                            bytes,
                            usize::try_from(index).map_err(|_| TensorError::ShapeOverflow)?,
                        )?;
                        values.try_push(value)?;
                    }
                    for _ in stride..channels {
                        values.try_push(0.)?;
                    }
                }
            }
            for row in active..padded {
                if row.is_multiple_of(1024) {
                    context.check()?;
                }
                for _ in 0..channels {
                    values.try_push(0.)?;
                }
            }
        }
        let mut shape = vec![batch, padded];
        shape.extend_from_slice(tail);
        Ok(tensor_from_f32_with_context_exact_native(
            backend,
            &shape,
            &values,
            DType::F32,
            backend.device(),
            context,
        )?)
    };
    let positions = merge(NativeSplatPayload::positions, &[3])?;
    let scales = merge(NativeSplatPayload::scales, &[3])?;
    let rotations = merge(NativeSplatPayload::rotations, &[4])?;
    let opacity = merge(NativeSplatPayload::opacity, &[1])?;
    let harmonics = merge(NativeSplatPayload::spherical_harmonics, &[degree_size, 3])?;
    let _validation = backend.reserve_workspace(
        context,
        items
            .checked_mul((11 + degree_size * 3) * 4)
            .ok_or(TensorError::ShapeOverflow)?,
    )?;
    let payload = NativeSplatPayload::checked(
        positions,
        scales,
        rotations,
        opacity,
        harmonics,
        Some(counts),
    )?;
    context.check()?;
    Ok(payload)
}

fn check_splat_device(
    splat: &NativeSplatPayload,
    backend: &CpuBackend,
) -> Result<(), GaussianSplatComputeError> {
    for tensor in [
        splat.positions(),
        splat.scales(),
        splat.rotations(),
        splat.opacity(),
        splat.spherical_harmonics(),
    ] {
        if tensor.descriptor().device() != backend.device() {
            return Err(GaussianSplatComputeError::DeviceMismatch);
        }
    }
    Ok(())
}

fn covariance(axes: Matrix3, scales: [f32; 3]) -> Matrix3 {
    axes.map(|row| {
        let weighted = std::array::from_fn(|index| row[index] * scales[index].powi(2));
        axes.map(|column| dot(weighted, column))
    })
}

fn transformed_covariance(transform: Matrix3, scales: [f32; 3], rotation: [f32; 4]) -> Matrix3 {
    let original = covariance(rotation_matrix(rotation), scales);
    transform.map(|row| {
        let projected = std::array::from_fn(|column| dot(row, original.map(|axis| axis[column])));
        transform.map(|column| dot(projected, column))
    })
}

pub fn transform_splat(
    splat: &NativeSplatPayload,
    translation: [f64; 3],
    rotation_degrees: [f64; 3],
    scale: [f64; 3],
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<NativeSplatPayload, GaussianSplatComputeError> {
    context.check()?;
    backend.validate_scratch_reservation(&context.scratch)?;
    check_splat_device(splat, backend)?;
    if translation
        .iter()
        .any(|value| !(-100.0..=100.0).contains(value))
        || rotation_degrees
            .iter()
            .any(|value| !(-360.0..=360.0).contains(value))
        || scale.iter().any(|value| !(0.01..=100.0).contains(value))
    {
        return Err(GaussianSplatComputeError::InvalidTransform);
    }
    let [(sx, cx), (sy, cy), (sz, cz)] = rotation_degrees.map(|degrees| {
        let (sine, cosine) = (degrees.to_radians() / 2.).sin_cos();
        (sine as f32, cosine as f32)
    });
    let rotation = quaternion_product(
        quaternion_product([cz, 0., 0., sz], [cy, 0., sy, 0.]),
        [cx, sx, 0., 0.],
    );
    let axes = rotation_matrix(rotation);
    let transform = std::array::from_fn(|row| axes[row].map(|value| scale[row] as f32 * value));
    let uniform = scale[0] == scale[1] && scale[1] == scale[2];
    let [batches, width, 3] = *splat.positions().descriptor().shape() else {
        return Err(GaussianSplatCodecError::InvalidRecord.into());
    };
    let items = usize::try_from(
        batches
            .checked_mul(width)
            .ok_or(TensorError::ShapeOverflow)?,
    )
    .map_err(|_| TensorError::ShapeOverflow)?;
    let allocate = |channels| {
        backend.workspace_vec::<f32>(
            context,
            items
                .checked_mul(channels)
                .ok_or(TensorError::ShapeOverflow)?,
        )
    };
    let mut positions = allocate(3)?;
    let mut scales = allocate(3)?;
    let mut rotations = allocate(4)?;
    let source_positions = splat.positions().contiguous_bytes()?;
    let source_scales = splat.scales().contiguous_bytes()?;
    let source_rotations = splat.rotations().contiguous_bytes()?;
    let tensor = |shape: &[u64], values: &[f32]| {
        tensor_from_f32_with_context_exact_native(
            backend,
            shape,
            values,
            DType::F32,
            backend.device(),
            context,
        )
    };
    let width = usize::try_from(width).map_err(|_| TensorError::ShapeOverflow)?;
    for batch in 0..usize::try_from(batches).map_err(|_| TensorError::ShapeOverflow)? {
        context.check()?;
        let active = usize::try_from(
            splat
                .active_splat_count(batch)
                .ok_or(GaussianSplatCodecError::InvalidCount)?,
        )
        .map_err(|_| TensorError::ShapeOverflow)?;
        for start in (0..active).step_by(1024) {
            context.check()?;
            let count = (active - start).min(1024);
            let mut matrices =
                backend.workspace_vec::<f32>(context, if uniform { 0 } else { count * 9 })?;
            for offset in start..start + count {
                let row = batch * width + offset;
                let position = read_vector(source_positions, row)?;
                for (axis, shift) in transform.into_iter().zip(translation) {
                    positions.try_push(dot(axis, position) + shift as f32)?;
                }
                let radii: [f32; 3] = read_vector(source_scales, row)?;
                let orientation = read_vector(source_rotations, row)?;
                if uniform {
                    for radius in radii {
                        scales.try_push(radius * scale[0] as f32)?;
                    }
                    for value in normalize_quaternion(quaternion_product(rotation, orientation)) {
                        rotations.try_push(value)?;
                    }
                } else {
                    for value in transformed_covariance(transform, radii, orientation)
                        .into_iter()
                        .flatten()
                    {
                        matrices.try_push(value)?;
                    }
                }
            }
            if !uniform {
                let input = tensor(&[count as u64, 3, 3], &matrices)?;
                drop(matrices);
                let decomposition =
                    eigh_with_context_exact_native(backend, &input, false, context)?;
                let eigenvalues = decomposition.eigenvalues.contiguous_bytes()?;
                let eigenvectors = decomposition.eigenvectors.contiguous_bytes()?;
                for index in 0..count {
                    for value in read_vector::<3>(eigenvalues, index)? {
                        scales.try_push(value.max(0.).sqrt())?;
                    }
                    for value in axes_to_rotation(read_vector(eigenvectors, index)?) {
                        rotations.try_push(value)?;
                    }
                }
            }
        }
        // Translation must not turn the inactive part of a padded batch into data.
        for row in active..width {
            if row.is_multiple_of(1024) {
                context.check()?;
            }
            for _ in 0..3 {
                positions.try_push(0.)?;
                scales.try_push(0.)?;
                rotations.try_push(0.)?;
            }
            rotations.try_push(0.)?;
        }
    }
    let output_positions = tensor(splat.positions().descriptor().shape(), &positions)?;
    drop(positions);
    let output_scales = tensor(splat.scales().descriptor().shape(), &scales)?;
    drop(scales);
    let output_rotations = tensor(splat.rotations().descriptor().shape(), &rotations)?;
    drop(rotations);
    let _validation = backend.reserve_workspace(context, splat.resident_bytes())?;
    let result = NativeSplatPayload::checked(
        output_positions,
        output_scales,
        output_rotations,
        splat.opacity().clone(),
        splat.spherical_harmonics().clone(),
        splat.counts().map(<[_]>::to_vec),
    )?;
    context.check()?;
    Ok(result)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SplatRenderStyle {
    Color,
    Clay,
    Depth,
    Normal,
}

pub struct SplatRenderOptions<'a> {
    pub width: usize,
    pub height: usize,
    pub frames: i32,
    pub scale: f32,
    pub sharpen: f32,
    pub headlight: f32,
    pub opacity_threshold: f32,
    pub style: SplatRenderStyle,
    pub background: [f32; 3],
    pub plate: Option<&'a ImageTensor>,
    pub camera: Option<&'a NativeCameraPayload>,
}

#[derive(Clone, Copy)]
struct View {
    eye: [f32; 3],
    target: [f32; 3],
    rotation: [f32; 4],
    focal: f32,
    orthographic: bool,
}

fn vector_length(vector: [f32; 3]) -> f32 {
    dot(vector, vector).sqrt()
}

fn splat_coordinates([x, y, z]: [f32; 3]) -> [f32; 3] {
    [x, -y, -z]
}

fn quantile(
    values: &[f32],
    fraction: f32,
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<f32, GaussianSplatComputeError> {
    let input = tensor_from_f32_with_context_exact_native(
        backend,
        &[values.len() as u64],
        values,
        DType::F32,
        backend.device(),
        context,
    )?;
    let output = quantile_with_context_exact_native(backend, &input, fraction, None, context)?;
    let [value] = read_vector(output.contiguous_bytes()?, 0)?;
    Ok(value)
}

impl View {
    fn orbit(self, angle: f64) -> Self {
        let (sine, cosine) = angle.sin_cos();
        let (sine, cosine) = (sine as f32, cosine as f32);
        let [x, y, z] = difference(self.eye, self.target);
        let offset = [cosine * x + sine * z, y, -sine * x + cosine * z];
        let (sine, cosine) = (angle / 2.).sin_cos();
        Self {
            eye: std::array::from_fn(|axis| self.target[axis] + offset[axis]),
            rotation: quaternion_product([cosine as f32, 0., sine as f32, 0.], self.rotation),
            ..self
        }
    }

    fn basis(self) -> Matrix3 {
        let rotation = rotation_matrix(self.rotation);
        std::array::from_fn(|column| {
            let direction = rotation.map(|row| {
                if column == 0 {
                    row[column]
                } else {
                    -row[column]
                }
            });
            normalized(splat_coordinates(direction), 1e-8)
        })
    }

    fn from_camera(
        camera: &NativeCameraPayload,
        half_size: f64,
    ) -> Result<Self, GaussianSplatComputeError> {
        camera.validate()?;
        if camera.role() != NativeCameraRole::Load3D {
            return Err(NativeMediaPayloadError::InvalidCamera.into());
        }
        let eye = *camera.position();
        let target = *camera.target();
        let rotation = camera
            .orientation_wxyz()
            .copied()
            .unwrap_or_else(|| look_at_rotation(eye, target, 0.));
        let (focal, orthographic) = match camera.projection() {
            NativeCameraProjection::Viewer {
                fov_degrees,
                orthographic,
            } => (
                half_size / (fov_degrees.to_radians() / 2.).tan() * camera.zoom(),
                orthographic,
            ),
            NativeCameraProjection::Perspective { fov_degrees, .. } => (
                half_size / (f64::from(fov_degrees).to_radians() / 2.).tan() * camera.zoom(),
                false,
            ),
            NativeCameraProjection::Orthographic {
                left,
                right,
                bottom,
                top,
                ..
            } => {
                let span = (right - left).min(top - bottom);
                (
                    half_size
                        * 2.
                        * camera.zoom()
                        * f64::from(vector_length(difference(eye, target)).max(1e-6))
                        / f64::from(span),
                    true,
                )
            }
        };
        Ok(Self {
            eye,
            target,
            rotation,
            focal: focal as f32,
            orthographic,
        })
    }
}

#[derive(Clone, Copy)]
struct Gaussian {
    position: [f32; 3],
    color: [f32; 3],
    opacity: f32,
    scales: [f32; 3],
    rotation: [f32; 4],
}

fn linear_color(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn display_color(value: f32) -> f32 {
    if value <= 0.0031308 {
        value * 12.92
    } else {
        1.055 * value.powf(1. / 2.4) - 0.055
    }
}

fn active_gaussians(
    splat: &NativeSplatPayload,
    batch: usize,
    threshold: f32,
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<CpuWorkspaceVec<Gaussian>, GaussianSplatComputeError> {
    let active = usize::try_from(
        splat
            .active_splat_count(batch)
            .ok_or(GaussianSplatCodecError::InvalidCount)?,
    )
    .map_err(|_| TensorError::ShapeOverflow)?;
    let width = usize::try_from(
        *splat
            .positions()
            .descriptor()
            .shape()
            .get(1)
            .ok_or(GaussianSplatCodecError::InvalidCount)?,
    )
    .map_err(|_| TensorError::ShapeOverflow)?;
    let coefficient_count = usize::try_from(
        *splat
            .spherical_harmonics()
            .descriptor()
            .shape()
            .get(2)
            .ok_or(GaussianSplatCodecError::InvalidRecord)?,
    )
    .map_err(|_| TensorError::ShapeOverflow)?;
    let positions = splat.positions().contiguous_bytes()?;
    let radii = splat.scales().contiguous_bytes()?;
    let rotations = splat.rotations().contiguous_bytes()?;
    let opacity = splat.opacity().contiguous_bytes()?;
    let harmonics = splat.spherical_harmonics().contiguous_bytes()?;
    let mut items = backend.workspace_vec(context, active)?;
    for index in 0..active {
        if index.is_multiple_of(1024) {
            context.check()?;
        }
        let row = batch * width + index;
        let [opacity] = read_vector(opacity, row)?;
        if opacity < threshold {
            continue;
        }
        let color = read_vector::<3>(harmonics, row * coefficient_count)?
            .map(|component| (component * 0.2820948 + 0.5).clamp(0., 1.));
        items.try_push(Gaussian {
            position: read_vector(positions, row)?,
            color,
            opacity,
            scales: read_vector(radii, row)?,
            rotation: read_vector(rotations, row)?,
        })?;
    }
    Ok(items)
}

fn quantile_stride(count: usize) -> usize {
    let maximum = 1 << 24;
    if count > maximum {
        count / maximum + 1
    } else {
        1
    }
}

fn auto_view(
    items: &[Gaussian],
    half_size: f64,
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<View, GaussianSplatComputeError> {
    let mut center = [0.; 3];
    for (index, item) in items.iter().enumerate() {
        if index.is_multiple_of(1024) {
            context.check()?;
        }
        for (total, value) in center.iter_mut().zip(item.position) {
            *total += value;
        }
    }
    let extent = if items.is_empty() {
        1.
    } else {
        center = center.map(|value| value / items.len() as f32);
        let stride = quantile_stride(items.len());
        let mut distances = backend.workspace_vec(context, items.len().div_ceil(stride))?;
        for (index, item) in items.iter().step_by(stride).enumerate() {
            if index.is_multiple_of(1024) {
                context.check()?;
            }
            distances.try_push(vector_length(difference(item.position, center)))?;
        }
        quantile(&distances, 0.99, backend, context)?.max(1e-4)
    };
    let (sy, cy) = 35_f64.to_radians().sin_cos();
    let (sp, cp) = 30_f64.to_radians().sin_cos();
    let tangent = 17.5_f64.to_radians().tan();
    let distance = extent / (tangent * 0.9) as f32;
    let forward = [-cp * sy, sp, cp * cy].map(|component| component as f32 * distance);
    let eye = splat_coordinates(difference(center, forward));
    let target = splat_coordinates(center);
    Ok(View {
        eye,
        target,
        rotation: look_at_rotation(eye, target, 0.),
        focal: (half_size / tangent) as f32,
        orthographic: false,
    })
}

struct ProjectedGaussian {
    ordinal: usize,
    center: [f32; 2],
    position: [f32; 3],
    inverse: Matrix3,
    weighted: [f32; 3],
    squared: f32,
    radius: f32,
    size: usize,
    normal: [f32; 3],
    color: [f32; 3],
    opacity: f32,
}

struct ProjectionPlane {
    origin: [f32; 2],
    focal: f32,
    orthographic: bool,
}

impl ProjectionPlane {
    fn project(
        &self,
        view: View,
        items: &[Gaussian],
        options: &SplatRenderOptions<'_>,
        backend: &CpuBackend,
        context: &ExecutionContext<'_>,
    ) -> Result<CpuWorkspaceVec<ProjectedGaussian>, GaussianSplatComputeError> {
        let basis = view.basis();
        let eye = splat_coordinates(view.eye);
        let mut projected = backend.workspace_vec(context, items.len())?;
        for chunk in items.chunks(1024) {
            context.check()?;
            let first = projected.len();
            let mut matrices = backend.workspace_vec::<f32>(context, chunk.len() * 9)?;
            for item in chunk {
                let position = basis.map(|row| dot(row, difference(item.position, eye)));
                let [x, y, z] = position;
                if z <= 0.01 {
                    continue;
                }
                let scales = item.scales.map(|radius| radius * options.scale);
                let rotation = rotation_matrix(item.rotation);
                let axes = basis.map(|row| {
                    std::array::from_fn(|column| dot(row, rotation.map(|axis| axis[column])))
                });
                let mut matrix = covariance(axes, scales);
                let regularization = (matrix[0][0] + matrix[1][1] + matrix[2][2]) / 3. * 1e-3;
                for (index, row) in matrix.iter_mut().enumerate() {
                    row[index] += regularization;
                    for value in row {
                        matrices.try_push(*value)?;
                    }
                }
                let shortest = (1..3).fold(0, |best, index| {
                    if scales[index] < scales[best] {
                        index
                    } else {
                        best
                    }
                });
                let mut normal = axes.map(|axis| axis[shortest]);
                if normal[2] > 0. {
                    normal = normal.map(|value| -value);
                }
                let inverse_depth = if self.orthographic { 1. } else { 1. / z };
                let gain = self.focal * inverse_depth;
                let depth_gain = if self.orthographic {
                    0.
                } else {
                    -self.focal * inverse_depth.powi(2)
                };
                let center = [
                    self.origin[0] + self.focal * x * inverse_depth,
                    self.origin[1] + self.focal * y * inverse_depth,
                ];
                let jacobian = [[gain, 0., depth_gain * x], [0., gain, depth_gain * y]];
                let [horizontal, vertical] = jacobian;
                let [first_row, second_row] = jacobian.map(|axis| {
                    std::array::from_fn(|column| dot(axis, matrix.map(|row| row[column])))
                });
                let a = dot(first_row, horizontal);
                let b = dot(first_row, vertical);
                let c = dot(second_row, vertical);
                let largest = (a + c) * 0.5 + (((a - c) * 0.5).powi(2) + b * b).sqrt();
                let radius = 3. * largest.max(1e-8).sqrt();
                if !radius.is_finite() || !center.into_iter().all(f32::is_finite) {
                    return Err(GaussianSplatComputeError::InvalidRender);
                }
                let color = match options.style {
                    SplatRenderStyle::Color => item.color.map(linear_color),
                    SplatRenderStyle::Clay => [0.75; 3],
                    _ => item.color,
                };
                projected.try_push(ProjectedGaussian {
                    ordinal: projected.len(),
                    center: center.map(f32::round_ties_even),
                    position,
                    inverse: [[0.; 3]; 3],
                    weighted: [0.; 3],
                    squared: 0.,
                    radius,
                    size: 0,
                    normal,
                    color,
                    opacity: item.opacity,
                })?;
            }
            let count = projected.len() - first;
            if count == 0 {
                continue;
            }
            let tensor = tensor_from_f32_with_context_exact_native(
                backend,
                &[count as u64, 3, 3],
                &matrices,
                DType::F32,
                backend.device(),
                context,
            )?;
            drop(matrices);
            let inverse = inverse_with_context_exact_native(backend, &tensor, context)?;
            let bytes = inverse.contiguous_bytes()?;
            for (index, item) in projected.iter_mut().skip(first).enumerate() {
                let values = read_vector::<9>(bytes, index)?;
                item.inverse = std::array::from_fn(|row| {
                    std::array::from_fn(|column| values[row * 3 + column])
                });
                item.weighted = item.inverse.map(|axis| dot(axis, item.position));
                item.squared = dot(item.position, item.weighted);
            }
        }
        if !projected.is_empty() {
            let stride = quantile_stride(projected.len());
            let mut radii = backend.workspace_vec(context, projected.len().div_ceil(stride))?;
            for item in projected.iter().step_by(stride) {
                radii.try_push(item.radius)?;
            }
            let maximum = (options.width.min(options.height) / 16).max(24);
            let limit =
                (quantile(&radii, 0.995, backend, context)?.ceil() as usize).clamp(2, maximum);
            for item in projected.iter_mut() {
                item.size = [16, 64, 256]
                    .into_iter()
                    .find(|&level| level < limit && item.radius * (4. / 3.) <= level as f32)
                    .unwrap_or(limit);
            }
        }
        Ok(projected)
    }

    fn alpha(&self, item: &ProjectedGaussian, column: usize, row: usize) -> f32 {
        let x = (column as f32 - self.origin[0]) / self.focal;
        let y = (row as f32 - self.origin[1]) / self.focal;
        let [[a, b, c], [_, d, e], [_, _, f]] = item.inverse;
        let squared = if self.orthographic {
            let [x, y, z] = difference([x, y, 0.], item.position);
            let horizontal = (2. * b).mul_add(y, a.mul_add(x, 2. * c * z));
            let total = y.mul_add(d.mul_add(y, 2. * e * z), x.mul_add(horizontal, (f * z) * z));
            let projected = e.mul_add(y, c.mul_add(x, f * z));
            total - projected * projected / f.max(1e-12)
        } else {
            let norm = x.mul_add(a.mul_add(x, 2. * c), f);
            let norm = y.mul_add(d.mul_add(y, 2. * e), norm);
            let norm = (2. * b * x).mul_add(y, norm);
            let [wx, wy, wz] = item.weighted;
            let projected = y.mul_add(wy, x.mul_add(wx, wz));
            item.squared - projected * projected / norm.max(1e-12)
        };
        (item.opacity * (-0.5 * squared.max(0.)).exp()).clamp(0., 0.999)
    }
}

#[derive(Clone, Copy, Default)]
struct SlabPixel {
    opacity: f32,
    thickness: f32,
    color: [f32; 3],
    weight: f32,
    normal: [f32; 3],
    depth: f32,
}

#[derive(Clone, Copy)]
struct Pixel {
    color: [f32; 3],
    transmission: f32,
    normal: [f32; 3],
    depth: f32,
}

impl Pixel {
    fn coverage(&self) -> f32 {
        1. - self.transmission
    }

    fn composite(&mut self, slab: &SlabPixel) -> f32 {
        let opacity = 1. - (-slab.thickness).exp();
        let front = self.transmission * opacity;
        self.transmission *= 1. - opacity;
        let weight = slab.weight.max(1e-8);
        let alpha = slab.opacity.max(1e-8);
        for component in 0..3 {
            self.color[component] =
                front.mul_add(slab.color[component] / weight, self.color[component]);
            self.normal[component] =
                front.mul_add(slab.normal[component] / alpha, self.normal[component]);
        }
        self.depth = front.mul_add(slab.depth / alpha, self.depth);
        front
    }
}

fn filled_workspace<T: Copy>(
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

impl SplatRenderOptions<'_> {
    fn rasterize(
        &self,
        plane: &ProjectionPlane,
        projected: &mut [ProjectedGaussian],
        backend: &CpuBackend,
        context: &ExecutionContext<'_>,
    ) -> Result<CpuWorkspaceVec<Pixel>, GaussianSplatComputeError> {
        let pixels = self.width * self.height;
        let empty = Pixel {
            color: [0.; 3],
            normal: [0.; 3],
            depth: 0.,
            transmission: 1.,
        };
        let mut output = filled_workspace(pixels, empty, backend, context)?;
        if projected.is_empty() {
            return Ok(output);
        }
        let mut slab = filled_workspace(pixels, SlabPixel::default(), backend, context)?;
        let count = projected.len();
        let slabs = (count / 1000).clamp(1, 256);
        if slabs > 1 {
            projected.sort_unstable_by(|left, right| {
                left.position[2]
                    .total_cmp(&right.position[2])
                    .then(left.ordinal.cmp(&right.ordinal))
            });
        }
        let mut stale = 0;
        let boundary = |index: usize| {
            ((index as f64 * count as f64 / slabs as f64).round_ties_even() as usize).min(count)
        };
        for index in 0..slabs {
            context.check()?;
            slab.fill(SlabPixel::default());
            let group = projected
                .get_mut(boundary(index)..boundary(index + 1))
                .ok_or(GaussianSplatComputeError::InvalidRender)?;
            group.sort_unstable_by_key(|item| (item.size, item.ordinal));
            for (ordinal, item) in group.iter().enumerate() {
                if ordinal.is_multiple_of(64) {
                    context.check()?;
                }
                let [cx, cy] = item.center;
                let radius = item.size as f32;
                let start_x = ((cx - radius) as usize).min(self.width);
                let end_x = ((cx + radius + 1.) as usize).min(self.width);
                let start_y = ((cy - radius) as usize).min(self.height);
                let end_y = ((cy + radius + 1.) as usize).min(self.height);
                for row in start_y..end_y {
                    for column in start_x..end_x {
                        let alpha = plane.alpha(item, column, row);
                        let pixel = slab
                            .get_mut(row * self.width + column)
                            .ok_or(GaussianSplatComputeError::InvalidRender)?;
                        pixel.opacity += alpha;
                        pixel.thickness -= (-alpha).ln_1p();
                        let weight = if self.sharpen == 1. {
                            alpha
                        } else {
                            alpha.powf(self.sharpen)
                        };
                        pixel.weight += weight;
                        for channel in 0..3 {
                            pixel.color[channel] += weight * item.color[channel];
                            pixel.normal[channel] += alpha * item.normal[channel];
                        }
                        pixel.depth += alpha * item.position[2];
                    }
                }
            }
            let mut maximum = 0_f32;
            for (offset, (pixel, layer)) in output.iter_mut().zip(slab.iter()).enumerate() {
                if offset.is_multiple_of(4096) {
                    context.check()?;
                }
                maximum = maximum.max(pixel.composite(layer));
            }
            if index % 8 == 7 {
                stale = if maximum < 1e-3 { stale + 1 } else { 0 };
                if stale >= 2 {
                    break;
                }
            }
        }
        Ok(output)
    }

    fn smooth_normals(
        &self,
        pixels: &mut [Pixel],
        backend: &CpuBackend,
        context: &ExecutionContext<'_>,
    ) -> Result<(), TensorError> {
        let mut kernel: [f32; 9] =
            std::array::from_fn(|index| (-0.5 * ((index as f32 - 4.) / 1.2).powi(2)).exp());
        let sum = kernel.iter().sum::<f32>();
        for value in &mut kernel {
            *value /= sum;
        }
        let mut temporary = filled_workspace(pixels.len(), [0.; 4], backend, context)?;
        for (index, result) in temporary.iter_mut().enumerate() {
            if index.is_multiple_of(4096) {
                context.check()?;
            }
            let row = index / self.width;
            let column = index % self.width;
            for (tap, weight) in kernel.iter().enumerate() {
                let Some(x) = (column + tap).checked_sub(4).filter(|x| *x < self.width) else {
                    continue;
                };
                let pixel = &pixels[row * self.width + x];
                let [x, y, z] = pixel.normal;
                for (value, channel) in result.iter_mut().zip([x, y, z, pixel.coverage()]) {
                    *value += weight * channel;
                }
            }
        }
        for (index, pixel) in pixels.iter_mut().enumerate() {
            if index.is_multiple_of(4096) {
                context.check()?;
            }
            let row = index / self.width;
            let column = index % self.width;
            let mut values = [0.; 4];
            for (tap, weight) in kernel.iter().enumerate() {
                let Some(y) = (row + tap).checked_sub(4).filter(|y| *y < self.height) else {
                    continue;
                };
                for (value, channel) in values.iter_mut().zip(temporary[y * self.width + column]) {
                    *value += weight * channel;
                }
            }
            let [x, y, z, coverage] = values;
            pixel.normal = normalized([x, y, z].map(|v| v / coverage.max(1e-6)), 1e-6);
        }
        Ok(())
    }

    fn frame(
        &self,
        view: View,
        items: &[Gaussian],
        plate: Option<&[f32]>,
        buffers: (&mut [f32], &mut [f32]),
        backend: &CpuBackend,
        context: &ExecutionContext<'_>,
    ) -> Result<(), GaussianSplatComputeError> {
        let focal = if view.orthographic {
            view.focal / vector_length(difference(view.eye, view.target)).max(1e-6)
        } else {
            view.focal
        };
        let plane = ProjectionPlane {
            origin: [self.width as f32 / 2., self.height as f32 / 2.],
            focal,
            orthographic: view.orthographic,
        };
        let mut projected = plane.project(view, items, self, backend, context)?;
        let empty = projected.is_empty();
        let mut pixels = self.rasterize(&plane, &mut projected, backend, context)?;
        drop(projected);
        if !empty
            && (self.headlight > 0.
                || matches!(
                    self.style,
                    SplatRenderStyle::Normal | SplatRenderStyle::Clay
                ))
        {
            self.smooth_normals(&mut pixels, backend, context)?;
        }
        let mut near = f32::INFINITY;
        let mut far = f32::NEG_INFINITY;
        if self.style == SplatRenderStyle::Depth {
            for pixel in pixels.iter_mut().filter(|pixel| pixel.coverage() > 0.5) {
                pixel.depth /= pixel.coverage();
                near = near.min(pixel.depth);
                far = far.max(pixel.depth);
            }
        }
        let light = normalized([-0.4, -0.7, -0.6], 1e-8);
        let (image, mask) = buffers;
        for (index, ((pixel, color), coverage)) in pixels
            .iter()
            .zip(image.chunks_exact_mut(3))
            .zip(mask)
            .enumerate()
        {
            if index.is_multiple_of(4096) {
                context.check()?;
            }
            *coverage = pixel.coverage().clamp(0., 1.);
            let background = if let Some(values) = plate {
                let offset = index * 3;
                let rgb: [f32; 3] = values
                    .get(offset..offset + 3)
                    .and_then(|values| values.try_into().ok())
                    .ok_or(GaussianSplatComputeError::InvalidRender)?;
                rgb.map(|value| value.clamp(0., 1.))
            } else {
                self.background
            };
            let rgb = match self.style {
                SplatRenderStyle::Color if empty => background,
                _ if empty => [0.; 3],
                SplatRenderStyle::Depth if *coverage > 0.5 => {
                    [(far - pixel.depth) / (far - near).max(1e-6); 3]
                }
                SplatRenderStyle::Normal if *coverage > 0.5 => {
                    let [x, y, z] = pixel.normal;
                    [x, -y, -z].map(|value| value * 0.5 + 0.5)
                }
                SplatRenderStyle::Normal | SplatRenderStyle::Depth => [0.; 3],
                SplatRenderStyle::Clay => {
                    let diffuse = (dot(pixel.normal, light) * 0.5 + 0.5).clamp(0., 1.);
                    let shade = 0.35 + 0.65 * diffuse * diffuse;
                    std::array::from_fn(|axis| {
                        pixel
                            .transmission
                            .mul_add(background[axis], pixel.color[axis] * shade)
                    })
                }
                SplatRenderStyle::Color => {
                    let diffuse = (-pixel.normal[2]).clamp(0., 1.);
                    let shade = 1. - 0.6 * self.headlight + 0.6 * self.headlight * diffuse;
                    std::array::from_fn(|axis| {
                        display_color(
                            pixel
                                .transmission
                                .mul_add(linear_color(background[axis]), pixel.color[axis] * shade),
                        )
                    })
                }
            };
            color.copy_from_slice(&rgb.map(|channel| channel.clamp(0., 1.)));
        }
        Ok(())
    }
}

pub fn render_splats(
    splat: &NativeSplatPayload,
    options: &SplatRenderOptions<'_>,
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<(ImageTensor, Tensor), GaussianSplatComputeError> {
    context.check()?;
    backend.validate_scratch_reservation(&context.scratch)?;
    check_splat_device(splat, backend)?;
    if !(64..=2048).contains(&options.width)
        || !(64..=2048).contains(&options.height)
        || !(-240..=240).contains(&options.frames)
        || !(0.1..=5.).contains(&options.scale)
        || !(1.0..=8.).contains(&options.sharpen)
        || !(0.0..=3.).contains(&options.headlight)
        || !(0.0..=1.).contains(&options.opacity_threshold)
        || options
            .background
            .iter()
            .any(|value| !(0.0..=1.).contains(value))
    {
        return Err(GaussianSplatComputeError::InvalidRender);
    }
    let frames = (options.frames.unsigned_abs() as usize).max(1);
    let batches = usize::try_from(splat.batch_count()).map_err(|_| TensorError::ShapeOverflow)?;
    let total = frames
        .checked_mul(batches)
        .ok_or(TensorError::ShapeOverflow)?;
    let frame_pixels = options.width * options.height;
    let pixels = frame_pixels
        .checked_mul(total)
        .ok_or(TensorError::ShapeOverflow)?;
    let mut image = filled_workspace(
        pixels.checked_mul(3).ok_or(TensorError::ShapeOverflow)?,
        0_f32,
        backend,
        context,
    )?;
    let mut mask = filled_workspace(pixels, 0_f32, backend, context)?;
    let width = options.width as u64;
    let height = options.height as u64;
    let half_size = options.width.min(options.height) as f64 / 2.;
    let supplied = options
        .camera
        .map(|camera| View::from_camera(camera, half_size))
        .transpose()?;
    let plate = if let Some(source) = options.plate {
        let (batch, source_height, source_width, channels) = source.dimensions()?;
        if batch == 0 || channels < 3 || source.tensor().descriptor().device() != backend.device() {
            return Err(GaussianSplatComputeError::InvalidRender);
        }
        let source = if channels == 3 {
            source.clone()
        } else {
            let values = source.as_f32_slice()?;
            let mut rgb = backend.workspace_vec(context, values.len() / channels as usize * 3)?;
            for (index, pixel) in values.chunks_exact(channels as usize).enumerate() {
                if index.is_multiple_of(4096) {
                    context.check()?;
                }
                for value in pixel.iter().take(3) {
                    rgb.try_push(*value)?;
                }
            }
            ImageTensor::from_f32(
                backend,
                context,
                batch,
                source_height,
                source_width,
                3,
                &rgb,
            )?
        };
        Some(source.resize(
            width,
            height,
            ResizeMode::Bicubic,
            ResizeCrop::Disabled,
            backend,
            context,
        )?)
    } else {
        None
    };
    let plate_values = plate.as_ref().map(ImageTensor::as_f32_slice).transpose()?;
    let mut buffers = image
        .chunks_exact_mut(frame_pixels * 3)
        .zip(mask.chunks_exact_mut(frame_pixels));
    for batch in 0..batches {
        let items = active_gaussians(splat, batch, options.opacity_threshold, backend, context)?;
        let view = match supplied {
            Some(view) => view,
            None => auto_view(&items, half_size, backend, context)?,
        };
        for frame in 0..frames {
            context.check()?;
            let angle = std::f64::consts::TAU * frame as f64 / frames as f64
                * options.frames.signum() as f64;
            let view = if frames > 1 { view.orbit(angle) } else { view };
            let background = if let Some(plate) = plate_values {
                let stride = frame_pixels * 3;
                let count = plate.len() / stride;
                if count == 0 {
                    return Err(GaussianSplatComputeError::InvalidRender);
                }
                let offset = (batch * frames + frame) % count * stride;
                Some(
                    plate
                        .get(offset..offset + stride)
                        .ok_or(GaussianSplatComputeError::InvalidRender)?,
                )
            } else {
                None
            };
            options.frame(
                view,
                &items,
                background,
                buffers
                    .next()
                    .ok_or(GaussianSplatComputeError::InvalidRender)?,
                backend,
                context,
            )?;
        }
    }
    let output = ImageTensor::from_f32(backend, context, total as u64, height, width, 3, &image)?;
    drop(image);
    let coverage = tensor_from_f32_with_context_exact_native(
        backend,
        &[total as u64, height, width],
        &mask,
        DType::F32,
        backend.device(),
        context,
    )?;
    context.check()?;
    Ok((output, coverage))
}

#[derive(Clone, Copy)]
pub struct SplatMeshOptions {
    pub resolution: usize,
    pub kernel: usize,
    pub smooth: usize,
    pub level: f64,
    pub min_component: usize,
    pub min_opacity: f32,
    pub color_sharpen: f32,
}

#[derive(Default, Clone, Copy)]
struct DensityVoxel {
    density: f32,
    weighted_color: [half::f16; 4],
    vertex: Option<std::num::NonZeroU32>,
}

#[derive(Clone, Copy)]
struct DensityRow {
    start: usize,
    end: usize,
    offset: usize,
}

impl DensityRow {
    fn index(self, z: usize) -> Option<usize> {
        (self.start..self.end)
            .contains(&z)
            .then(|| self.offset + (z - self.start))
    }
}

struct DensityGrid {
    origin: [f32; 3],
    spacing: f32,
    size: [usize; 3],
    rows: CpuWorkspaceVec<DensityRow>,
    voxels: CpuWorkspaceVec<DensityVoxel>,
    sharpen: f32,
}

impl DensityGrid {
    fn build(
        items: &[Gaussian],
        options: SplatMeshOptions,
        backend: &CpuBackend,
        context: &ExecutionContext<'_>,
    ) -> Result<Self, GaussianSplatComputeError> {
        let mut low = [f32::INFINITY; 3];
        let mut high = [f32::NEG_INFINITY; 3];
        let mut scales = backend.workspace_vec(
            context,
            items
                .len()
                .checked_mul(3)
                .ok_or(TensorError::ShapeOverflow)?,
        )?;
        for (index, item) in items.iter().enumerate() {
            if index.is_multiple_of(1024) {
                context.check()?;
            }
            for axis in 0..3 {
                low[axis] = low[axis].min(item.position[axis]);
                high[axis] = high[axis].max(item.position[axis]);
                scales.try_push(item.scales[axis])?;
            }
        }
        // Torch median selects the lower middle scale even for an even population.
        let middle = (scales.len() - 1) / 2;
        let pad = 4. * *scales.select_nth_unstable_by(middle, f32::total_cmp).1;
        drop(scales);
        let origin = low.map(|value| value - pad);
        let extent = difference(high.map(|value| value + pad), origin);
        if !extent
            .iter()
            .all(|length| length.is_finite() && *length >= 0.)
        {
            return Err(GaussianSplatComputeError::InvalidMesh);
        }
        let spacing = (extent.into_iter().fold(0., f32::max) / options.resolution as f32).max(1e-8);
        let size = extent.map(|value| (value / spacing).ceil() as usize + 1);
        let mut rows = filled_workspace(
            size[0] * size[1],
            DensityRow {
                start: size[2],
                end: 0,
                offset: 0,
            },
            backend,
            context,
        )?;
        let center = |item: &Gaussian| {
            difference(item.position, origin)
                .map(|value| (value / spacing).round_ties_even() as i32)
        };
        let radius = |item: &Gaussian| {
            ((3. * item.scales.into_iter().fold(0., f32::max) / spacing).ceil() as usize)
                .clamp(1, options.kernel) as i32
        };
        // Reserve only occupied row spans plus one preceding cell for surface-net corners.
        for (index, item) in items.iter().enumerate() {
            if index.is_multiple_of(256) {
                context.check()?;
            }
            let point = center(item);
            let width = radius(item);
            let bounds = |axis: usize| {
                (point[axis] - width - 1).max(0) as usize
                    ..(point[axis] + width + 1).min(size[axis] as i32) as usize
            };
            let depth = bounds(2);
            for x in bounds(0) {
                for y in bounds(1) {
                    let row = &mut rows[x * size[1] + y];
                    row.start = row.start.min(depth.start);
                    row.end = row.end.max(depth.end);
                }
            }
        }
        let mut length = 0;
        for row in rows.iter_mut() {
            row.offset = length;
            length += row.end.saturating_sub(row.start);
        }
        let voxels = filled_workspace(length, DensityVoxel::default(), backend, context)?;
        let mut grid = Self {
            origin,
            spacing,
            size,
            rows,
            voxels,
            sharpen: options.color_sharpen,
        };
        for width in 1..=options.kernel as i32 {
            for (index, item) in items.iter().enumerate() {
                if index.is_multiple_of(32) {
                    context.check()?;
                }
                if radius(item) == width {
                    grid.accumulate(item, center(item), width)?;
                }
            }
        }
        Ok(grid)
    }

    fn accumulate(
        &mut self,
        item: &Gaussian,
        center: [i32; 3],
        width: i32,
    ) -> Result<(), GaussianSplatComputeError> {
        let axes = rotation_matrix(item.rotation);
        let inverse = axes.map(|row| {
            let weighted =
                std::array::from_fn(|axis| row[axis] * item.scales[axis].max(1e-8).powi(2).recip());
            axes.map(|column| dot(weighted, column))
        });
        let range = |axis: usize| center[axis] - width..=center[axis] + width;
        for x in range(0) {
            for y in range(1) {
                for z in range(2) {
                    let point = [x, y, z];
                    let delta = std::array::from_fn(|axis| {
                        self.origin[axis] + point[axis] as f32 * self.spacing - item.position[axis]
                    });
                    let quadratic = dot(delta, inverse.map(|row| dot(delta, row)));
                    if quadratic >= 9. {
                        continue;
                    }
                    let weight = item.opacity * (-0.5 * quadratic).exp();
                    let bounded = std::array::from_fn(|axis| {
                        point[axis].clamp(0, self.size[axis] as i32 - 1) as usize
                    });
                    let index = self
                        .index(bounded)
                        .ok_or(GaussianSplatComputeError::InvalidMesh)?;
                    let voxel = &mut self.voxels[index];
                    voxel.density += weight;
                    let strength = weight.powf(self.sharpen);
                    for (component, value) in voxel
                        .weighted_color
                        .iter_mut()
                        .zip(item.color.into_iter().chain([1.]))
                    {
                        *component += half::f16::from_f32(value * strength);
                    }
                }
            }
        }
        Ok(())
    }

    fn index(&self, [x, y, z]: [usize; 3]) -> Option<usize> {
        self.rows[x * self.size[1] + y].index(z)
    }

    fn sample(&self, point: [usize; 3]) -> DensityVoxel {
        self.index(point)
            .map(|index| self.voxels[index])
            .unwrap_or_default()
    }

    fn color(&self, position: [f32; 3]) -> [f32; 3] {
        let coords: [f64; 3] = std::array::from_fn(|axis| {
            ((position[axis] - self.origin[axis]) / self.spacing)
                .clamp(0., (self.size[axis] - 1) as f32) as f64
        });
        let mut total = [0f64; 4];
        for corner in 0..8 {
            let mut weight = 1.;
            let point = std::array::from_fn(|axis| {
                let fraction = coords[axis].fract();
                let offset = (corner >> axis) & 1;
                weight *= if offset == 0 { 1. - fraction } else { fraction };
                (coords[axis] as usize + offset).min(self.size[axis] - 1)
            });
            let voxel = self.sample(point);
            let mut values = voxel.weighted_color.map(half::f16::to_f32);
            if self.sharpen == 1. {
                values[3] = voxel.density;
            }
            for (sum, value) in total.iter_mut().zip(values) {
                *sum += weight * f64::from(value);
            }
        }
        let denominator = (total[3] as f32).max(1e-8);
        std::array::from_fn(|axis| linear_color((total[axis] as f32 / denominator).clamp(0., 1.)))
    }

    fn level(&self, bias: f64, context: &ExecutionContext<'_>) -> Result<Option<f32>, TensorError> {
        let mut low = if self.voxels.len() < self.size.iter().product() {
            0.
        } else {
            f32::INFINITY
        };
        let mut high = 0f32;
        for block in self.voxels.chunks(4096) {
            context.check()?;
            for voxel in block {
                low = low.min(voxel.density);
                high = high.max(voxel.density);
            }
        }
        if high <= 0. {
            return Ok(None);
        }
        let mut minimum = high;
        let occupied = high * 1e-3;
        for block in self.voxels.chunks(4096) {
            context.check()?;
            for voxel in block {
                if voxel.density > occupied {
                    minimum = minimum.min(voxel.density);
                }
            }
        }
        let (start, end) = if minimum == high {
            (minimum - 0.5, high + 0.5)
        } else {
            (minimum, high)
        };
        let step = (end - start) / 256.;
        let edge = |index: usize| start + index as f32 * step;
        let mut histogram = [0f64; 256];
        for block in self.voxels.chunks(4096) {
            context.check()?;
            for voxel in block {
                if voxel.density > occupied {
                    let mut index = (((voxel.density - start) / step) as usize).min(255);
                    if index > 0 && voxel.density < edge(index) {
                        index -= 1;
                    }
                    if index < 255 && voxel.density >= edge(index + 1) {
                        index += 1;
                    }
                    histogram[index] += 1.;
                }
            }
        }
        let center = |index| f64::from((edge(index) + edge(index + 1)) * 0.5);
        let count = histogram.iter().sum::<f64>();
        let moment = histogram
            .iter()
            .enumerate()
            .map(|(index, n)| n * center(index))
            .sum::<f64>();
        let (mut weight, mut sum, mut best, mut threshold) = (0., 0., -1., center(0));
        for (index, n) in histogram.into_iter().enumerate() {
            weight += n;
            sum += n * center(index);
            let remaining = count - weight;
            if weight > 0. && remaining > 0. {
                let variance =
                    weight * remaining * (sum / weight - (moment - sum) / remaining).powi(2);
                if variance > best {
                    best = variance;
                    threshold = center(index);
                }
            }
        }
        let margin = 1e-6 * (f64::from(high) - f64::from(low));
        Ok(Some(
            (threshold * bias)
                .max(f64::from(low) + margin)
                .min(f64::from(high) - margin) as f32,
        ))
    }
}

type Triangle = [u32; 3];

struct SplatSurface {
    vertices: CpuWorkspaceVec<[f32; 3]>,
    faces: CpuWorkspaceVec<Triangle>,
}

impl DensityGrid {
    fn surface(
        &mut self,
        level: f32,
        backend: &CpuBackend,
        context: &ExecutionContext<'_>,
    ) -> Result<SplatSurface, GaussianSplatComputeError> {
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
        let corner = |index: usize, axis: usize| (index >> axis) & 1;
        let values = |grid: &Self, point: [usize; 3]| -> [f32; 8] {
            std::array::from_fn(|index| {
                grid.sample(std::array::from_fn(|axis| {
                    point[axis] + corner(index, axis)
                }))
                .density
            })
        };
        let mut active = 0usize;
        let mut quads = [0usize; 3];
        let [width, height, depth] = self.size;
        for x in 0..width - 1 {
            for y in 0..height - 1 {
                context.check()?;
                let row = self.rows[x * height + y];
                for z in row.start..row.end.min(depth - 1) {
                    let point = [x, y, z];
                    let inside = values(self, point).map(|density| density >= level);
                    if inside.iter().all(|value| *value == inside[0]) {
                        continue;
                    }
                    active += 1;
                    let index = self
                        .index(point)
                        .ok_or(GaussianSplatComputeError::InvalidMesh)?;
                    self.voxels[index].vertex = std::num::NonZeroU32::new(
                        u32::try_from(active).map_err(|_| TensorError::ShapeOverflow)?,
                    );
                    for axis in 0..3 {
                        if point[(axis + 1) % 3] > 0
                            && point[(axis + 2) % 3] > 0
                            && inside[0] != inside[1 << axis]
                        {
                            quads[axis] += 1;
                        }
                    }
                }
            }
        }
        let mut vertices = backend.workspace_vec(context, active)?;
        let mut faces =
            filled_workspace(2 * quads.iter().sum::<usize>(), [0u32; 3], backend, context)?;
        let mut next = [0, 2 * quads[0], 2 * (quads[0] + quads[1])];
        let vertex = |point| {
            self.sample(point)
                .vertex
                .map(|index| index.get() - 1)
                .ok_or(GaussianSplatComputeError::InvalidMesh)
        };
        for x in 0..width - 1 {
            for y in 0..height - 1 {
                context.check()?;
                let row = self.rows[x * height + y];
                for z in row.start..row.end.min(depth - 1) {
                    let point = [x, y, z];
                    if self.sample(point).vertex.is_none() {
                        continue;
                    }
                    let density = values(self, point);
                    let inside = density.map(|value| value >= level);
                    let mut local = [0.; 3];
                    let mut count = 0.;
                    for (start, end) in EDGES {
                        if inside[start] == inside[end] {
                            continue;
                        }
                        let delta = density[end] - density[start];
                        let t = if delta.abs() > 1e-12 {
                            ((level - density[start]) / delta).clamp(0., 1.)
                        } else {
                            0.5
                        };
                        for (axis, sum) in local.iter_mut().enumerate() {
                            *sum += if corner(start, axis) == corner(end, axis) {
                                corner(start, axis) as f32
                            } else {
                                t
                            };
                        }
                        count += 1.;
                    }
                    vertices.try_push(std::array::from_fn(|axis| {
                        self.origin[axis]
                            + (point[axis] as f32 + local[axis] / count) * self.spacing
                    }))?;
                    for axis in 0..3 {
                        let first = (axis + 1) % 3;
                        let second = (axis + 2) % 3;
                        if point[first] == 0 || point[second] == 0 || inside[0] == inside[1 << axis]
                        {
                            continue;
                        }
                        let mut diagonal = point;
                        diagonal[first] -= 1;
                        diagonal[second] -= 1;
                        let mut side = diagonal;
                        side[if inside[0] { first } else { second }] += 1;
                        let mut opposite = diagonal;
                        opposite[if inside[0] { second } else { first }] += 1;
                        // Comfy packs all first triangles for an axis before their partners.
                        let a = vertex(diagonal)?;
                        let d = vertex(point)?;
                        faces[next[axis]] = [a, vertex(side)?, d];
                        faces[next[axis] + quads[axis]] = [a, d, vertex(opposite)?];
                        next[axis] += 1;
                    }
                }
            }
        }
        Ok(SplatSurface { vertices, faces })
    }
}

#[derive(Clone, Copy)]
struct Shell {
    low: [f32; 3],
    high: [f32; 3],
    vertices: usize,
    faces: usize,
    volume: f64,
}

impl Shell {
    fn surrounds(&self, other: &Self) -> bool {
        let tolerance = difference(self.high, self.low)
            .into_iter()
            .fold(0., f32::max)
            * 1e-4;
        (0..3).all(|axis| {
            self.low[axis] - tolerance <= other.low[axis]
                && self.high[axis] + tolerance >= other.high[axis]
        })
    }
}

fn component(parents: &mut [usize], mut index: usize) -> usize {
    while parents[index] != index {
        parents[index] = parents[parents[index]];
        index = parents[index];
    }
    index
}

impl SplatSurface {
    fn clean(
        self,
        minimum: usize,
        backend: &CpuBackend,
        context: &ExecutionContext<'_>,
    ) -> Result<Self, TensorError> {
        if minimum == 0 || self.faces.is_empty() {
            return Ok(self);
        }
        let mut parents = backend.workspace_vec(context, self.vertices.len())?;
        for index in 0..self.vertices.len() {
            parents.try_push(index)?;
        }
        for block in self.faces.chunks(4096) {
            context.check()?;
            for triangle in block {
                let roots = triangle.map(|index| component(&mut parents, index as usize));
                let root = roots[0].min(roots[1]).min(roots[2]);
                for index in roots {
                    parents[index] = root;
                }
            }
        }
        let mut shells = filled_workspace(
            self.vertices.len(),
            Shell {
                low: [f32::INFINITY; 3],
                high: [f32::NEG_INFINITY; 3],
                vertices: 0,
                faces: 0,
                volume: 0.,
            },
            backend,
            context,
        )?;
        for (index, point) in self.vertices.iter().enumerate() {
            if index.is_multiple_of(4096) {
                context.check()?;
            }
            let root = component(&mut parents, index);
            parents[index] = root;
            let shell = &mut shells[root];
            shell.vertices += 1;
            for (axis, value) in point.iter().enumerate() {
                shell.low[axis] = shell.low[axis].min(*value);
                shell.high[axis] = shell.high[axis].max(*value);
            }
        }
        for block in self.faces.chunks(4096) {
            context.check()?;
            for triangle in block {
                let shell = &mut shells[parents[triangle[0] as usize]];
                shell.faces += 1;
                let [a, b, c] = triangle.map(|index| self.vertices[index as usize]);
                shell.volume += f64::from(dot(a, cross(b, c)));
            }
        }
        let largest = shells
            .iter()
            .enumerate()
            .filter(|(_, shell)| shell.vertices >= minimum)
            .max_by_key(|(index, shell)| (shell.faces, std::cmp::Reverse(*index)))
            .map(|(_, shell)| *shell);
        let keep = |index: usize| {
            let shell = &shells[parents[index]];
            shell.faces > 0
                && shell.vertices >= minimum
                && !largest.is_some_and(|outer| {
                    outer.volume.partial_cmp(&0.) != shell.volume.partial_cmp(&0.)
                        && outer.surrounds(shell)
                })
        };
        let mut remap = filled_workspace(self.vertices.len(), 0u32, backend, context)?;
        let mut vertices = backend.workspace_vec(context, self.vertices.len())?;
        for (index, vertex) in self.vertices.iter().enumerate() {
            if index.is_multiple_of(4096) {
                context.check()?;
            }
            if keep(index) {
                remap[index] = vertices.len() as u32;
                vertices.try_push(*vertex)?;
            }
        }
        let mut faces = backend.workspace_vec(context, self.faces.len())?;
        for block in self.faces.chunks(4096) {
            context.check()?;
            for triangle in block {
                if keep(triangle[0] as usize) {
                    faces.try_push(triangle.map(|index| remap[index as usize]))?;
                }
            }
        }
        Ok(Self { vertices, faces })
    }

    fn smooth(
        &mut self,
        iterations: usize,
        backend: &CpuBackend,
        context: &ExecutionContext<'_>,
    ) -> Result<(), TensorError> {
        if iterations == 0 || self.faces.is_empty() {
            return Ok(());
        }
        let mut neighbors = backend.workspace_vec(
            context,
            self.faces
                .len()
                .checked_mul(6)
                .ok_or(TensorError::ShapeOverflow)?,
        )?;
        for block in self.faces.chunks(4096) {
            context.check()?;
            for &[a, b, c] in block {
                for edge in [(a, b), (b, a), (b, c), (c, b), (c, a), (a, c)] {
                    neighbors.try_push(edge)?;
                }
            }
        }
        neighbors.sort_unstable();
        let mut next = filled_workspace(self.vertices.len(), [0.; 3], backend, context)?;
        for _ in 0..iterations {
            for factor in [0.5, -0.53] {
                let mut edges = neighbors.iter().copied().peekable();
                for (index, point) in self.vertices.iter().enumerate() {
                    if index.is_multiple_of(1024) {
                        context.check()?;
                    }
                    let mut sum = [0.; 3];
                    let mut count = 0f32;
                    let mut previous = None;
                    while let Some((_, neighbor)) = edges.next_if(|(row, _)| *row as usize == index)
                    {
                        if previous == Some(neighbor) {
                            continue;
                        }
                        previous = Some(neighbor);
                        count += 1.;
                        for (total, value) in sum.iter_mut().zip(self.vertices[neighbor as usize]) {
                            *total += value;
                        }
                    }
                    next[index] = std::array::from_fn(|axis| {
                        point[axis] + factor * (sum[axis] / count.max(1.) - point[axis])
                    });
                }
                std::mem::swap(&mut self.vertices, &mut next);
            }
        }
        Ok(())
    }
}

fn mesh_batch(
    vertices: &[[f32; 3]],
    faces: &[Triangle],
    colors: &[[f32; 3]],
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<NativeMeshBatch, GaussianSplatComputeError> {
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
        Some(points(colors)?),
        None,
    )?)
}

pub fn splat_to_mesh(
    splat: &NativeSplatPayload,
    options: SplatMeshOptions,
    backend: &CpuBackend,
    context: &ExecutionContext<'_>,
) -> Result<NativeMeshPayload, GaussianSplatComputeError> {
    context.check()?;
    check_splat_device(splat, backend)?;
    if !(64..=768).contains(&options.resolution)
        || !(1..=8).contains(&options.kernel)
        || options.smooth > 60
        || !(0.0..=2.0).contains(&options.level)
        || options.min_component > 100000
        || !(0.0..=1.0).contains(&options.min_opacity)
        || !(1.0..=8.0).contains(&options.color_sharpen)
    {
        return Err(GaussianSplatComputeError::InvalidMesh);
    }
    let count = usize::try_from(splat.batch_count()).map_err(|_| TensorError::ShapeOverflow)?;
    let mut batches = Vec::with_capacity(count);
    let empty = || mesh_batch(&[], &[], &[], backend, context);
    for batch in 0..count {
        context.check()?;
        let items = active_gaussians(splat, batch, options.min_opacity, backend, context)?;
        if items.is_empty() {
            batches.push(empty()?);
            continue;
        }
        let mut grid = DensityGrid::build(&items, options, backend, context)?;
        drop(items);
        let Some(level) = grid.level(options.level, context)? else {
            batches.push(empty()?);
            continue;
        };
        let mut surface = grid.surface(level, backend, context)?.clean(
            options.min_component,
            backend,
            context,
        )?;
        if surface.faces.is_empty() {
            batches.push(empty()?);
            continue;
        }
        surface.smooth(options.smooth, backend, context)?;
        let mut colors = backend.workspace_vec(context, surface.vertices.len())?;
        for (index, position) in surface.vertices.iter_mut().enumerate() {
            if index.is_multiple_of(1024) {
                context.check()?;
            }
            colors.try_push(grid.color(*position))?;
            *position = splat_coordinates(*position);
        }
        drop(grid);
        batches.push(mesh_batch(
            &surface.vertices,
            &surface.faces,
            &colors,
            backend,
            context,
        )?);
    }
    context.check()?;
    Ok(NativeMeshPayload::checked(batches, true)?)
}

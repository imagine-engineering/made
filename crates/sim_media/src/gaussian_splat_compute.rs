use crate::{
    GaussianSplatCodecError, GaussianSplatCodecLimits, GaussianSplatData, GaussianSplatRecord,
    NativeFile3DFormat, NativeFile3DPayload, NativeFile3DRole, NativeMediaPayloadError,
    NativeSplatPayload, encode_gaussian_ksplat, encode_gaussian_ply, encode_gaussian_spz,
    gaussian_splat::decode_gaussian_splat_as,
};
use sim_tensor::{
    CpuBackend, DType, ExecutionContext, Tensor, TensorBackend, TensorError,
    generated_linear_algebra_01::{LinearAlgebraPartOneError, eigh_with_context_exact_native},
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
    #[error("Invalid splat transform")]
    InvalidTransform,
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

type Matrix3 = [[f32; 3]; 3];

fn quaternion_product([w, x, y, z]: [f32; 4], [a, b, c, d]: [f32; 4]) -> [f32; 4] {
    [
        w * a - x * b - y * c - z * d,
        w * b + x * a + y * d - z * c,
        w * c - x * d + y * a + z * b,
        w * d + x * c - y * b + z * a,
    ]
}

fn normalize_quaternion(value: [f32; 4]) -> [f32; 4] {
    let length = value.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    value.map(|component| component / length)
}

fn rotation_matrix(rotation: [f32; 4]) -> Matrix3 {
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

fn axes_to_rotation(mut axes: [f32; 9]) -> [f32; 4] {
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

fn dot([a, b, c]: [f32; 3], [x, y, z]: [f32; 3]) -> f32 {
    a * x + b * y + c * z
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

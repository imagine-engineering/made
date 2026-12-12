use crate::{
    GaussianSplatCodecError, GaussianSplatCodecLimits, GaussianSplatData, GaussianSplatRecord,
    NativeFile3DFormat, NativeFile3DPayload, NativeFile3DRole, NativeMediaPayloadError,
    NativeSplatPayload, encode_gaussian_ksplat, encode_gaussian_ply, encode_gaussian_spz,
    gaussian_splat::decode_gaussian_splat_as,
};
use sim_tensor::{
    CpuBackend, DType, ExecutionContext, Tensor, TensorBackend, TensorError,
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
    #[error("Splat tensors must be resident on the active CPU device")]
    DeviceMismatch,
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
        .counts()
        .and_then(|counts| counts.first().copied())
        .unwrap_or_else(|| splat.splat_count() / splat.batch_count());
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

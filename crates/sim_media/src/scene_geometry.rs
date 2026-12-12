use crate::{
    GaussianSplatCodecLimits, NativeFile3DFormat, gaussian_splat::decode_gaussian_splat_as,
};
use sim_types::CancellationToken;
use thiserror::Error;

const MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_VERTICES: usize = 524_288;
const MAX_EDGES: usize = 1_572_864;

#[derive(Debug, Error)]
pub enum SceneGeometryError {
    #[error("Geometry exceeds the inspection limit")]
    Limit,
    #[error("Invalid vertex data or face index")]
    Invalid,
    #[error("This viewer supports static OBJ, single mesh GLB, and point and splat data")]
    Unsupported,
    #[error("Scene inspection cancelled")]
    Cancelled,
    #[error(transparent)]
    Codec(#[from] crate::GaussianSplatCodecError),
}

#[derive(Debug, Default)]
pub struct SceneGeometry {
    vertices: Vec<[f32; 3]>,
    edges: Vec<[usize; 2]>,
    colors: Vec<[u8; 3]>,
}

impl SceneGeometry {
    pub fn vertices(&self) -> &[[f32; 3]] {
        &self.vertices
    }
    pub fn edges(&self) -> &[[usize; 2]] {
        &self.edges
    }
    pub fn colors(&self) -> &[[u8; 3]] {
        &self.colors
    }

    pub fn decode(
        bytes: &[u8],
        format: NativeFile3DFormat,
        cancellation: &CancellationToken,
    ) -> Result<Self, SceneGeometryError> {
        check(cancellation)?;
        if bytes.len() > MAX_BYTES {
            return Err(SceneGeometryError::Limit);
        }
        let geometry = match format {
            NativeFile3DFormat::Obj => Self::obj(bytes, cancellation)?,
            NativeFile3DFormat::Glb => Self::glb(bytes, cancellation)?,
            NativeFile3DFormat::Ply
            | NativeFile3DFormat::Splat
            | NativeFile3DFormat::Ksplat
            | NativeFile3DFormat::Spz => {
                let data = decode_gaussian_splat_as(
                    bytes,
                    format,
                    GaussianSplatCodecLimits {
                        maximum_input_bytes: MAX_BYTES,
                        maximum_decoded_bytes: 64 * 1024 * 1024,
                        maximum_splats: MAX_VERTICES,
                        ..Default::default()
                    },
                    cancellation,
                )?;
                let mut geometry = Self::default();
                for point in data.splats() {
                    let dc = point
                        .spherical_harmonics
                        .first()
                        .ok_or(SceneGeometryError::Invalid)?;
                    geometry.vertices.push(point.position);
                    geometry.colors.push(dc.map(|value| {
                        ((value * crate::gaussian_splat::SH_DC + 0.5) * 255.)
                            .round()
                            .clamp(0., 255.) as u8
                    }));
                }
                geometry
            }
            _ => return Err(SceneGeometryError::Unsupported),
        };
        check(cancellation)?;
        if geometry.vertices.is_empty()
            || geometry
                .vertices
                .iter()
                .flatten()
                .any(|value| !value.is_finite())
            || geometry
                .edges
                .iter()
                .flatten()
                .any(|&index| index >= geometry.vertices.len())
        {
            return Err(SceneGeometryError::Invalid);
        }
        Ok(geometry)
    }

    fn obj(bytes: &[u8], cancellation: &CancellationToken) -> Result<Self, SceneGeometryError> {
        let text = std::str::from_utf8(bytes).map_err(|_| SceneGeometryError::Invalid)?;
        let mut geometry = Self::default();
        for (line_number, line) in text.lines().enumerate() {
            if line_number.is_multiple_of(1024) {
                check(cancellation)?;
            }
            if line.len() > 64 * 1024 {
                return Err(SceneGeometryError::Limit);
            }
            let mut fields = line
                .split_once('#')
                .map_or(line, |(text, _)| text)
                .split_ascii_whitespace();
            match fields.next() {
                Some("v") => {
                    if geometry.vertices.len() >= MAX_VERTICES {
                        return Err(SceneGeometryError::Limit);
                    }
                    let mut coordinate = || {
                        fields
                            .next()
                            .and_then(|value| value.parse::<f32>().ok())
                            .ok_or(SceneGeometryError::Invalid)
                    };
                    geometry
                        .vertices
                        .push([coordinate()?, coordinate()?, coordinate()?]);
                }
                Some(kind @ ("f" | "l")) => {
                    let mut indices = fields.map(|field| {
                        let index = field.split('/').next()?.parse::<isize>().ok()?;
                        if index < 0 {
                            geometry.vertices.len().checked_add_signed(index)
                        } else {
                            usize::try_from(index).ok()?.checked_sub(1)
                        }
                    });
                    let first = indices
                        .next()
                        .flatten()
                        .ok_or(SceneGeometryError::Invalid)?;
                    let mut previous = first;
                    let mut count = 1;
                    for index in indices {
                        if geometry.edges.len() >= MAX_EDGES {
                            return Err(SceneGeometryError::Limit);
                        }
                        let index = index.ok_or(SceneGeometryError::Invalid)?;
                        geometry.edges.push([previous, index]);
                        previous = index;
                        count += 1;
                    }
                    if count < 2 || (kind == "f" && count < 3) {
                        return Err(SceneGeometryError::Invalid);
                    }
                    if kind == "f" {
                        if geometry.edges.len() >= MAX_EDGES {
                            return Err(SceneGeometryError::Limit);
                        }
                        geometry.edges.push([previous, first]);
                    }
                }
                _ => {}
            }
        }
        Ok(geometry)
    }

    fn glb(bytes: &[u8], cancellation: &CancellationToken) -> Result<Self, SceneGeometryError> {
        use SceneGeometryError::{Invalid, Unsupported};
        let (json, rest) = crate::metadata::glb_json_chunk(bytes).map_err(|_| Invalid)?;
        if bytes.get(4..8) != Some(&2_u32.to_le_bytes())
            || json.len() > 1024 * 1024
            || json.len() + rest.len() + 20 != bytes.len()
        {
            return Err(Unsupported);
        }
        let (header, binary) = rest.split_first_chunk::<8>().ok_or(Invalid)?;
        if header.get(4..) != Some(b"BIN\0") || read_word(header)? as usize != binary.len() {
            return Err(Invalid);
        }
        let document: serde_json::Value = serde_json::from_slice(json).map_err(|_| Invalid)?;
        let single = |name: &str| match document
            .get(name)
            .and_then(serde_json::Value::as_array)
            .map(Vec::as_slice)
        {
            Some([entry]) => Ok(entry),
            _ => Err(Unsupported),
        };
        let node = single("nodes")?;
        let buffer = single("buffers")?;
        if document["asset"]["version"] != "2.0"
            || node["mesh"] != 0
            || ["matrix", "rotation", "scale", "translation", "skin"]
                .iter()
                .any(|key| node.get(*key).is_some())
            || buffer.get("uri").is_some()
            || document.get("extensionsRequired").is_some()
        {
            return Err(Unsupported);
        }
        let binary = binary
            .get(..number(&buffer["byteLength"])?)
            .ok_or(Invalid)?;
        let [primitive] = single("meshes")?["primitives"]
            .as_array()
            .ok_or(Invalid)?
            .as_slice()
        else {
            return Err(Unsupported);
        };
        if primitive.get("mode").is_some_and(|mode| mode != 4) || primitive.get("targets").is_some()
        {
            return Err(Unsupported);
        }
        let accessor = |reference: &serde_json::Value,
                        kind: &str,
                        component: u32,
                        stride: usize,
                        limit: usize| {
            let accessor = &document["accessors"][number(reference)?];
            let view = &document["bufferViews"][number(&accessor["bufferView"])?];
            if accessor["type"] != kind
                || accessor["componentType"] != component
                || accessor.get("sparse").is_some()
                || view["buffer"] != 0
                || view.get("byteStride").is_some_and(|value| value != stride)
            {
                return Err(Unsupported);
            }
            let count = number(&accessor["count"])?;
            if count > limit {
                return Err(SceneGeometryError::Limit);
            }
            let offset =
                |object: &serde_json::Value| object.get("byteOffset").map_or(Ok(0), number);
            let data = binary
                .get(offset(view)?..)
                .and_then(|data| data.get(..number(&view["byteLength"]).ok()?))
                .ok_or(Invalid)?;
            data.get(offset(accessor)?..)
                .and_then(|data| data.get(..stride * count))
                .ok_or(Invalid)
        };
        let positions = accessor(
            &primitive["attributes"]["POSITION"],
            "VEC3",
            5126,
            12,
            MAX_VERTICES,
        )?;
        let indices = accessor(&primitive["indices"], "SCALAR", 5125, 4, MAX_EDGES)?;
        if !indices.len().is_multiple_of(12) || indices.is_empty() {
            return Err(Invalid);
        }
        let mut geometry = Self::default();
        for (index, position) in positions.chunks_exact(12).enumerate() {
            if index.is_multiple_of(4096) {
                check(cancellation)?;
            }
            geometry
                .vertices
                .push(triple(position)?.map(f32::from_bits));
        }
        for (index, triangle) in indices.chunks_exact(12).enumerate() {
            if index.is_multiple_of(4096) {
                check(cancellation)?;
            }
            let [a, b, c] = triple(triangle)?.map(|index| index as usize);
            geometry.edges.extend([[a, b], [b, c], [c, a]]);
        }
        Ok(geometry)
    }
}

fn read_word(data: &[u8]) -> Result<u32, SceneGeometryError> {
    data.first_chunk::<4>()
        .copied()
        .map(u32::from_le_bytes)
        .ok_or(SceneGeometryError::Invalid)
}

fn triple(data: &[u8]) -> Result<[u32; 3], SceneGeometryError> {
    let [x, y, z] = data.as_chunks::<4>().0 else {
        return Err(SceneGeometryError::Invalid);
    };
    Ok([*x, *y, *z].map(u32::from_le_bytes))
}

fn number(value: &serde_json::Value) -> Result<usize, SceneGeometryError> {
    value
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or(SceneGeometryError::Invalid)
}

fn check(cancellation: &CancellationToken) -> Result<(), SceneGeometryError> {
    cancellation
        .check()
        .map_err(|_| SceneGeometryError::Cancelled)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geometry_inspection_bounds_indices_and_preserves_point_colors()
    -> Result<(), SceneGeometryError> {
        let cancellation = CancellationToken::default();
        let obj =
            |bytes: &[u8]| SceneGeometry::decode(bytes, NativeFile3DFormat::Obj, &cancellation);
        let triangle = obj(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3/1 -2/2 -1/3 # face")?;
        assert_eq!(triangle.edges(), &[[0, 1], [1, 2], [2, 0]]);
        for invalid in [
            "v 0 0 nan",
            "v inf 0 0",
            "v 0 0 0\nf 1 1 2",
            "f -1 -2 -3",
            "v 0 0 0\nl 1 0",
            "v 0\n",
            "",
        ] {
            assert!(obj(invalid.as_bytes()).is_err());
        }
        let mut point=b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".to_vec();
        point.extend([0; 12]);
        point.extend([200, 10, 42]);
        let ply = SceneGeometry::decode(&point, NativeFile3DFormat::Ply, &cancellation)?;
        assert_eq!(ply.colors(), &[[200, 10, 42]]);
        assert!(cancellation.cancel());
        assert!(matches!(
            obj(b"v 0 0 0"),
            Err(SceneGeometryError::Cancelled)
        ));
        Ok(())
    }
}

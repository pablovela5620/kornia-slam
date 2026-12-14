//! `KORNIA_PGO_DUMP=<dir>`: every sparse pose-graph solve writes its graph and result to a file
//! in `<dir>` for an offline replay. One record per line, numbers in shortest round-trip form:
//!
//! ```text
//! kornia-pgo-dump 1
//! manifold se3 | manifold gravity <x> <y> <z>
//! params <max_iterations> <cost_tolerance> <gradient_tolerance> <initial_lambda>
//! fixed <index>...
//! pose <world-to-camera rotation, 9 column-major> <translation, 3>
//! edge <a> <b> <t_ab_meas: qw qx qy qz tx ty tz> <sqrt_information, 36 row-major> <cauchy|none>
//! result <iterations> <converged> | error <message>
//! ```

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use kornia_3d::pgo::PgoParams;
use kornia_3d::pose::Pose3d;

use super::{PoseGraphEdge, PoseManifold, SparsePgoError, SparsePgoResult};

pub(super) const DUMP_HEADER: &str = "kornia-pgo-dump 1";

/// The `KORNIA_PGO_DUMP` directory, read once.
pub(super) fn dump_dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("KORNIA_PGO_DUMP").map(PathBuf::from))
        .as_deref()
}

/// Writes `text` to a new file in `dir`, named by process and call order.
pub(super) fn write_dump(dir: &Path, text: &str) -> std::io::Result<PathBuf> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let call = NEXT.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!("pgo-{}-{call:06}.txt", std::process::id()));
    std::fs::create_dir_all(dir)?;
    std::fs::write(&path, text)?;
    Ok(path)
}

pub(super) fn format_dump<const DOF: usize, E: PoseGraphEdge>(
    poses: &[Pose3d],
    edges: &[E],
    fixed_pose_indices: &[usize],
    params: &PgoParams,
    manifold: &impl PoseManifold<DOF>,
    result: &Result<SparsePgoResult, SparsePgoError>,
) -> String {
    let mut lines = vec![
        DUMP_HEADER.to_string(),
        format!("manifold {}", manifold.dump_name()),
        format!(
            "params {} {} {} {}",
            params.max_iterations,
            params.cost_tolerance,
            params.gradient_tolerance,
            params.initial_lambda
        ),
        joined("fixed", fixed_pose_indices),
    ];
    for pose in poses {
        let translation = [pose.translation.x, pose.translation.y, pose.translation.z];
        let values = pose.rotation.to_cols_array().into_iter().chain(translation);
        lines.push(joined("pose", &values.collect::<Vec<_>>()));
    }
    for edge in edges.iter().map(|edge| edge.information_edge()) {
        let tag = format!("edge {} {}", edge.pose_a, edge.pose_b);
        let values = [
            &edge.t_ab_meas.to_array(),
            edge.sqrt_information.as_flattened(),
        ]
        .concat();
        let cauchy = edge
            .cauchy_scale
            .map_or("none".into(), |scale| scale.to_string());
        lines.push(format!("{} {cauchy}", joined(&tag, &values)));
    }
    lines.push(match result {
        Ok(result) => format!("result {} {}", result.iterations, result.converged),
        Err(error) => format!("error {error}"),
    });
    lines.join("\n") + "\n"
}

fn joined<T: std::fmt::Display>(tag: &str, values: &[T]) -> String {
    values
        .iter()
        .fold(tag.to_string(), |line, value| format!("{line} {value}"))
}

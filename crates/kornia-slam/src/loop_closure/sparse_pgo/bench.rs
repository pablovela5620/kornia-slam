//! A drifting multi-lap pose graph closed by loop edges, for the sparse pose-graph solver's tests
//! and its criterion bench (`benches/pgo.rs`).

use kornia_3d::pgo::PgoParams;
use kornia_3d::pose::Pose3d;
use kornia_algebra::{SE3F32, SO3F64, Vec3F64};

use super::{
    GravityManifold, InformationEdge, Se3Manifold, SparsePgoError, pose_to_se3,
    sparse_pose_graph_optimize,
};
use crate::loop_closure::{PgoConfig, PgoError};

/// Keyframes and loop edges of the bench graph: about three laps.
pub const LAP_GRAPH: (usize, usize) = (501, 6);

const SPACING_M: f64 = 0.15;
const RADIUS_M: f64 = 4.0;

/// The tangent space a bench solve moves poses in.
#[derive(Debug, Clone, Copy)]
pub enum BenchManifold {
    Se3,
    /// Gravity on world +Z.
    Gravity,
}

/// One solve of a drifting lap graph from its odometry poses.
pub struct PgoBench {
    pub(crate) poses: Vec<Pose3d>,
    pub(crate) edges: Vec<InformationEdge>,
}

impl PgoBench {
    /// World-to-camera keyframes 0.15 m apart on a 4 m circle centred at (6, 2, 1.5) m, with
    /// odometry drift in yaw and translation, and `loops` edges at the truth to the lap before.
    /// Edge information is [`PgoConfig`]'s scalar weights: 1 on odometry, `loop_edge_weight` on
    /// loops.
    pub fn new(keyframes: usize, loops: usize) -> Result<Self, PgoError> {
        let truth = lap_truth(keyframes);
        let poses = drifted(&truth);
        let lap = (std::f64::consts::TAU * RADIUS_M / SPACING_M).round() as usize;
        let edge = |pose_a, pose_b, t_ab_meas, weight: f32| InformationEdge {
            pose_a,
            pose_b,
            t_ab_meas,
            sqrt_information: std::array::from_fn(|row| {
                std::array::from_fn(|col| if row == col { weight } else { 0.0 })
            }),
            cauchy_scale: None,
        };
        let mut edges = (0..keyframes.saturating_sub(1))
            .map(|a| Ok(edge(a, a + 1, relative(&poses, a, a + 1)?, 1.0)))
            .collect::<Result<Vec<_>, PgoError>>()?;
        let first = lap / 4;
        let stride = keyframes.saturating_sub(lap + first) / loops.max(1);
        for a in (0..loops).map(|index| first + index * stride) {
            if a + lap < keyframes {
                let measured = relative(&truth, a, a + lap)?;
                edges.push(edge(
                    a,
                    a + lap,
                    measured,
                    PgoConfig::default().loop_edge_weight,
                ));
            }
        }
        Ok(Self { poses, edges })
    }

    /// Solves with the default [`PgoConfig`] and the first pose fixed; returns the trial count.
    pub fn solve(&self, manifold: BenchManifold) -> Result<usize, PgoError> {
        let params = default_params();
        let result = match manifold {
            BenchManifold::Se3 => {
                sparse_pose_graph_optimize(&self.poses, &self.edges, &[0], &params, &Se3Manifold)
            }
            BenchManifold::Gravity => {
                let manifold = GravityManifold::new(Vec3F64::new(0.0, 0.0, 1.0)).map_err(solver)?;
                sparse_pose_graph_optimize(&self.poses, &self.edges, &[0], &params, &manifold)
            }
        };
        Ok(result.map_err(solver)?.iterations)
    }
}

/// The solver settings of the default [`PgoConfig`].
pub(crate) fn default_params() -> PgoParams {
    let config = PgoConfig::default();
    PgoParams {
        max_iterations: config.max_iterations,
        cost_tolerance: config.cost_tolerance,
        gradient_tolerance: config.gradient_tolerance,
        initial_lambda: config.initial_lambda,
    }
}

/// The world-to-camera truth of [`PgoBench::new`], before drift.
pub(crate) fn lap_truth(count: usize) -> Vec<Pose3d> {
    let tilt = SO3F64::exp(Vec3F64::new(0.04, -0.03, 0.0)).matrix();
    (0..count)
        .map(|index| {
            let angle = index as f64 * SPACING_M / RADIUS_M;
            let center = Vec3F64::new(
                6.0 + RADIUS_M * angle.cos(),
                2.0 + RADIUS_M * angle.sin(),
                1.5 + 0.3 * (3.0 * angle).sin(),
            );
            let yaw = angle + std::f64::consts::FRAC_PI_2;
            let rotation = tilt * SO3F64::exp(Vec3F64::new(0.0, 0.0, -yaw)).matrix();
            Pose3d::new(rotation, -(rotation * center))
        })
        .collect()
}

/// `truth` turned about the world-vertical axis through its first camera centre by 0.2 mrad and
/// shifted by about 1.2 mm per keyframe.
fn drifted(truth: &[Pose3d]) -> Vec<Pose3d> {
    let Some(start) = truth.first().map(Pose3d::camera_centre) else {
        return Vec::new();
    };
    truth
        .iter()
        .enumerate()
        .map(|(index, pose)| {
            let step = index as f64;
            let yaw = SO3F64::exp(Vec3F64::new(0.0, 0.0, 2e-4 * step)).matrix();
            let center = yaw * (pose.camera_centre() - start)
                + start
                + Vec3F64::new(1e-3, -6e-4, 2e-4) * step;
            let rotation = pose.rotation * yaw.transpose();
            Pose3d::new(rotation, -(rotation * center))
        })
        .collect()
}

/// `T_b * T_a^-1`, in f32 as the solver measures it.
fn relative(poses: &[Pose3d], a: usize, b: usize) -> Result<SE3F32, PgoError> {
    Ok(pose_to_se3(&poses[b]).map_err(solver)? * pose_to_se3(&poses[a]).map_err(solver)?.inverse())
}

fn solver(error: SparsePgoError) -> PgoError {
    PgoError::Solver(error.to_string())
}

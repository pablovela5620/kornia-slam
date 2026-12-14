use kornia_3d::pose::Pose3d;
use kornia_algebra::Vec3F64;

use super::bench::{BenchManifold, LAP_GRAPH, PgoBench, default_params, lap_truth};
use super::sealed::EdgeTerm;
use super::{
    GravityManifold, PoseManifold, Se3Manifold, SparsePgoResult, SparsePgoTestHooks,
    active_graph_cost, build_normal_system, sparse_pose_graph_optimize_with_test_hooks,
    validate_pose_graph,
};

/// Edge information of a test graph.
#[derive(Debug, Clone, Copy)]
pub(super) enum Information {
    /// The bench's `w * I`.
    ScalarWeights,
    /// Odometry a few cm and under a mrad per edge; loops 10 cm and 1 degree under Cauchy at 3.
    Drift,
}

fn diagonal(sigma_m: f64, sigma_rad: f64) -> [[f32; 6]; 6] {
    std::array::from_fn(|row| {
        std::array::from_fn(|col| match (row == col, row < 3) {
            (true, true) => (1.0 / sigma_m) as f32,
            (true, false) => (1.0 / sigma_rad) as f32,
            _ => 0.0,
        })
    })
}

/// The bench's lap graph of `keyframes` and `loops` at `information`.
pub(super) fn lap_graph(keyframes: usize, loops: usize, information: Information) -> PgoBench {
    let mut bench = PgoBench::new(keyframes, loops).unwrap();
    if let Information::Drift = information {
        for edge in &mut bench.edges {
            let odometry = edge.pose_b == edge.pose_a + 1;
            let (sigma_m, sigma_rad) = match odometry {
                true => (0.047, 6.4e-4),
                false => (0.10, 1.0f64.to_radians()),
            };
            edge.sqrt_information = diagonal(sigma_m, sigma_rad);
            edge.cauchy_scale = (!odometry).then_some(3.0);
        }
    }
    bench
}

const CASES: [(Information, BenchManifold); 4] = [
    (Information::ScalarWeights, BenchManifold::Se3),
    (Information::ScalarWeights, BenchManifold::Gravity),
    (Information::Drift, BenchManifold::Se3),
    (Information::Drift, BenchManifold::Gravity),
];

/// Undamped Gauss-Newton steps from the bench's poses, with no acceptance test: the optimum the
/// LM solve must reach, up to the f32 residuals' noise.
fn gauss_newton<const DOF: usize>(
    bench: &PgoBench,
    manifold: &impl PoseManifold<DOF>,
    steps: usize,
) -> Vec<Pose3d> {
    let pose_to_block = validate_pose_graph(&bench.poses, &bench.edges, &[0]).unwrap();
    let mut poses = bench.poses.clone();
    for _ in 0..steps {
        let normal = build_normal_system(&poses, &bench.edges, &[0], manifold).unwrap();
        let step = normal.solve_damped(0.0).unwrap();
        for (pose, block) in poses.iter_mut().zip(&pose_to_block) {
            if let Some(block) = block {
                let delta = std::array::from_fn(|index| step[block * DOF + index]);
                *pose = manifold.retract(pose, &delta).unwrap();
            }
        }
    }
    poses
}

fn solve<const DOF: usize>(
    bench: &PgoBench,
    manifold: &impl PoseManifold<DOF>,
    hooks: &mut SparsePgoTestHooks,
) -> (SparsePgoResult, Vec<Pose3d>) {
    let result = sparse_pose_graph_optimize_with_test_hooks(
        &bench.poses,
        &bench.edges,
        &[0],
        &default_params(),
        manifold,
        hooks,
    )
    .unwrap();
    let reference = gauss_newton(bench, manifold, 20);
    (result, reference)
}

fn max_centre_gap(poses: &[Pose3d], reference: &[Pose3d]) -> f64 {
    poses
        .iter()
        .zip(reference)
        .map(|(pose, reference)| (pose.camera_centre() - reference.camera_centre()).length())
        .fold(0.0, f64::max)
}

fn rms_centre_error(poses: &[Pose3d], truth: &[Pose3d]) -> f64 {
    let squared = poses
        .iter()
        .zip(truth)
        .map(|(pose, truth)| {
            (pose.camera_centre() - truth.camera_centre())
                .length()
                .powi(2)
        })
        .sum::<f64>();
    (squared / poses.len() as f64).sqrt()
}

/// The f32 cost resolves the optimum of this ~0.5 m correction to a few mm: Gauss-Newton itself
/// still moves 5 mm between its 20th and 40th step.
#[test]
fn lap_graph_stops_at_its_optimum_without_trials_at_the_rounding_floor() {
    let truth = lap_truth(LAP_GRAPH.0);
    for (noise, manifold) in CASES {
        let bench = lap_graph(LAP_GRAPH.0, LAP_GRAPH.1, noise);
        let mut hooks = SparsePgoTestHooks::default();
        let (result, reference) = match manifold {
            BenchManifold::Se3 => solve(&bench, &Se3Manifold, &mut hooks),
            BenchManifold::Gravity => {
                let gravity = GravityManifold::new(Vec3F64::new(0.0, 0.0, 1.0)).unwrap();
                solve(&bench, &gravity, &mut hooks)
            }
        };
        let rejected = hooks.iterations.iter().filter(|t| !t.accepted).count();
        let gap = max_centre_gap(&result.poses, &reference);
        let error = rms_centre_error(&result.poses, &truth);
        let reference_error = rms_centre_error(&reference, &truth);
        println!(
            "{noise:?}/{manifold:?}: {} trials ({rejected} rejected), converged {}; {gap:.2e} m from Gauss-Newton; RMS error to truth {error:.4} m, Gauss-Newton {reference_error:.4} m",
            result.iterations, result.converged
        );
        assert_eq!(bench.solve(manifold).unwrap(), result.iterations);
        assert!(result.converged);
        assert!(result.iterations <= 10, "{} trials", result.iterations);
        assert!(rejected <= 1, "{rejected} rejected trials");
        assert!(gap < 1e-2, "{gap} m from the Gauss-Newton optimum");
        assert!((error - reference_error).abs() < 1.5e-3);
    }
}

#[test]
fn the_cost_sums_many_small_terms_in_f64() {
    let bench = PgoBench::new(LAP_GRAPH.0, 0).unwrap();
    let truth = lap_truth(LAP_GRAPH.0);
    let pose_to_block = validate_pose_graph(&truth, &bench.edges, &[0]).unwrap();
    let expected = bench
        .edges
        .iter()
        .map(|edge| {
            let residual = edge
                .residual(&truth[edge.pose_a], &truth[edge.pose_b])
                .unwrap();
            residual
                .iter()
                .map(|&value| f64::from(value) * f64::from(value))
                .sum::<f64>()
        })
        .sum::<f64>();

    let cost = active_graph_cost(&truth, &bench.edges, &pose_to_block).unwrap();

    assert!(expected > 0.0);
    assert!(
        ((cost.value - expected) / expected).abs() < 1e-12,
        "{} against {expected}",
        cost.value
    );
}

/// At its optimum the cost cannot see a step any more: a second solve from there stops at its
/// first trial instead of raising the damping until the step tolerance or the iteration cap.
#[test]
fn a_solve_restarted_at_its_optimum_stops_at_the_first_trial() {
    let bench = PgoBench::new(LAP_GRAPH.0, LAP_GRAPH.1).unwrap();
    let (solved, _) = solve(&bench, &Se3Manifold, &mut SparsePgoTestHooks::default());
    let restarted = PgoBench {
        poses: solved.poses,
        ..bench
    };
    let mut hooks = SparsePgoTestHooks::default();

    let result = sparse_pose_graph_optimize_with_test_hooks(
        &restarted.poses,
        &restarted.edges,
        &[0],
        &default_params(),
        &Se3Manifold,
        &mut hooks,
    )
    .unwrap();

    assert!(result.converged);
    assert_eq!(result.iterations, 1);
    assert_eq!(hooks.iterations.len(), 1);
}

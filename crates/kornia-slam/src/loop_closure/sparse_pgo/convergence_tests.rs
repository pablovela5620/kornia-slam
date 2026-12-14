use kornia_3d::pgo::PgoParams;
use kornia_3d::pose::Pose3d;
use kornia_algebra::{SO3F64, Vec3F64};

use super::bench::{BenchManifold, LAP_GRAPH, PgoBench, default_params, lap_truth};
use super::sealed::EdgeTerm;
use super::{
    GraphCost, GravityManifold, PoseManifold, Se3Manifold, SparsePgoResult, SparsePgoTestHooks,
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
    params: &PgoParams,
    hooks: &mut SparsePgoTestHooks,
) -> SparsePgoResult {
    sparse_pose_graph_optimize_with_test_hooks(
        &bench.poses,
        &bench.edges,
        &[0],
        params,
        manifold,
        hooks,
    )
    .unwrap()
}

/// The solve at `params`, and the Gauss-Newton reference after 20 and after 40 steps.
fn solve_case(
    bench: &PgoBench,
    manifold: BenchManifold,
    params: &PgoParams,
    hooks: &mut SparsePgoTestHooks,
) -> (SparsePgoResult, Vec<Pose3d>, Vec<Pose3d>) {
    match manifold {
        BenchManifold::Se3 => (
            solve(bench, &Se3Manifold, params, hooks),
            gauss_newton(bench, &Se3Manifold, 20),
            gauss_newton(bench, &Se3Manifold, 40),
        ),
        BenchManifold::Gravity => {
            let gravity = GravityManifold::new(Vec3F64::new(0.0, 0.0, 1.0)).unwrap();
            (
                solve(bench, &gravity, params, hooks),
                gauss_newton(bench, &gravity, 20),
                gauss_newton(bench, &gravity, 40),
            )
        }
    }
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
/// still moves that much between its 20th and 40th step (printed). Also prints the trials at a
/// coarser `cost_tolerance` of `1e-5`.
#[test]
fn lap_graph_stops_at_its_optimum_without_trials_at_the_rounding_floor() {
    let truth = lap_truth(LAP_GRAPH.0);
    let coarse = PgoParams {
        cost_tolerance: 1e-5,
        ..default_params()
    };
    for (noise, manifold) in CASES {
        let bench = lap_graph(LAP_GRAPH.0, LAP_GRAPH.1, noise);
        let mut hooks = SparsePgoTestHooks::default();
        let (result, reference, reference_40) =
            solve_case(&bench, manifold, &default_params(), &mut hooks);
        let mut coarse_hooks = SparsePgoTestHooks::default();
        let (coarse_result, _, _) = solve_case(&bench, manifold, &coarse, &mut coarse_hooks);
        let rejected = hooks.iterations.iter().filter(|t| !t.accepted).count();
        let gap = max_centre_gap(&result.poses, &reference);
        let coarse_gap = max_centre_gap(&coarse_result.poses, &reference);
        let reference_drift = max_centre_gap(&reference_40, &reference);
        let error = rms_centre_error(&result.poses, &truth);
        let reference_error = rms_centre_error(&reference, &truth);
        println!(
            "{noise:?}/{manifold:?}: {} trials ({rejected} rejected), converged {}; {gap:.2e} m from Gauss-Newton (20 steps), which moves {reference_drift:.2e} m by step 40; RMS error to truth {error:.4} m, Gauss-Newton {reference_error:.4} m; at cost_tolerance 1e-5: {} trials, {coarse_gap:.2e} m from Gauss-Newton",
            result.iterations, result.converged, coarse_result.iterations
        );
        assert_eq!(bench.solve(manifold).unwrap(), result.iterations);
        assert!(result.converged);
        assert!(result.iterations <= 12, "{} trials", result.iterations);
        // The base solver spends most of its trials rejected at the floor; a margin of one
        // rejected trial covers platform rounding.
        assert!(rejected <= 2, "{rejected} rejected trials");
        // Scalar weights on SE(3) leave a weak mode: Gauss-Newton itself still moves several mm
        // after step 20, and its bits differ by platform, so allow 2 cm here and check the error
        // to truth tightly.
        assert!(gap < 2e-2, "{gap} m from the Gauss-Newton optimum");
        assert!((error - reference_error).abs() < 3e-3);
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

/// At its optimum the cost cannot see a step any more: a second solve from there stops within
/// two trials instead of raising the damping until the step tolerance or the iteration cap.
#[test]
fn a_solve_restarted_at_its_optimum_stops_at_once() {
    let bench = PgoBench::new(LAP_GRAPH.0, LAP_GRAPH.1).unwrap();
    let solved = solve(
        &bench,
        &Se3Manifold,
        &default_params(),
        &mut SparsePgoTestHooks::default(),
    );
    let restarted = PgoBench {
        poses: solved.poses,
        ..bench
    };
    let mut hooks = SparsePgoTestHooks::default();

    let result = solve(&restarted, &Se3Manifold, &default_params(), &mut hooks);

    assert!(result.converged);
    assert!(result.iterations <= 2, "{} trials", result.iterations);
    assert_eq!(hooks.iterations.len(), result.iterations);
}

/// The same graph in a slightly moved world frame, at and away from the optimum, on plain and
/// Cauchy edges: the relative poses, so the cost, are unchanged, and only the f32 rounding of the
/// residuals differs. The estimate covers that change without being far above it.
#[test]
fn the_rounding_estimate_covers_the_cost_noise_of_f32_residuals() {
    for information in [Information::ScalarWeights, Information::Drift] {
        let bench = lap_graph(LAP_GRAPH.0, LAP_GRAPH.1, information);
        let pose_to_block = validate_pose_graph(&bench.poses, &bench.edges, &[0]).unwrap();
        let solved = solve(
            &bench,
            &Se3Manifold,
            &default_params(),
            &mut SparsePgoTestHooks::default(),
        );
        for (name, poses) in [("drifted", &bench.poses), ("solved", &solved.poses)] {
            let cost = active_graph_cost(poses, &bench.edges, &pose_to_block).unwrap();
            let mut largest_ratio = 0.0f64;
            for seed in 1..=16u32 {
                let moved = in_moved_world(poses, seed);
                let other = active_graph_cost(&moved, &bench.edges, &pose_to_block).unwrap();
                let change = (other.value - cost.value).abs();
                let band = cost.rounding + other.rounding;
                largest_ratio = largest_ratio.max(change / band);
                assert!(
                    other.indistinguishable_from(&cost, 0.0),
                    "{information:?} {name} seed {seed}: change {change:e} outside the band {band:e}"
                );
            }
            println!(
                "{information:?} {name}: cost {:.6e}, rounding {:.2e} ({:.2e} relative), largest change / band {largest_ratio:.2}",
                cost.value,
                cost.rounding,
                cost.rounding / cost.value
            );
            assert!(
                largest_ratio > 0.05,
                "{information:?} {name}: the estimate is far above the noise ({largest_ratio})"
            );
        }
    }
}

/// World-to-camera `poses` composed with one pseudo-random world motion of about a mrad and a
/// mm: `T_b T_a^-1` is the same in exact arithmetic.
fn in_moved_world(poses: &[Pose3d], seed: u32) -> Vec<Pose3d> {
    let mut state = seed.wrapping_mul(0x9e37_79b9);
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        f64::from(state) / f64::from(u32::MAX) - 0.5
    };
    let rotation = SO3F64::exp(Vec3F64::new(next(), next(), next()) * 2e-3).matrix();
    let translation = Vec3F64::new(next(), next(), next()) * 2e-3;
    poses
        .iter()
        .map(|pose| {
            Pose3d::new(
                pose.rotation * rotation,
                pose.rotation * translation + pose.translation,
            )
        })
        .collect()
}

#[test]
fn a_cost_change_outside_the_rounding_and_the_tolerance_is_resolved() {
    let current = GraphCost {
        value: 100.0,
        rounding: 1e-3,
    };
    let at = |value: f64| GraphCost {
        value,
        rounding: 1e-3,
    };

    assert!(at(100.0 + 1.5e-3).indistinguishable_from(&current, 0.0));
    assert!(at(100.0 - 1.5e-3).indistinguishable_from(&current, 0.0));
    assert!(!at(100.0 + 4e-3).indistinguishable_from(&current, 0.0));
    assert!(!at(100.0 - 4e-3).indistinguishable_from(&current, 0.0));
    // The relative tolerance: 1e-4 of the cost is 1e-2.
    assert!(at(100.0 + 8e-3).indistinguishable_from(&current, 1e-4));
    assert!(!at(100.0 + 2e-2).indistinguishable_from(&current, 1e-4));
}

/// A step that overshoots by far raises the cost well outside the rounding: a plain rejection
/// that raises the damping, not a stop as converged. In f64 a huge translation no longer
/// overflows the cost, so this is a cost rejection, not a numerical failure.
#[test]
fn a_rejected_trial_outside_the_rounding_raises_the_damping() {
    // Just over one lap, so the graph has a loop to close.
    let bench = lap_graph(240, 1, Information::ScalarWeights);
    let mut forced_step = vec![0.0; 6 * (bench.poses.len() - 1)];
    // Translation of the first free pose.
    forced_step[0] = 1e3;
    let mut hooks = SparsePgoTestHooks {
        forced_step: Some(forced_step),
        ..SparsePgoTestHooks::default()
    };
    let mut huge = vec![0.0; 6 * (bench.poses.len() - 1)];
    huge[0] = 1e30;
    let mut huge_hooks = SparsePgoTestHooks {
        forced_step: Some(huge),
        ..SparsePgoTestHooks::default()
    };

    // A relative tolerance far above the rise does not end the solve either: only the rounding
    // band does.
    let coarse = PgoParams {
        cost_tolerance: 1e30,
        ..default_params()
    };
    let mut coarse_hooks = SparsePgoTestHooks {
        forced_step: hooks.forced_step.clone(),
        ..SparsePgoTestHooks::default()
    };

    let result = solve(&bench, &Se3Manifold, &default_params(), &mut hooks);
    solve(&bench, &Se3Manifold, &default_params(), &mut huge_hooks);
    solve(&bench, &Se3Manifold, &coarse, &mut coarse_hooks);

    let params = default_params();
    for trials in [
        &hooks.iterations,
        &huge_hooks.iterations,
        &coarse_hooks.iterations,
    ] {
        let first = &trials[0];
        assert!(!first.accepted && !first.numerical_failure);
        assert!(first.cost - first.cost_before > first.rounding_band);
        assert_eq!(first.damping, params.initial_lambda * 10.0);
        assert!(trials.len() > 1, "the solve must go on after the rejection");
    }
    assert!(result.converged);
}

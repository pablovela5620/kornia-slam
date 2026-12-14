//! Reads `KORNIA_PGO_DUMP` files back and replays them through the solver.

use std::path::Path;

use kornia_3d::pgo::PgoParams;
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, SE3F32, Vec3F64};

use super::bench::{PgoBench, default_params};
use super::convergence_tests::{Information, lap_graph};
use super::dump::{DUMP_HEADER, format_dump, write_dump};
use super::{
    GravityManifold, InformationEdge, PoseManifold, Se3Manifold, SparsePgoResult,
    SparsePgoTestHooks, sparse_pose_graph_optimize, sparse_pose_graph_optimize_with_test_hooks,
};

struct Dump {
    gravity: Option<Vec3F64>,
    params: PgoParams,
    fixed: Vec<usize>,
    poses: Vec<Pose3d>,
    edges: Vec<InformationEdge>,
    result: Option<(usize, bool)>,
}

fn numbers<T: std::str::FromStr>(fields: &[&str]) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    fields.iter().map(|field| field.parse().unwrap()).collect()
}

fn parse_dump(text: &str) -> Dump {
    let mut lines = text.lines();
    assert_eq!(lines.next(), Some(DUMP_HEADER));
    let mut dump = Dump {
        gravity: None,
        params: PgoParams::default(),
        fixed: Vec::new(),
        poses: Vec::new(),
        edges: Vec::new(),
        result: None,
    };
    for line in lines {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        match fields.as_slice() {
            ["manifold", "se3"] => dump.gravity = None,
            ["manifold", "gravity", axis @ ..] => {
                let axis = numbers::<f64>(axis);
                dump.gravity = Some(Vec3F64::new(axis[0], axis[1], axis[2]));
            }
            ["params", iterations, values @ ..] => {
                let values = numbers::<f32>(values);
                dump.params = PgoParams {
                    max_iterations: iterations.parse().unwrap(),
                    cost_tolerance: values[0],
                    gradient_tolerance: values[1],
                    initial_lambda: values[2],
                };
            }
            ["fixed", indices @ ..] => dump.fixed = numbers(indices),
            ["pose", values @ ..] => {
                let values = numbers::<f64>(values);
                let rotation = Mat3F64::from_cols_array(&std::array::from_fn(|i| values[i]));
                let translation = Vec3F64::new(values[9], values[10], values[11]);
                dump.poses.push(Pose3d::new(rotation, translation));
            }
            ["edge", pose_a, pose_b, values @ .., cauchy] => {
                let values = numbers::<f32>(values);
                dump.edges.push(InformationEdge {
                    pose_a: pose_a.parse().unwrap(),
                    pose_b: pose_b.parse().unwrap(),
                    t_ab_meas: SE3F32::from_array(std::array::from_fn(|i| values[i])),
                    sqrt_information: std::array::from_fn(|row| {
                        std::array::from_fn(|col| values[7 + 6 * row + col])
                    }),
                    cauchy_scale: (*cauchy != "none").then(|| cauchy.parse().unwrap()),
                });
            }
            ["result", iterations, converged] => {
                dump.result = Some((iterations.parse().unwrap(), converged.parse().unwrap()));
            }
            ["error", ..] => {}
            other => panic!("unknown dump line {other:?}"),
        }
    }
    dump
}

fn replay(dump: &Dump, hooks: &mut SparsePgoTestHooks) -> SparsePgoResult {
    match dump.gravity {
        None => sparse_pose_graph_optimize_with_test_hooks(
            &dump.poses,
            &dump.edges,
            &dump.fixed,
            &dump.params,
            &Se3Manifold,
            hooks,
        ),
        Some(axis) => sparse_pose_graph_optimize_with_test_hooks(
            &dump.poses,
            &dump.edges,
            &dump.fixed,
            &dump.params,
            &GravityManifold::new(axis).unwrap(),
            hooks,
        ),
    }
    .unwrap()
}

fn print_trials(name: &str, hooks: &SparsePgoTestHooks) {
    for (index, trial) in hooks.iterations.iter().enumerate() {
        println!(
            "{name} trial {index:2} {} damping {:.0e} cost {:.9e} -> {:.9e} rounding band {:.2e}",
            if trial.accepted {
                "accepted"
            } else {
                "rejected"
            },
            trial.damping,
            trial.cost_before,
            trial.cost,
            trial.rounding_band,
        );
    }
}

fn pose_bits(poses: &[Pose3d]) -> Vec<u64> {
    poses
        .iter()
        .flat_map(|pose| {
            let translation = [pose.translation.x, pose.translation.y, pose.translation.z];
            pose.rotation.to_cols_array().into_iter().chain(translation)
        })
        .map(f64::to_bits)
        .collect()
}

fn dump_and_replay<const DOF: usize>(
    dir: &Path,
    bench: &PgoBench,
    manifold: &impl PoseManifold<DOF>,
) {
    let params = default_params();
    let solved = sparse_pose_graph_optimize(&bench.poses, &bench.edges, &[0], &params, manifold);
    let text = format_dump(&bench.poses, &bench.edges, &[0], &params, manifold, &solved);
    let path = write_dump(dir, &text).unwrap();
    let dump = parse_dump(&std::fs::read_to_string(&path).unwrap());
    let solved = solved.unwrap();
    let replayed = replay(&dump, &mut SparsePgoTestHooks::default());

    assert!(solved.iterations > 0);
    assert_eq!(dump.result, Some((solved.iterations, solved.converged)));
    assert_eq!(replayed.iterations, solved.iterations);
    assert_eq!(pose_bits(&replayed.poses), pose_bits(&solved.poses));
}

#[test]
fn a_dump_replays_its_solve_bit_for_bit() {
    let dir = std::env::temp_dir().join(format!("kornia-pgo-dump-test-{}", std::process::id()));
    // Just over one lap, so the graph has a loop to close.
    let bench = lap_graph(240, 1, Information::Drift);
    dump_and_replay(&dir, &bench, &Se3Manifold);
    let gravity = GravityManifold::new(Vec3F64::new(0.0, 0.0, 1.0)).unwrap();
    dump_and_replay(&dir, &bench, &gravity);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `KORNIA_PGO_REPLAY=<dir> cargo test -p kornia-slam --lib replay_pgo_dumps -- --ignored
/// --nocapture` replays every dump a `KORNIA_PGO_DUMP=<dir>` run wrote and prints its trials.
#[test]
#[ignore = "needs KORNIA_PGO_REPLAY=<dir> of KORNIA_PGO_DUMP files"]
fn replay_pgo_dumps() {
    let dir = std::env::var_os("KORNIA_PGO_REPLAY").expect("KORNIA_PGO_REPLAY=<dir>");
    let mut paths = std::fs::read_dir(Path::new(&dir))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect::<Vec<_>>();
    paths.sort();
    let mut total = 0;
    for path in &paths {
        let dump = parse_dump(&std::fs::read_to_string(path).unwrap());
        let mut hooks = SparsePgoTestHooks::default();
        let result = replay(&dump, &mut hooks);
        let name = path.file_name().unwrap().to_string_lossy();
        print_trials(&name, &hooks);
        println!(
            "{name}: {} poses, {} edges, {} trials, converged {} (recorded {:?})",
            dump.poses.len(),
            dump.edges.len(),
            result.iterations,
            result.converged,
            dump.result
        );
        total += result.iterations;
    }
    println!(
        "{} solves, {:.1} trials per solve",
        paths.len(),
        total as f64 / paths.len().max(1) as f64
    );
}

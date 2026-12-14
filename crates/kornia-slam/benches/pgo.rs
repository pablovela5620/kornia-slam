//! One sparse pose-graph solve of a drifting ~500-keyframe, three-lap graph closed by six loop
//! edges, in the full SE(3) and the gravity-aligned 4-DoF manifold, at the default `PgoConfig`.
//! Run with `cargo bench -p kornia-slam --features bench --bench pgo`.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use kornia_slam::loop_closure::bench::{BenchManifold, LAP_GRAPH, PgoBench};

fn solve(c: &mut Criterion) {
    let mut group = c.benchmark_group("pgo/solve");
    group.sample_size(20);
    let bench = PgoBench::new(LAP_GRAPH.0, LAP_GRAPH.1).expect("pose-graph fixture");
    for (name, manifold) in [
        ("se3", BenchManifold::Se3),
        ("gravity", BenchManifold::Gravity),
    ] {
        group.bench_function(BenchmarkId::from_parameter(name), |b| {
            b.iter(|| bench.solve(manifold).expect("pose-graph solve"))
        });
    }
    group.finish();
}

criterion_group!(benches, solve);
criterion_main!(benches);

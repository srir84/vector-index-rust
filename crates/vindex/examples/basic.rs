//! Build, search, adapt to queries, mutate, save and load from Rust.
//! cargo run --release -p vindex --example basic

use vindex::{Effort, Index, Metric, Numbers, Settings};

fn random_rows(n: usize, dim: usize, mut s: u64) -> Vec<f32> {
    (0..n * dim)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

fn main() -> Result<(), vindex::Error> {
    let (n, dim) = (20_000, 64);
    let items = random_rows(n, dim, 1);
    let training = random_rows(2_000, dim, 2); // representative queries, never test queries
    let queries = random_rows(100, dim, 3);

    // Day 0: fast deterministic build with no training queries required
    let mut idx = Index::new(dim, Metric::Cos, Settings::default())?;
    idx.build_auto_ids(&items, None)?;
    let cold = idx.search(&queries, 10, Effort::List(100))?;
    println!("cold-start top 3: {:?}, checks {}", &cold.ids[..3], cold.checks[0]);

    // Adapt to representative query traffic without rebuilding the base graph
    let adapted = idx.adapt_queries(&training)?;
    println!("adapted: {adapted:?}");

    // Recall-targeted search using the learned per-query effort table
    let out = idx.search(&queries, 10, Effort::Target(0.95))?;
    println!("target=0.95 top 3: {:?}, checks {}", &out.ids[..3], out.checks[0]);

    idx.add(1_000_000, &random_rows(1, dim, 4))?;
    idx.delete(0)?;
    idx.update(1, &random_rows(1, dim, 5))?;

    let dir = std::env::temp_dir().join(format!(
        "vindex-basic-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |t| t.as_nanos())
    ));
    idx.save(&dir)?;
    let on_ssd = Index::load(&dir, Numbers::Ssd)?; // full vectors stay on SSD: search only
    let again = on_ssd.search(&queries, 10, Effort::Target(0.95))?;
    let fresh = idx.search(&queries, 10, Effort::Target(0.95))?;
    println!("same answers after loading: {}", again.ids == fresh.ids);
    println!("resident RAM: {} bytes per item", idx.memory().total / idx.memory().items);
    std::fs::remove_dir_all(&dir).ok();
    Ok(())
}

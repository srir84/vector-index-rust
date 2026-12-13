//! Black-box adversarial regression tests exercising the public Rust API of `vindex`:
//! numerical stability, recall contract integrity, Day-0 cold start + `adapt_queries`,
//! mutation safety, persistence robustness, and unbiased recall monitoring.

use std::collections::HashSet;
use std::fs;

use vindex::__internal::{active_snapshot_dir, dot, normalize, parse_target_label, SpotChecks};
use vindex::{BuildSpaceKind, Effort, Index, Metric, Numbers, Settings, Switch, Tune};

fn random_data(n: usize, d: usize, mut s: u64) -> Vec<f32> {
    (0..n * d)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

fn exact_top_k(x: &[f32], q: &[f32], d: usize, k: usize, metric: Metric) -> Vec<HashSet<u64>> {
    let (mut xs, mut qs) = (x.to_vec(), q.to_vec());
    if metric == Metric::Cos {
        xs.chunks_mut(d).for_each(normalize);
        qs.chunks_mut(d).for_each(normalize);
    }
    qs.chunks(d)
        .map(|qq| {
            let mut all: Vec<(f64, u64)> = xs
                .chunks(d)
                .enumerate()
                .map(|(i, r)| {
                    let dist = match metric {
                        Metric::L2 => qq
                            .iter()
                            .zip(r)
                            .map(|(&a, &b)| {
                                let t = a as f64 - b as f64;
                                t * t
                            })
                            .sum(),
                        Metric::Cos => {
                            1.0 - qq.iter().zip(r).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>()
                        }
                        Metric::Ip => {
                            -qq.iter().zip(r).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>()
                        }
                    };
                    (dist, i as u64)
                })
                .collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            all.into_iter().take(k).map(|p| p.1).collect()
        })
        .collect()
}

fn exact_recall(ids: &[i64], truth: &[HashSet<u64>], k: usize) -> f64 {
    let hits: usize = ids
        .chunks(k)
        .zip(truth)
        .map(|(got, t)| {
            let unique: HashSet<u64> = got.iter().filter(|&&id| id >= 0).map(|&id| id as u64).collect();
            unique.intersection(t).count()
        })
        .sum();
    hits as f64 / (k * truth.len()) as f64
}

fn tmp_dir(name: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("vindex-adv-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

#[test]
fn l2_origin_shift_preserves_code_recall() {
    let (n, d) = (4_000, 32);
    let shift = 8192.0f32;
    let x: Vec<f32> = random_data(n, d, 101).into_iter().map(|v| v + shift).collect();
    let tq: Vec<f32> = random_data(1_000, d, 102).into_iter().map(|v| v + shift).collect();
    let q: Vec<f32> = random_data(100, d, 103).into_iter().map(|v| v + shift).collect();

    let s = Settings {
        r: 24,
        l_build: 64,
        code_bits: 8,
        question_bits: 16,
        tune: Tune::Off,
        question_links: Switch::Off,
        effort_questions: 800,
        ..Settings::default()
    };
    let mut idx = Index::new(d, Metric::L2, s).unwrap();
    idx.build_auto_ids(&x, Some(&tq)).unwrap();

    let truth = exact_top_k(&x, &q, d, 10, Metric::L2);
    let out = idx.search(&q, 10, Effort::Target(0.95)).unwrap();
    let recall = exact_recall(&out.ids, &truth, 10);
    assert!(recall >= 0.88, "shifted L2 recall@10 collapsed to {recall:.3}");
}

#[test]
fn mips_tiny_query_scaling_keeps_recall_and_audit_honest() {
    let (n, d) = (4_000, 32);
    let x = random_data(n, d, 201);
    let scale = 1e-6f32;
    let tq: Vec<f32> = random_data(1_000, d, 202).into_iter().map(|v| v * scale).collect();
    let q: Vec<f32> = random_data(200, d, 203).into_iter().map(|v| v * scale).collect();

    let s = Settings {
        r: 24,
        l_build: 64,
        tune: Tune::Off,
        question_links: Switch::Off,
        effort_questions: 800,
        audit_budget: 1e12,
        relearn_every: 0,
        ..Settings::default()
    };
    let mut idx = Index::new(d, Metric::Ip, s).unwrap();
    idx.build_auto_ids(&x, Some(&tq)).unwrap();

    let truth = exact_top_k(&x, &q, d, 10, Metric::Ip);
    let out = idx.search(&q, 10, Effort::Target(0.95)).unwrap();
    let real_recall = exact_recall(&out.ids, &truth, 10);
    let report = idx.audit();
    let audited = report.estimates[0].accuracy;

    assert!(real_recall >= 0.88, "scaled MIPS exact recall@10 fell to {real_recall:.3}");
    assert!(
        (audited - real_recall).abs() < 0.02,
        "audit reported {audited:.3} against exact recall {real_recall:.3}"
    );
    assert!(report.estimates[0].p10.is_some());
}

#[test]
fn learned_effort_with_large_k_returns_full_distinct_results() {
    let (n, d) = (1_000, 16);
    let x = random_data(n, d, 301);
    let tq = random_data(500, d, 302);
    let q = random_data(50, d, 303);

    let s = Settings {
        r: 16,
        l_build: 48,
        tune: Tune::Off,
        question_links: Switch::Off,
        effort_questions: 400,
        ..Settings::default()
    };
    let mut idx = Index::new(d, Metric::Cos, s).unwrap();
    idx.build_auto_ids(&x, Some(&tq)).unwrap();

    let k = 50;
    let out = idx.search(&q, k, Effort::Target(0.90)).unwrap();
    for (qi, row) in out.ids.chunks(k).enumerate() {
        let valid: HashSet<i64> = row.iter().copied().filter(|&id| id >= 0).collect();
        assert_eq!(valid.len(), k, "query {qi}: expected {k} distinct valid IDs, got {}", valid.len());
    }
    let truth = exact_top_k(&x, &q, d, k, Metric::Cos);
    let recall = exact_recall(&out.ids, &truth, k);
    assert!(recall >= 0.80, "recall@{k} too low: {recall:.3}");
}

#[test]
fn day_zero_build_without_queries_then_adapt_queries() {
    let (n, d) = (2_000, 16);
    let x = random_data(n, d, 351);
    let tq = random_data(600, d, 352);
    let q = random_data(60, d, 353);

    // Default Settings must allow building cleanly with zero training queries
    let mut idx = Index::new(d, Metric::Cos, Settings::default()).unwrap();
    idx.build_auto_ids(&x, None).unwrap();
    assert!(!idx.has_learned_effort());
    assert!(idx.search(&q, 10, Effort::Target(0.95)).is_err());
    let cold = idx.search(&q, 10, Effort::List(100)).unwrap();
    let truth = exact_top_k(&x, &q, d, 10, Metric::Cos);
    assert!(exact_recall(&cold.ids, &truth, 10) >= 0.88);

    // Later adapt to real query traffic without rebuilding the base graph
    let rep = idx.adapt_queries(&tq).unwrap();
    assert!(idx.has_learned_effort());
    assert_eq!(rep.effort_questions, 600);
    let warm = idx.search(&q, 10, Effort::Target(0.95)).unwrap();
    assert!(exact_recall(&warm.ids, &truth, 10) >= 0.88);
    assert!(idx.diagnostics().is_empty());
}

#[test]
fn ssd_mode_refuses_delete_cleanly_without_panicking() {
    let (n, d) = (300, 8);
    let x = random_data(n, d, 401);
    let s = Settings { r: 8, l_build: 20, ..Settings::default() };
    let mut idx = Index::new(d, Metric::L2, s).unwrap();
    idx.build_auto_ids(&x, None).unwrap();

    let dir = tmp_dir("ssd-delete");
    idx.save(&dir).unwrap();
    let mut ssd = Index::load(&dir, Numbers::Ssd).unwrap();
    assert!(ssd.delete(0).is_err(), "delete() on SSD index must return Err, not panic");
    let out = ssd.search(&x[..d], 1, Effort::List(20)).unwrap();
    assert_eq!(out.ids[0], 0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn non_finite_target_and_settings_are_rejected_before_corrupting_disk() {
    let (n, d) = (300, 8);
    let x = random_data(n, d, 501);
    let tq = random_data(100, d, 502);

    assert!(Index::new(d, Metric::Cos, Settings { alpha: f32::NAN, ..Settings::default() }).is_err());
    assert!(Index::new(d, Metric::Cos, Settings { spare: f32::INFINITY, ..Settings::default() }).is_err());
    assert!(Index::new(d, Metric::Cos, Settings { tune_target: 1.5, ..Settings::default() }).is_err());

    let s = Settings {
        r: 8,
        l_build: 20,
        effort_questions: 80,
        audit_budget: 1e12,
        ..Settings::default()
    };
    let mut idx = Index::new(d, Metric::Cos, s).unwrap();
    idx.build_auto_ids(&x, Some(&tq)).unwrap();

    assert!(idx.search(&x[..d], 10, Effort::Target(f64::NAN)).is_err());
    assert!(idx.search(&x[..d], 10, Effort::Target(f64::INFINITY)).is_err());
    assert!(idx.search(&x[..d], 10, Effort::Target(-0.1)).is_err());
    assert!(idx.search(&x[..d], 10, Effort::Target(1.5)).is_err());

    idx.audit();
    let dir = tmp_dir("nan-target");
    idx.save(&dir).unwrap();
    assert!(Index::load(&dir, Numbers::Ram).is_ok());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn delete_all_then_add_keeps_all_new_items_searchable() {
    let d = 8;
    let x = random_data(10, d, 601);
    let s = Settings { r: 4, l_build: 16, ..Settings::default() };
    let mut idx = Index::new(d, Metric::L2, s).unwrap();
    idx.build_auto_ids(&x, None).unwrap();

    for id in 0..10u64 {
        idx.delete(id).unwrap();
    }
    let fresh = random_data(5, d, 602);
    for i in 0..5usize {
        idx.add(100 + i as u64, &fresh[i * d..(i + 1) * d]).unwrap();
    }
    for i in 0..5usize {
        let out = idx.search(&fresh[i * d..(i + 1) * d], 1, Effort::List(10)).unwrap();
        assert_eq!(out.ids[0], 100 + i as i64, "re-added item {} unreachable", 100 + i);
    }
}

#[test]
fn audit_sampling_is_unbiased_between_easy_and_hard_singleton_queries() {
    let mut spot = SpotChecks::default();
    let found = vec![0i64; 10];
    for step in 0..4_000usize {
        let hard = step % 2 == 1;
        let checks = if hard { 10_000 } else { 100 };
        let tag = if hard { 1.0f32 } else { 0.0f32 };
        spot.offer(0.02, checks, 10_000, 4, 10, Effort::Target(0.95), 1, 0, 0, |_| vec![tag; 4], &found);
    }
    let n_easy = spot.pending.iter().filter(|s| s.q[0] == 0.0).count();
    let n_hard = spot.pending.iter().filter(|s| s.q[0] == 1.0).count();
    assert!(n_easy > 10 && n_hard > 10, "too few samples: easy={n_easy}, hard={n_hard}");
    let ratio = n_hard as f64 / n_easy as f64;
    assert!(
        (0.5..=2.0).contains(&ratio),
        "sampling is strongly biased toward hard queries: easy={n_easy}, hard={n_hard} (ratio {ratio:.2})"
    );
}

#[test]
fn normalize_handles_huge_magnitude_vectors_without_overflowing_to_zero() {
    let mut v = vec![1e22f32, 2e22, 2e22, 0.0];
    normalize(&mut v);
    let norm = dot(&v, &v).sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "expected unit norm, got {norm} (v={v:?})");
}

#[test]
fn ip_memory_accounting_is_honest_and_drops_flipped_after_build() {
    let (n, d) = (600, 16);
    let x = random_data(n, d, 701);
    let s = Settings { r: 12, l_build: 32, build_space: BuildSpaceKind::Auto, ..Settings::default() };
    let mut idx = Index::new(d, Metric::Ip, s).unwrap();
    idx.build_auto_ids(&x, None).unwrap();

    let mem = idx.memory();
    assert_eq!(mem.full_numbers_on_ssd, 0, "RAM-backed index should report 0 bytes on SSD");
    assert!(
        mem.total >= n * d * 4,
        "RAM-backed index total {} must include full vectors ({})",
        mem.total,
        n * d * 4
    );
    assert_eq!(idx.stats().build_space, "flipped");
}

#[test]
fn persist_rejects_corrupted_free_slots() {
    let (n, d) = (200, 8);
    let x = random_data(n, d, 901);
    let s = Settings { r: 8, l_build: 20, ..Settings::default() };
    let mut idx = Index::new(d, Metric::L2, s).unwrap();
    idx.build_auto_ids(&x, None).unwrap();
    idx.delete(5).unwrap();

    let dir = tmp_dir("corrupt-free");
    idx.save(&dir).unwrap();
    let snap = active_snapshot_dir(&dir);
    fs::write(snap.join("free.u32"), 999_999u32.to_le_bytes()).unwrap();
    assert!(Index::load(&dir, Numbers::Ram).is_err(), "load must reject out-of-bounds free slot");
    // Slot 0 is alive after renumbering (entry point)
    fs::write(snap.join("free.u32"), 0u32.to_le_bytes()).unwrap();
    assert!(Index::load(&dir, Numbers::Ram).is_err(), "load must reject live slot in free.u32");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn duplicate_and_reserved_ids_fail_fast() {
    let d = 8;
    let x = random_data(100, d, 951);
    let s = Settings { r: 8, l_build: 20, ..Settings::default() };
    let mut idx = Index::new(d, Metric::Cos, s.clone()).unwrap();
    let mut dup_ids: Vec<u64> = (0..100u64).collect();
    dup_ids[50] = 0;
    assert!(idx.build(&x, &dup_ids, None).is_err());
    assert!(idx.is_empty());

    let mut reserved_ids: Vec<u64> = (0..100u64).collect();
    reserved_ids[10] = u64::MAX;
    assert!(idx.build(&x, &reserved_ids, None).is_err());

    let mut ok = Index::new(d, Metric::Cos, s).unwrap();
    ok.build_auto_ids(&x, None).unwrap();
    assert!(ok.add(u64::MAX, &x[..d]).is_err());
    assert!(ok.add((i64::MAX as u64) + 1, &x[..d]).is_err(), "ids above i64::MAX must be rejected");
}

#[test]
fn shifted_integer_ip_audit_does_not_inflate_recall_via_loose_tie_epsilon() {
    // Regression for Codex P0-4: vectors sharing first coord 1024 with distinct small integer tails.
    let (n, d) = (400, 8);
    let mut seed = 42u64;
    let mut next_int = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 58) as i32 - 32) as f32
    };
    let mut x = vec![0f32; n * d];
    for i in 0..n {
        x[i * d] = 1024.0;
        for j in 1..d {
            x[i * d + j] = next_int();
        }
    }
    let mut q = vec![0f32; 40 * d];
    for i in 0..40 {
        q[i * d] = 1024.0;
        for j in 1..d {
            q[i * d + j] = next_int();
        }
    }
    let s = Settings {
        r: 4,
        l_build: 8,
        code_bits: 0,
        learned_effort: false,
        audit_budget: 1e12,
        relearn_every: 0,
        ..Settings::default()
    };
    let mut idx = Index::new(d, Metric::Ip, s).unwrap();
    idx.build_auto_ids(&x, None).unwrap();
    let out = idx.search(&q, 10, Effort::List(10)).unwrap();
    let rep = idx.audit();
    let audited = rep.estimates[0].accuracy;

    // Independent exact tie-aware recall@10 oracle
    let mut exact_sum = 0.0;
    for i in 0..40 {
        let qi = &q[i * d..(i + 1) * d];
        let mut ds: Vec<f32> = (0..n).map(|u| Metric::Ip.distance(qi, &x[u * d..(u + 1) * d])).collect();
        ds.sort_by(|a, b| a.total_cmp(b));
        let kth = ds[9];
        let hits = out.ids[i * 10..(i + 1) * 10]
            .iter()
            .filter(|&&id| id >= 0 && Metric::Ip.distance(qi, &x[id as usize * d..(id as usize + 1) * d]) <= kth)
            .count();
        exact_sum += hits as f64 / 10.0;
    }
    let exact = exact_sum / 40.0;
    assert!(
        (audited - exact).abs() < 0.02,
        "audited recall ({audited:.3}) diverged from exact tie-aware recall ({exact:.3})"
    );
}

#[test]
fn l2_centered_f64_precision_and_tiny_ip_query_scaling_preserve_exact_winner() {
    // Regression for Codex P0-5 & P1-1:
    // (1) Shifted L2 [10000, 3] vs [10000, 0] with rerank=1 must return exact nearest neighbor.
    let x_l2 = [10000.0f32, 0.0, 10000.0, 1.0, 10000.0, 2.0, 10000.0, 3.0, 10000.0, 4.0, 10000.0, 255.0];
    let s_l2 = Settings { r: 6, l_build: 16, code_bits: 8, question_bits: 32, rerank: 1, learned_effort: false, ..Settings::default() };
    let mut idx = Index::new(2, Metric::L2, s_l2).unwrap();
    idx.build_auto_ids(&x_l2, None).unwrap();
    let out = idx.search(&[10000.0f32, 3.0], 1, Effort::List(100)).unwrap();
    assert_eq!(out.ids[0], 3, "centered f64 L2 code scoring must return exact self-match");

    // (2) 1D IP with tiny query 1e-41 must still rank max row (id 15) first under SQ8 + i16 queries.
    let x_ip: Vec<f32> = (0..16).map(|i| (i * 16) as f32).collect();
    let s_ip = Settings { r: 8, l_build: 16, code_bits: 8, question_bits: 16, rerank: 1, learned_effort: false, ..Settings::default() };
    let mut idx_ip = Index::new(1, Metric::Ip, s_ip).unwrap();
    idx_ip.build_auto_ids(&x_ip, None).unwrap();
    let out_ip = idx_ip.search(&[1e-41f32], 1, Effort::List(100)).unwrap();
    assert_eq!(out_ip.ids[0], 15, "f64 query scale must preserve 1e-41 IP winner");
}

#[test]
fn audit_survives_streaming_writes_and_detects_non_k10_target_misses() {
    let (n, d) = (600, 16);
    let x = random_data(n, d, 711);
    let tq = random_data(200, d, 712);
    let q = random_data(60, d, 713);
    let s = Settings {
        r: 6,
        l_build: 16,
        effort_questions: 200,
        audit_budget: 1e12,
        relearn_every: 0,
        ..Settings::default()
    };
    let mut idx = Index::new(d, Metric::Cos, s).unwrap();
    idx.build_auto_ids(&x, Some(&tq)).unwrap();

    // Search with k=5 and then do 1 add before calling audit(): pending samples must still be graded!
    let _ = idx.search(&q, 5, Effort::Target(0.995)).unwrap();
    idx.add(n as u64, &random_data(1, d, 714)).unwrap();
    let rep = idx.audit();
    assert_eq!(rep.estimates.len(), 1);
    assert_eq!(rep.estimates[0].questions, 60, "streaming single add must not discard all pending samples");

    // Verify parse_target_label handles non-k=10 target labels cleanly.
    assert_eq!(parse_target_label("target 0.995 (k=5)"), Some(0.995));
    assert_eq!(parse_target_label("target 0.95"), Some(0.95));

    // Verify single-live-item item_gap does not poison OnceLock with infinity, and list_size=usize::MAX does not overflow.
    let mut tiny = Index::new(d, Metric::Cos, Settings { r: 4, l_build: 8, ..Settings::default() }).unwrap();
    tiny.build_auto_ids(&x[..2 * d], None).unwrap();
    tiny.delete(1).unwrap();
    assert!(tiny.item_gap().is_none(), "single live item must not produce infinite item_gap");
    let huge_l = tiny.search(&q[..d], 1, Effort::List(usize::MAX)).unwrap();
    assert_eq!(huge_l.ids[0], 0);
}

#[test]
fn second_adapt_queries_clears_stale_ood_train_queries() {
    let (n, d) = (400, 16);
    // Put items tightly clustered near dim 1 (small item-to-item angle gap), and OOD queries orthogonal along dim 0.
    let mut x = random_data(n, d, 811);
    for i in 0..n {
        x[i * d] = 0.0;
        x[i * d + 1] += 5.0;
    }
    let mut ood_q = vec![0.0f32; 80 * d];
    for i in 0..80 {
        ood_q[i * d] = 1.0;
    }
    let s = Settings { r: 8, l_build: 20, effort_questions: 40, ..Settings::default() };
    let mut idx = Index::new(d, Metric::Cos, s).unwrap();
    idx.build_auto_ids(&x, None).unwrap();

    let r1 = idx.adapt_queries(&ood_q).unwrap();
    assert!(r1.question_links, "OOD queries should enable question links (ratio={:?})", r1.ood_ratio);
    // Re-adapt with exact copies of indexed items -> ratio ~ 0 -> must clear stale OOD train_q and extra links
    let r2 = idx.adapt_queries(&x[..80 * d]).unwrap();
    assert!(!r2.question_links, "in-distribution re-adaptation must clear stale OOD query links");
    assert_eq!(r2.popular_items, 0, "in-distribution re-adaptation must clear stale OOD popular extra links");
    assert_eq!(idx.refresh_query_links().unwrap(), 0);
}

#[test]
fn security_bounds_reject_unbounded_settings_k_nan_disk_and_symlinks() {
    // 1. Unbounded settings rejected cleanly before allocation.
    assert!(Index::new(8, Metric::Cos, Settings { l_build: usize::MAX, ..Settings::default() }).is_err());
    assert!(Index::new(8, Metric::Cos, Settings { r: 100_000, ..Settings::default() }).is_err());
    assert!(Index::new(100_000, Metric::Cos, Settings::default()).is_err());
    assert!(Index::new(8, Metric::Cos, Settings { q_topk: 100_000, ..Settings::default() }).is_err());

    let d = 8;
    let x = random_data(80, d, 991);
    let mut idx = Index::new(d, Metric::L2, Settings { r: 6, l_build: 16, learned_effort: false, ..Settings::default() }).unwrap();
    idx.build_auto_ids(&x, None).unwrap();

    // 2. Unbounded k rejected cleanly (no OOM abort / panic; 32-bit safe constant).
    assert!(idx.search(&x[..d], 200_000, Effort::List(10)).is_err());
    assert!(idx.search(&x[..d], 100_001, Effort::List(10)).is_err());

    // 3. Crafted meta.bin with huge l_build rejected on load.
    let dir = tmp_dir("sec-bounds");
    idx.save(&dir).unwrap();
    let snap = active_snapshot_dir(&dir);
    let mut meta = fs::read(snap.join("meta.bin")).unwrap();
    // Header layout: MAGIC(8) + ver(4) + endian(4) + dim(8) + metric(4) + r(8) + l_build(8) -> offset 36..44
    meta[36..44].copy_from_slice(&(1u64 << 40).to_le_bytes());
    fs::write(snap.join("meta.bin"), &meta).unwrap();
    assert!(Index::load(&dir, Numbers::Ram).is_err(), "crafted huge l_build in meta.bin must fail load");

    // 4. NaN injected into numbers.f32 rejected on RAM load.
    idx.save(&dir).unwrap();
    let snap = active_snapshot_dir(&dir);
    let mut nums = fs::read(snap.join("numbers.f32")).unwrap();
    nums[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(snap.join("numbers.f32"), &nums).unwrap();
    assert!(Index::load(&dir, Numbers::Ram).is_err(), "NaN in numbers.f32 must fail RAM load");

    // 5. Symlinked numbers.f32 rejected on both RAM and SSD load (Unix).
    #[cfg(unix)]
    {
        idx.save(&dir).unwrap();
        let snap = active_snapshot_dir(&dir);
        let target_copy = snap.join("real_numbers.bin");
        fs::rename(snap.join("numbers.f32"), &target_copy).unwrap();
        std::os::unix::fs::symlink(&target_copy, snap.join("numbers.f32")).unwrap();
        assert!(Index::load(&dir, Numbers::Ram).is_err(), "symlinked numbers.f32 must fail RAM load");
        assert!(Index::load(&dir, Numbers::Ssd).is_err(), "symlinked numbers.f32 must fail SSD load");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn implicit_state_all_deleted_search_and_effort_epoch_isolation() {
    let (n, d) = (120, 8);
    let x = random_data(n, d, 992);
    let tq = random_data(60, d, 993);
    let mut idx = Index::new(
        d,
        Metric::Cos,
        Settings { r: 6, l_build: 16, effort_questions: 60, audit_budget: 1e12, relearn_every: 0, ..Settings::default() },
    )
    .unwrap();
    idx.build_auto_ids(&x, Some(&tq)).unwrap();

    // Queue target samples, then re-calibrate effort table -> stale pending samples must be dropped and counted.
    let _ = idx.search(&tq[..10 * d], 5, Effort::Target(0.95)).unwrap();
    let queued = idx.spot_report().pending as u64;
    assert!(queued > 0);
    let dropped_before = idx.spot_report().dropped;
    idx.learn_effort(&tq).unwrap();
    assert_eq!(idx.spot_report().pending, 0, "learn_effort must drop stale pending target samples");
    assert!(idx.spot_report().dropped >= dropped_before + queued, "dropped pending target samples must be counted");

    // Heavy churn must trigger stale-effort diagnostic note, and that staleness must survive save/load.
    for i in 0..100u64 {
        idx.update(i, &random_data(1, d, 1000 + i)).unwrap();
    }
    let notes = idx.diagnostics();
    assert!(
        notes.iter().any(|s| s.what.contains("effort table may be stale")),
        "expected stale effort diagnostic after heavy churn, got: {notes:?}"
    );
    let dir = tmp_dir("effort-gen-roundtrip");
    idx.save(&dir).unwrap();
    let reloaded = Index::load(&dir, Numbers::Ram).unwrap();
    assert!(
        reloaded.diagnostics().iter().any(|s| s.what.contains("effort table may be stale")),
        "stale effort_gen must persist across save/load"
    );
    reloaded.learn_effort(&tq).unwrap();
    reloaded.save(&dir).unwrap();
    let fresh = Index::load(&dir, Numbers::Ram).unwrap();
    assert!(
        !fresh.diagnostics().iter().any(|s| s.what.contains("effort table may be stale")),
        "re-calibrated effort_gen must clear stale warning after save/load"
    );
    let _ = fs::remove_dir_all(&dir);

    // Enqueue a sample while alive, then delete ALL items -> audit() must drop it rather than record 0% recall.
    let _ = idx.search(&tq[..d], 5, Effort::List(10)).unwrap();
    let pending_before_del = idx.spot_report().pending;
    for i in 0..n as u64 {
        idx.delete(i).unwrap();
    }
    let rep_after_del = idx.audit();
    assert_eq!(rep_after_del.pending, 0);
    assert!(rep_after_del.dropped >= pending_before_del as u64);

    // Searching an all-deleted index must return -1 cleanly, record usage, and NOT enqueue audit samples.
    let calls_before = idx.usage().calls;
    let out = idx.search(&tq[..d], 5, Effort::List(10)).unwrap();
    assert_eq!(out.ids, vec![-1; 5]);
    assert_eq!(idx.usage().calls, calls_before + 1, "all-deleted search should still record usage calls");
    assert_eq!(idx.spot_report().pending, 0, "searching an all-deleted index must not enqueue bogus audit samples");
}

#[test]
fn day0_messy_mixed_scale_and_duplicates_preserve_recall_and_zero_unreachable() {
    let (n, d) = (2_000, 32);
    let mut x = random_data(n, d, 7701);
    // Inject extreme mixed-scale outlier column (1e6x scale on col 0, 1 outlier at 5e6) + 60% exact duplicates (with -0.0).
    for i in 0..n {
        if i % 5 < 3 && i >= 5 {
            let src = (i % 5) * d;
            for j in 0..d {
                x[i * d + j] = x[src + j];
            }
            if i % 2 == 0 {
                x[i * d + 1] = -0.0;
            }
        } else {
            x[i * d] = if i == 8 { 5_000_000.0 } else { x[i * d] * 100.0 };
        }
    }
    let mut q = random_data(80, d, 7702);
    for i in 0..80 {
        q[i * d] *= 100.0;
    }

    // Default Day-0 build (tune=Auto, train_queries=None) must self-detect SQ8 collapse and keep zero unreachable.
    let s = Settings { r: 24, l_build: 64, ..Settings::default() };
    let mut idx = Index::new(d, Metric::L2, s).unwrap();
    idx.build_auto_ids(&x, None).unwrap();
    assert_eq!(idx.stats().unreachable, 0, "duplicate rings + BFS repair must eliminate unreachable items");
    assert!(
        idx.diagnostics().iter().any(|n| n.what.contains("quantization self-check")),
        "expected codec fallback diagnostic note, got {:?}",
        idx.diagnostics()
    );

    let out = idx.search(&q, 10, Effort::List(100)).unwrap();
    let mut hits = 0usize;
    for (qi, got) in out.ids.chunks(10).enumerate() {
        let qv = &q[qi * d..(qi + 1) * d];
        let mut all_d: Vec<f64> = x
            .chunks(d)
            .map(|r| qv.iter().zip(r).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum())
            .collect();
        let (_, tk, _) = all_d.select_nth_unstable_by(9, |a, b| a.total_cmp(b));
        let tk = *tk;
        for &id in got {
            assert!(id >= 0);
            let r = &x[id as usize * d..(id as usize + 1) * d];
            let ed: f64 = qv.iter().zip(r).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum();
            if ed <= tk + 1e-6 * tk.abs().max(1.0) {
                hits += 1;
            }
        }
    }
    let tie_recall = hits as f64 / (80.0 * 10.0);
    assert!(tie_recall >= 0.90, "Day-0 messy mixed-scale tie-recall collapsed to {tie_recall:.3}");

    // Explicit tune=Off must respect caller's pinned code_bits=8.
    let s_off = Settings { r: 16, l_build: 40, tune: Tune::Off, code_bits: 8, ..Settings::default() };
    let mut pinned = Index::new(d, Metric::L2, s_off).unwrap();
    pinned.build_auto_ids(&x[..400 * d], None).unwrap();
    assert_eq!(pinned.settings().code_bits, 8);
}

#[test]
fn zero_query_and_zero_items_stay_bounded_and_nonzero_start_on_cos_and_ip() {
    let (n, d) = (1_000, 16);
    // Balanced vectors around origin + exact zero at row 0 and row 1.
    let mut x = random_data(n, d, 8801);
    for j in 0..d {
        x[j] = 0.0;
        x[d + j] = 0.0;
    }
    // Make all nonzero vectors have negative first coordinate for a clean IP zero-wins test.
    for i in 2..n {
        x[i * d] = -x[i * d].abs() - 1.0;
        for j in 1..d {
            x[i * d + j] *= 0.01;
        }
    }

    for metric in [Metric::Cos, Metric::Ip] {
        let s = Settings { r: 16, l_build: 40, tune: Tune::Off, learned_effort: false, renumber: false, ..Settings::default() };
        let mut idx = Index::new(d, metric, s).unwrap();
        idx.build_auto_ids(&x, None).unwrap();
        let st = idx.stats();
        assert_eq!(st.unreachable, 0);
        assert!(st.start >= 2, "{metric:?}: exact-zero slot {} must not hijack start", st.start);

        // Zero query must terminate cleanly within O(L * D) checks (never O(N) full-graph scan).
        let zero_q = vec![0.0f32; d];
        let out_z = idx.search(&zero_q, 10, Effort::List(32)).unwrap();
        let max_checks = 1 + 35u64 * (16 * 2) + 64;
        assert!(
            out_z.checks[0] <= max_checks,
            "{metric:?}: zero query did {} checks > bound {max_checks}",
            out_z.checks[0]
        );

        // On Metric::Ip, when every nonzero vector has negative dot product with q, exact-zero must win rank #1!
        if metric == Metric::Ip {
            let mut pos_q = vec![0.0f32; d];
            pos_q[0] = 10.0;
            let out_ip = idx.search(&pos_q, 5, Effort::List(40)).unwrap();
            assert!(
                out_ip.ids[0] == 0 || out_ip.ids[0] == 1,
                "expected exact-zero item to beat all negative IP vectors, got ids={:?} dists={:?}",
                out_ip.ids,
                out_ip.dists
            );
            assert_eq!(out_ip.dists[0], 0.0);
        }
    }

    // All-zero index must still build and search cleanly without panicking.
    let all_zero = vec![0.0f32; 64 * d];
    let mut z_idx = Index::new(d, Metric::Cos, Settings { r: 8, l_build: 16, tune: Tune::Off, ..Settings::default() }).unwrap();
    z_idx.build_auto_ids(&all_zero, None).unwrap();
    let out = z_idx.search(&vec![1.0f32; d], 5, Effort::List(20)).unwrap();
    assert_eq!(out.ids.len(), 5);
}

#[test]
fn l2_in_distribution_with_sentinels_does_not_false_trigger_ood() {
    let (n, d) = (2_000, 24);
    let make_messy = |rows: usize, seed: u64| -> Vec<f32> {
        let mut v = random_data(rows, d, seed);
        for i in 0..rows {
            // Mix realistic scales + -999.0 missingness sentinels in 25% of rows (higgs-like).
            for j in 0..d {
                v[i * d + j] *= if j < 4 { 200.0 } else { 2.0 };
            }
            if i % 4 == 0 {
                for j in 4..12 {
                    v[i * d + j] = -999.0;
                }
            }
        }
        v
    };
    let x = make_messy(n, 9101);
    let tq = make_messy(600, 9102);
    let s = Settings { r: 16, l_build: 48, tune: Tune::Off, effort_questions: 300, ..Settings::default() };
    let mut idx = Index::new(d, Metric::L2, s).unwrap();
    idx.build_auto_ids(&x, None).unwrap();
    let rep = idx.adapt_queries(&tq).unwrap();
    let ratio = rep.ood_ratio.expect("ood_ratio must be measured");
    assert!(ratio < 1.3, "in-distribution L2 with -999 sentinels falsely gave ood_ratio={ratio:.3}");
    assert!(!rep.question_links, "in-distribution L2 must not enable question_links");

    // Verify L2 Euclidean item_gap persists under item_gap_l2 and survives reload.
    let dir = tmp_dir("l2-gap-persist");
    idx.save(&dir).unwrap();
    let back = Index::load(&dir, Numbers::Ram).unwrap();
    assert!(back.item_gap().is_some());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn l2_extreme_overflow_fallback_handles_large_finite_vectors() {
    let d = 8;
    let mut x = vec![0.0f32; 32 * d];
    for i in 0..32 {
        for j in 0..d {
            x[i * d + j] = 1e19 + (i as f32) * 1e18;
        }
    }
    let mut idx = Index::new(d, Metric::L2, Settings { r: 8, l_build: 16, code_bits: 0, tune: Tune::Off, ..Settings::default() }).unwrap();
    idx.build_auto_ids(&x, None).unwrap();
    let out = idx.search(&x[5 * d..6 * d], 3, Effort::List(16)).unwrap();
    assert_eq!(out.ids[0], 5);
    assert_eq!(out.dists[0], 0.0);
}

#[test]
fn l2_usage_gap_tracks_large_and_tiny_scales_and_persists_cleanly() {
    // 1. Large-scale L2 (> 11.86): verify scale-free l2_gap does not saturate and emits live OOD alert.
    let x = vec![0.0f32, 0.0, 100.0, 0.0, 200.0, 0.0, 300.0, 0.0];
    let mut idx = Index::new(
        2,
        Metric::L2,
        Settings { r: 3, l_build: 8, tune: Tune::Off, code_bits: 0, learned_effort: false, ..Settings::default() },
    )
    .unwrap();
    idx.build_auto_ids(&x, None).unwrap();
    // Squared L2 item_gap on [0, 100, 200, 300] is 100^2 = 10_000.
    assert!((idx.item_gap().unwrap() - 10_000.0).abs() < 1e-1);
    // Query at x=1200 is 900 away from nearest item (300) -> squared ratio = (900/100)^2 = 81x.
    let q_ood = vec![1200.0f32, 0.0];
    idx.search(&q_ood, 2, Effort::List(8)).unwrap();
    let rep = idx.usage_report();
    let ratio = rep.unlike_items.expect("L2 unlike_items must be measured");
    assert!(ratio > 60.0 && ratio < 110.0, "expected ~81x squared-L2 OOD ratio, got {ratio:.3}");
    assert!(
        idx.diagnostics().iter().any(|n| n.what.contains("out-of-distribution")),
        "expected live OOD diagnostic on L2, got {:?}",
        idx.diagnostics()
    );

    // Save/reload roundtrip preserves l2_gap + item_gap_l2 in usage.json without adding unknown meta.bin keys.
    let dir = tmp_dir("l2-usage-gap-persist");
    idx.save(&dir).unwrap();
    let current = fs::read_to_string(dir.join("CURRENT")).unwrap();
    let snap = dir.join(current.trim());
    let meta_bytes = fs::read(snap.join("meta.bin")).unwrap();
    assert!(
        !meta_bytes.windows(b"item_gap_l2".len()).any(|w| w == b"item_gap_l2"),
        "meta.bin must not emit unknown v2 extras key item_gap_l2 (breaks rollback)"
    );
    for mode in [Numbers::Ram, Numbers::Ssd] {
        let back = Index::load(&dir, mode).unwrap();
        let back_ratio = back.usage_report().unlike_items.expect("reloaded L2 unlike_items");
        assert!((back_ratio - ratio).abs() < 1e-6, "{mode:?}: reloaded ratio {back_ratio} != {ratio}");
        assert!(
            back.diagnostics().iter().any(|n| n.what.contains("out-of-distribution")),
            "{mode:?}: expected cached L2 OOD diagnostic immediately after reload"
        );
    }
    let _ = fs::remove_dir_all(&dir);

    // 2. Tiny-scale L2 (1e-9): in-distribution queries must stay near ~1.0 (not floored at 1e-6).
    let tiny_x: Vec<f32> = x.iter().map(|&v| v * 1e-11).collect();
    let mut tiny = Index::new(
        2,
        Metric::L2,
        Settings { r: 3, l_build: 8, tune: Tune::Off, code_bits: 0, learned_effort: false, ..Settings::default() },
    )
    .unwrap();
    tiny.build_auto_ids(&tiny_x, None).unwrap();
    let tiny_q = vec![150.0e-11f32, 0.0]; // 50e-11 away from nearest item -> 0.5x item_gap
    tiny.search(&tiny_q, 2, Effort::List(8)).unwrap();
    let tiny_ratio = tiny.usage_report().unlike_items.unwrap();
    assert!(tiny_ratio < 1.5, "tiny-scale in-distribution L2 must not false-trigger OOD, got {tiny_ratio:.3}");
}

#[test]
fn tight_degree_reachability_single_delete_ring_and_adapt_queries_stay_connected() {
    // 1. Tight degree (r=2, degree_slack=1.0, l_build=4) must stay 100% reachable (no bogus seen mark).
    let x32 = random_data(32, 2, 4242);
    let mut tight = Index::new(
        2,
        Metric::L2,
        Settings { r: 2, degree_slack: 1.0, l_build: 4, tune: Tune::Off, code_bits: 0, ..Settings::default() },
    )
    .unwrap();
    tight.build_auto_ids(&x32, None).unwrap();
    assert_eq!(tight.stats().unreachable, 0);
    let out = tight.search(&x32[..2], 32, Effort::List(32)).unwrap();
    assert!(out.ids.iter().all(|&id| id >= 0), "full-width search returned missing ids: {:?}", out.ids);

    // 2. Deleting one duplicate from a 500-duplicate ring must not disconnect the rest of the ring.
    let dups = vec![1.0f32; 500 * 4];
    let mut dup_idx = Index::new(
        4,
        Metric::L2,
        Settings { renumber: false, tune: Tune::Off, ..Settings::default() },
    )
    .unwrap();
    dup_idx.build_auto_ids(&dups, None).unwrap();
    assert_eq!(dup_idx.stats().unreachable, 0);
    dup_idx.delete(250).unwrap();
    assert_eq!(dup_idx.stats().unreachable, 0, "single delete must not disconnect duplicate ring");

    // 3. adapt_queries() with question_links=On on all-zero L2 must preserve 0 unreachable.
    let zeros = vec![0.0f32; 64 * 4];
    let mut z_idx = Index::new(
        4,
        Metric::L2,
        Settings { r: 4, l_build: 8, tune: Tune::Off, question_links: Switch::On, learned_effort: false, ..Settings::default() },
    )
    .unwrap();
    z_idx.build_auto_ids(&zeros, Some(&zeros[..32 * 4])).unwrap();
    assert_eq!(z_idx.stats().unreachable, 0);
    z_idx.adapt_queries(&zeros[..32 * 4]).unwrap();
    assert_eq!(z_idx.stats().unreachable, 0, "adapt_queries must preserve reachability");
}

#[test]
fn codec_fidelity_scale_invariance_small_n_guard_budget_and_ip_overflow_start() {
    // 1. Rescaling outlier data by 1e-9 must still trigger exact fallback (scale-relative tolerance).
    let mut x1k = vec![0.0f32; 1_000];
    for (i, v) in x1k.iter_mut().enumerate() {
        *v = (i as f32) * 1e-9;
    }
    x1k[999] = 1e6 * 1e-9; // 1e6x outlier at tiny scale
    let mut tiny_idx = Index::new(1, Metric::L2, Settings { r: 16, l_build: 32, ..Settings::default() }).unwrap();
    tiny_idx.build_auto_ids(&x1k, None).unwrap();
    assert_eq!(tiny_idx.settings().code_bits, 0, "1e-9 rescaled outlier must still fall back to code_bits=0");

    // 2. Small-N (128 distinct rows) with 1e6 outlier must not be fooled by rerank=200 swallowing the pool.
    let mut x128 = vec![0.0f32; 128];
    for (i, v) in x128.iter_mut().enumerate() {
        *v = i as f32;
    }
    x128[127] = 1_000_000.0;
    let mut small_idx = Index::new(1, Metric::L2, Settings { r: 16, l_build: 32, ..Settings::default() }).unwrap();
    small_idx.build_auto_ids(&x128, None).unwrap();
    assert_eq!(small_idx.settings().code_bits, 0, "128-row outlier must fall back to exact walk, not rerank=200");

    // 3. Explicit max_bytes_per_item budget must prevent check_codec_fidelity from exceeding RAM limit.
    let d = 16;
    let mut xb = vec![0.0f32; 500 * d];
    for i in 0..500 {
        for j in 0..d {
            xb[i * d + j] = (i as f32) * 0.1 + (j as f32) * 0.01;
        }
    }
    // Put a 1e7 outlier in EVERY coordinate of row 0 so even question_bits=32 collapses all other 499 items into bin 0.
    xb[..d].fill(1e7);
    let s_budget = Settings { r: 8, l_build: 24, max_bytes_per_item: 80, ..Settings::default() };
    let mut b_idx = Index::new(d, Metric::L2, s_budget).unwrap();
    b_idx.build_auto_ids(&xb, None).unwrap();
    assert_ne!(b_idx.settings().code_bits, 0, "max_bytes_per_item=80 must block 120-byte exact fallback");
    assert!(
        b_idx.diagnostics().iter().any(|n| n.what.contains("failed") && n.what.contains("max_bytes_per_item")),
        "expected honest budget-blocked failure diagnostic, got {:?}",
        b_idx.diagnostics()
    );

    // 4. Metric::Ip with build_space=Same and extreme 1e20 rows must still exclude slot-0 zero row from start.
    let x_ip = vec![0.0f32, 1e20, -1e20];
    let mut ip_idx = Index::new(
        1,
        Metric::Ip,
        Settings {
            r: 2,
            l_build: 4,
            build_space: vindex::BuildSpaceKind::Same,
            tune: Tune::Off,
            code_bits: 0,
            renumber: false,
            ..Settings::default()
        },
    )
    .unwrap();
    ip_idx.build_auto_ids(&x_ip, None).unwrap();
    assert_ne!(ip_idx.stats().start, 0, "extreme 1e20 Ip rows must not leave exact-zero slot 0 as start");

    // 5. Updating all items to zero and calling adapt_queries must clear stale positive item_gap baseline.
    let mut z_up = Index::new(
        1,
        Metric::L2,
        Settings { r: 2, l_build: 4, tune: Tune::Off, code_bits: 0, learned_effort: false, ..Settings::default() },
    )
    .unwrap();
    z_up.build_auto_ids(&[0.0, 1.0, 2.0, 3.0], None).unwrap();
    assert!(z_up.item_gap().is_some());
    for id in 0..4u64 {
        z_up.update(id, &[0.0]).unwrap();
    }
    let rep = z_up.adapt_queries(&[5.0, 6.0]).unwrap();
    assert_eq!(rep.ood_ratio, Some(1.0));
    assert_eq!(z_up.item_gap(), None, "cached 0.0 item_gap after adapt_queries must invalidate old positive baseline");
}

#[test]
fn multi_model_review_regressions_l2_ood_parity_determinism_small_classes_and_splice() {
    // 1. Unit-normalized OOD dataset must produce matching ood_ratio and question_links on both Cos and L2.
    let d = 16;
    let mut x = random_data(500, d, 3101);
    for row in x.chunks_mut(d) {
        row[0] = row[0].abs() + 2.0; // items clustered in +x hemisphere
        let n: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in row.iter_mut() {
            *v /= n;
        }
    }
    let mut q_ood = random_data(200, d, 3102);
    for row in q_ood.chunks_mut(d) {
        row[0] = -row[0].abs() - 2.0; // OOD queries in -x hemisphere
        let n: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in row.iter_mut() {
            *v /= n;
        }
    }
    let mut cos_idx = Index::new(d, Metric::Cos, Settings { r: 12, l_build: 32, tune: Tune::Off, learned_effort: false, ..Settings::default() }).unwrap();
    cos_idx.build_auto_ids(&x, Some(&q_ood)).unwrap();
    let mut l2_idx = Index::new(d, Metric::L2, Settings { r: 12, l_build: 32, tune: Tune::Off, learned_effort: false, ..Settings::default() }).unwrap();
    l2_idx.build_auto_ids(&x, Some(&q_ood)).unwrap();
    let (r_cos, r_l2) = (cos_idx.stats().ood_ratio.unwrap(), l2_idx.stats().ood_ratio.unwrap());
    assert!(
        (r_cos - r_l2).abs() / r_cos.max(1.0) < 0.05,
        "unit-normalized OOD ratio must match across Cos ({r_cos:.3}) and L2 ({r_l2:.3})"
    );
    assert!(cos_idx.stats().question_links && l2_idx.stats().question_links, "both Cos and L2 must enable question_links on OOD unit vectors");

    // 2. Duplicate-heavy (67% exact dups) L2 dataset must still detect OOD queries via distinct-neighbor item_gap.
    let mut xdup = Vec::with_capacity(600 * 4);
    let base = random_data(200, 4, 3201);
    for i in 0..600 {
        let src = (i % 200) * 4;
        xdup.extend_from_slice(&base[src..src + 4]);
    }
    let mut dup_ood = Index::new(4, Metric::L2, Settings { r: 12, l_build: 32, tune: Tune::Off, learned_effort: false, ..Settings::default() }).unwrap();
    dup_ood.build_auto_ids(&xdup, None).unwrap();
    assert!(dup_ood.item_gap().unwrap() > 0.0, "67%-duplicate L2 dataset must still measure positive distinct-neighbor item_gap");
    let far_q = vec![100.0f32; 64 * 4];
    let rep = dup_ood.adapt_queries(&far_q).unwrap();
    assert!(rep.ood_ratio.unwrap() > 10.0 && rep.question_links, "OOD queries on duplicate-heavy L2 must still trigger question_links");

    // 3. Codex 6.3 P1 #1: L2 [1,0,0,0,0] + delete(2) must not disconnect ID 0.
    let mut sp_idx = Index::new(
        1,
        Metric::L2,
        Settings { r: 2, l_build: 4, code_bits: 0, renumber: false, tune: Tune::Off, ..Settings::default() },
    )
    .unwrap();
    sp_idx.build_auto_ids(&[1.0, 0.0, 0.0, 0.0, 0.0], None).unwrap();
    sp_idx.delete(2).unwrap();
    assert_eq!(sp_idx.stats().unreachable, 0);
    let out = sp_idx.search(&[1.0], 4, Effort::List(4)).unwrap();
    assert_eq!(out.ids[0], 0, "unique exact match ID 0 must remain reachable after duplicate delete");

    // 4. Codex 6.3 P1 #3: 256 rows with 17 distinct classes + 1e6 outlier must catch SQ8 collapse.
    let mut x17: Vec<f32> = (0..256).map(|i| (i % 16) as f32).collect();
    x17[255] = 1_000_000.0;
    let mut idx17 = Index::new(1, Metric::L2, Settings::default()).unwrap();
    idx17.build_auto_ids(&x17, None).unwrap();
    assert_eq!(idx17.settings().code_bits, 0, "17-class collapsed dataset must fall back to exact walk");

    // 5. Fable F1 + Codex 6.3 P2 #6: check_codec_fidelity must be deterministic for a fixed seed.
    let mut xdet: Vec<f32> = (0..128).map(|i| i as f32).collect();
    xdet[127] = 11_500.0;
    let mut first_cb = None;
    for _ in 0..8 {
        let mut di = Index::new(1, Metric::L2, Settings { seed: 7, ..Settings::default() }).unwrap();
        di.build_auto_ids(&xdet, None).unwrap();
        match first_cb {
            None => first_cb = Some(di.settings().code_bits),
            Some(cb) => assert_eq!(di.settings().code_bits, cb, "seeded codec selection must be deterministic"),
        }
    }

    // 6. Codex 6.3 P2 #7 & #8: singleton build + add must not poison item_gap; extreme L2 OOD ratio stays finite.
    let mut s1 = Index::new(1, Metric::L2, Settings { r: 2, l_build: 4, tune: Tune::Off, code_bits: 0, learned_effort: false, ..Settings::default() }).unwrap();
    s1.build_auto_ids(&[1.0], Some(&[1.0])).unwrap();
    s1.add(1, &[2.0]).unwrap();
    assert!((s1.item_gap().unwrap() - 1.0).abs() < 1e-4, "singleton build must not poison item_gap after add");

    let mut ex = Index::new(1, Metric::L2, Settings { r: 2, l_build: 4, tune: Tune::Off, code_bits: 0, learned_effort: false, ..Settings::default() }).unwrap();
    ex.build_auto_ids(&[0.0, 1e-20], None).unwrap();
    let ex_rep = ex.adapt_queries(&[1e20]).unwrap();
    assert!(ex_rep.ood_ratio.unwrap().is_finite() && ex_rep.ood_ratio.unwrap() > 1e10);

    // 7. Codex 6.2 P1: crafted out-of-range l2_gap bucket in usage.json must be rejected cleanly on load.
    let dir = tmp_dir("bad-l2-gap-bucket");
    ex.save(&dir).unwrap();
    let snap = dir.join(fs::read_to_string(dir.join("CURRENT")).unwrap().trim());
    let up = snap.join("usage.json");
    let mut j: serde_json::Value = serde_json::from_slice(&fs::read(&up).unwrap()).unwrap();
    j["l2_gap"] = serde_json::json!({ "32767": 5 });
    fs::write(&up, serde_json::to_vec(&j).unwrap()).unwrap();
    assert!(Index::load(&dir, Numbers::Ram).is_err(), "out-of-range l2_gap bucket 32767 must be rejected");
    let _ = fs::remove_dir_all(&dir);

    // 8. Sign-off regressions: subnormal L2 save/load roundtrip (-1192 bucket), f64 item_gap on 1e20 & 1e-25,
    //    duplicate delete [1,1,0,2,1] delete(1), cached 0.0 invalidation on add, and deterministic dup-ring build.
    let mut sub = Index::new(1, Metric::L2, Settings { r: 2, l_build: 4, tune: Tune::Off, code_bits: 0, learned_effort: false, ..Settings::default() }).unwrap();
    sub.build_auto_ids(&[0.0, 1.0, 2.0, 3.0], None).unwrap();
    sub.search(&[f32::from_bits(1)], 1, Effort::List(4)).unwrap();
    let dir_sub = tmp_dir("subnormal-l2-gap");
    sub.save(&dir_sub).unwrap();
    assert!(Index::load(&dir_sub, Numbers::Ram).is_ok(), "subnormal f32::from_bits(1) squared L2 gap must save and reload cleanly");
    let _ = fs::remove_dir_all(&dir_sub);

    // Extreme 1e20 and 1e-25 live L2 unlike_items stay accurate in f64 (no false OOD on 1e20, no None on 1e-25).
    let mut big = Index::new(1, Metric::L2, Settings { r: 2, l_build: 4, tune: Tune::Off, code_bits: 0, learned_effort: false, ..Settings::default() }).unwrap();
    big.build_auto_ids(&[0.0, 1e20, 2e20, 3e20], None).unwrap();
    big.search(&[1.5e20], 1, Effort::List(4)).unwrap();
    let big_u = big.usage_report().unlike_items.expect("1e20 L2 unlike_items");
    assert!(big_u < 1.0, "in-distribution 1e20 L2 query must not false-trigger OOD, got {big_u:.3}");

    let mut small = Index::new(1, Metric::L2, Settings { r: 2, l_build: 4, tune: Tune::Off, code_bits: 0, learned_effort: false, ..Settings::default() }).unwrap();
    small.build_auto_ids(&[0.0, 1e-25, 2e-25, 3e-25], None).unwrap();
    small.search(&[1.5e-25], 1, Effort::List(4)).unwrap();
    let small_u = small.usage_report().unlike_items.expect("1e-25 L2 unlike_items must not vanish to None");
    assert!(small_u < 1.0, "in-distribution 1e-25 L2 query must stay < 1.0, got {small_u:.3}");

    // Codex 6.3 P1: [1,1,0,2,1] r=2 l_build=4 delete(1) must keep ID 2 reachable.
    let mut dd = Index::new(1, Metric::L2, Settings { r: 2, l_build: 4, code_bits: 0, renumber: false, tune: Tune::Off, ..Settings::default() }).unwrap();
    dd.build_auto_ids(&[1.0, 1.0, 0.0, 2.0, 1.0], None).unwrap();
    dd.delete(1).unwrap();
    assert_eq!(dd.stats().unreachable, 0, "duplicate delete on [1,1,0,2,1] must preserve 0 unreachable");

    // Codex 6.3 P2: cached 0.0 all-duplicate baseline must invalidate immediately on adding a distinct item.
    let mut zadd = Index::new(1, Metric::L2, Settings { r: 2, l_build: 4, code_bits: 0, tune: Tune::Off, learned_effort: false, ..Settings::default() }).unwrap();
    zadd.build_auto_ids(&[0.0, 0.0], None).unwrap();
    assert_eq!(zadd.item_gap(), None);
    zadd.add(2, &[1.0]).unwrap();
    assert!((zadd.item_gap().unwrap() - 1.0).abs() < 1e-4, "adding distinct item must invalidate cached 0.0 baseline");
}

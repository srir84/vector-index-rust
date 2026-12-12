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

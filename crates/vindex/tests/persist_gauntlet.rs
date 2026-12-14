//! 14-file persistence corruption gauntlet, `LoadOptions` memory budget enforcement,
//! atomic snapshot isolation, and multi-threaded concurrency stress tests.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use vindex::__internal::active_snapshot_dir;
use vindex::{Effort, Index, LoadOptions, Metric, Numbers, Settings, Switch, Tune};

fn tmp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("vindex-gauntlet-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn rand_f32s(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let z = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

fn build_rich_index(d: usize) -> (Index, Vec<f32>) {
    let n = 160;
    let x = rand_f32s(n * d, 42);
    let tq = rand_f32s(80 * d, 43);
    let s = Settings {
        r: 8,
        l_build: 20,
        code_bits: 8,
        question_bits: 16,
        question_links: Switch::On,
        popular_links: Switch::On,
        effort_questions: 60,
        audit_budget: 1e12,
        relearn_every: 0,
        tune: Tune::Off,
        ..Settings::default()
    };
    let mut idx = Index::new(d, Metric::Cos, s).unwrap();
    idx.build_auto_ids(&x, Some(&tq)).unwrap();
    idx.delete(3).unwrap();
    let _ = idx.search(&tq[..12 * d], 5, Effort::Target(0.95)).unwrap();
    let _ = idx.audit();
    (idx, tq)
}

#[test]
fn persistence_corruption_gauntlet_never_panics_or_ooms() {
    let d = 8;
    let (idx, tq) = build_rich_index(d);
    let base = tmp_dir("base");
    idx.save(&base).unwrap();
    let snap = active_snapshot_dir(&base);

    // 1. LoadOptions memory budget enforcement.
    assert!(
        Index::load_with_options(&base, Numbers::Ram, LoadOptions { max_memory_bytes: Some(128) }).is_err(),
        "tiny max_memory_bytes must reject load before allocating"
    );
    assert!(
        Index::load_with_options(&base, Numbers::Ram, LoadOptions { max_memory_bytes: Some(64 << 20) }).is_ok(),
        "generous max_memory_bytes must succeed"
    );

    // 2. CURRENT path-traversal & symlink attacks must fail cleanly (never fall back to flat files).
    // Place a valid sibling index outside `work` so `../<sibling>` proves pointer validation fired (not NotFound).
    let work = tmp_dir("current-attacks");
    let sibling_outside = tmp_dir("valid-outside");
    idx.save(&sibling_outside).unwrap();
    let sibling_rel = format!("../{}", sibling_outside.file_name().unwrap().to_str().unwrap());
    for bad in [sibling_rel.as_str(), "../outside", "snap-abc/../../etc", "meta.bin", "snap-BADUPPER", "snap-", "\0bad"] {
        let _ = fs::remove_dir_all(&work);
        idx.save(&work).unwrap();
        fs::write(work.join("CURRENT"), bad).unwrap();
        assert!(Index::load(&work, Numbers::Ram).is_err(), "CURRENT={bad:?} must be rejected");
    }
    let _ = fs::remove_dir_all(&sibling_outside);
    #[cfg(unix)]
    {
        let _ = fs::remove_dir_all(&work);
        idx.save(&work).unwrap();
        let real = active_snapshot_dir(&work);
        let moved = work.join("real-moved");
        fs::rename(&real, &moved).unwrap();
        std::os::unix::fs::symlink(&moved, &real).unwrap();
        assert!(Index::load(&work, Numbers::Ram).is_err(), "symlinked snap dir must be rejected");

        // Named pipe (FIFO) in place of meta.bin must fail immediately via O_NONBLOCK without hanging.
        let _ = fs::remove_dir_all(&work);
        idx.save(&work).unwrap();
        let fifo_meta = active_snapshot_dir(&work).join("meta.bin");
        fs::remove_file(&fifo_meta).unwrap();
        let mk = std::process::Command::new("mkfifo").arg(&fifo_meta).status().unwrap();
        assert!(mk.success(), "mkfifo failed");
        let t0 = std::time::Instant::now();
        assert!(Index::load(&work, Numbers::Ram).is_err(), "FIFO meta.bin must be rejected cleanly");
        assert!(t0.elapsed() < std::time::Duration::from_secs(2), "FIFO load must not block");

        // Strictly read-only directory (0555 dirs + 0444 files) must load cleanly with zero mutations.
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::remove_dir_all(&work);
        idx.save(&work).unwrap();
        let ro_snap = active_snapshot_dir(&work);
        for entry in fs::read_dir(&ro_snap).unwrap() {
            let p = entry.unwrap().path();
            if p.is_file() {
                fs::set_permissions(&p, fs::Permissions::from_mode(0o444)).unwrap();
            }
        }
        fs::set_permissions(work.join("CURRENT"), fs::Permissions::from_mode(0o444)).unwrap();
        fs::set_permissions(&ro_snap, fs::Permissions::from_mode(0o555)).unwrap();
        fs::set_permissions(&work, fs::Permissions::from_mode(0o555)).unwrap();
        let ro_res = Index::load(&work, Numbers::Ram);
        fs::set_permissions(&work, fs::Permissions::from_mode(0o755)).unwrap();
        fs::set_permissions(&ro_snap, fs::Permissions::from_mode(0o755)).unwrap();
        for entry in fs::read_dir(&ro_snap).unwrap() {
            let p = entry.unwrap().path();
            if p.is_file() {
                fs::set_permissions(&p, fs::Permissions::from_mode(0o644)).unwrap();
            }
        }
        fs::set_permissions(work.join("CURRENT"), fs::Permissions::from_mode(0o644)).unwrap();
        let ro_loaded = ro_res.expect("read-only 0555/0444 folder must load cleanly");
        assert_eq!(ro_loaded.stats(), idx.stats());

        // Sparse payload (>= 16 MiB logical length with ~0 allocated blocks) must be rejected cleanly.
        let _ = fs::remove_dir_all(&work);
        idx.save(&work).unwrap();
        let sp_snap = active_snapshot_dir(&work);
        let sp_file = fs::OpenOptions::new().write(true).truncate(true).open(sp_snap.join("numbers.f32")).unwrap();
        sp_file.set_len(16 << 20).unwrap();
        drop(sp_file);
        assert!(Index::load(&work, Numbers::Ram).is_err(), "sparse numbers.f32 must be rejected");
    }

    // 3. Invalid semantic usage.json payloads must be rejected cleanly.
    let _ = fs::remove_dir_all(&work);
    idx.save(&work).unwrap();
    let wsnap = active_snapshot_dir(&work);
    let orig_usage = fs::read_to_string(wsnap.join("usage.json")).unwrap();
    for bad_usage in [
        orig_usage.replace("\"fixed\": 0", "\"fixed\": 999999"),
        orig_usage.replace("\"target 0.95 (k=5)\"", "\"target 2.5 (k=5)\""),
        orig_usage.replace("\"k\": 5", "\"k\": 0"),
        orig_usage.replace("\"correct\": 5", "\"correct\": 999"),
    ] {
        if bad_usage == orig_usage {
            continue;
        }
        fs::write(wsnap.join("usage.json"), &bad_usage).unwrap();
        assert!(Index::load(&work, Numbers::Ram).is_err(), "damaged usage.json must fail load");
    }

    // 4. Narrowing-cast overflow values in meta.bin (`code_bits = 0x108`, `start = 1 << 32`).
    let _ = fs::remove_dir_all(&work);
    idx.save(&work).unwrap();
    let wsnap = active_snapshot_dir(&work);
    let orig_meta = fs::read(wsnap.join("meta.bin")).unwrap();
    // code_bits offset: MAGIC(8)+ver(4)+endian(4)+dim(8)+metric(4)+r(8)+l_build(8)+alpha(4)+deg_slack(4)+bspace(4)+seed(8)+mbf(4) = 68
    let mut bad_cb = orig_meta.clone();
    bad_cb[68..72].copy_from_slice(&0x108u32.to_le_bytes());
    fs::write(wsnap.join("meta.bin"), &bad_cb).unwrap();
    assert!(Index::load(&work, Numbers::Ram).is_err(), "code_bits=0x108 must not truncate to 8");

    // 5. Mutate every file in the snapshot (truncation + seeded byte flips); any accepted load must run cleanly without panicking.
    let files: Vec<String> = fs::read_dir(&snap)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    let mut seed = 9001u64;
    let mut next_u64 = || {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (seed ^ (seed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^ (z >> 31)
    };
    let budget = LoadOptions { max_memory_bytes: Some(32 << 20) };
    for fname in &files {
        let orig = fs::read(snap.join(fname)).unwrap();
        let mut variants: Vec<Vec<u8>> = vec![Vec::new()];
        if orig.len() > 1 {
            variants.push(orig[..orig.len() / 2].to_vec());
            variants.push(orig[..orig.len() - 1].to_vec());
        }
        for _ in 0..4 {
            if !orig.is_empty() {
                let mut m = orig.clone();
                let pos = (next_u64() as usize) % m.len();
                m[pos] ^= 0xFF;
                variants.push(m);
            }
        }
        for mut_bytes in variants {
            let _ = fs::remove_dir_all(&work);
            idx.save(&work).unwrap();
            let ws = active_snapshot_dir(&work);
            fs::write(ws.join(fname), &mut_bytes).unwrap();
            if let Ok(loaded) = Index::load_with_options(&work, Numbers::Ram, budget) {
                let _ = loaded.search(&tq[..d], 5, Effort::List(12));
                let _ = loaded.usage_report();
                let _ = loaded.spot_report();
                let _ = loaded.diagnostics();
                let _ = loaded.audit();
            }
        }
    }
    let _ = fs::remove_dir_all(&base);
    let _ = fs::remove_dir_all(&work);
}

#[test]
fn effort_k_bin_rejects_corruption_bounds_and_symlinks() {
    let d = 8;
    let (idx, _) = build_rich_index(d);
    let dir = tmp_dir("effort_k_corrupt");
    idx.save(&dir).unwrap();
    let snap = active_snapshot_dir(&dir);
    let ek_path = snap.join("effort_k.bin");
    assert!(ek_path.exists(), "expected effort_k.bin for calibrated index");
    let orig = fs::read(&ek_path).unwrap();

    // 1. Bad magic rejected
    let mut bad_magic = orig.clone();
    bad_magic[0] ^= 0xFF;
    fs::write(&ek_path, &bad_magic).unwrap();
    assert!(Index::load(&dir, Numbers::Ram).is_err());

    // 2. Trailing bytes rejected
    let mut trailing = orig.clone();
    trailing.push(0);
    fs::write(&ek_path, &trailing).unwrap();
    assert!(Index::load(&dir, Numbers::Ram).is_err());

    // 3. Oversized (> 64 KiB) rejected
    fs::write(&ek_path, vec![0u8; 70 * 1024]).unwrap();
    assert!(Index::load(&dir, Numbers::Ram).is_err());

    // 4. Tiny max_memory_bytes rejects effort_k.bin before allocating
    fs::write(&ek_path, &orig).unwrap();
    assert!(Index::load_with_options(&dir, Numbers::Ram, LoadOptions { max_memory_bytes: Some(16) }).is_err());

    // 5. Removing effort_k.bin falls back cleanly to legacy v2 k=10 scaling
    fs::remove_file(&ek_path).unwrap();
    let legacy = Index::load(&dir, Numbers::Ram).unwrap();
    assert!(legacy.effort_table_for_k(0.95, 100).is_ok());

    // 6. Symlinked effort_k.bin rejected on unix
    #[cfg(unix)]
    {
        let target = dir.join("decoy.bin");
        fs::write(&target, &orig).unwrap();
        std::os::unix::fs::symlink(&target, &ek_path).unwrap();
        assert!(Index::load(&dir, Numbers::Ram).is_err());
    }

    // 7. effort_k.bin present on an index without an effort table is rejected
    let dir_no_eff = tmp_dir("effort_k_orphan");
    let mut idx_plain = Index::new(d, Metric::Cos, Settings { learned_effort: false, tune: Tune::Off, ..Settings::default() }).unwrap();
    let x: Vec<f32> = (0..64 * d).map(|i| ((i * 17) % 101) as f32 * 0.01).collect();
    idx_plain.build_auto_ids(&x, None).unwrap();
    idx_plain.save(&dir_no_eff).unwrap();
    let snap_plain = active_snapshot_dir(&dir_no_eff);
    fs::write(snap_plain.join("effort_k.bin"), &orig).unwrap();
    assert!(Index::load(&dir_no_eff, Numbers::Ram).is_err());

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&dir_no_eff);
}

#[test]
fn concurrent_search_audit_relearn_save_and_ssd_reader_isolation() {
    let d = 8;
    let (idx, tq) = build_rich_index(d);
    let dir = tmp_dir("concurrent");
    idx.save(&dir).unwrap();

    // Open an SSD reader on snapshot #1, then overwrite `dir` with snapshot #2; the SSD reader must stay valid.
    let ssd_old = Index::load(&dir, Numbers::Ssd).unwrap();
    let expected_old = ssd_old.search(&tq[..5 * d], 5, Effort::List(20)).unwrap();

    let shared = Arc::new(idx);
    let q_arc = Arc::new(tq);
    let dir_arc = Arc::new(dir.clone());
    std::thread::scope(|s| {
        for tid in 0..4 {
            let idx = shared.clone();
            let q = q_arc.clone();
            s.spawn(move || {
                for r in 0..25 {
                    let row = &q[((tid + r) % 40) * d..((tid + r) % 40 + 1) * d];
                    let out = idx.search(row, 5, Effort::Target(0.95)).unwrap();
                    assert_eq!(out.ids.len(), 5);
                }
            });
        }
        let idx_a = shared.clone();
        s.spawn(move || {
            for _ in 0..10 {
                let _ = idx_a.audit();
                let _ = idx_a.diagnostics();
            }
        });
        let idx_s = shared.clone();
        let d_s = dir_arc.clone();
        s.spawn(move || {
            for _ in 0..5 {
                let _ = idx_s.save(&d_s);
            }
        });
    });

    // Original SSD reader still returns identical results after multiple saves pruned old snap directories!
    let after_old = ssd_old.search(&q_arc[..5 * d], 5, Effort::List(20)).unwrap();
    assert_eq!(after_old.ids, expected_old.ids);
    assert_eq!(after_old.dists.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
               expected_old.dists.iter().map(|v| v.to_bits()).collect::<Vec<_>>());

    // Fresh load from `dir` succeeds cleanly with full Stats parity (not just `.items`).
    let reloaded = Index::load(&dir, Numbers::Ram).unwrap();
    assert_eq!(reloaded.len(), shared.len());
    assert_eq!(reloaded.stats(), shared.stats());
    let _ = fs::remove_dir_all(&dir);
}

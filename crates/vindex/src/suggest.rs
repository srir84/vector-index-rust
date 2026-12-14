//! Diagnostics and rebuild suggestions derived from observed search usage and spot checks.
//! Each says why. A change of settings is measured on a trial built from the current items and the spot-checked
//! questions, timed against the index as it is now, never guessed.

use crate::audit::RELEARN_MIN;
use crate::index::{Index, Settings, Switch};
use crate::rng::Rng;
use crate::tune::{self, Tuning};

/// A rebuild is suggested only when its trial is at least this much faster than the index as it is.
pub const WORTH_IT: f64 = 1.15;
/// Slots holding deleted items get a note from this share of the used slots.
pub const EMPTY_SHARE: f64 = 0.2;
/// A suggestion's trial takes the whole index up to this many items.
pub const SUGGEST_TRIAL_MAX: usize = 100_000;

/// One suggestion.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Suggestion {
    /// "rebuild" (measured on a trial) or "note".
    pub kind: &'static str,
    /// What to do, and the evidence, in plain words.
    pub what: String,
    pub why: String,
    /// Settings for the rebuild, as name and value.
    pub settings: Vec<(String, String)>,
    /// Whether the rebuild should take the spot-checked questions (`Index::checked_questions`) as its sample
    /// questions: true when they change whether question links turn on.
    pub use_checked_questions: bool,
    /// Searches per second at the tuning target in the trial: the index as it is, and after the rebuild.
    pub now: Option<f64>,
    pub after: Option<f64>,
}

fn note(what: String, why: String) -> Suggestion {
    Suggestion { kind: "note", what, why, settings: Vec::new(), use_checked_questions: false, now: None, after: None }
}

impl Index {
    /// Lightweight health diagnostics (tombstone bloat, live OOD shift without query links, below-target recall).
    /// Reads only cached/in-memory telemetry (never scans full vectors or builds trial indexes).
    pub fn diagnostics(&self) -> Vec<Suggestion> {
        let mut out = Vec::new();
        let (used, alive) = (self.n_used, self.slot_of.len());
        let links_on = self.train_q.is_some();

        // slots holding deleted items (exclude the single dead sentinel slot kept on a compacted-empty index)
        let empty = if alive == 0 { used.saturating_sub(1) } else { used.saturating_sub(alive) };
        if used > 0 && empty as f64 >= EMPTY_SHARE * used as f64 {
            let per = self.memory().total as f64 / used as f64;
            out.push(note(
                "Call compact() (or rebuild) to free memory.".into(),
                format!("{empty} of {used} slots ({:.0}%) hold deleted items: about {:.0} MB that adds will only partly reuse.",
                        100.0 * empty as f64 / used as f64, empty as f64 * per / 1e6),
            ));
        }

        // real questions unlike the items while question links are off (uses cached baseline only; never scans)
        let use_report = self.usage_report_with_gap(self.cached_item_gap_f64());
        if let Some(u) = use_report.unlike_items {
            if !links_on && self.s.question_links != Switch::Off && u > self.s.ood_ratio as f64 {
                out.push(note(
                    "Live queries look out-of-distribution relative to items, and query links are off.".into(),
                    format!("In use, a query's best answer is {u:.1}x as far as items are from each other \
                             (query links turn on above {:.1}); the build's sample queries gave {}. Call \
                             adapt_queries() with logged queries (or checked_questions()) to enable them.",
                            self.s.ood_ratio, self.ood_ratio.map_or("no reading".into(), |r| format!("{r:.1}"))),
                ));
            }
        }

        // stale learned effort table after heavy churn
        if let Some(calib) = self.calibrated() {
            if alive > 0 {
                let stale_changes = self.generation.saturating_sub(calib.generation);
                let threshold = (alive / 10).max(100) as u64;
                if stale_changes >= threshold {
                    out.push(note(
                        "Learned effort table may be stale after index mutations.".into(),
                        format!("{stale_changes} mutations occurred since effort calibration (live items: {alive}). \
                                 Run audit() or adapt_queries()/learn_effort() to recalibrate."),
                    ));
                }
            }
        }

        // lazy flipped build-space cache retained after mutations (visible in memory().other)
        if let Some(f) = &self.flipped {
            let mb = (f.len() * 4) as f64 / (1024.0 * 1024.0);
            out.push(note(
                "Flipped build-space vectors are cached in memory for mutations.".into(),
                format!("Holding {mb:.1} MiB of transformed build vectors (included in memory().other) so \
                         incremental add/delete/update stay fast; save() and reload to release them."),
            ));
        }

        // cached build-time structural & quantization health (zero graph or vector scans)
        if let Some(h) = &self.build_health {
            if h.generation == self.generation && h.live_items > 0 && h.unreachable.saturating_mul(100) > h.live_items {
                out.push(note(
                    "Some indexed items are unreachable from the graph entry point.".into(),
                    format!(
                        "{} of {} items ({:.1}%) had no directed path from start after the last build or repair.",
                        h.unreachable,
                        h.live_items,
                        100.0 * h.unreachable as f64 / h.live_items as f64,
                    ),
                ));
            }
            if let Some(action) = h.codec_fallback {
                if h.codec_repaired {
                    out.push(note(
                        format!("Day-0 quantization self-check switched walk scorer to {action}."),
                        format!(
                            "Initial coded shortlist measured {:.1}% recall ({:.1}% zero-hit) across {} distinct probes; \
                             switched automatically to preserve accuracy.",
                            100.0 * h.initial_codec_recall,
                            100.0 * h.initial_codec_zero_hits,
                            h.codec_probes,
                        ),
                    ));
                } else {
                    out.push(note(
                        format!("Day-0 quantization self-check failed ({action})."),
                        format!(
                            "Initial coded shortlist measured {:.1}% recall ({:.1}% zero-hit) across {} distinct probes, \
                             and could not be fully repaired within max_bytes_per_item; raise max_bytes_per_item or set code_bits=0.",
                            100.0 * h.initial_codec_recall,
                            100.0 * h.initial_codec_zero_hits,
                            h.codec_probes,
                        ),
                    ));
                }
            }
        }

        // accuracy below a target (or low measured fixed-list recall on Day 0)
        let spot = self.spot_report();
        let checked_len = self.monitor().spot.window.len();
        for e in &spot.estimates {
            if let Some(t) = crate::audit::parse_target_label(&e.label) {
                if let Some(m) = e.margin {
                    if t - e.accuracy > m {
                        let extra = if checked_len < RELEARN_MIN {
                            format!("relearning requires at least {RELEARN_MIN}")
                        } else if self.s.relearn_every == 0 {
                            "automatic relearning is disabled".to_string()
                        } else {
                            "accuracy remains below target after monitoring".to_string()
                        };
                        out.push(note(
                            format!("Accuracy is below its {:.0}% target ({}).", 100.0 * t, e.label),
                            format!(
                                "Spot checks found {:.1}% ± {:.1}% ({} checked queries; {extra}).",
                                100.0 * e.accuracy,
                                100.0 * m,
                                e.questions,
                            ),
                        ));
                    }
                }
            } else if e.label.starts_with("list ") && e.questions >= 20 {
                let upper = e.accuracy + e.margin.unwrap_or(0.0);
                if upper < 0.85 {
                    out.push(note(
                        format!("Measured recall is low on fixed-effort search ({}).", e.label),
                        format!(
                            "Spot checks found {:.1}%{} over {} audited queries; increase list_size, \
                             call adapt_queries(), or check code_bits=0 if vectors have extreme outliers.",
                            100.0 * e.accuracy,
                            e.margin.map_or(String::new(), |m| format!(" ± {:.1}%", 100.0 * m)),
                            e.questions,
                        ),
                    ));
                }
            }
        }
        out
    }

    /// Offline rebuild advisor: runs [`Index::diagnostics`] plus an expensive multi-trial settings search
    /// (up to 100,000 items, several trial builds). Intended for offline inspection, not hot serving paths.
    pub fn suggest(&self) -> (Vec<Suggestion>, Option<Tuning>) {
        let mut out = self.diagnostics();
        let (used, links_on) = (self.n_used, self.train_q.is_some());
        let checked = self.checked_questions();

        // a settings trial on the current items and the spot-checked questions
        let alive_slots: Vec<u32> = (0..used as u32).filter(|&u| self.graph.is_alive(u as usize)).collect();
        if checked.len() < tune::MIN_QUESTIONS || alive_slots.len() < tune::MIN_ITEMS {
            out.push(note(
                "No settings trial yet.".into(),
                format!("It needs {} spot-checked questions and {} items; there are {} and {}.",
                        tune::MIN_QUESTIONS, tune::MIN_ITEMS, checked.len(), alive_slots.len()),
            ));
            return (out, None);
        }
        let qs: Vec<f32> = checked.iter().flat_map(|c| c.q.iter().copied()).collect();
        // the whole index, up to 100,000 items: a fifth of it understates what better links gain at full size
        // (GloVe at 16 links: 1.8x in a fifth-size trial, 2.9x for real)
        let m = alive_slots.len().min(SUGGEST_TRIAL_MAX);
        let mut pick = Rng::new(self.s.seed ^ 0x7375_6767).sample(alive_slots.len(), m);
        pick.sort_unstable();
        let xs: Vec<f32> = pick.iter().flat_map(|&j| self.store.row(alive_slots[j] as usize).iter().copied()).collect();
        // the index as it is: its settings, with question links as they are now
        let now = Settings { question_links: if links_on { Switch::On } else { Switch::Off }, ..self.s.clone() };
        // the choices: question links decided by the spot-checked questions, unless switched off
        let base = Settings { question_links: if self.s.question_links == Switch::Off { Switch::Off } else { Switch::Auto }, ..self.s.clone() };
        // The baseline is the index itself only when the trial holds all of its items AND full numbers are in RAM
        // (comparing an SSD-mapped index against RAM-built trials would always fabricate a false rebuild speedup).
        let first = if m == alive_slots.len() && !self.store.is_mapped() {
            tune::First::Index(self)
        } else {
            tune::First::Settings(&now)
        };
        // Time trials on the trailing quarter (capped at 1,000) of checked queries, matching build-time tuning.
        let t = tune::search(
            &base,
            first,
            self.metric,
            self.dim,
            &xs,
            &qs,
            (checked.len() / 4).min(1000),
            &Default::default(),
            None,
            None,
        );
        if let (Some(c), Some(v0)) = (t.chosen, t.trials.first().and_then(|f| f.searches_per_s)) {
            let best = &t.trials[c];
            let v1 = best.searches_per_s.unwrap_or(0.0);
            if c != 0 && v0.is_finite() && v0 > 0.0 && v1.is_finite() && v1 >= WORTH_IT * v0 {
                let mut settings = Vec::new();
                let mut changes = Vec::new();
                if best.r != self.s.r {
                    settings.push(("r".to_string(), best.r.to_string()));
                    changes.push(format!("{} links per item (now {})", best.r, self.s.r));
                }
                if best.alpha != self.s.alpha {
                    settings.push(("alpha".to_string(), format!("{:?}", best.alpha)));
                    changes.push(format!("slack {:.1} (now {:.1})", best.alpha, self.s.alpha));
                }
                if best.code_bits != self.s.code_bits {
                    settings.push(("code_bits".to_string(), best.code_bits.to_string()));
                    changes.push(format!("{}-bit copies (now {}-bit)", best.code_bits, self.s.code_bits));
                }
                let links_change = best.question_links != links_on;
                if links_change {
                    changes.push(if best.question_links {
                        "the spot-checked questions as sample questions, which turn question links on".to_string()
                    } else {
                        "the spot-checked questions as sample questions, which leave question links off".to_string()
                    });
                }
                if changes.is_empty() {
                    return (out, Some(t));
                }
                settings.push(("tune".to_string(), "off".to_string()));
                out.push(Suggestion {
                    kind: "rebuild",
                    what: format!("Rebuild with {}: about {:.1}x faster at {:.0}% accuracy.", changes.join(" and "), v1 / v0, 100.0 * t.target),
                    why: format!("A trial on {m} of the items with {} spot-checked questions: {v0:.0} searches/s as the \
                                  index is now, {v1:.0} with the change, one core. Memory {:.0} bytes per item (now {:.0}).",
                                 checked.len(), best.bytes_per_item, t.trials[0].bytes_per_item),
                    settings,
                    use_checked_questions: links_change,
                    now: Some(v0),
                    after: Some(v1),
                });
            }
        }
        (out, Some(t))
    }
}

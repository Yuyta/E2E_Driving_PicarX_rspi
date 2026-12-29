//! `picar-x-rust model ...`: Pi の走行モデルの版の管理（走行サーバーとは別に実行する）。
//!
//! ```text
//! picar-x-rust model list                    版の一覧（* が使用中）
//! picar-x-rust model install <dir> [--activate]  PC から送ったフォルダを確かめて版として加える
//! picar-x-rust model activate <版>           版を使用中にする
//! picar-x-rust model rollback                1つ前に使っていた版へ戻す
//! picar-x-rust model verify                  使用中の版のハッシュと中身を確かめる
//! picar-x-rust model bench                   使用中の版の推論の速さを測る（車は動かない）
//! ```
//!
//! モデルのフォルダは `PICARX_MODELS_DIR`（既定は `~/picarx/models`）。切り替えは次の自律走行の
//! 開始から使われる。

use crate::autopilot::Intent;
use crate::autopilot::model::{Steering, TractModel, verify};
use crate::autopilot::models_dir_from_env;
use crate::autopilot::store::ModelStore;
use std::path::Path;
use std::time::Instant;

const USAGE: &str = "使い方: picar-x-rust model <list | install <dir> [--activate] | activate <version> | rollback | verify | bench>";

/// `bench` で推論する回数
const BENCH_RUNS: usize = 200;

pub fn run(args: &[String]) -> i32 {
    let store = ModelStore::new(models_dir_from_env());
    let result = match args.first().map(String::as_str) {
        Some("list") => {
            let versions = store.list();
            if versions.is_empty() {
                println!("版がありません（{}）", store.root().display());
            }
            for v in versions {
                println!("{} {}", if v.current { "*" } else { " " }, v.version);
            }
            Ok(())
        }
        Some("install") => match args.get(1) {
            Some(dir) => store.install(Path::new(dir)).and_then(|version| {
                println!("✓ 版 {version} を加えました");
                if args.iter().any(|a| a == "--activate") {
                    store.activate(&version)?;
                    println!("✓ 版 {version} を使用中にしました（次の自律走行から使います）");
                }
                Ok(())
            }),
            None => Err(USAGE.to_string()),
        },
        Some("activate") => match args.get(1) {
            Some(version) => store.activate(version).map(|()| {
                println!("✓ 版 {version} を使用中にしました（次の自律走行から使います）");
            }),
            None => Err(USAGE.to_string()),
        },
        Some("rollback") => store.rollback().map(|version| {
            println!("✓ 版 {version} へ戻しました（次の自律走行から使います）");
        }),
        Some("verify") => match store.current() {
            Some((version, dir)) => verify(&dir).map(|m| {
                println!(
                    "✓ 版 {version} は正しい中身です（入力 {}x{}、塞がっているかの出力: {}）",
                    m.input.width,
                    m.input.height,
                    if m.blocked_trained {
                        "使う"
                    } else {
                        "使わない"
                    }
                );
            }),
            None => Err("使用中の版がありません".to_string()),
        },
        Some("bench") => match store.current() {
            Some((version, dir)) => bench(&dir).map(|b| {
                println!(
                    "版 {version}: 読み込み {:.0}ms、推論 中央値 {:.2}ms、90% {:.2}ms（{BENCH_RUNS}回）",
                    b.load_ms, b.median_ms, b.p90_ms
                );
                // 推論のライブラリを替えた時に、同じ答えになるかを比べる
                for (intent, steering) in b.answers {
                    println!("  決まった入力への答え {}: {steering:.5}", intent.as_str());
                }
            }),
            None => Err("使用中の版がありません".to_string()),
        },
        _ => Err(USAGE.to_string()),
    };
    match result {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("✗ {error}");
            1
        }
    }
}

struct Bench {
    load_ms: f64,
    median_ms: f64,
    p90_ms: f64,
    answers: Vec<(Intent, f64)>,
}

/// 決まった模様の入力で推論をくり返し、1回の時間を測る
fn bench(dir: &Path) -> Result<Bench, String> {
    let started = Instant::now();
    let mut model = TractModel::load(dir)?;
    let load_ms = millis(started);
    let input = &model.manifest().input;
    let pattern: Vec<f32> = (0..3 * input.width * input.height)
        .map(|i| ((i * 7919) % 1000) as f32 / 250.0 - 2.0)
        .collect();
    let mut answers = Vec::new();
    for intent in Intent::ALL {
        answers.push((intent, model.infer(&pattern, intent)?.steering));
    }
    let mut times = Vec::with_capacity(BENCH_RUNS);
    for i in 0..BENCH_RUNS {
        let started = Instant::now();
        model.infer(&pattern, Intent::ALL[i % Intent::ALL.len()])?;
        times.push(millis(started));
    }
    times.sort_by(f64::total_cmp);
    Ok(Bench {
        load_ms,
        median_ms: times[BENCH_RUNS / 2],
        p90_ms: times[BENCH_RUNS * 9 / 10],
        answers,
    })
}

fn millis(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autopilot::model::tests::v006_bundle;

    #[test]
    fn bench_times_the_model_and_gives_an_answer_for_each_intent() {
        let tmp = tempfile::tempdir().unwrap();
        let result = bench(&v006_bundle(tmp.path())).unwrap();
        assert!(result.median_ms > 0.0 && result.median_ms <= result.p90_ms);
        assert_eq!(result.answers.len(), 3);
        assert!(result.answers.iter().all(|(_, v)| v.is_finite()));
        assert!(bench(&tmp.path().join("missing")).is_err());
    }
}

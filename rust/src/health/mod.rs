//! Pi の自己診断（ROADMAP の M7）。PC がなくても動く。
//!
//! 5秒ごとに温度、電源、電池、Wi-Fi、SD カードの空き、CPU とメモリを測り、過熱、低電圧、電池切れの
//! 時は `SafetyController` に走れない理由を渡す（止めるのは反射ループ）。人には声で知らせる。

pub mod guard;
pub mod notice;
pub mod sample;

use crate::api::handlers::AppState;
use crate::safety::SafetyReason;
use guard::{BatteryLevel, HOT_CLEAR_C, HealthGuard, Verdict};
use notice::Notices;
use sample::{HealthSample, Sampler};
use serde::Serialize;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

/// 過熱、低電圧、電池切れで走行を止めない。センサーの故障などで誤って止まる時の逃げ道
pub const DISABLE_HEALTH_GUARD_ENV: &str = "PICARX_DISABLE_HEALTH_GUARD";
const PERIOD: Duration = Duration::from_secs(5);
/// 電池の値は1秒ごとに更新される。これより古ければ読めていない
const BATTERY_MAX_AGE: Duration = Duration::from_secs(5);
/// 記録を書く余地が足りない
pub const DISK_LOW_MB: u64 = 1024;
const MEMORY_LOW_MB: u64 = 300;
const WIFI_WEAK_DBM: f64 = -75.0;

#[derive(Debug, Clone, Copy, Default)]
struct Shared {
    sample: Option<(HealthSample, Instant)>,
    verdict: Verdict,
}

/// PC との最後の通信
#[derive(Debug, Clone, Copy)]
enum PcContact {
    Never,
    At(Instant),
    /// 用事が済んだと言って終わった。切れたのではない
    Left,
}

/// 診断の結果と、PC との最後の通信。ハンドラと診断のスレッドで共有する
pub struct Health {
    started: Instant,
    pc_contact: Mutex<PcContact>,
    shared: Mutex<Shared>,
}

impl Default for Health {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            pc_contact: Mutex::new(PcContact::Never),
            shared: Mutex::new(Shared::default()),
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

/// `GET /api/health` の応答
#[derive(Debug, Clone, Serialize)]
pub struct HealthReport {
    /// 走行を止めている理由。`null` なら自己診断では止めていない
    pub fault: Option<SafetyReason>,
    pub battery: BatteryLevel,
    pub warnings: Vec<&'static str>,
    pub sample: Option<HealthSample>,
    pub sample_age_ms: Option<u64>,
    /// PC からの最後の要求からの時間。この要求より前の通信がなければ `null`
    pub pc_silent_ms: Option<u64>,
}

/// 走行は止めないが、人に見てほしいこと
pub fn warnings(sample: &HealthSample) -> Vec<&'static str> {
    let throttled = sample.throttled.unwrap_or_default();
    [
        (sample.cpu_temp_c.is_some_and(|t| t > HOT_CLEAR_C), "hot"),
        (throttled.limited_now, "cpu_limited"),
        (throttled.undervoltage_occurred, "undervoltage_occurred"),
        (
            sample.disk_free_mb.is_some_and(|mb| mb < DISK_LOW_MB),
            "disk_low",
        ),
        (
            sample
                .memory_available_mb
                .is_some_and(|mb| mb < MEMORY_LOW_MB),
            "memory_low",
        ),
        (
            sample.wifi_dbm.is_some_and(|dbm| dbm < WIFI_WEAK_DBM),
            "wifi_weak",
        ),
    ]
    .into_iter()
    .filter_map(|(found, name)| found.then_some(name))
    .collect()
}

impl Health {
    /// 認証を通った要求が来た（PC とつながっている）
    pub fn note_pc(&self, now: Instant) {
        *lock(&self.pc_contact) = PcContact::At(now);
    }

    /// PC のコマンドが用事を終えた。ほかの画面が開いていれば、次の要求でまたつながる
    pub fn note_pc_left(&self) {
        *lock(&self.pc_contact) = PcContact::Left;
    }

    fn pc_silent(&self, now: Instant) -> (Duration, bool) {
        match *lock(&self.pc_contact) {
            PcContact::Never => (now.saturating_duration_since(self.started), false),
            PcContact::At(at) => (now.saturating_duration_since(at), true),
            PcContact::Left => (Duration::ZERO, true),
        }
    }

    pub fn disk_free_mb(&self) -> Option<u64> {
        lock(&self.shared).sample.and_then(|(s, _)| s.disk_free_mb)
    }

    pub fn report(&self, now: Instant) -> HealthReport {
        let shared = *lock(&self.shared);
        let millis = |d: Duration| u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
        let (silent, seen) = self.pc_silent(now);
        HealthReport {
            fault: shared.verdict.fault,
            battery: shared.verdict.battery,
            warnings: shared.sample.map(|(s, _)| warnings(&s)).unwrap_or_default(),
            sample: shared.sample.map(|(s, _)| s),
            sample_age_ms: shared
                .sample
                .map(|(_, at)| millis(now.saturating_duration_since(at))),
            pc_silent_ms: seen.then(|| millis(silent)),
        }
    }
}

/// 1回分の診断。走れない理由を安全系へ渡し、話す言葉があれば返す
pub fn tick(
    state: &AppState,
    guard: &mut HealthGuard,
    notices: &mut Notices,
    sample: HealthSample,
    now: Instant,
    stop_driving: bool,
) -> Option<&'static str> {
    let volts = state
        .hardware
        .sensors()
        .battery
        .and_then(|r| r.fresh(now, BATTERY_MAX_AGE))
        .map(|(volts, _)| volts);
    let mut verdict = guard.step(now, &sample, volts);
    if !stop_driving {
        verdict.fault = None;
    }
    *lock(&state.health.shared) = Shared {
        sample: Some((sample, now)),
        verdict,
    };
    state.safety().set_body_fault(verdict.fault);
    let (mut silent, seen) = state.health.pc_silent(now);
    // 離れた部屋を測っている間は、PC とつながらないのが普通なので、合図の声に重ねて知らせない
    if state.survey.is_running() {
        silent = Duration::ZERO;
    }
    notices.step(now, verdict, silent, seen)
}

/// 診断のスレッド。音声の合成には時間がかかるので、話す間は次の測定が遅れることがある
pub fn spawn_health_loop(
    state: Arc<AppState>,
    disk: PathBuf,
) -> std::io::Result<thread::JoinHandle<()>> {
    let stop_driving = !std::env::var(DISABLE_HEALTH_GUARD_ENV).is_ok_and(|v| v == "1");
    if !stop_driving {
        eprintln!("⚠ {DISABLE_HEALTH_GUARD_ENV}=1: 過熱、低電圧、電池切れで走行を止めません");
    }
    thread::Builder::new()
        .name("health".to_string())
        .spawn(move || {
            let mut sampler = Sampler::default();
            let mut guard = HealthGuard::default();
            let mut notices = Notices::default();
            loop {
                let sample = sampler.sample(&disk);
                let now = Instant::now();
                let notice = tick(&state, &mut guard, &mut notices, sample, now, stop_driving);
                if let Some(text) = notice {
                    println!("[health] {text}");
                }
                if let Some(text) = notice
                    && let Err(error) = state.hardware.speak(text)
                {
                    eprintln!("⚠ 音声で知らせられません（{text}）: {error}");
                }
                thread::sleep(PERIOD);
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warnings_name_what_needs_attention() {
        assert!(warnings(&HealthSample::default()).is_empty());
        let sample = HealthSample {
            cpu_temp_c: Some(78.0),
            disk_free_mb: Some(500),
            wifi_dbm: Some(-80.0),
            memory_available_mb: Some(4000),
            ..Default::default()
        };
        assert_eq!(warnings(&sample), ["hot", "disk_low", "wifi_weak"]);
    }

    #[test]
    fn the_time_without_the_pc_starts_at_the_last_request() {
        let health = Health::default();
        let t0 = health.started;
        let later = t0 + Duration::from_secs(40);
        assert_eq!(health.pc_silent(later), (Duration::from_secs(40), false));
        assert_eq!(health.report(later).pc_silent_ms, None);
        health.note_pc(t0 + Duration::from_secs(30));
        assert_eq!(health.pc_silent(later), (Duration::from_secs(10), true));
        assert_eq!(health.report(later).pc_silent_ms, Some(10_000));
        // 用事を終えて切ったなら、いくら待っても切れたとは言わない
        health.note_pc_left();
        assert_eq!(health.pc_silent(later), (Duration::ZERO, true));
    }
}

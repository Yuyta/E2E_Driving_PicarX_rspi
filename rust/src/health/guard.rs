//! 過熱、電源の低電圧、電池切れで走行を止める判断。時刻を引数で受け取り、実機なしで試せる。
//!
//! 一瞬の値で止めたり戻したりしないよう、止める値と戻す値を離し、それぞれ続いた時間を見る。
//! 値が読めない時は、今の判断を変えない（読めないだけで止めず、止めた後に読めなくても戻さない）。

use super::sample::HealthSample;
use crate::safety::SafetyReason;
use serde::Serialize;
use std::time::{Duration, Instant};

/// Pi 5 は 80℃ で速さを落とし始め、85℃ で強く落とす。その間で走行を休む
pub const HOT_STOP_C: f64 = 82.0;
pub const HOT_CLEAR_C: f64 = 75.0;
/// Robot HAT の電池の表示灯が消える電圧（充電が必要）
pub const BATTERY_LOW_V: f64 = 7.15;
/// 残量の目安が 0% になる電圧（`picarx::core` の `BATTERY_VOLTAGE_EMPTY`）
pub const BATTERY_EMPTY_V: f64 = 6.8;
/// 車輪が回ると電圧が下がり、止まると戻る。その分を超えて上がった時だけ充電されたとみなす
const BATTERY_CLEAR_MARGIN_V: f64 = 0.3;
/// 電池の箱が空か、USB の給電だけで動かしている時の値。電池の判断に使わない
const BATTERY_ABSENT_V: f64 = 5.0;

/// 測定は5秒ごとなので、続けて2回で決まる
const FAULT_HOLD: Duration = Duration::from_secs(4);
const HOT_CLEAR_HOLD: Duration = Duration::from_secs(9);
const SUPPLY_CLEAR_HOLD: Duration = Duration::from_secs(30);
/// 走り出しの電圧の落ち込みでは止めない
const BATTERY_HOLD: Duration = Duration::from_secs(14);

#[derive(Debug, Default)]
struct Latch {
    active: bool,
    since: Option<Instant>,
}

impl Latch {
    /// 止まっていない時は `bad` が、止まっている時は `good` が、続いた時間で切り替わる
    fn step(&mut self, now: Instant, bad: bool, good: bool, hold: (Duration, Duration)) -> bool {
        let (moving, needed) = if self.active {
            (good, hold.1)
        } else {
            (bad, hold.0)
        };
        if !moving {
            self.since = None;
        } else if now.saturating_duration_since(*self.since.get_or_insert(now)) >= needed {
            self.active = !self.active;
            self.since = None;
        }
        self.active
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BatteryLevel {
    /// 読めない、または電池がない
    #[default]
    Unknown,
    Ok,
    /// 充電を頼む。走行はできる
    Low,
    /// 走行を止める
    Empty,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Verdict {
    /// 走行を止める理由
    pub fault: Option<SafetyReason>,
    pub battery: BatteryLevel,
}

#[derive(Debug, Default)]
pub struct HealthGuard {
    hot: Latch,
    supply: Latch,
    battery_low: Latch,
    battery_empty: Latch,
}

impl HealthGuard {
    pub fn step(
        &mut self,
        now: Instant,
        sample: &HealthSample,
        battery_volts: Option<f64>,
    ) -> Verdict {
        let volts = battery_volts.filter(|&v| v >= BATTERY_ABSENT_V);
        let below = |limit: f64| volts.is_some_and(|v| v < limit);
        let above = |limit: f64| volts.is_some_and(|v| v >= limit + BATTERY_CLEAR_MARGIN_V);
        let battery_hold = (BATTERY_HOLD, BATTERY_HOLD);
        let empty = self.battery_empty.step(
            now,
            below(BATTERY_EMPTY_V),
            above(BATTERY_EMPTY_V),
            battery_hold,
        );
        let low = self.battery_low.step(
            now,
            below(BATTERY_LOW_V),
            above(BATTERY_LOW_V),
            battery_hold,
        );
        let undervoltage = sample.throttled.map(|t| t.undervoltage_now);
        let supply = self.supply.step(
            now,
            undervoltage == Some(true),
            undervoltage == Some(false),
            (FAULT_HOLD, SUPPLY_CLEAR_HOLD),
        );
        let hot = self.hot.step(
            now,
            sample.cpu_temp_c.is_some_and(|t| t >= HOT_STOP_C),
            sample.cpu_temp_c.is_some_and(|t| t <= HOT_CLEAR_C),
            (FAULT_HOLD, HOT_CLEAR_HOLD),
        );

        Verdict {
            fault: if empty {
                Some(SafetyReason::BatteryEmpty)
            } else if supply {
                Some(SafetyReason::LowVoltage)
            } else if hot {
                Some(SafetyReason::Overheated)
            } else {
                None
            },
            battery: if empty {
                BatteryLevel::Empty
            } else if low {
                BatteryLevel::Low
            } else if volts.is_some() {
                BatteryLevel::Ok
            } else {
                BatteryLevel::Unknown
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::health::sample::Throttled;

    const PERIOD: Duration = Duration::from_secs(5);

    struct Rig {
        guard: HealthGuard,
        now: Instant,
    }

    impl Rig {
        fn new() -> Self {
            Self {
                guard: HealthGuard::default(),
                now: Instant::now(),
            }
        }

        /// 同じ値を `times` 回測った後の判断
        fn hold(&mut self, sample: HealthSample, volts: Option<f64>, times: usize) -> Verdict {
            let mut verdict = Verdict::default();
            for _ in 0..times {
                self.now += PERIOD;
                verdict = self.guard.step(self.now, &sample, volts);
            }
            verdict
        }
    }

    fn at(temp: f64) -> HealthSample {
        HealthSample {
            cpu_temp_c: Some(temp),
            ..Default::default()
        }
    }

    fn supply(low: bool) -> HealthSample {
        HealthSample {
            throttled: Some(Throttled {
                undervoltage_now: low,
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn heat_stops_the_car_until_it_has_cooled_down() {
        let mut rig = Rig::new();
        assert_eq!(rig.hold(at(83.0), None, 1).fault, None);
        let hot = Some(SafetyReason::Overheated);
        assert_eq!(rig.hold(at(83.0), None, 1).fault, hot);
        // 止める値を下回っただけでは戻さない。読めない時も戻さない
        assert_eq!(rig.hold(at(79.0), None, 10).fault, hot);
        assert_eq!(rig.hold(HealthSample::default(), None, 10).fault, hot);
        assert_eq!(rig.hold(at(74.0), None, 3).fault, None);
    }

    #[test]
    fn a_short_dip_of_the_supply_does_not_stop_the_car() {
        let mut rig = Rig::new();
        rig.hold(supply(true), None, 1);
        assert_eq!(rig.hold(supply(false), None, 1).fault, None);
        let low = Some(SafetyReason::LowVoltage);
        assert_eq!(rig.hold(supply(true), None, 2).fault, low);
        assert_eq!(rig.hold(supply(false), None, 3).fault, low);
        assert_eq!(rig.hold(supply(false), None, 6).fault, None);
    }

    #[test]
    fn the_battery_warns_before_it_stops_the_car() {
        let mut rig = Rig::new();
        let sample = HealthSample::default();
        assert_eq!(rig.hold(sample, Some(7.6), 1).battery, BatteryLevel::Ok);
        let low = rig.hold(sample, Some(7.1), 4);
        assert_eq!((low.battery, low.fault), (BatteryLevel::Low, None));
        let empty = rig.hold(sample, Some(6.7), 4);
        assert_eq!(empty.battery, BatteryLevel::Empty);
        assert_eq!(empty.fault, Some(SafetyReason::BatteryEmpty));
        // 止まって電圧が少し戻っても、走り出さない
        assert_eq!(
            rig.hold(sample, Some(7.0), 20).fault,
            Some(SafetyReason::BatteryEmpty)
        );
        let charged = rig.hold(sample, Some(8.2), 4);
        assert_eq!((charged.battery, charged.fault), (BatteryLevel::Ok, None));
    }

    #[test]
    fn a_dip_while_starting_to_move_is_not_an_empty_battery() {
        let mut rig = Rig::new();
        let sample = HealthSample::default();
        rig.hold(sample, Some(6.7), 3);
        assert_eq!(rig.hold(sample, Some(7.4), 1).fault, None);
    }

    #[test]
    fn running_without_a_battery_is_not_an_empty_battery() {
        let mut rig = Rig::new();
        let verdict = rig.hold(HealthSample::default(), Some(0.4), 20);
        assert_eq!(verdict, Verdict::default());
    }
}

//! 人に声で知らせる言葉と、その間隔。画面を見ていなくても、PC が止まっていても伝わるようにする。

use super::guard::{BatteryLevel, Verdict};
use crate::safety::SafetyReason;
use std::time::{Duration, Instant};

/// PC からの要求がこの時間途絶えたら、つながっていないと知らせる
pub const PC_LOST_AFTER: Duration = Duration::from_secs(30);
/// 起動してから、PC がつながるのを待つ時間
pub const PC_FIRST_WAIT: Duration = Duration::from_secs(60);
const REPEAT_LOW: Duration = Duration::from_secs(10 * 60);
const REPEAT_FAULT: Duration = Duration::from_secs(3 * 60);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Topic {
    Fault(SafetyReason),
    BatteryLow,
    PcLost,
    PcWaiting,
}

impl Topic {
    fn text(self) -> &'static str {
        match self {
            Self::Fault(SafetyReason::BatteryEmpty) => {
                "電池がなくなりそうなので、走るのをやめます。充電してください。"
            }
            Self::Fault(SafetyReason::LowVoltage) => {
                "電源の電圧が下がっているので、走るのをやめます。電池と配線を確かめてください。"
            }
            Self::Fault(_) => "熱くなりすぎたので、冷めるまで休みます。",
            Self::BatteryLow => "電池が少なくなってきました。充電してください。",
            Self::PcLost => "PCとつながっていません。つながるまで待っています。",
            Self::PcWaiting => "起動しました。PCからの操作を待っています。",
        }
    }

    /// もう一度知らせるまでの時間。`None` なら、一度直ってからまた起きるまで黙る
    fn repeat(self) -> Option<Duration> {
        match self {
            Self::Fault(_) => Some(REPEAT_FAULT),
            Self::BatteryLow => Some(REPEAT_LOW),
            Self::PcLost | Self::PcWaiting => None,
        }
    }
}

#[derive(Debug, Default)]
pub struct Notices {
    said: Vec<(Topic, Instant)>,
}

impl Notices {
    /// 今話す言葉。`pc_silent` は最後の要求（一度もなければ起動）からの時間
    pub fn step(
        &mut self,
        now: Instant,
        verdict: Verdict,
        pc_silent: Duration,
        pc_seen: bool,
    ) -> Option<&'static str> {
        let (wait, pc) = if pc_seen {
            (PC_LOST_AFTER, Topic::PcLost)
        } else {
            // まだ一度もつながっていないので、切れたとは言わない
            (PC_FIRST_WAIT, Topic::PcWaiting)
        };
        // 大事な順。同時に起きたら1つずつ話す
        let current = [
            verdict.fault.map(Topic::Fault),
            // 走行を止める設定が切られていても、電池のことは知らせる
            (verdict.fault.is_none()
                && matches!(verdict.battery, BatteryLevel::Low | BatteryLevel::Empty))
            .then_some(Topic::BatteryLow),
            (pc_silent >= wait).then_some(pc),
        ];
        self.said
            .retain(|(topic, _)| current.contains(&Some(*topic)));
        let topic = current.into_iter().flatten().find(|topic| {
            match self.said.iter().find(|(said, _)| said == topic) {
                None => true,
                Some((_, at)) => topic
                    .repeat()
                    .is_some_and(|every| now.saturating_duration_since(*at) >= every),
            }
        })?;
        self.said.retain(|(said, _)| *said != topic);
        self.said.push((topic, now));
        Some(topic.text())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OK: Verdict = Verdict {
        fault: None,
        battery: BatteryLevel::Ok,
    };
    const LOW: Verdict = Verdict {
        fault: None,
        battery: BatteryLevel::Low,
    };
    const EMPTY: Verdict = Verdict {
        fault: Some(SafetyReason::BatteryEmpty),
        battery: BatteryLevel::Empty,
    };

    #[test]
    fn a_lost_pc_is_announced_once_per_disconnection() {
        let t0 = Instant::now();
        let mut notices = Notices::default();
        let minute = Duration::from_secs(60);
        assert_eq!(notices.step(t0, OK, Duration::from_secs(29), true), None);
        let text = notices.step(t0, OK, PC_LOST_AFTER, true).unwrap();
        assert!(text.contains("PCとつながっていません"));
        assert_eq!(notices.step(t0 + minute * 60, OK, minute * 60, true), None);
        // つながり直してから、また切れた
        assert_eq!(notices.step(t0, OK, Duration::ZERO, true), None);
        assert!(notices.step(t0, OK, PC_LOST_AFTER, true).is_some());
    }

    #[test]
    fn the_pc_gets_time_to_connect_after_the_start() {
        let mut notices = Notices::default();
        let now = Instant::now();
        assert_eq!(notices.step(now, OK, PC_LOST_AFTER, false), None);
        let text = notices.step(now, OK, PC_FIRST_WAIT, false).unwrap();
        assert!(!text.contains("つながっていません"), "{text}");
    }

    #[test]
    fn battery_notices_repeat_with_a_gap_and_the_worst_comes_first() {
        let t0 = Instant::now();
        let mut notices = Notices::default();
        let connected = Duration::ZERO;
        let low = notices.step(t0, LOW, connected, true).unwrap();
        assert!(low.contains("充電してください"));
        let soon = t0 + Duration::from_secs(60);
        assert_eq!(notices.step(soon, LOW, connected, true), None);
        assert_eq!(
            notices.step(t0 + REPEAT_LOW, LOW, connected, true),
            Some(low)
        );

        let empty = notices.step(soon, EMPTY, PC_LOST_AFTER, true).unwrap();
        assert!(empty.contains("走るのをやめます"));
        let next = notices.step(soon, EMPTY, PC_LOST_AFTER, true).unwrap();
        assert!(next.contains("PC"));
    }
}

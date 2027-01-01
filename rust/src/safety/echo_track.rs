//! 前に見えていた物の反射が途切れても、その手前で止まるための推測。
//!
//! 超音波は、平らな面に斜めに向くと音が別の方へ逸れ、反射が戻らないか、ずっと遠い値になる。
//! 2027-01-01 の実機では、約75cm 先の面が約3秒見えなくなり、走り続ければ当たっていた。
//! 最後に見えた距離から進んだ分を引き、「まだそこにある」とみなす。
//!
//! 一度も正しく映らない物には効かない。壁に大きく斜めに向くと、壁ではなくその先の物までの
//! 距離を読み続け、この推測も遅れる（同じ日の実機で、車が壁に触れた）。

use crate::api::models::DriveDirection;
use std::time::{Duration, Instant};

/// 速さ1あたりの車の速さ（cm/s）と軸の間隔（cm）。`python/configs/motion.toml` と同じ値にする
pub const SPEED_CM_S_PER_UNIT: f64 = 0.42;
pub const WHEELBASE_CM: f64 = 12.5;
/// 前進は少し速く見積もる。速さ50（計算では 21cm/s）で、約23cm/s 出た回があった
const FORWARD_MARGIN: f64 = 1.1;
/// これより遠い物は追わない。遠いほど、横を通り過ぎるだけの物で止まりやすい
const TRACK_MAX_CM: f64 = 100.0;
/// 推測よりこれ以上遠い値は、同じ物の反射ではないとみなす（cm）。見えない間に進んだ分の誤差も足す
const AGREE_CM: f64 = 10.0;
const AGREE_TRAVEL_RATIO: f64 = 0.25;
/// 見えなくなってからこれだけ向きを変えたら、前にあるとは言えないので忘れる（度）
const FORGET_YAW_DEG: f64 = 20.0;
/// 止まったまま、これだけ続けて見えなければ、どけられたとみなして忘れる。
/// 止まっていても約38cm 先の面が約1.5秒見えないことがあった
const FORGET_STILL: Duration = Duration::from_millis(2000);
/// 更新の間隔が空いた時に、進みすぎたと計算しないための上限
const MAX_STEP: Duration = Duration::from_millis(250);

#[derive(Debug, Clone, Copy)]
struct Track {
    /// 今あると推測する距離
    cm: f64,
    /// 見えなくなってから進んだ長さと、変えた向き
    blind_cm: f64,
    yaw_deg: f64,
    /// 見えないまま止まっている時間
    still: Duration,
    visible: bool,
}

#[derive(Debug, Default)]
pub struct EchoTrack {
    track: Option<Track>,
    last: Option<Instant>,
}

impl EchoTrack {
    /// 反射ループの1周ごとに呼ぶ。`distance` は新しい測定値だけを渡す
    pub fn update(
        &mut self,
        now: Instant,
        distance: Option<f64>,
        motion: Option<(DriveDirection, i32)>,
        steer_deg: i32,
    ) {
        let step = self.last.map_or(Duration::ZERO, |last| {
            now.saturating_duration_since(last).min(MAX_STEP)
        });
        self.last = Some(now);

        let speed = match motion {
            Some((DriveDirection::Forward, speed)) => f64::from(speed),
            Some((DriveDirection::Backward, speed)) => -f64::from(speed),
            _ => 0.0,
        } * SPEED_CM_S_PER_UNIT;
        let moved = speed * step.as_secs_f64();
        if let Some(track) = &mut self.track {
            track.cm -= if moved > 0.0 {
                moved * FORWARD_MARGIN
            } else {
                moved
            };
            track.blind_cm += moved.abs();
            let turned = moved / WHEELBASE_CM * f64::from(steer_deg).to_radians().tan();
            track.yaw_deg += turned.to_degrees();
            if moved == 0.0 {
                track.still += step;
            } else {
                track.still = Duration::ZERO;
            }
        }

        let seen = distance.filter(|&cm| {
            self.track
                .is_none_or(|t| cm <= t.cm + AGREE_CM + t.blind_cm * AGREE_TRAVEL_RATIO)
        });
        if let Some(cm) = seen {
            self.track = (cm <= TRACK_MAX_CM).then_some(Track {
                cm,
                blind_cm: 0.0,
                yaw_deg: 0.0,
                still: Duration::ZERO,
                visible: true,
            });
        } else if let Some(track) = &mut self.track {
            track.visible = false;
            if track.yaw_deg.abs() > FORGET_YAW_DEG
                || track.still >= FORGET_STILL
                || track.cm > TRACK_MAX_CM
            {
                self.track = None;
            }
        }
    }

    /// 見えなくなった物までの推測の距離。見えている間と、追っている物がない時は `None`
    pub fn hidden_cm(&self) -> Option<f64> {
        self.track.filter(|t| !t.visible).map(|t| t.cm.max(0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use DriveDirection::{Backward, Forward};

    const TICK: Duration = Duration::from_millis(25);

    /// `seconds` の間、同じ値と指令で更新する
    fn run(
        track: &mut EchoTrack,
        now: &mut Instant,
        seconds: f64,
        cm: f64,
        motion: Option<(DriveDirection, i32)>,
        steer: i32,
    ) {
        for _ in 0..(seconds / TICK.as_secs_f64()).round() as usize {
            *now += TICK;
            track.update(*now, Some(cm), motion, steer);
        }
    }

    fn seen_at(cm: f64) -> (EchoTrack, Instant) {
        let (mut track, now) = (EchoTrack::default(), Instant::now());
        track.update(now, Some(cm), None, 0);
        assert_eq!(track.hidden_cm(), None);
        (track, now)
    }

    #[test]
    fn a_surface_that_vanishes_is_still_ahead_by_the_distance_left() {
        // 2027-01-01 の実機: 約73cm で見えなくなり、約158cm と読み続けた
        let (mut track, mut now) = seen_at(73.0);
        run(&mut track, &mut now, 2.0, 158.0, Some((Forward, 50)), 0);
        let left = track.hidden_cm().unwrap();
        assert!((left - 26.8).abs() < 0.5, "{left}");
        run(&mut track, &mut now, 0.6, 343.0, Some((Forward, 50)), 0);
        assert!(track.hidden_cm().unwrap() < 15.0);
    }

    #[test]
    fn a_normal_approach_follows_the_measured_distance() {
        let (mut track, mut now) = seen_at(70.0);
        for cm in [65.0, 60.0, 55.0, 50.0] {
            run(&mut track, &mut now, 0.25, cm, Some((Forward, 50)), 0);
            assert_eq!(track.hidden_cm(), None);
        }
    }

    #[test]
    fn a_returning_echo_corrects_the_guess() {
        let (mut track, mut now) = seen_at(70.0);
        run(&mut track, &mut now, 1.5, 343.0, Some((Forward, 50)), 0);
        assert!(track.hidden_cm().is_some());
        // 実際は計算より遅く、推測（約35cm）より遠くに残っていた
        run(&mut track, &mut now, 0.05, 50.0, Some((Forward, 50)), 0);
        assert_eq!(track.hidden_cm(), None);
    }

    #[test]
    fn far_things_are_not_tracked() {
        let (mut track, mut now) = seen_at(120.0);
        run(&mut track, &mut now, 3.0, 343.0, Some((Forward, 50)), 0);
        assert_eq!(track.hidden_cm(), None);
    }

    #[test]
    fn turning_away_forgets_it() {
        for steer in [30, -30] {
            let (mut track, mut now) = seen_at(60.0);
            run(&mut track, &mut now, 0.2, 200.0, Some((Forward, 50)), steer);
            assert!(track.hidden_cm().is_some());
            run(&mut track, &mut now, 0.4, 200.0, Some((Forward, 50)), steer);
            assert_eq!(track.hidden_cm(), None);
        }
    }

    #[test]
    fn standing_still_forgets_it_after_a_while() {
        let (mut track, mut now) = seen_at(12.0);
        run(&mut track, &mut now, 1.8, 200.0, None, 0);
        assert_eq!(track.hidden_cm(), Some(12.0));
        run(&mut track, &mut now, 0.3, 200.0, None, 0);
        assert_eq!(track.hidden_cm(), None);
    }

    #[test]
    fn backing_away_makes_it_farther() {
        let (mut track, mut now) = seen_at(20.0);
        run(&mut track, &mut now, 1.0, 343.0, Some((Backward, 50)), 0);
        let left = track.hidden_cm().unwrap();
        assert!((left - 41.0).abs() < 0.5, "{left}");
    }

    #[test]
    fn a_failed_measurement_does_not_lose_it() {
        let (mut track, mut now) = seen_at(40.0);
        for _ in 0..40 {
            now += TICK;
            track.update(now, None, Some((Forward, 50)), 0);
        }
        assert!((track.hidden_cm().unwrap() - 16.9).abs() < 0.5);
    }
}

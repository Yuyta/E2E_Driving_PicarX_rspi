//! まっすぐ走る計算。ジャイロの値だけで決め、部品にも走行の仕組みにもよらない
//!
//! 頼まれた舵が 0 の前進の間、走り始めの向きを保つように舵を少し足す。曲がる指令の間と
//! 後退の間は何もしない（後退では、同じ舵で車の向きが逆に変わる）。

/// 車の動き。ジャイロの側では決めず、走行の指令から決める
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Motion {
    Stopped,
    /// 舵 0 で前進している
    Straight,
    /// 曲がっている、または後退している
    Other,
}

/// 止まってから、車体の揺れが収まるまで
const REST_S: f64 = 0.5;
/// 止まっている時の値（ずれ）を平均する長さ
const BIAS_S: f64 = 2.0;
/// この幅（°/s）より揺れていれば、手で動かされているとみなして測り直す
const BIAS_MAX_SPREAD: f64 = 3.0;

/// 走り出しと、舵を戻した直後は、前輪がまだ曲がっているので向きを決めない
const SETTLE_S: f64 = 0.2;
/// 向きのずれ 1° につき足す舵（°）
const GAIN: f64 = 1.5;
/// ずれが 1° 続く時に、1秒ごとに足していく舵（°）。いつも左へ寄る分は、これが覚える
const GAIN_STEADY: f64 = 2.0;
const MAX_STEADY_DEG: f64 = 12.0;
/// 足す舵の上限（°）。計算が誤っていても、人が止められる範囲に収める
const MAX_TRIM_DEG: f64 = 15.0;
/// これより大きくずれたら、ぶつかったか持ち上げられたとみなし、今の向きから保ち直す
const GIVE_UP_DEG: f64 = 25.0;

#[derive(Debug, Default)]
pub struct HeadingKeeper {
    /// 止まっている時にもジャイロが出す値（°/s）
    bias: Option<f64>,
    rest_s: f64,
    samples: u32,
    sum: f64,
    lowest: f64,
    highest: f64,
    straight_s: f64,
    /// 保つ向きからのずれ（°、右が正）
    error: f64,
    steady: f64,
}

impl HeadingKeeper {
    pub fn is_ready(&self) -> bool {
        self.bias.is_some()
    }

    /// 向きの変わる速さ（°/s、右が正）。止まっている時の値を測るまでは分からない
    pub fn rate(&self, raw: f64) -> Option<f64> {
        self.bias.map(|bias| raw - bias)
    }

    /// ジャイロの値を1つ受け取り、足す舵（°、右が正）を返す
    pub fn update(&mut self, raw: f64, motion: Motion, dt_s: f64) -> i32 {
        match motion {
            Motion::Stopped => {
                self.straight_s = 0.0;
                self.measure_bias(raw, dt_s);
                0
            }
            Motion::Other => {
                self.straight_s = 0.0;
                self.restart_bias();
                0
            }
            Motion::Straight => {
                self.restart_bias();
                self.rate(raw).map_or(0, |rate| self.keep(rate, dt_s))
            }
        }
    }

    fn keep(&mut self, rate: f64, dt_s: f64) -> i32 {
        self.straight_s += dt_s;
        self.error += rate * dt_s;
        if self.straight_s < SETTLE_S || self.error.abs() > GIVE_UP_DEG {
            self.error = 0.0;
        }
        self.steady =
            (self.steady - GAIN_STEADY * self.error * dt_s).clamp(-MAX_STEADY_DEG, MAX_STEADY_DEG);
        (self.steady - GAIN * self.error)
            .clamp(-MAX_TRIM_DEG, MAX_TRIM_DEG)
            .round() as i32
    }

    fn restart_bias(&mut self) {
        self.rest_s = 0.0;
        self.samples = 0;
    }

    fn measure_bias(&mut self, raw: f64, dt_s: f64) {
        self.rest_s += dt_s;
        if self.rest_s < REST_S {
            return;
        }
        if self.samples == 0 {
            (self.sum, self.lowest, self.highest) = (0.0, raw, raw);
        }
        self.samples += 1;
        self.sum += raw;
        self.lowest = self.lowest.min(raw);
        self.highest = self.highest.max(raw);
        if self.highest - self.lowest > BIAS_MAX_SPREAD {
            self.restart_bias();
        } else if self.rest_s >= REST_S + BIAS_S {
            self.bias = Some(self.sum / f64::from(self.samples));
            self.restart_bias();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    const DT: f64 = 0.01;
    const BIAS: f64 = 2.4;

    /// 仮の車。前輪が動くまでの遅れと、いつも寄る癖を持つ
    struct Car {
        drift: f64,
        /// 舵 1° で向きが変わる速さ（°/s）
        turn_per_deg: f64,
        steer: VecDeque<i32>,
        heading: f64,
        ticks: u32,
    }

    impl Car {
        fn new(drift: f64, turn_per_deg: f64, delay_s: f64) -> Self {
            Self {
                drift,
                turn_per_deg,
                steer: vec![0; (delay_s / DT) as usize].into(),
                heading: 0.0,
                ticks: 0,
            }
        }

        fn advance(&mut self, steer: i32) -> f64 {
            self.steer.push_back(steer);
            let steer = f64::from(self.steer.pop_front().unwrap());
            let rate = self.drift + self.turn_per_deg * steer;
            self.heading += rate * DT;
            self.ticks += 1;
            // 走っている時の振動
            let shake = if self.ticks.is_multiple_of(2) {
                4.0
            } else {
                -4.0
            };
            rate + BIAS + shake
        }
    }

    fn ready() -> HeadingKeeper {
        let mut keeper = HeadingKeeper::default();
        for i in 0..260 {
            let noise = if i % 2 == 0 { 0.1 } else { -0.1 };
            assert_eq!(keeper.update(BIAS + noise, Motion::Stopped, DT), 0);
        }
        assert!((keeper.rate(BIAS).unwrap()).abs() < 0.05);
        keeper
    }

    fn drive(keeper: &mut HeadingKeeper, car: &mut Car, seconds: f64) -> f64 {
        let (mut trim, mut widest) = (0, 0.0f64);
        let start = car.heading;
        for _ in 0..(seconds / DT) as usize {
            let raw = car.advance(trim);
            trim = keeper.update(raw, Motion::Straight, DT);
            widest = widest.max((car.heading - start).abs());
        }
        widest
    }

    /// 2026-11-16 に測った、舵 0 で毎秒約14°左へ曲がる癖でも、3秒で ±3° に収まる（M6 の目標）。
    /// 舵の効きと遅れは測っていないので、幅を持たせて確かめる
    #[test]
    fn a_car_that_pulls_left_goes_straight() {
        let mut worst = [0.0f64; 3];
        for turn_per_deg in [1.5, 2.6, 4.0] {
            for delay_s in [0.05, 0.1, 0.15] {
                let mut keeper = ready();
                let mut car = Car::new(-14.0, turn_per_deg, delay_s);
                let first = drive(&mut keeper, &mut car, 3.0);
                let at_end = car.heading.abs();
                for _ in 0..200 {
                    keeper.update(BIAS, Motion::Stopped, DT);
                }
                car.heading = 0.0;
                let second = drive(&mut keeper, &mut car, 3.0);
                worst = [
                    worst[0].max(first),
                    worst[1].max(at_end),
                    worst[2].max(second),
                ];
            }
        }
        // 1回目は、寄る癖を覚えるまで途中でふくらむ。2回目からは始めから足せる
        assert!(
            worst[0] <= 8.0 && worst[1] <= 3.0 && worst[2] <= 1.0,
            "{worst:?}"
        );
    }

    #[test]
    fn nothing_is_added_before_the_bias_is_known_or_while_turning() {
        let mut keeper = HeadingKeeper::default();
        for _ in 0..100 {
            assert_eq!(keeper.update(-20.0, Motion::Straight, DT), 0);
        }
        assert!(!keeper.is_ready());
        let mut keeper = ready();
        for _ in 0..100 {
            assert_eq!(keeper.update(-60.0, Motion::Other, DT), 0);
        }
    }

    #[test]
    fn being_carried_is_not_taken_as_the_bias() {
        let mut keeper = HeadingKeeper::default();
        for i in 0..1000 {
            keeper.update(f64::from(i % 50), Motion::Stopped, DT);
        }
        assert!(!keeper.is_ready());
    }

    #[test]
    fn a_turn_of_the_car_by_hand_is_not_steered_back() {
        let mut keeper = ready();
        let mut trims = Vec::new();
        for _ in 0..100 {
            keeper.update(BIAS, Motion::Straight, DT);
        }
        for _ in 0..50 {
            trims.push(keeper.update(BIAS + 180.0, Motion::Straight, DT));
        }
        for _ in 0..50 {
            trims.push(keeper.update(BIAS, Motion::Straight, DT));
        }
        assert!(trims.iter().all(|t| t.abs() <= MAX_TRIM_DEG as i32));
    }
}

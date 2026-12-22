//! Pi 自身の状態の読み取り。値の取り方（ファイルとコマンド）と、読み方（文字列の解釈）を分け、
//! 解釈は実機なしで試せるようにしている。読めない値は `None` にし、推測しない。

use serde::Serialize;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// 外のコマンドが返らない時に、診断が止まらないようにする
const COMMAND_TIMEOUT: Duration = Duration::from_secs(2);

/// `vcgencmd get_throttled` の値。`_now` は今、`_occurred` は起動してから一度でもあったこと
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Throttled {
    pub undervoltage_now: bool,
    /// 熱か電圧で、CPU の速さを落としている
    pub limited_now: bool,
    pub undervoltage_occurred: bool,
    pub limited_occurred: bool,
}

impl Throttled {
    pub fn from_bits(bits: u32) -> Self {
        let any = |mask: u32| bits & mask != 0;
        Self {
            undervoltage_now: any(1),
            // 周波数の上限、減速、温度の緩い制限
            limited_now: any(0b1110),
            undervoltage_occurred: any(1 << 16),
            limited_occurred: any(0b1110 << 16),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct HealthSample {
    pub cpu_temp_c: Option<f64>,
    pub throttled: Option<Throttled>,
    /// Pi 5 の電源の入り口の電圧（5V の系統）。電池の電圧とは別
    pub supply_volts: Option<f64>,
    /// 前の測定からの平均（%、全コアの合計で 100）
    pub cpu_percent: Option<f64>,
    pub memory_available_mb: Option<u64>,
    pub memory_total_mb: Option<u64>,
    pub disk_free_mb: Option<u64>,
    pub disk_total_mb: Option<u64>,
    pub wifi_dbm: Option<f64>,
    pub uptime_s: Option<u64>,
}

/// `/proc/stat` の1行目の、動いていた時間と全体の時間
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuTimes {
    busy: u64,
    total: u64,
}

pub fn parse_temp(text: &str) -> Option<f64> {
    let milli: f64 = text.trim().parse().ok()?;
    Some(milli / 1000.0)
}

/// `throttled=0x50005`
pub fn parse_throttled(text: &str) -> Option<Throttled> {
    let hex = text.trim().strip_prefix("throttled=0x")?;
    u32::from_str_radix(hex, 16).ok().map(Throttled::from_bits)
}

/// `EXT5V_V volt(24)=5.13920000V`
pub fn parse_supply_volts(text: &str) -> Option<f64> {
    let (_, value) = text.trim().rsplit_once('=')?;
    value.strip_suffix('V')?.parse().ok()
}

pub fn parse_cpu_times(text: &str) -> Option<CpuTimes> {
    let line = text.lines().next()?.strip_prefix("cpu ")?;
    // user nice system idle iowait irq softirq steal（guest は user に入っている）
    let values: Vec<u64> = line
        .split_whitespace()
        .take(8)
        .map_while(|v| v.parse().ok())
        .collect();
    if values.len() < 5 {
        return None;
    }
    let total = values.iter().sum();
    Some(CpuTimes {
        busy: total - values[3] - values[4],
        total,
    })
}

pub fn cpu_percent(before: CpuTimes, after: CpuTimes) -> Option<f64> {
    let total = after.total.checked_sub(before.total).filter(|&t| t > 0)?;
    let busy = after.busy.checked_sub(before.busy)?;
    Some((busy as f64 / total as f64 * 1000.0).round() / 10.0)
}

pub fn parse_meminfo_mb(text: &str, key: &str) -> Option<u64> {
    let line = text
        .lines()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix(':'))?;
    let kb: u64 = line.split_whitespace().next()?.parse().ok()?;
    Some(kb / 1024)
}

/// `/proc/net/wireless` の信号の強さ（dBm）。Wi-Fi につながっていなければ `None`
pub fn parse_wifi_dbm(text: &str) -> Option<f64> {
    text.lines().find_map(|line| {
        let (name, values) = line.split_once(':')?;
        if !name.trim().starts_with("wl") {
            return None;
        }
        // status link level noise ...（値の後ろの点は「更新された」の印）
        let level = values.split_whitespace().nth(2)?;
        let dbm: f64 = level.trim_end_matches('.').parse().ok()?;
        (dbm < 0.0).then_some(dbm)
    })
}

/// `df -Pk` の（空き、全体）MB
pub fn parse_df_mb(text: &str) -> Option<(u64, u64)> {
    let fields: Vec<&str> = text.lines().nth(1)?.split_whitespace().collect();
    let total: u64 = fields.get(1)?.parse().ok()?;
    let free: u64 = fields.get(3)?.parse().ok()?;
    Some((free / 1024, total / 1024))
}

fn run(program: &str, args: &[&str]) -> Option<String> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + COMMAND_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => break,
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(10));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let mut text = String::new();
    child.stdout.take()?.read_to_string(&mut text).ok()?;
    Some(text)
}

fn read(path: &str) -> Option<String> {
    std::fs::read_to_string(path).ok()
}

/// 空きを調べるのは、走行の記録を書く SD カード
pub fn disk_mb(path: &Path) -> Option<(u64, u64)> {
    parse_df_mb(&run("df", &["-Pk", path.to_str()?])?)
}

/// 今の値を読む。CPU の使用率は前の測定との差で決めるので、測定の間で持ち越す
#[derive(Debug, Default)]
pub struct Sampler {
    cpu: Option<CpuTimes>,
}

impl Sampler {
    pub fn sample(&mut self, disk: &Path) -> HealthSample {
        let cpu = read("/proc/stat").as_deref().and_then(parse_cpu_times);
        let before = std::mem::replace(&mut self.cpu, cpu);
        let memory = read("/proc/meminfo").unwrap_or_default();
        let disk = disk_mb(disk);
        HealthSample {
            cpu_temp_c: read("/sys/class/thermal/thermal_zone0/temp")
                .as_deref()
                .and_then(parse_temp),
            throttled: run("vcgencmd", &["get_throttled"])
                .as_deref()
                .and_then(parse_throttled),
            supply_volts: run("vcgencmd", &["pmic_read_adc", "EXT5V_V"])
                .as_deref()
                .and_then(parse_supply_volts),
            cpu_percent: before.zip(cpu).and_then(|(b, a)| cpu_percent(b, a)),
            memory_available_mb: parse_meminfo_mb(&memory, "MemAvailable"),
            memory_total_mb: parse_meminfo_mb(&memory, "MemTotal"),
            disk_free_mb: disk.map(|(free, _)| free),
            disk_total_mb: disk.map(|(_, total)| total),
            wifi_dbm: read("/proc/net/wireless")
                .as_deref()
                .and_then(parse_wifi_dbm),
            uptime_s: read("/proc/uptime").and_then(|t| t.split('.').next()?.parse().ok()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn throttled_bits_separate_now_from_the_past() {
        let now = parse_throttled("throttled=0x50005\n").unwrap();
        assert!(now.undervoltage_now && now.limited_now);
        assert!(now.undervoltage_occurred && now.limited_occurred);
        let past = parse_throttled("throttled=0x50000").unwrap();
        assert!(!past.undervoltage_now && !past.limited_now);
        assert!(past.undervoltage_occurred && past.limited_occurred);
        assert_eq!(parse_throttled("throttled=0x0"), Some(Throttled::default()));
        assert_eq!(parse_throttled("VCHI initialization failed"), None);
    }

    #[test]
    fn reads_the_values_the_pi_reports() {
        assert_eq!(parse_temp("61450\n"), Some(61.45));
        assert_eq!(
            parse_supply_volts("     EXT5V_V volt(24)=5.13920000V\n"),
            Some(5.1392)
        );
        let meminfo = "MemTotal:        8245680 kB\nMemFree: 1 kB\nMemAvailable:    6291456 kB\n";
        assert_eq!(parse_meminfo_mb(meminfo, "MemAvailable"), Some(6144));
        assert_eq!(parse_meminfo_mb(meminfo, "Mem"), None);
        let df = "Filesystem 1024-blocks Used Available Capacity Mounted on\n\
                  /dev/mmcblk0p2 61202244 20000000 38654976 35% /\n";
        assert_eq!(parse_df_mb(df), Some((37749, 59767)));
    }

    #[test]
    fn wifi_strength_is_unknown_without_a_connection() {
        let header = "Inter-| sta-|   Quality        |   Discarded packets\n \
                      face | tus | link level noise |  nwid  crypt   frag\n";
        let connected = format!("{header} wlan0: 0000   54.  -56.  -256        0      0      0\n");
        assert_eq!(parse_wifi_dbm(&connected), Some(-56.0));
        assert_eq!(parse_wifi_dbm(header), None);
    }

    #[test]
    fn cpu_use_is_the_difference_between_two_readings() {
        let before = parse_cpu_times("cpu  100 0 100 800 0 0 0 0 0 0\ncpu0 1 2 3 4\n").unwrap();
        let after = parse_cpu_times("cpu  150 0 150 850 50 0 0 0 0 0\n").unwrap();
        assert_eq!(cpu_percent(before, after), Some(50.0));
        assert_eq!(cpu_percent(before, before), None);
        assert_eq!(parse_cpu_times("intr 1 2 3"), None);
    }

    #[test]
    fn a_missing_command_is_unknown() {
        assert_eq!(run("picarx-no-such-command", &[]), None);
    }
}

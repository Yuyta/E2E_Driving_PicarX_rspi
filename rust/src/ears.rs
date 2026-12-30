//! 車のマイクで、人の合図の言葉を聞き取る。PC もネットもない部屋で使う。
//!
//! 認識は vosk（`ears.py`、別のプログラム）で行い、決まった言葉だけを聞き分ける。落ちても走行サーバーを
//! 巻き込まない。音は保存も送信もせず、聞こえた言葉もログに書かない。

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError, channel};
use std::thread;
use std::time::Duration;

pub const VOICE_MODEL_ENV: &str = "PICARX_VOICE_MODEL";
const SCRIPT: &str = include_str!("ears.py");
/// モデルの読み込みは約1秒
const READY_WAIT: Duration = Duration::from_secs(15);

/// 聞き分ける言葉。ここにない言葉は `[unk]` になる。「初めて」と「始めて」は音が同じ
const PHRASES: &str = r#"["始めて いい よ","初めて いい よ","始め て いい よ","始めて いい です",
"始め て いい です","始めて","初めて","始め て","始めて ください","始め て ください",
"測っ て いい よ","測っ て いい です","撮っ て いい よ","写し て いい よ","開始","スタート",
"はい","もう","じゃあ","オーケー","まだ","待っ て","始め ない で","ください","[unk]"]"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Heard {
    /// 「始めていいよ」など
    Start,
    /// 合図らしいが、はっきりしない
    Unclear,
    /// 関係のない話か、「まだ」「待って」
    Other,
}

/// `text` は vosk が返した言葉（空白で区切られている）
fn understand(text: &str) -> Heard {
    let text: String = text.replace('初', "始").split_whitespace().collect();
    if ["ない", "まだ", "待っ"].iter().any(|no| text.contains(no)) {
        return Heard::Other;
    }
    let allowed = ["始めて", "測って", "撮って", "写して"].iter().any(|verb| {
        ["いいよ", "いいです"]
            .iter()
            .any(|end| text.ends_with(&format!("{verb}{end}")))
    });
    // 短い言葉は普段の話にも出るので、それだけを言った時に限る
    let mut rest = text.as_str();
    while let Some(next) = ["はい", "もう", "じゃあ", "オーケー", "いい", "よ"]
        .iter()
        .find_map(|filler| rest.strip_prefix(filler))
    {
        rest = next;
    }
    if allowed || ["始めて", "始めてください", "開始", "スタート"].contains(&rest) {
        Heard::Start
    } else if text.contains("始め") || text.contains("開始") || text.ends_with("いいよ") {
        Heard::Unclear
    } else {
        Heard::Other
    }
}

/// 1回の聞き取り。捨てるとマイクを閉じる
pub trait Hearing: Send {
    /// 聞き始める。車の声が終わってから呼ぶ（自分の声を合図と間違えないため）
    fn listen(&mut self) -> Result<(), String>;
    /// 前に呼んだ後に聞こえた言葉。まだなければ `None`
    fn heard(&mut self) -> Result<Option<Heard>, String>;
}

pub trait Ears: Send + Sync {
    /// 聞き取りの用意をする。マイクかモデルがなければ理由を返す
    fn open(&self) -> Result<Box<dyn Hearing>, String>;
}

pub struct CarMicrophone {
    model: PathBuf,
}

impl CarMicrophone {
    pub fn from_env() -> Self {
        let model = std::env::var(VOICE_MODEL_ENV)
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                crate::autopilot::home_dir("voice").join("vosk-model-small-ja-0.22")
            });
        Self { model }
    }
}

impl Ears for CarMicrophone {
    fn open(&self) -> Result<Box<dyn Hearing>, String> {
        let mut command = Command::new("python3");
        command
            .args(["-u", "-c", SCRIPT])
            .arg(&self.model)
            .arg(PHRASES);
        Ok(Box::new(Listener::start(command)?))
    }
}

struct Listener {
    child: Child,
    lines: Receiver<String>,
}

impl Listener {
    fn start(mut command: Command) -> Result<Self, String> {
        let mut child = command
            .env("PYTHONUTF8", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("聞き取りのプログラムを起動できません: {e}"))?;
        let (send, lines) = channel();
        let output = child.stdout.take();
        let listener = Self { child, lines };
        // 終われば標準出力が閉じ、このスレッドも終わる
        thread::Builder::new()
            .name("ears".to_string())
            .spawn(move || {
                let lines = output
                    .into_iter()
                    .flat_map(|out| BufReader::new(out).lines());
                for line in lines.map_while(Result::ok) {
                    if send.send(line).is_err() {
                        return;
                    }
                }
            })
            .map_err(|e| format!("聞き取りのスレッドを起動できません: {e}"))?;
        match listener.lines.recv_timeout(READY_WAIT) {
            Ok(line) if line == "ready" => Ok(listener),
            Ok(line) => Err(reason(&line)),
            Err(RecvTimeoutError::Timeout) => Err("聞き取りの用意が終わりません".to_string()),
            Err(RecvTimeoutError::Disconnected) => Err(ENDED.to_string()),
        }
    }
}

const ENDED: &str = "聞き取りのプログラムが終わってしまいました";

fn reason(line: &str) -> String {
    line.strip_prefix("error ").unwrap_or(ENDED).to_string()
}

impl Hearing for Listener {
    fn listen(&mut self) -> Result<(), String> {
        let input = self.child.stdin.as_mut().ok_or(ENDED)?;
        input
            .write_all(b"listen\n")
            .and_then(|()| input.flush())
            .map_err(|_| ENDED.to_string())
    }

    fn heard(&mut self) -> Result<Option<Heard>, String> {
        match self.lines.try_recv() {
            Ok(line) => match line.strip_prefix("heard ") {
                Some(text) => Ok(Some(understand(text))),
                None => Err(reason(&line)),
            },
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(ENDED.to_string()),
        }
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        // 録音のプログラムは、受け取り手がいなくなると終わる
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 車の声と合成の声を、車のマイクと vosk に通して出た言葉（2026-12-30）
    #[test]
    fn only_the_signal_starts_the_survey() {
        for text in [
            "始めて いい よ",
            "初めて いい よ",
            "[unk] はい 始めて いい よ",
            "初めて",
            "始めて ください",
            "いい よ 初めて",
            "よ 初めて",
            "始めて いい です",
            "測っ て いい よ",
            "開始",
        ] {
            assert_eq!(understand(text), Heard::Start, "{text}");
        }
        for text in ["て いい よ", "[unk] 始め [unk]", "始めて [unk]"] {
            assert_eq!(understand(text), Heard::Unclear, "{text}");
        }
        for text in [
            "まだ 始め ない で",
            "[unk] 待っ て",
            "いい [unk] て ください",
            "[unk] いい [unk]",
            "[unk]",
            "ない で ください",
            "",
        ] {
            assert_eq!(understand(text), Heard::Other, "{text}");
        }
    }

    fn shell(script: &str) -> Command {
        let mut command = Command::new("sh");
        command.args(["-c", script]);
        command
    }

    #[test]
    fn words_come_only_after_the_car_starts_to_listen() {
        let script = "echo ready; read go; echo 'heard 始めて いい よ'; echo 'error 切れた'";
        let mut listener = Listener::start(shell(script)).unwrap();
        thread::sleep(Duration::from_millis(50));
        assert_eq!(listener.heard(), Ok(None));
        listener.listen().unwrap();
        let mut next = || {
            for _ in 0..500 {
                match listener.heard() {
                    Ok(None) => thread::sleep(Duration::from_millis(10)),
                    other => return other,
                }
            }
            panic!("何も届かない");
        };
        assert_eq!(next(), Ok(Some(Heard::Start)));
        assert_eq!(next(), Err("切れた".to_string()));
        assert_eq!(next(), Err(ENDED.to_string()));
    }

    #[test]
    fn a_missing_microphone_is_explained() {
        let start = |script| Listener::start(shell(script)).err();
        let no_mic = start("echo 'error マイクが見つかりません'");
        assert_eq!(no_mic.as_deref(), Some("マイクが見つかりません"));
        assert_eq!(start("exit 1").as_deref(), Some(ENDED));
        assert!(Listener::start(Command::new("/no/such/program")).is_err());
    }
}

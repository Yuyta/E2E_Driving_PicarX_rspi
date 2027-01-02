/**
 * Control Center の API が返す値の形（型の確認だけに使う。ブラウザへは配らない）。
 *
 * 元はサーバー（server.py）と、そこが呼ぶ Python のコード。形を変えた時は、ここも直す。
 * 記録の全体像（/api/catalog）は大きく、変わりやすいので、ここでは形を決めない。
 */

/** 画面の文の辞書（server.py が texts.js として返す）。日本語の時は空 */
declare const TEXTS: Record<string, string>;

/** ツールのジョブ（jobs.py の Job.public） */
interface Job {
  id: string;
  workflow: string;
  title: string;
  module: string;
  args: string[];
  moves_car: boolean;
  kind: string;
  started_at: string;
  produces: string | null;
  status: "running" | "succeeded" | "failed" | "stopped";
  exit_code: number | null;
  ended_at: string | null;
  stop_note: string | null;
  line_offset: number;
  line_count: number;
  command: string;
}

/** ジョブの出力（/api/jobs/<id>/log） */
interface JobLog {
  lines: string[];
  next: number;
  status: Job["status"];
  exit_code: number | null;
  /** 異常終了の説明。ふつうの終了コードなら null */
  crash: string | null;
}

/** ツール（server.py の App.workflows、元は workflows.py の WORKFLOWS） */
interface Workflow {
  id: string;
  title: string;
  description: string;
  module: string;
  phase: string;
  moves_car: boolean;
  arguments: string;
  /** [説明, 引数] の組 */
  examples: [string, string][];
  confirm: string | null;
  kind: "job" | "window";
  /** 選んだ機体で使えない理由。使えれば null */
  why_not: string | null;
}

/** 機体の一覧の1行（gui/machines.py の listing） */
interface MachineRow {
  id: string;
  name: string;
  simulated: boolean;
  /** 「設定」の接続先の機体か */
  connected: boolean;
  /** 構成表を読めない理由 */
  error: string | null;
}

/** 原因の候補（gui/machines.py の diagnose）。rank は 1 が一番確からしい */
interface CauseCandidate {
  id: string;
  title: string;
  look: string;
  fix: string;
  rank: number;
  basis: string;
  evidence: { cause: string; symptoms: string[]; machine: string; date: string; result: "confirmed" | "suspected" | "ruled_out"; note: string }[];
}

/** 開発の流れのフェーズ（workflows.py の Phase）。number は共通のフェーズで null */
interface Phase {
  id: string;
  number: number | null;
  title: string;
  summary: string;
  color: string;
  page: string;
  icon: string;
}

/** フォルダやファイルを指す引数（workflows.py の PathArg） */
interface PathArg {
  label: string;
  kind: "dir" | "file" | "new";
  exts: string[];
}

/** 統合チャットの根拠のリンク */
interface ChatSource {
  title: string;
  href: string | null;
}

/** 開く画面の提案（proposals.py の Proposal.public。空の欄は送らない） */
interface ChatProposal {
  kind: "launch" | "stage";
  label: string;
  workflow?: string;
  args?: string;
  version?: string;
  stage?: string;
}

/** 緊急停止の結果（server.py の App.emergency_stop） */
interface EmergencyStop {
  ok: boolean;
  robot: string;
  stopped_jobs: string[];
}

/** 統合チャットの返事（POST /api/chat。chat.py の OperatorChat.ask） */
interface ChatReply {
  kind: "stop" | "state" | "guide" | "proposal" | "record" | "answer" | "error";
  answer: string;
  sources: ChatSource[];
  local_only: boolean;
  model?: "gemini" | "local";
  notes?: string[];
  proposals?: ChatProposal[];
  stop?: EmergencyStop;
  /** 履歴に残せなかった時だけ false */
  saved?: false;
}

/** 答えを待っている質問の経過（GET /api/chat/progress/<turn>）。終わった質問は stage が null */
interface ChatProgress {
  stage: string | null;
  /** 今の段階に入ってからの秒数 */
  since?: number;
}

/** 選べる AI（GET /api/chat） */
interface ChatModels {
  models: { id: "gemini" | "local"; label: string }[];
  default: "gemini" | "local";
}

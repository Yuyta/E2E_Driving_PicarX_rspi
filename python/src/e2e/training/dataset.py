"""
PyTorch Dataset and DataLoader for PiCar-X Driving Data
単一セッション、親フォルダ (例: data/raw/) 配下の全セッション、または複数セッションの統合に対応。
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

try:
    from ..dataset.annotations import AnnotationStore
    from ..dataset.labels import (
        BLOCKED_CLEAR_CM,
        BLOCKED_NEAR_CM,
        blocked_labels,
        is_stopped,
        resolve_session_dirs,
        turn_intents,
    )
    from ..intent import INTENT_ANY, one_hot
    from ..registry import machines
    from ..registry.body import read_session_record
except ImportError:
    from src.e2e.dataset.annotations import AnnotationStore
    from src.e2e.dataset.labels import (
        BLOCKED_CLEAR_CM,
        BLOCKED_NEAR_CM,
        blocked_labels,
        is_stopped,
        resolve_session_dirs,
        turn_intents,
    )
    from src.e2e.intent import INTENT_ANY, one_hot
    from src.e2e.registry import machines
    from src.e2e.registry.body import read_session_record


class DrivingDataset(Dataset):
    """
    収集された画像とステアリング角のデータセット (複数セッション統合対応)
    """

    def __init__(
        self,
        data_dir: Union[str, Path, Sequence[Union[str, Path]]],
        transform=None,
        include_excluded: bool = False,
        include_motion_mismatch: bool = False,
        include_stopped: bool = False,
        keep_for_blocked: bool = False,
        blocked_near_cm: float = BLOCKED_NEAR_CM,
        blocked_clear_cm: float = BLOCKED_CLEAR_CM,
        turn_intent: bool = False,
        blocked_stuck: bool = True,
        annotations: Union[bool, AnnotationStore] = True,
    ):
        """
        Args:
            data_dir: 単一セッションフォルダ、親フォルダ (data/raw)、またはそのリスト
            transform: torchvision 変換パイプライン
            include_excluded: False の場合、exclude: true のデータ（未承認の介入データ等）を除外
            include_motion_mismatch: False の場合、指令と実際の動きが食い違ったフレーム
                （`motion_check.flags` が空でないもの。空転、滑りなど）を除外
            include_stopped: False の場合、前進の指令がないフレーム（`throttle` が 0）を除外。
                止まっている間の舵角は、その景色でどう曲がるかの手本にならない
            keep_for_blocked: True の場合、上の3つで舵角の学習から外すフレームも、前方が
                塞がっているかのラベルが決まれば残す（`steer_valid` が False）。止まった時、
                下がった時、曲がれなかった時のフレームは、前が近い画像の多くを占める
            blocked_near_cm, blocked_clear_cm: 前方が塞がっているかのラベルの境界（`blocked_label`）
            turn_intent: True の場合、曲がりの区間に曲がった向きを意図として付け直す
                （`turn_intents`）。記録のままの意図は `intent_recorded` に残る
            blocked_stuck: True の場合、引っかかったフレームを塞がっているとし、前後の
                「空いている」を不明にする（`blocked_labels`）
            annotations: 手作業のラベル（`data/annotations`、`dataset.annotations`）を使うか。
                除外の印が付いたフレームは学習にも評価にも使わず、意図と塞がっているかは
                上書きがあればそれを使う。読み込み済みの `AnnotationStore` も渡せる
        """
        self.session_dirs = resolve_session_dirs(data_dir)
        # 速さも曲がり方も違うので、別の機体のデータは混ぜない
        machines.only_one(machines.of_record(read_session_record(s)) for s in self.session_dirs)
        self.samples: List[Dict[str, Any]] = []
        self.skipped_motion_mismatch = 0
        self.skipped_stopped = 0
        # 舵角の学習からは外し、前方が塞がっているかの学習だけに残したフレーム
        self.kept_for_blocked_only = 0
        # 曲がりの区間なので、意図を おまかせ から左右へ付け直したフレーム
        self.relabeled_turn_intent = 0
        # 引っかかったので塞がっているとしたフレームのうち、超音波では空いているか不明だったもの
        self.stuck_blocked = 0
        # 引っかかったフレームの近くなので、「空いている」から不明にしたフレーム
        self.stuck_unknown = 0
        # 手作業のラベルで除外したフレームと、意図、塞がっているかを上書きしたフレーム
        self.annotated_excluded = 0
        self.annotated_intent = 0
        self.annotated_blocked = 0
        # セッションごとの注釈の中身のハッシュ（注釈がなければ None）。学習の記録に残す
        self.annotation_hashes: Dict[str, Optional[str]] = {}
        if annotations is True:
            store: Optional[AnnotationStore] = AnnotationStore()
        elif annotations is False:
            store = None
        else:
            store = annotations

        for s_dir in self.session_dirs:
            labels_file = s_dir / "labels.jsonl"
            images_dir = s_dir / "images"

            with open(labels_file, "r", encoding="utf-8") as f:
                records = [json.loads(line) for line in f if line.strip()]
            recorded = [record.get("intent") or INTENT_ANY for record in records]
            intents = turn_intents(records) if turn_intent else recorded
            plain = blocked_labels(records, blocked_near_cm, blocked_clear_cm, stuck=False)
            labels = (
                blocked_labels(records, blocked_near_cm, blocked_clear_cm)
                if blocked_stuck
                else plain
            )
            # 超音波では塞がっていなかったが、引っかかったので塞がっているとした
            by_stuck = [bool(b and not a) for a, b in zip(plain, labels)]
            self.stuck_blocked += sum(by_stuck)
            self.stuck_unknown += sum(1 for a, b in zip(plain, labels) if a is False and b is None)
            notes = store.session(s_dir) if store is not None else None
            if notes is not None:
                self.annotation_hashes[s_dir.name] = notes.content_hash()

            for record, intent, intent_recorded, blocked, blocked_by_stuck in zip(
                records, intents, recorded, labels, by_stuck
            ):
                steer_valid = True
                note = notes.get(record.get("frame", "")) if notes is not None else {}
                turn_label = intent
                if note.get("exclude"):
                    # 人がおかしいと判断したフレームは、塞がっているかの学習にも使わない
                    self.annotated_excluded += 1
                    continue
                if "intent" in note:
                    if note["intent"] != intent:
                        self.annotated_intent += 1
                    intent = note["intent"]
                if "blocked" in note:
                    if note["blocked"] != blocked:
                        self.annotated_blocked += 1
                    blocked = note["blocked"]
                    blocked_by_stuck = False

                # 学習除外フラグの確認 (未承認の介入データや外れ値データをスキップ)
                if not include_excluded and (
                    record.get("exclude", False) or record.get("exclude_from_training", False)
                ):
                    steer_valid = False

                # 指令と実際の動きが食い違ったフレームは、誤った操作の例になるので学習に使わない
                elif not include_motion_mismatch and (record.get("motion_check") or {}).get(
                    "flags"
                ):
                    self.skipped_motion_mismatch += 1
                    steer_valid = False

                elif not include_stopped and is_stopped(record):
                    self.skipped_stopped += 1
                    steer_valid = False

                if not steer_valid:
                    if not (keep_for_blocked and blocked is not None):
                        continue
                    self.kept_for_blocked_only += 1
                elif turn_label != intent_recorded:
                    self.relabeled_turn_intent += 1

                frame_name = record.get("frame", "")

                # クリーナーの出力は画像を複製せず、元のセッションを `source_dir` で参照する
                source_dir = record.get("source_dir")
                if source_dir:
                    origin_dir = (s_dir / source_dir).resolve()
                    img_path = origin_dir / "images" / frame_name
                    if not img_path.exists() and (origin_dir / frame_name).exists():
                        img_path = origin_dir / frame_name
                else:
                    origin_dir = s_dir
                    img_path = images_dir / frame_name
                    if not img_path.exists() and (s_dir / frame_name).exists():
                        img_path = s_dir / frame_name

                self.samples.append(
                    {
                        "image_path": img_path,
                        "steering": float(record.get("steering", 0.0)),
                        "throttle": float(record.get("throttle", 0.0)),
                        # 意図のない古い記録は any。turn_intent なら曲がりの区間は付け直した向き
                        "intent": intent,
                        "intent_recorded": intent_recorded,
                        # False なら舵角の学習と評価には使わない（keep_for_blocked で残した）
                        "steer_valid": steer_valid,
                        # 前方が塞がっているか。None は不明
                        "blocked": blocked,
                        # 超音波ではなく、引っかかったことから塞がっているとした
                        "blocked_by_stuck": blocked_by_stuck,
                        "tags": note.get("tags", []),
                        # 分割と集計は元のセッション単位で行う。
                        # 画像を複製していた旧形式の出力は cleaned_meta から元を読む
                        "session_id": (
                            origin_dir.name
                            if source_dir
                            else record.get("cleaned_meta", {}).get("original_session")
                            or s_dir.name
                        ),
                        "session_dir": origin_dir,
                        "raw_record": record,
                    }
                )

        if transform is None:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((120, 160)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
        else:
            self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image_path = sample["image_path"]

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        steering = torch.tensor(sample["steering"], dtype=torch.float32)
        throttle = torch.tensor(sample["throttle"], dtype=torch.float32)
        intent = torch.tensor(one_hot(sample["intent"]), dtype=torch.float32)

        return image, steering, throttle, intent

    @property
    def source_session_dirs(self) -> List[Path]:
        """サンプルの元になったセッション（クリーナーの出力なら参照先の元データ）"""
        return sorted({sample["session_dir"] for sample in self.samples})

    def steer_indices(self, indices: Optional[Sequence[int]] = None) -> List[int]:
        """舵角の学習と評価に使うサンプル"""
        pool = range(len(self.samples)) if indices is None else indices
        return [i for i in pool if self.samples[i]["steer_valid"]]

    def blocked_indices(self, indices: Optional[Sequence[int]] = None) -> List[int]:
        """前方が塞がっているかのラベルが決まっているサンプル"""
        pool = range(len(self.samples)) if indices is None else indices
        return [i for i in pool if self.samples[i]["blocked"] is not None]

    def get_sample_info(self, idx: int) -> Dict[str, Any]:
        """サンプルの画像パスやメタデータを取得"""
        return self.samples[idx]

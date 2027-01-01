"""どの機体かの記録（ROADMAP の M10）。データ、モデル、走行が、別の機体の物と混ざらないようにする

- 1台目の PiCar-X は `configs/machine.toml` と `configs/body.toml`、`data/` を今までどおり使う
- ほかの機体は `configs/machines/<id>/` に構成表と車体の版を、`data/machines/<id>/` に記録を置く
- **機体の名前がない記録は PiCar-X の物と読む**。D-12（2027-01-01）より前の記録は書き換えない
- どのコンピューターがどの機体かは `data/machines.json` に残す（git に入らない）。製造番号は
  そのまま残さず、ハッシュにする
"""

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from src.files import replacing

PYTHON_DIR = Path(__file__).resolve().parents[3]
CONFIGS = PYTHON_DIR / "configs"
DATA = PYTHON_DIR / "data"
KNOWN_FILE = DATA / "machines.json"
FIRST_MACHINE = "picar-x"
MACHINE_ID = re.compile(r"^[a-z0-9][a-z0-9\-]{0,31}$")


class MachineMismatch(ValueError):
    """違う機体の物を混ぜようとした"""


def check_id(machine_id: str) -> str:
    if not MACHINE_ID.match(str(machine_id)):
        raise ValueError(f"機体の id は英小文字、数字、- だけにしてください: {machine_id!r}")
    return machine_id


def config_dir(machine_id: str) -> Path:
    check_id(machine_id)
    return CONFIGS if machine_id == FIRST_MACHINE else CONFIGS / "machines" / machine_id


def machine_file(machine_id: str) -> Path:
    return config_dir(machine_id) / "machine.toml"


def body_file(machine_id: str) -> Path:
    return config_dir(machine_id) / "body.toml"


def data_dir(machine_id: str) -> Path:
    check_id(machine_id)
    return DATA if machine_id == FIRST_MACHINE else DATA / "machines" / machine_id


def of_record(record: Optional[Dict[str, Any]]) -> str:
    """記録（セッションの body.json、モデルの metadata の body）の機体。名前がなければ PiCar-X"""
    return str((record or {}).get("machine") or FIRST_MACHINE)


def only_one(machine_ids: Iterable[str]) -> str:
    """1つの機体の記録だけか確かめて返す。空なら PiCar-X"""
    found = sorted(set(machine_ids))
    if len(found) > 1:
        raise MachineMismatch(f"違う機体のデータを混ぜて学習できません: {', '.join(found)}")
    return found[0] if found else FIRST_MACHINE


# ---------------------------------------------------------------- つないだ機体


def load_known(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = Path(path or KNOWN_FILE)
    if not path.is_file():
        return []
    try:
        machines = json.loads(path.read_text(encoding="utf-8"))["machines"]
        for entry in machines:
            check_id(entry["machine"])
        return machines
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # 読めないまま「未登録」とみなすと、別の機体へモデルを送りうる
        raise ValueError(f"{path.name} を読めません: {exc}") from exc


def remember(machine_id: str, hardware: str, host: str, path: Optional[Path] = None) -> None:
    path = Path(path or KNOWN_FILE)
    check_id(machine_id)
    # 同じ接続先やコンピューターが前に別の機体だったら、新しい方だけを残す
    entries = [e for e in load_known(path) if hardware != e.get("hardware") and host != e["host"]]
    entries.append(
        {
            "machine": machine_id,
            "hardware": hardware,
            "host": host,
            "seen_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    with replacing(path) as f:
        f.write(json.dumps({"machines": entries}, indent=2, ensure_ascii=False) + "\n")


def of_host(host: Optional[str], path: Optional[Path] = None) -> str:
    """その接続先の機体。登録していなければ PiCar-X（登録ができる前からの接続先）"""
    return next((e["machine"] for e in load_known(path) if e["host"] == host), FIRST_MACHINE)


def of_hardware(hardware: str, path: Optional[Path] = None) -> Optional[str]:
    return next((e["machine"] for e in load_known(path) if e.get("hardware") == hardware), None)


def current() -> str:
    """今の設定の接続先（PICARX_SSH_HOST）の機体"""
    from src.e2e.deploy.pi import HOST_ENV, _dotenv_value

    return of_host(os.environ.get(HOST_ENV) or _dotenv_value(HOST_ENV))

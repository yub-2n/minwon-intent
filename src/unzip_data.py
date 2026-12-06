"""AI Hub 압축 파일 4개를 data/raw/ 아래로 푼다.

AI Hub zip은 파일 이름이 UTF-8인데 UTF-8 표시(flag)가 없어서
그냥 풀면 한글 이름이 깨진다. 이름을 UTF-8로 다시 읽어서 푼다.

실행: python src/unzip_data.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "143.민원 업무 효율, 자동화를 위한 언어 AI 학습데이터" / "01.데이터"
DST = ROOT / "data" / "raw"

TARGETS = {
    "1.Training/라벨링데이터/TL1.zip": "train_label",
    "1.Training/원천데이터/TS1.zip": "train_source",
    "2.Validation/라벨링데이터/VL1.zip": "val_label",
    "2.Validation/원천데이터/VS1.zip": "val_source",
}


def fix_name(info: zipfile.ZipInfo) -> str:
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("utf-8")
    except UnicodeError:
        return info.filename.encode("cp437").decode("cp949")


def main() -> None:
    for rel, out_name in TARGETS.items():
        out_dir = DST / out_name
        with zipfile.ZipFile(SRC / rel) as zf:
            n = 0
            for info in zf.infolist():
                target = out_dir / fix_name(info)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as dst:
                    dst.write(src.read())
                n += 1
        print(f"{rel} -> {out_dir.relative_to(ROOT)} ({n} files)")


if __name__ == "__main__":
    main()

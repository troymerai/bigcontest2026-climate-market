"""노트북 출력 지우기 (git 커밋용). 설치할 패키지 없이 표준 라이브러리만 쓴다.

2026-10-14부터 꺼 둠: 노트북을 출력이 든 채로 올리기로 해 .gitattributes의 필터 줄을 주석으로 바꿨다.
git이 이 스크립트를 부르지 않으므로 코드는 그대로 둔다. 다시 켜려면 .gitattributes의 주석을 푼다.
아래는 켜 두었을 때의 설명이다.

노트북의 출력(표·그림)에는 대회 카드 데이터에서 나온 값이 들어 있어 GitHub에 올리지 않는다.
.gitattributes가 *.ipynb를 이 스크립트에 통과시키므로, 내 PC의 노트북에는 출력이 그대로 남고 커밋되는 쪽만 출력이 지워진다.

처음 한 번 (저장소를 내려받은 PC마다, conda activate 26bigcontest 상태에서):
    git config filter.strip-outputs.clean "python tools/strip_outputs.py"
    git config filter.strip-outputs.smudge cat
    git config filter.strip-outputs.required true

직접 쓸 때:
    python tools/strip_outputs.py < 입력.ipynb > 출력.ipynb      (표준 입력 → 표준 출력)
    python tools/strip_outputs.py --check notebooks/*.ipynb      (출력이 남은 노트북이 있으면 이름을 보이고 종료 코드 1)

지우는 것: 코드 칸의 outputs, execution_count, 칸 metadata의 실행 시각(execution). 노트북의 글과 코드, 커널 정보는 그대로 둔다.
"""
import json
import sys


def strip(nb: dict) -> dict:
    for c in nb.get("cells", []):
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None
        c.get("metadata", {}).pop("execution", None)
    return nb


def dump(nb: dict) -> str:
    return json.dumps(nb, ensure_ascii=False, indent=1) + "\n"


def main():
    args = sys.argv[1:]
    if args and args[0] == "--check":
        sys.stdout.reconfigure(encoding="utf-8")
        dirty = []
        for path in args[1:]:
            nb = json.load(open(path, encoding="utf-8"))
            if any(c.get("cell_type") == "code" and (c.get("outputs") or c.get("execution_count")) for c in nb.get("cells", [])):
                dirty.append(path)
        for p in dirty:
            print("출력이 남아 있음:", p)
        sys.exit(1 if dirty else 0)
    data = sys.stdin.buffer.read().decode("utf-8")
    sys.stdout.buffer.write(dump(strip(json.loads(data))).encode("utf-8"))


if __name__ == "__main__":
    main()

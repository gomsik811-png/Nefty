"""실행 결과 묶음(run_dir)으로 마크다운 보고서를 만든다. 수치는 저장된 json에서만 가져온다."""

from __future__ import annotations

import json
from pathlib import Path


def _fmt(v, pct=False):
    if v is None:
        return "-"
    return f"{v * 100:.2f}%" if pct else f"{v:.4f}" if isinstance(v, float) else str(v)


def build_report(run_dir: str | Path) -> str:
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    v = metrics["valid"]
    L = []
    L += [f"# 학습 결과 보고서 — {info['run_id']}", ""]
    L += ["> 아래 수치는 Colab 실행에서 실제로 얻은 출력(`metrics.json`, `run_info.json`)에서 자동 생성했다.", ""]

    L += ["## 1. 실험 개요", "",
          "| 항목 | 내용 |", "| --- | --- |",
          f"| 실행자 | {info['member']} |",
          f"| 모델 | {info['model']} {info.get('model_params') or ''} |",
          f"| 전처리 | {info['preprocess_id']} (특성 {len(manifest['features'])}개) |",
          f"| 레이블 | {info['label_version']}: {', '.join(manifest['classes'])} |",
          f"| 분할 | {info['split_version']} |",
          f"| 코드 | {info['ref']} @ `{info['commit'][:10]}` |",
          f"| 시드 | {info['seed']} |",
          f"| 라이브러리 | {', '.join(f'{k} {x}' for k, x in info['libraries'].items())} |", ""]

    L += ["## 2. 처리 과정", ""]
    for i, s in enumerate(info.get("steps", []), 1):
        L.append(f"{i}. {s}")
    L.append("")

    L += ["## 3. 검증(valid) 성능", "",
          "| 지표 | 값 |", "| --- | --- |",
          f"| 표본 수 | {v['n']:,} |",
          f"| Macro F1 | {_fmt(v['macro_f1'])} |",
          f"| 정상 오탐률 (FPR) | {_fmt(v['normal_fpr'], pct=True)} |",
          f"| 공격 탐지율 (유형 무관) | {_fmt(v['attack_recall_binary'], pct=True)} |",
          f"| Accuracy | {_fmt(v['accuracy'])} |",
          f"| Log Loss | {_fmt(v['log_loss'])} |",
          f"| Brier Score | {_fmt(v['brier'])} |", ""]

    L += ["### 클래스별 재현율", "", "| 클래스 | Recall |", "| --- | --- |"]
    L += [f"| {c} | {_fmt(r, pct=True)} |" for c, r in v["recall_per_class"].items()]
    L.append("")

    cls = v["classes"]
    L += ["### 혼동행렬 (행: 실제, 열: 예측)", "",
          "| 실제 \\ 예측 | " + " | ".join(cls) + " |",
          "| --- | " + " | ".join("---" for _ in cls) + " |"]
    L += [f"| {cls[i]} | " + " | ".join(f"{x:,}" for x in row) + " |" for i, row in enumerate(v["confusion_matrix"])]
    L.append("")

    if "latency" in metrics:
        L += ["## 4. 추론 성능 (전처리 포함)", "", "| 배치 | 평균(ms) | P95(ms) | 처리량(건/초) |", "| --- | --- | --- | --- |"]
        for b, m in metrics["latency"].items():
            L.append(f"| {b.replace('batch_', '')} | {m['mean_ms']:.3f} | {m['p95_ms']:.3f} | {m['throughput_rps']:,.0f} |")
        L.append("")

    if "test" in metrics:
        t = metrics["test"]
        L += ["## 5. 최종 시험(test) 성능", "",
              f"Macro F1 {_fmt(t['macro_f1'])} · 정상 오탐률 {_fmt(t['normal_fpr'], pct=True)} · "
              f"공격 탐지율 {_fmt(t['attack_recall_binary'], pct=True)}", ""]
    else:
        L += ["## 5. 최종 시험(test) 성능", "", "미실행 — test는 모델·특성·임계값을 고정한 뒤 1회만 평가한다.", ""]

    L += ["## 6. 해석 시 유의사항", "",
          "- 컬럼 가공 없이 학습한 기준선이며, 전처리·특성 선택 실험의 비교 기준으로 쓴다.",
          "- 공개 IoT 데이터셋 결과로, 실제 쇼핑몰 트래픽 성능을 의미하지 않는다.",
          "- 학습에서 제외한 공격 그룹과 새로운 공격 유형의 탐지는 보장하지 않는다.",
          "- 같은 세션 데이터가 분할 간에 섞였다면 성능이 과대평가될 수 있다 (분할 기준 확인 필요).", ""]
    return "\n".join(L)


def write_report(run_dir: str | Path) -> Path:
    path = Path(run_dir) / "report.md"
    path.write_text(build_report(run_dir), encoding="utf-8")
    return path

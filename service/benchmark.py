"""Benchmark the Flow CSV analysis pipeline without running a web server."""

import argparse
import io
import json
import platform
import random
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import pandas as pd

from app import BASELINE_THRESHOLD, risk_status, summarize
from inference import FlowModel, get_model_profile, read_flows
from monitoring import window_status


DEFAULT_SIZES = (100, 1000, 10000)


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("1 이상의 정수를 지정해 주세요.")
    return number


def processor_name():
    if platform.system() == "Windows":
        from winreg import HKEY_LOCAL_MACHINE, OpenKey, QueryValueEx

        try:
            with OpenKey(HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def build_inputs(sample, sizes):
    source = pd.read_csv(sample, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if source.empty:
        raise ValueError("반복 입력을 만들 수 있도록 샘플에 Flow가 한 건 이상 있어야 해요.")

    payloads = {}
    for size in sizes:
        rows = source.iloc[[index % len(source) for index in range(size)]].copy()
        rows["replay_order"] = range(1, size + 1)
        payloads[size] = rows.to_csv(index=False).encode("utf-8")
    return len(source), payloads


def measure(model, payload, size):
    started = perf_counter()
    flows = read_flows(io.BytesIO(payload), model.features)
    validated = perf_counter()
    result = model.predict(flows, inference_ms=[])
    predicted = perf_counter()
    result["현재 판정"] = risk_status(result["공격 점수"], BASELINE_THRESHOLD)
    summary = summarize(result)
    window_status(result)
    finished = perf_counter()

    if len(flows) != size or len(result) != size or int(summary["예측 건수"].sum()) != size:
        raise ValueError(f"{size:,}건 입력과 분석 결과 건수가 일치하지 않아요.")
    if not result["실제 유형"].notna().all():
        raise ValueError("모든 행에 인식 가능한 실제 유형이 있는 테스트 샘플을 지정해 주세요.")

    return {
        "csv_read_and_validation": validated - started,
        "feature_transform_and_prediction": predicted - validated,
        "risk_status_and_summary": finished - predicted,
        "total": finished - started,
    }


def run_benchmark(model, payloads, rounds):
    for size, payload in payloads.items():
        measure(model, payload, size)

    trials = {size: [] for size in payloads}
    random_order = random.Random(42)
    for _ in range(rounds):
        sizes = list(payloads)
        random_order.shuffle(sizes)
        for size in sizes:
            trials[size].append(measure(model, payloads[size], size))

    results = []
    for size, runs in trials.items():
        seconds = {stage: median(run[stage] for run in runs) for stage in runs[0]}
        results.append({
            "flows": size,
            "median_ms": {stage: round(duration * 1_000, 2) for stage, duration in seconds.items()},
            "flows_per_second": round(size / seconds["total"], 1),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="NEFTY_MODEL_PROFILE: split_v2(기본) 또는 split_v3")
    parser.add_argument("--model-dir", type=Path, help="같은 분할의 모델 묶음 폴더 (기본값은 실행 설정에 따라 선택)")
    parser.add_argument("--sample", type=Path, help="실제 유형이 있는 테스트 샘플 CSV (기본값은 실행 설정에 따라 선택)")
    parser.add_argument("--sizes", type=positive_integer, nargs="+", default=DEFAULT_SIZES,
                        help="입력 건수 (기본값 100 1000 10000)")
    parser.add_argument("--rounds", type=positive_integer, default=9,
                        help="입력 건수별 측정 횟수 (기본값 9)")
    args = parser.parse_args()
    if len(args.sizes) != len(set(args.sizes)):
        parser.error("입력 건수는 중복 없이 지정해 주세요.")

    try:
        profile = get_model_profile()
        sample = args.sample or profile.sample_path
        model = FlowModel.load(
            args.model_dir or profile.model_directory,
            expected_run_id=profile.run_id if args.model_dir is None else None,
            expected_split=profile.split_version,
        )
        source_rows, payloads = build_inputs(sample, args.sizes)
        results = run_benchmark(model, payloads, args.rounds)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    report = {
        "model_run": model.run["run_id"],
        "split_version": model.run["split_version"],
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "processor": processor_name(),
            "python": platform.python_version(),
            "lightgbm": version("lightgbm"),
            "pandas": pd.__version__,
        },
        "method": {
            "sample_filename": sample.name,
            "source_rows": source_rows,
            "input": "샘플을 반복하고 재생 순번을 새로 부여한 메모리 CSV",
            "attack_threshold_percent": BASELINE_THRESHOLD,
            "warmups_per_size": 1,
            "trials_per_size": args.rounds,
            "trial_order_seed": 42,
            "includes": "CSV 읽기·검증, 모델 입력 변환·추론·결과 구성, 위험 판정·최근 구간·유형별 집계",
            "excludes": "모델 로딩, 입력 데이터 생성, 파일 업로드, 네트워크, 브라우저 렌더링",
            "validation": "정답 라벨이 있는 모든 입력 행의 예측 및 집계 건수 일치",
        },
        "results": results,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

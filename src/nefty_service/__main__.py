"""명령행 실행: `PYTHONPATH=src python -m nefty_service {validate,replay} FILE [옵션]`

예)
    # 파일 검증 (통합 CSV 메타 컬럼 제외, 앞 10만 행만)
    python -m nefty_service validate merged.csv --merged --max-rows 100000

    # 전처리 명세의 특성 목록 기준으로 검증
    python -m nefty_service validate flows.csv --manifest runs/<run_id>/manifest.json

    # 서비스 샘플 재생: 명세 features만 모델 입력, 라벨·replay_order·수집 시각은 meta로 유지,
    # replay_order 순으로 정렬 재생 (JSON Lines → stdout, 요약 → stderr)
    python -m nefty_service replay sample.csv --manifest runs/<run_id>/manifest.json \
        --group-col label --order-col replay_order --time-col collected_at --limit 5

    # 명세 없이 replay하면 실행하지 않고 필요한 설정을 안내한다 (종료 코드 2)

종료 코드: 0 정상, 1 검증 실패/오류 레코드 있음, 2 실행 불가(파일·헤더·인자 오류).
"""

from __future__ import annotations

import argparse
import json
import sys

from .replay import FlowReplayer, ReplayError
from .schema import RawSchema, load_manifest
from .validate import validate_flow_csv


def _split(text: str | None) -> list[str]:
    return [t.strip() for t in text.split(",") if t.strip()] if text else []


def build_schema(args: argparse.Namespace) -> RawSchema:
    overrides = {"allow_missing": args.allow_missing, "allow_inf": args.allow_inf,
                 "auto_meta": not args.no_auto_meta}
    if args.order_col:
        overrides["order_column"] = args.order_col
    if args.group_col:
        overrides["group_column"] = args.group_col
    if args.time_col:
        overrides["time_column"] = args.time_col
    meta = _split(args.meta)
    if args.manifest and args.features:
        raise ValueError("--manifest와 --features는 함께 쓸 수 없습니다 (특성 목록은 명세를 따릅니다)")
    if args.manifest:
        manifest = load_manifest(args.manifest)
        schema = RawSchema.from_manifest(manifest, **overrides)
        if meta:
            schema = RawSchema(**{**schema.__dict__, "meta_columns": (*schema.meta_columns, *meta)})
        return schema
    if args.merged:
        return RawSchema.for_merged_csv(_split(args.features), meta, **overrides)
    return RawSchema(feature_columns=tuple(_split(args.features)), meta_columns=tuple(meta), **overrides)


def _add_schema_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("file", help="Flow CSV 경로")
    g = p.add_argument_group("컬럼 역할")
    g.add_argument("--merged", action="store_true",
                   help="팀 통합 CSV: row_id·attack_group·attack_type·source_file·label_v1을 메타로, label_v1을 그룹으로")
    g.add_argument("--manifest", help="팀 전처리 명세 manifest.json: features 목록만 그 순서대로 모델 입력")
    g.add_argument("--features",
                   help="모델 입력 특성(쉼표 구분, 명세 순서). replay에는 --manifest나 이것이 필수, "
                        "validate에서 생략하면 이름으로 추정한 후보만 보여줌")
    g.add_argument("--meta", help="메타 컬럼(쉼표 구분)")
    g.add_argument("--order-col", help="재생 순서 컬럼 (replay_order 등, 모델 입력에서 제외)")
    g.add_argument("--group-col", help="실제 라벨/공격 그룹 컬럼 (모델 입력에서 제외, label-v1 대상 아닌 행 제외)")
    g.add_argument("--time-col", help="수집 시각 컬럼 (모델 입력에서 제외, 빈 값 허용)")
    g.add_argument("--no-auto-meta", action="store_true",
                   help="replay_order·label·timestamp 같은 이름의 컬럼을 자동으로 메타 처리하지 않음")
    g.add_argument("--allow-missing", action="store_true", help="빈 값·NaN 허용")
    g.add_argument("--allow-inf", action="store_true", help="inf 허용")


def cmd_validate(args: argparse.Namespace) -> int:
    report = validate_flow_csv(args.file, build_schema(args), max_rows=args.max_rows)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.summary())
    if report.file_errors:
        return 2
    return 0 if report.ok else 1


def cmd_replay(args: argparse.Namespace) -> int:
    replayer = FlowReplayer(
        args.file, build_schema(args), rate=args.rate, start=args.start, limit=args.limit,
        labels=_split(args.labels) or None, sort=False if args.file_order else None,
        on_invalid="skip" if args.skip_invalid else "emit",
    )
    try:
        for item in replayer:
            out = item.to_dict()
            if args.with_label and item.label is not None:
                out["true_label"] = item.label
            print(json.dumps(out, ensure_ascii=False), flush=True)
    except BrokenPipeError:  # `| head` 등으로 출력이 끊겨도 조용히 종료
        sys.stderr.close()
        return 0
    print(json.dumps({"replay_stats": replayer.stats.to_dict()}, ensure_ascii=False), file=sys.stderr)
    return 1 if replayer.stats.invalid else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nefty_service", description="Flow CSV 입력 검증과 재생")
    sub = parser.add_subparsers(dest="command", required=True)

    pv = sub.add_parser("validate", help="CSV 파일 검증 리포트")
    _add_schema_args(pv)
    pv.add_argument("--max-rows", type=int, help="앞에서부터 이 행 수까지만 검사")
    pv.add_argument("--json", action="store_true", help="리포트를 JSON으로 출력")
    pv.set_defaults(func=cmd_validate)

    pr = sub.add_parser("replay", help="레코드를 JSON Lines로 재생")
    _add_schema_args(pr)
    pr.add_argument("--rate", type=float, help="초당 레코드 수 (생략하면 최대 속도)")
    pr.add_argument("--start", type=int, default=0, help="앞에서 건너뛸 행 수")
    pr.add_argument("--limit", type=int, help="최대 재생 건수")
    pr.add_argument("--labels", help="재생할 label-v1 클래스 (쉼표 구분, --group-col/--merged 필요)")
    pr.add_argument("--file-order", action="store_true", help="--order-col이 있어도 정렬하지 않고 파일 순서로 재생")
    pr.add_argument("--skip-invalid", action="store_true", help="오류 레코드는 출력하지 않음")
    pr.add_argument("--with-label", action="store_true", help="정답 label-v1을 true_label로 함께 출력 (모델 입력 밖)")
    pr.set_defaults(func=cmd_replay)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ReplayError, ValueError, OSError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

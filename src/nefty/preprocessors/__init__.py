"""담당자별 전처리기 등록소. 새 전처리기는 파일을 추가하고 REGISTRY에 등록한다."""

from .baseline import BaselinePreprocessor
from .raw import RawPreprocessor

REGISTRY = {
    RawPreprocessor.PREPROCESS_ID: RawPreprocessor,
    BaselinePreprocessor.PREPROCESS_ID: BaselinePreprocessor,
}


def get_preprocessor(preprocess_id: str, **params):
    if preprocess_id not in REGISTRY:
        raise KeyError(f"등록되지 않은 전처리: {preprocess_id}. 사용 가능: {list(REGISTRY)}")
    return REGISTRY[preprocess_id](**params)

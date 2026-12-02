"""raw-v1 컬럼 정의 (팀 기준선과 같은 입력을 쓰기 위한 상수).

RAW_FEATURES_V1 출처: Drive `05. 모델링 저장/runs/20261202-0317_수성_lgbm_raw/manifest.json`의
"features" 69개 (수성 `raw` 전처리, 분할 split_v1). 기준선과 후보가 같은 원본 특성에서 출발해야
전처리 차이만 비교할 수 있으므로 순서까지 그대로 옮겼다. 컬럼 표가 확정되면(IO_SCHEMA §⑥) 갱신한다.
"""

from __future__ import annotations

CLASSES: tuple[str, ...] = ("Normal", "DDoS", "DoS", "Reconnaissance", "Mirai")
ATTACKS: tuple[str, ...] = CLASSES[1:]

RAW_FEATURES_V1: tuple[str, ...] = (
    "flow_duration", "Header_Length", "Protocol_Type", "Duration", "Rate", "Srate", "Drate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number", "ack_flag_number",
    "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count", "fin_count", "urg_count",
    "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP",
    "ARP", "ICMP", "IPv", "LLC", "Tot_sum", "Min", "Max", "AVG", "Std", "Tot_size", "IAT",
    "Number", "Magnitude", "Radius", "Covariance", "Variance", "Weight",
    "total_fwd_packets", "total_bwd_packets", "total_length_fwd_packets", "total_length_bwd_packets",
    "fwd_packet_length_mean", "fwd_packet_length_max", "fwd_packet_length_min",
    "fwd_packet_length_std", "bwd_packet_length_mean", "bwd_packet_length_max",
    "bwd_packet_length_min", "bwd_packet_length_std", "flow_bytes_s", "flow_packets_s",
    "fwd_iat_mean", "fwd_iat_max", "fwd_iat_min", "fwd_iat_std", "bwd_iat_mean", "bwd_iat_max",
    "bwd_iat_min", "bwd_iat_std", "down_up_ratio",
)

# 모델 입력에 절대 넣지 않는 컬럼: 실제 라벨, 원본 파일명, 재생 순서, 식별자·주소·시각, 분할 표시.
# (수성 data.non_feature_columns + 원본 메타 6개 + 서비스 재생 컬럼)
META_COLUMNS: frozenset[str] = frozenset({
    "label", "label_v1", "class_label", "y", "attack_group", "attack_type", "source_file",
    "row_id", "split", "replay_order", "record_id", "seq", "collected_at",
    "timestamp", "src_ip", "src_port", "dst_ip", "dst_port", "service",
})

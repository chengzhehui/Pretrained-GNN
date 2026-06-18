from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class RuleConfig:
    """
    规则配置：可以根据不同装置/设计院习惯灵活调整。

    当前假设：
      - 既出现 SUCTION/INLET，又出现 DISCHARGE/OUTLET 的 IDF，更可能是泵线；
      - 含有 PUMP/泵 等关键字时进一步加分；
      - 也可以按管线名或单元名做白名单/黑名单过滤。
    """

    # 英文关键字
    suction_keywords: List[str] = field(
        default_factory=lambda: ["SUCTION", "INLET", "IN ", " IN-", "/IN", " SUC"]
    )
    discharge_keywords: List[str] = field(
        default_factory=lambda: ["DISCHARGE", "OUTLET", "OUT ", " OUT-", "/OUT", " DIS"]
    )
    pump_keywords: List[str] = field(
        default_factory=lambda: ["PUMP", "P-", "P00", "P10", "泵"]
    )

    # 最终评分阈值：>= threshold 认为是“疑似泵管线 IDF 文件”
    score_threshold: float = 3.0


def _count_occurrences(text_upper: str, patterns: List[str]) -> int:
    """统计 text_upper 中所有 patterns 的出现总次数。"""
    return sum(text_upper.count(pat) for pat in patterns)


def score_idf_text(lines: List[str], cfg: RuleConfig | None = None) -> Dict[str, float]:
    """
    基于 IDF 原始文本的“结构和关键字规律”给一个文件打分。

    返回:
      {
        "score": 总评分,
        "suction_hits": 吸入侧关键字命中次数,
        "discharge_hits": 排出侧关键字命中次数,
        "pump_hits": 泵相关关键字命中次数,
      }
    """
    if cfg is None:
        cfg = RuleConfig()

    # 将全文拼成大写字符串，便于关键字搜索
    full_text_upper = "".join(lines).upper()

    suction_hits = _count_occurrences(full_text_upper, cfg.suction_keywords)
    discharge_hits = _count_occurrences(full_text_upper, cfg.discharge_keywords)
    pump_hits = _count_occurrences(full_text_upper, cfg.pump_keywords)

    score = 0.0

    # 吸入/排出关键字
    if suction_hits > 0:
        score += 1.0
    if discharge_hits > 0:
        score += 1.0
    if suction_hits > 0 and discharge_hits > 0:
        # 同时出现，强烈暗示是泵进出口组合
        score += 1.0

    # 泵相关关键字
    if pump_hits > 0:
        score += 1.5

    return {
        "score": score,
        "suction_hits": float(suction_hits),
        "discharge_hits": float(discharge_hits),
        "pump_hits": float(pump_hits),
    }


def is_pump_like_idf(lines: List[str], cfg: RuleConfig | None = None) -> bool:
    """
    给定 IDF 文本行，根据规则判断该文件是否“疑似泵相关管线”。
    """
    if cfg is None:
        cfg = RuleConfig()
    result = score_idf_text(lines, cfg)
    return result["score"] >= cfg.score_threshold




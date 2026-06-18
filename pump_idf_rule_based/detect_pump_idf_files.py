import os
from importlib.machinery import SourceFileLoader
from typing import List

import pandas as pd

from pump_idf_rule_based.rules import RuleConfig, score_idf_text, is_pump_like_idf


def load_idf_module(script_path: str = "process_idf_to_excel-250801.py"):
    """
    复用已有的 IDF 处理脚本中的文件读取函数等工具。
    """
    module_name = "process_idf_to_excel_250801_for_rules"
    loader = SourceFileLoader(module_name, script_path)
    return loader.load_module()


def read_idf_lines(file_path: str) -> List[str]:
    """
    利用原脚本的 read_file_with_fallback_encodings，保证读取方式一致。
    """
    idf_module = load_idf_module()
    if hasattr(idf_module, "read_file_with_fallback_encodings"):
        lines = idf_module.read_file_with_fallback_encodings(file_path)
        if lines is None:
            raise IOError(f"无法读取文件（编码问题）: {file_path}")
        return lines

    # 兜底：简单按 utf-8/gbk 尝试
    for enc in ["utf-8", "gbk", "ISO-8859-1"]:
        try:
            with open(file_path, "r", encoding=enc) as f:
                return f.readlines()
        except UnicodeDecodeError:
            continue
    raise IOError(f"无法读取文件: {file_path}")


def detect_pump_like_idf_files(
    start_folder: str = ".", cfg: RuleConfig | None = None
) -> pd.DataFrame:
    """
    遍历指定目录下的所有 IDF 文件，基于“文本结构 & 关键字规则”判断是否为泵相关管线。

    返回:
        DataFrame，列包括：
          - 文件路径
          - 管线号（如果能解析到）
          - 规则得分
          - 各类关键字命中次数
          - 是否疑似泵管线 (is_pump_like)
    """
    idf_module = load_idf_module()
    if cfg is None:
        cfg = RuleConfig()

    records = []

    for root, _, files in os.walk(start_folder):
        for fname in sorted(files):
            if not fname.lower().endswith(".idf"):
                continue

            file_path = os.path.join(root, fname)
            try:
                lines = read_idf_lines(file_path)
            except Exception as e:
                print(f"[RuleDetect] 读取失败: {file_path} | {e}")
                continue

            # 尝试解析管线号
            pipeline_name = "UNKNOWN"
            if hasattr(idf_module, "parse_pipeline_info"):
                try:
                    info = idf_module.parse_pipeline_info(lines)
                    pipeline_name = info.get("name", "UNKNOWN")
                except Exception:
                    pass

            score_info = score_idf_text(lines, cfg)
            is_pump_flag = is_pump_like_idf(lines, cfg)

            records.append(
                {
                    "文件路径": os.path.relpath(file_path, start_folder),
                    "文件名": fname,
                    "管线号": pipeline_name,
                    "score": score_info["score"],
                    "suction_hits": score_info["suction_hits"],
                    "discharge_hits": score_info["discharge_hits"],
                    "pump_hits": score_info["pump_hits"],
                    "is_pump_like": is_pump_flag,
                }
            )

    df = pd.DataFrame(records)
    return df


def main():
    """
    示例入口：
      - 默认扫描当前目录及子目录的所有 .idf
      - 生成一个简单的 Excel 报表：rule_based_pump_idf_detection.xlsx
    你也可以手动修改 start_folder，仅扫描某个单元目录。
    """
    start_folder = "."  # 可以改为 "聚合车间IDF文件" 等
    cfg = RuleConfig()

    print(f"开始基于规则扫描 IDF 文件，起始目录: {os.path.abspath(start_folder)}")
    df = detect_pump_like_idf_files(start_folder, cfg)

    if df.empty:
        print("未找到任何 IDF 文件。")
        return

    # 按 score 从高到低排序，方便优先查看最像泵线的文件
    df = df.sort_values(by="score", ascending=False).reset_index(drop=True)

    output_excel = "rule_based_pump_idf_detection.xlsx"
    df.to_excel(output_excel, index=False)
    print(f"✓ 规则识别结果已保存到: {output_excel}")
    print("前若干条疑似泵管线文件预览：")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()



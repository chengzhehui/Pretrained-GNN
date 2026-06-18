import os
from importlib.machinery import SourceFileLoader

import pandas as pd


def load_idf_module(script_path: str = "process_idf_to_excel-250801.py"):
    """
    通过 SourceFileLoader 动态加载带有连字符的脚本文件，
    以便复用其中的 build_unit_level_graph 和 build_pipeline_level_pyg_data 函数。
    """
    module_name = "process_idf_to_excel_250801"
    loader = SourceFileLoader(module_name, script_path)
    return loader.load_module()


def build_pyg_dataset(
    unit_folder: str = "热媒站IDF文件",
    label_excel_path: str = "外部标注表.xlsx",
    output_dir: str = "gnn_datasets",
):
    """
    从指定单元文件夹读取全部 IDF，构建单元级连接点图，
    再结合外部标注表 (pipeline_name, label) 生成 PyTorch Geometric Data 列表并保存。

    标签约定（当前二分类）:
        0: 常规管线
        1: 地面泵设备进出口管线（不再区分进口/出口）
    """
    try:
        import torch
    except ImportError as e:
        raise ImportError(
            "未找到 torch，请先安装：pip install torch\n"
            "如需在 GPU 上训练，请根据显卡和 CUDA 版本选择合适的 PyTorch 安装命令。"
        ) from e

    # 动态加载 IDF 处理脚本
    idf_module = load_idf_module()

    if not hasattr(idf_module, "build_unit_level_graph") or not hasattr(
        idf_module, "build_pipeline_level_pyg_data"
    ):
        raise AttributeError(
            "process_idf_to_excel-250801.py 中未找到 "
            "`build_unit_level_graph` 或 `build_pipeline_level_pyg_data` 函数，"
            "请确认该脚本已按最新版本更新。"
        )

    unit_folder = os.path.abspath(unit_folder)
    if not os.path.isdir(unit_folder):
        raise FileNotFoundError(f"单元文件夹不存在: {unit_folder}")

    if not os.path.isfile(label_excel_path):
        raise FileNotFoundError(f"未找到外部标注表: {label_excel_path}")

    print(f"✓ 使用单元文件夹: {unit_folder}")
    print(f"✓ 读取标注表: {label_excel_path}")

    # 1. 构建单元级连接点图
    unit_graph, pipeline_infos = idf_module.build_unit_level_graph(unit_folder)
    print(
        f"✓ 单元级连接点图构建完成: 节点数={unit_graph.number_of_nodes()}, "
        f"边数={unit_graph.number_of_edges()}"
    )

    # 2. 读取外部标注表 (pipeline_name, label)
    df_labels = pd.read_excel(label_excel_path)
    if "pipeline_name" not in df_labels.columns or "label" not in df_labels.columns:
        raise ValueError("外部标注表必须包含 'pipeline_name' 和 'label' 两列。")

    # 转成字典：{pipeline_name -> label}
    pipeline_label_dict = {
        str(row["pipeline_name"]): int(row["label"])
        for _, row in df_labels.iterrows()
        if pd.notna(row["pipeline_name"])
    }

    print(f"✓ 从标注表中读取到 {len(pipeline_label_dict)} 条管线标签。")

    # 3. 按管线拆分子图并生成 PyG Data
    data_list = idf_module.build_pipeline_level_pyg_data(
        unit_graph, pipeline_label_dict=pipeline_label_dict
    )

    if not data_list:
        raise RuntimeError(
            "未生成任何 PyG Data 对象，请检查：\n"
            "1) 单元文件夹中是否存在有效 IDF 文件；\n"
            "2) 标注表中的 pipeline_name 是否与 IDF 内解析到的管线号一致。"
        )

    # 统计标签分布
    label_counts = {}
    for data in data_list:
        y = int(data.y.item())
        label_counts[y] = label_counts.get(y, 0) + 1

    print(f"✓ 共生成 {len(data_list)} 条管线子图数据。")
    print("✓ 标签分布:")
    for lbl, cnt in sorted(label_counts.items()):
        print(f"    label={lbl}: {cnt} 条")

    # 4. 保存到磁盘
    os.makedirs(output_dir, exist_ok=True)
    unit_name = os.path.basename(unit_folder.rstrip(os.sep))
    output_path = os.path.join(output_dir, f"{unit_name}_pipelines.pt")

    torch.save(data_list, output_path)
    print(f"✓ 数据集已保存到: {output_path}")

    return output_path


def main():
    # 默认使用聚合车间数据
    unit_folder = "聚合车间IDF文件"
    label_excel_path = "外部标注表-聚合车间.xlsx"
    output_dir = "gnn_datasets"

    build_pyg_dataset(unit_folder, label_excel_path, output_dir)


if __name__ == "__main__":
    main()



import os
import sys
from importlib.machinery import SourceFileLoader
from typing import List, Optional

import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

# 确保项目根目录在 sys.path 中
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pump_pipeline_recognition.config import default_config
from pump_pipeline_recognition.models.pipeline_classifier import PipelineGNN


def load_idf_module(script_path: str = "process_idf_to_excel-250801.py"):
    """
    动态加载 IDF 处理脚本，复用其中的图构建函数。
    """
    module_name = "process_idf_to_excel_250801"
    loader = SourceFileLoader(module_name, os.path.join(PROJECT_ROOT, script_path))
    return loader.load_module()


def load_trained_model(in_dim: int, num_classes: int, device: torch.device):
    """
    加载已经微调好的管线级 GNN 模型。
    """
    cfg = default_config
    model = PipelineGNN(in_dim=in_dim, num_classes=num_classes).to(device)

    model_path = os.path.join(PROJECT_ROOT, "gnn_models", "pipeline_gnn_finetuned.pt")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"未找到已训练模型: {model_path}\n"
            f"请先运行 pump_pipeline_recognition/training/finetune.py 完成训练。"
        )

    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"✓ 已加载训练模型: {model_path}")
    return model


def generate_prediction_report_for_labeled_dataset(
    dataset_path: str,
    output_path: str,
    batch_size: Optional[int] = None,
):
    """
    对已有带标签的数据集（如 聚合车间IDF文件_pipelines.pt）生成
    “管线预测对照表”（包含真实标签与预测结果）。
    """
    cfg = default_config
    if batch_size is None:
        batch_size = cfg.model.batch_size

    if not os.path.isfile(dataset_path):
        raise FileNotFoundError(f"未找到数据集: {dataset_path}")

    print(f"✓ 读取数据集: {dataset_path}")
    data_list: List = torch.load(dataset_path, weights_only=False)

    # 只保留有标签的数据
    labeled_data = [d for d in data_list if int(d.y.item()) >= 0]
    if not labeled_data:
        raise ValueError("数据集中没有有效标签（y < 0），无法生成对照表。")

    # 设备
    device_str = cfg.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("⚠ 未检测到可用的 CUDA，自动回退到 CPU。")
        device_str = "cpu"
    device = torch.device(device_str)
    print(f"✓ 使用设备: {device}")

    # 模型
    in_dim = labeled_data[0].x.size(-1)
    num_classes = int(
        max(int(d.y.item()) for d in labeled_data if int(d.y.item()) >= 0) + 1
    )
    model = load_trained_model(in_dim=in_dim, num_classes=num_classes, device=device)

    loader = DataLoader(labeled_data, batch_size=batch_size, shuffle=False)

    records = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch)
            probs = F.softmax(logits, dim=-1)
            preds = logits.argmax(dim=-1)

            # pipeline_name 在 Data 对象中是一个列表，DataLoader 会按图级聚合
            names = batch.pipeline_name

            for i in range(batch.num_graphs):
                name = str(names[i])
                y_true = int(batch.y[i].item())
                y_pred = int(preds[i].item())
                prob_pred = float(probs[i, y_pred].item())

                # 关注“泵线”这一类（label=1）的置信度；若为多类，可根据需要调整索引
                prob_class1 = float(probs[i, 1].item()) if probs.size(1) > 1 else prob_pred

                records.append(
                    {
                        "pipeline_name": name,
                        "label_true": y_true,
                        "label_pred": y_pred,
                        "prob_pred": prob_pred,
                        "prob_class1": prob_class1,
                        "correct": y_true == y_pred,
                    }
                )

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if output_path.lower().endswith(".xlsx"):
        df.to_excel(output_path, index=False)
    else:
        df.to_csv(output_path, index=False, encoding="utf-8-sig")

    acc = df["correct"].mean() if not df.empty else 0.0
    print(f"✓ 已生成管线预测对照表: {output_path}")
    print(f"整体准确率: {acc:.4f}")


def build_unlabeled_dataset_from_unit_folder(
    unit_folder: str, output_dir: str = "gnn_datasets"
):
    """
    针对“新单元”的 IDF 目录，仅基于 IDF 构建图与特征，
    不依赖外部标注表，生成一个未标注的数据集 .pt 文件。
    """
    idf_module = load_idf_module()
    unit_folder_abs = os.path.join(PROJECT_ROOT, unit_folder)
    if not os.path.isdir(unit_folder_abs):
        raise FileNotFoundError(f"单元文件夹不存在: {unit_folder_abs}")

    unit_graph, _ = idf_module.build_unit_level_graph(unit_folder_abs)
    print(
        f"✓ 新单元图构建完成: 节点数={unit_graph.number_of_nodes()}, "
        f"边数={unit_graph.number_of_edges()}"
    )

    # 不提供 label dict，则所有 y 将被置为 -1（未标注）
    data_list = idf_module.build_pipeline_level_pyg_data(
        unit_graph, pipeline_label_dict=None
    )

    if not data_list:
        raise RuntimeError("未生成任何管线子图，请检查新单元 IDF 数据是否正确。")

    os.makedirs(os.path.join(PROJECT_ROOT, output_dir), exist_ok=True)
    unit_name = os.path.basename(unit_folder_abs.rstrip(os.sep))
    output_path = os.path.join(
        PROJECT_ROOT, output_dir, f"{unit_name}_unlabeled_pipelines.pt"
    )
    torch.save(data_list, output_path)
    print(f"✓ 未标注数据集已保存到: {output_path}")
    return output_path


def predict_for_unlabeled_dataset(dataset_path: str, output_path: str):
    """
    使用已经训练好的模型，对未标注的数据集（新单元）进行预测，
    生成包含预测标签与置信度的结果表。
    """
    cfg = default_config

    if not os.path.isfile(dataset_path):
        raise FileNotFoundError(f"未找到未标注数据集: {dataset_path}")

    print(f"✓ 读取未标注数据集: {dataset_path}")
    data_list: List = torch.load(dataset_path, weights_only=False)

    if not data_list:
        raise ValueError("未标注数据集为空。")

    # 设备
    device_str = cfg.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("⚠ 未检测到可用的 CUDA，自动回退到 CPU。")
        device_str = "cpu"
    device = torch.device(device_str)
    print(f"✓ 使用设备: {device}")

    # 模型（使用与训练时相同的输入维度与类别数）
    in_dim = data_list[0].x.size(-1)
    # 二分类：0=常规管线，1=地面泵进出口管线
    num_classes = 2
    model = load_trained_model(in_dim=in_dim, num_classes=num_classes, device=device)

    loader = DataLoader(data_list, batch_size=cfg.model.batch_size, shuffle=False)

    records = []
    pipeline_label_dict = {}
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch)
            probs = F.softmax(logits, dim=-1)
            preds = logits.argmax(dim=-1)

            names = batch.pipeline_name

            for i in range(batch.num_graphs):
                name = str(names[i])
                y_pred = int(preds[i].item())
                prob_pred = float(probs[i, y_pred].item())

                records.append(
                    {
                        "pipeline_name": name,
                        "label_pred": y_pred,
                        "prob_pred": prob_pred,
                    }
                )
                # 用于后续三维拓扑图着色：记录每条管线的预测标签
                pipeline_label_dict[name] = y_pred

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if output_path.lower().endswith(".xlsx"):
        df.to_excel(output_path, index=False)
    else:
        df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"✓ 新单元预测结果已保存到: {output_path}")
    return pipeline_label_dict


def main():
    """
    示例入口：
    1）对聚合车间已有标注数据生成“管线预测对照表”
    2）对新的单元 IDF 目录进行预测（此处示例为“熔融结晶框架IDF文件”）
    """
    # 1. 对当前聚合车间数据生成预测对照表
    labeled_dataset = os.path.join(
        PROJECT_ROOT, "gnn_datasets", "聚合车间IDF文件_pipelines.pt"
    )
    report_output = os.path.join(
        PROJECT_ROOT, "results", "聚合车间_管线预测对照表.xlsx"
    )
    generate_prediction_report_for_labeled_dataset(
        dataset_path=labeled_dataset,
        output_path=report_output,
    )

    # 2. 对新的单元进行预测（此处示例为“热媒站IDF文件”）
    new_unit_folder = "聚合车间IDF文件"  # 相对于项目根目录
    unlabeled_dataset = build_unlabeled_dataset_from_unit_folder(new_unit_folder)
    new_unit_report = os.path.join(
        PROJECT_ROOT, "results", f"{os.path.basename(new_unit_folder)}_预测结果.xlsx"
    )
    pipeline_label_dict = predict_for_unlabeled_dataset(
        unlabeled_dataset, new_unit_report
    )

    # 3. 基于预测结果生成单元级三维拓扑图，并将预测为泵进/出口的管线高亮为红色
    idf_module = load_idf_module()
    unit_folder_abs = os.path.join(PROJECT_ROOT, new_unit_folder)
    unit_html = os.path.join(
        PROJECT_ROOT,
        "results",
        f"{os.path.basename(new_unit_folder)}_三维拓扑预测.html",
    )
    if hasattr(idf_module, "create_unit_topology_plot_with_pipeline_labels"):
        idf_module.create_unit_topology_plot_with_pipeline_labels(
            unit_folder_abs, pipeline_label_dict, unit_html, pump_label_value=1
        )
    else:
        print(
            "⚠ 当前 IDF 处理脚本中未找到 "
            "`create_unit_topology_plot_with_pipeline_labels` 函数，"
            "无法生成单元级三维拓扑预测图。"
        )


if __name__ == "__main__":
    main()



import os
import sys
import random
from typing import List

import torch
from torch import nn
from torch.optim import Adam
from torch_geometric.loader import DataLoader

# 确保项目根目录在 sys.path 中，方便直接运行本脚本
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pump_pipeline_recognition.config import default_config
from pump_pipeline_recognition.models.pipeline_classifier import PipelineGNN


def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_dataset(
    data_list: List, train_ratio: float = 0.6, val_ratio: float = 0.2
):
    """
    将 Data 列表随机划分为 train/val/test 三部分。
    """
    labeled_data = [d for d in data_list if int(d.y.item()) >= 0]
    if not labeled_data:
        raise ValueError("数据集中没有有效标签（y < 0），无法进行监督训练。")

    random.shuffle(labeled_data)
    n = len(labeled_data)
    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))
    n_test = max(1, n - n_train - n_val)

    train_data = labeled_data[:n_train]
    val_data = labeled_data[n_train : n_train + n_val]
    test_data = labeled_data[n_train + n_val : n_train + n_val + n_test]

    return train_data, val_data, test_data


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(logits, batch.y.view(-1))
            loss_sum += loss.item() * batch.num_graphs

            preds = logits.argmax(dim=-1)
            correct += (preds == batch.y.view(-1)).sum().item()
            total += batch.num_graphs

    avg_loss = loss_sum / max(1, total)
    acc = correct / max(1, total)
    return avg_loss, acc


def main():
    cfg = default_config
    set_seed(cfg.seed)

    # 构造数据集路径（相对于项目根目录）
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    # 如需切换到其他单元，只需修改这里的文件名，例如 "热媒站IDF文件_pipelines.pt"
    dataset_path = os.path.join(
        project_root, "gnn_datasets", "聚合车间IDF文件_pipelines.pt"
    )

    if not os.path.isfile(dataset_path):
        raise FileNotFoundError(
            f"未找到数据集文件: {dataset_path}\n"
            f"请先在项目根目录运行 build_pyg_dataset_from_idf.py 生成该文件。"
        )

    print(f"✓ 读取数据集: {dataset_path}")
    # PyTorch 2.6 之后 torch.load 默认 weights_only=True，这里需要完整反序列化 Data 对象
    data_list = torch.load(dataset_path, weights_only=False)

    train_data, val_data, test_data = split_dataset(data_list)
    print(
        f"数据集划分: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}"
    )

    batch_size = cfg.model.batch_size
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    # 确定设备
    device_str = cfg.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("⚠ 未检测到可用的 CUDA，自动回退到 CPU。")
        device_str = "cpu"
    device = torch.device(device_str)
    print(f"✓ 使用设备: {device}")

    # 模型初始化
    in_dim = train_data[0].x.size(-1)
    num_classes = int(
        max(int(d.y.item()) for d in data_list if int(d.y.item()) >= 0) + 1
    )
    model = PipelineGNN(in_dim=in_dim, num_classes=num_classes).to(device)

    optimizer = Adam(
        model.parameters(),
        lr=cfg.model.learning_rate,
        weight_decay=cfg.model.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state = None

    print("开始微调训练（仅监督学习）...")
    for epoch in range(1, cfg.model.finetune_epochs + 1):
        model.train()
        epoch_loss = 0.0
        total_graphs = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(logits, batch.y.view(-1))
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * batch.num_graphs
            total_graphs += batch.num_graphs

        avg_train_loss = epoch_loss / max(1, total_graphs)
        val_loss, val_acc = evaluate(model, val_loader, device)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()

        if epoch % 5 == 0 or epoch == 1 or epoch == cfg.model.finetune_epochs:
            print(
                f"[Epoch {epoch:03d}] "
                f"train_loss={avg_train_loss:.4f}  "
                f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"
            )

    # 使用验证集上最优模型，评估测试集
    if best_state is not None:
        model.load_state_dict(best_state)
    test_loss, test_acc = evaluate(model, test_loader, device)
    print(f"测试集结果: loss={test_loss:.4f}, acc={test_acc:.4f}")

    # 保存最终模型
    output_dir = os.path.join(project_root, "gnn_models")
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "pipeline_gnn_finetuned.pt")
    torch.save(model.state_dict(), model_path)
    print(f"✓ 模型已保存到: {model_path}")


if __name__ == "__main__":
    main()



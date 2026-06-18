import torch
import torch.nn as nn
from torch_geometric.nn import GATConv, global_mean_pool

from pump_pipeline_recognition.config import default_config


class PipelineGNN(nn.Module):
    """
    基于 GAT 的简单管线级图分类模型：
    - 输入：节点特征 x，边索引 edge_index
    - 输出：每条管线图的类别
      当前推荐二分类含义:
        0 = 常规管线
        1 = 地面泵设备进出口管线
    """

    def __init__(self, in_dim: int, num_classes: int = 2):
        super().__init__()
        cfg = default_config.model

        hidden_dim = cfg.hidden_dim
        num_layers = cfg.num_layers
        num_heads = cfg.num_heads
        dropout = cfg.dropout

        layers = []

        # 第一层 GAT
        layers.append(
            GATConv(
                in_channels=in_dim,
                out_channels=hidden_dim // num_heads,
                heads=num_heads,
                dropout=dropout,
            )
        )

        # 中间层
        for _ in range(num_layers - 2):
            layers.append(
                GATConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim // num_heads,
                    heads=num_heads,
                    dropout=dropout,
                )
            )

        # 最后一层 GAT（不再多头拼接，直接输出 hidden_dim）
        layers.append(
            GATConv(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                heads=1,
                dropout=dropout,
            )
        )

        self.gnn_layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(dropout)

        # 图级读出 + 分类头
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x, edge_index, batch):
        h = x
        for layer in self.gnn_layers:
            h = layer(h, edge_index)
            h = torch.relu(h)
            h = self.dropout(h)

        # 图级池化：对每条管线图的节点做 mean pooling
        hg = global_mean_pool(h, batch)
        out = self.mlp(hg)
        return out


__all__ = ["PipelineGNN"]



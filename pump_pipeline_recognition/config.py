# -*- coding: utf-8 -*-
"""
配置文件：化工管道地面泵进出口管线识别系统
"""

from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class DataConfig:
    """数据配置"""
    # IDF/PCF文件路径
    idf_dir: str = "./data/idf_files"
    pcf_dir: str = "./data/pcf_files"
    
    # NWD模型路径
    nwd_dir: str = "./data/nwd_models"
    
    # 材料表路径
    material_table_path: str = "./data/material_tables"
    
    # 输出路径
    output_dir: str = "./output"
    graph_cache_dir: str = "./cache/graphs"


@dataclass
class FeatureConfig:
    """特征配置"""
    # 语义特征
    semantic_dim: int = 64  # 语义特征向量维度
    
    # 管道构件类型编码
    component_types: List[str] = field(default_factory=lambda: [
        'PIPE',      # 直管
        'ELBOW',     # 弯头
        'TEE',       # 三通
        'REDUCER',   # 大小头
        'FLANGE',    # 法兰
        'VALVE',     # 阀门
        'PUMP',      # 泵
        'EQUIPMENT', # 设备
        'GASKET',    # 垫片
        'BOLT',      # 螺栓
        'CAP',       # 管帽
        'COUPLING',  # 接头
        'INSTRUMENT',# 仪表
        'SUPPORT',   # 支架
        'OTHER'      # 其他
    ])
    
    # 泵类型编码
    pump_types: List[str] = field(default_factory=lambda: [
        'CENTRIFUGAL',   # 离心泵
        'POSITIVE',      # 容积泵
        'RECIPROCATING', # 往复泵
        'ROTARY',        # 旋转泵
        'SUBMERSIBLE',   # 潜水泵
        'GROUND',        # 地面泵
        'OTHER'
    ])
    
    # 空间特征
    spatial_dim: int = 32  # 空间特征向量维度
    spatial_radius: float = 0.3  # 局部空间关系半径（米）
    normalize_coords: bool = True  # 是否归一化坐标
    
    # 拓扑特征
    topology_dim: int = 32  # 拓扑特征向量维度
    max_hops: int = 3  # 最大跳数
    
    # 融合特征
    fused_dim: int = 128  # 融合后特征维度


@dataclass
class GraphConfig:
    """图构建配置"""
    # 节点类型
    node_types: List[str] = field(default_factory=lambda: [
        'component',  # 管道构件
        'pump',       # 泵设备
        'equipment',  # 其他设备
        'weld'        # 焊口
    ])
    
    # 边类型
    edge_types: List[str] = field(default_factory=lambda: [
        'physical_connect',  # 物理连接
        'spatial_near',      # 空间邻近
        'same_line',         # 同一管线
        'inlet',             # 进口连接
        'outlet'             # 出口连接
    ])
    
    # 是否构建异构图
    heterogeneous: bool = False  # 论文发现同构图效果更好
    
    # 添加自环
    add_self_loops: bool = True
    
    # 双向边
    bidirectional: bool = True


@dataclass
class ModelConfig:
    """模型配置"""
    # 模型类型
    model_type: str = "GAT"  # GAT效果最佳
    
    # 网络结构
    hidden_dim: int = 256
    num_layers: int = 3
    num_heads: int = 4  # GAT注意力头数
    dropout: float = 0.1
    
    # 预训练配置
    pretrain_epochs: int = 100
    mask_ratio: float = 0.5  # 节点掩码比例
    
    # 微调配置
    finetune_epochs: int = 50
    
    # 优化器
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    
    # 批次大小
    batch_size: int = 32


@dataclass
class PumpRecognitionConfig:
    """泵识别专用配置"""
    # 泵进出口判别规则
    inlet_indicators: List[str] = field(default_factory=lambda: [
        'SUCTION',   # 吸入
        'INLET',     # 进口
        'IN',
        'S'          # Suction缩写
    ])
    
    outlet_indicators: List[str] = field(default_factory=lambda: [
        'DISCHARGE', # 排出
        'OUTLET',    # 出口
        'OUT',
        'D'          # Discharge缩写
    ])
    
    # 典型泵进出口管径关系
    # 通常进口管径 >= 出口管径
    inlet_outlet_diameter_ratio_min: float = 0.8
    inlet_outlet_diameter_ratio_max: float = 1.5
    
    # 进出口高度差异（出口通常高于进口）
    height_diff_threshold: float = 0.1  # 米
    
    # 分类置信度阈值
    confidence_threshold: float = 0.8


@dataclass
class Config:
    """总配置"""
    data: DataConfig = field(default_factory=DataConfig)
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    pump: PumpRecognitionConfig = field(default_factory=PumpRecognitionConfig)
    
    # 全局设置
    seed: int = 42
    device: str = "cuda"  # cuda or cpu
    num_workers: int = 4


# 默认配置实例
default_config = Config()


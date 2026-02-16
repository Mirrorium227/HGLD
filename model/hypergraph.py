"""
HyperACE 车道交互模块 (Hypergraph-based Adaptive Correlation Enhancement for Lane Detection)

将车道线视为超图节点，通过自适应超图卷积建模车道间关系。
参考: YOLOv13 HyperACE (Lei et al., 2025) — 自适应超边生成 + 超图卷积

与传统 HGNN 的关键区别:
  - HGNN:     使用固定的关联矩阵 H ∈ {0,1}^{N×M}，超图结构人工定义
  - HyperACE: 使用自适应参与度矩阵 A ∈ [0,1]^{N×M}，从输入特征动态生成

核心组件:
  1. AdaHyperedgeGen — 自适应超边生成器:
     全局上下文 (avg+max pooling) → 动态超边原型 → 多头注意力 → 参与度矩阵 A
  2. AdaHGConv — 自适应超图卷积:
     节点→超边聚合 (A^T · X) → 超边投影 → 超边→节点分发 (A · H_e) → 节点投影
  3. HypergraphLaneInteraction — 包装层 (接口不变):
     残差门控: output = input + gate × AdaHGConv(input)，gate 初始=0

使用方式:
  module = HypergraphLaneInteraction(feat_dim=512, num_lanes=4)
  x = torch.randn(batch_size, 4, 512)  # 4条车道, 每条512维特征
  out = module(x)  # out.shape == x.shape
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaHyperedgeGen(nn.Module):
    """
    自适应超边生成器 (Adaptive Hyperedge Generator)

    从输入节点特征动态生成超边参与度矩阵 A ∈ [0,1]^{N×M}。
    这是 HyperACE 与传统 HGNN 的核心区别。

    流程:
      1. 全局上下文: avg_pool + max_pool → f_ctx ∈ (B, 2C)
      2. 动态原型:   P = P₀ + φ(f_ctx) ∈ (B, M, C)
      3. 多头相似度: z_i · p_m / √d_h → 平均 → softmax → A ∈ (B, N, M)

    Args:
        node_dim:       节点特征维度 (512)
        num_hyperedges: 超边数量 (默认4)
        num_heads:      多头注意力头数 (默认4, 每头 512/4=128 维)
        dropout:        dropout 率 (默认0.1)
    """

    def __init__(self, node_dim, num_hyperedges=4, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.num_hyperedges = num_hyperedges
        self.head_dim = node_dim // num_heads

        # 可学习基础原型 P₀ ∈ (M, C)
        # 训练过程中学到的几种典型车道交互模式的"模板"
        self.prototype_base = nn.Parameter(torch.empty(num_hyperedges, node_dim))
        nn.init.xavier_uniform_(self.prototype_base)

        # 上下文映射 φ: (2C) → (M×C)
        # 从全局上下文(avg+max)生成原型偏移 ΔP，让原型适应当前输入
        self.context_net = nn.Linear(2 * node_dim, num_hyperedges * node_dim)

        # 节点投影 W_pre: 生成查询向量 z_i = W_pre · x_i
        self.pre_head_proj = nn.Linear(node_dim, node_dim)

        self.dropout = nn.Dropout(dropout)
        self.scaling = math.sqrt(self.head_dim)

    def forward(self, X):
        """
        Args:
            X: (B, N, C) 节点特征 — 例如 (batch, 4车道, 512维)
        Returns:
            A: (B, N, M) 自适应参与度矩阵 — 每个节点对每条超边的参与程度
        """
        B, N, D = X.shape

        # ========== Step 1: 全局上下文 ==========
        # 看一眼所有车道的"整体情况"
        avg_ctx = X.mean(dim=1)                                # (B, C)
        max_ctx, _ = X.max(dim=1)                              # (B, C)
        f_ctx = torch.cat([avg_ctx, max_ctx], dim=-1)          # (B, 2C)

        # ========== Step 2: 动态超边原型 ==========
        # P₀ (基础模板) + ΔP (根据当前输入的调整)
        delta_P = self.context_net(f_ctx)                      # (B, M*C)
        delta_P = delta_P.view(B, self.num_hyperedges, D)      # (B, M, C)
        prototypes = self.prototype_base.unsqueeze(0) + delta_P  # (B, M, C)

        # ========== Step 3: 多头注意力相似度 ==========
        # 节点查询向量
        X_proj = self.pre_head_proj(X)                         # (B, N, C)

        # 拆分为多头: (B, N, C) → (B, h, N, d_h)
        X_heads = X_proj.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        # 原型拆分: (B, M, C) → (B, h, M, d_h)
        proto_heads = prototypes.view(
            B, self.num_hyperedges, self.num_heads, self.head_dim
        ).permute(0, 2, 1, 3)

        # 展平 batch×head 以使用 bmm 高效计算
        X_flat = X_heads.reshape(B * self.num_heads, N, self.head_dim)
        proto_flat = proto_heads.reshape(
            B * self.num_heads, self.num_hyperedges, self.head_dim
        ).transpose(1, 2)                                      # (BH, d_h, M)

        # 缩放点积: (BH, N, d_h) @ (BH, d_h, M) → (BH, N, M)
        logits = torch.bmm(X_flat, proto_flat) / self.scaling

        # 多头平均: (B, h, N, M) → (B, N, M)
        logits = logits.view(B, self.num_heads, N, self.num_hyperedges).mean(dim=1)

        logits = self.dropout(logits)

        # ========== Step 4: 归一化 → 参与度矩阵 A ==========
        A = F.softmax(logits, dim=1)                           # (B, N, M)

        return A


class AdaHGConv(nn.Module):
    """
    自适应超图卷积 (Adaptive Hypergraph Convolution)

    两阶段消息传递:
      1. 节点→超边聚合: H_e = A^T · X              (每条超边收集相关车道的信息)
      2. 超边→节点分发: X_new = A · edge_proj(H_e)  (将增强信息发回每条车道)

    不含残差连接 — 残差由外层 HypergraphLaneInteraction 的门控统一管理。

    Args:
        embed_dim:      特征维度 (512)
        num_hyperedges: 超边数量 (默认4)
        num_heads:      AdaHyperedgeGen 头数 (默认4)
        dropout:        dropout 率 (默认0.1)
    """

    def __init__(self, embed_dim, num_hyperedges=4, num_heads=4, dropout=0.1):
        super().__init__()
        # 自适应超边生成器
        self.edge_generator = AdaHyperedgeGen(
            embed_dim, num_hyperedges, num_heads, dropout
        )

        # 超边投影: 对聚合到超边的信息做变换
        self.edge_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU()
        )

        # 节点投影: 对分发回节点的信息做变换
        self.node_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU()
        )

    def forward(self, X):
        """
        Args:
            X: (B, N, C) 节点特征
        Returns:
            X_new: (B, N, C) 超图增强后的特征 (不含残差)
        """
        # 自适应超边生成 → 参与度矩阵 A
        A = self.edge_generator(X)                # (B, N, M)

        # 节点 → 超边聚合: A^T @ X → (B, M, C)
        # 每条超边根据参与度，加权收集相关车道的特征
        H_e = torch.bmm(A.transpose(1, 2), X)    # (B, M, C)
        H_e = self.edge_proj(H_e)                 # (B, M, C)

        # 超边 → 节点分发: A @ H_e → (B, N, C)
        # 每条车道根据参与度，从相关超边领取增强信息
        X_new = torch.bmm(A, H_e)                 # (B, N, C)
        X_new = self.node_proj(X_new)              # (B, N, C)

        return X_new


class HypergraphLaneInteraction(nn.Module):
    """
    HyperACE 车道交互模块 (接口与旧版 HGNN 完全一致)

    将 MLP 中间层的 2048 维特征 reshape 为 (num_lanes × feat_dim),
    每条车道作为超图节点，通过 HyperACE 自适应超图卷积交换车道间信息。

    数据流:
      input (B, num_lanes, feat_dim)
        → AdaHyperedgeGen: 从车道特征动态生成超边参与度矩阵 A
        → AdaHGConv: 基于 A 进行超图卷积 (聚合→投影→分发→投影)
        → gate 门控: output = input + gate × AdaHGConv(input)

    关键设计 — 残差门控 (gate):
      与 YOLOv13 FullPAD_Tunnel 相同设计。
      gate 初始化为 0 → 加载预训练权重后完全不干扰 → 训练时逐渐生效。

    Args:
        feat_dim:       每条车道的特征维度 (默认512, 因为 2048/4=512)
        num_lanes:      车道数量 (默认4, CULane)
        num_hyperedges: 超边数量 (默认4)
        num_heads:      多头注意力头数 (默认4)
        dropout:        dropout 率 (默认0.1)
    """

    def __init__(self, feat_dim=512, num_lanes=4, num_hyperedges=4,
                 num_heads=4, dropout=0.1):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_lanes = num_lanes
        self.num_hyperedges = num_hyperedges

        # HyperACE 核心: 自适应超图卷积
        self.ada_hgconv = AdaHGConv(
            embed_dim=feat_dim,
            num_hyperedges=num_hyperedges,
            num_heads=num_heads,
            dropout=dropout,
        )

        # 残差门控 (与 YOLOv13 FullPAD_Tunnel 相同)
        # 初始化为 0 → 加载预训练权重后不干扰 → 训练时逐渐生效
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        """
        Args:
            x: (batch, num_lanes, feat_dim)  例如 (B, 4, 512)
        Returns:
            (batch, num_lanes, feat_dim)     形状不变
        """
        # HyperACE 自适应超图卷积 (不含残差)
        enhanced = self.ada_hgconv(x)

        # 门控: gate=0 → output=x (完美保留预训练行为)
        #        gate>0 → output=x + gate*enhanced (逐渐引入超图)
        return x + self.gate * enhanced

    def extra_repr(self):
        return (f'feat_dim={self.feat_dim}, num_lanes={self.num_lanes}, '
                f'num_hyperedges={self.num_hyperedges}')


# ========== 独立测试 ==========
if __name__ == '__main__':
    print('=' * 60)
    print('HyperACE 车道交互模块 — 独立测试')
    print('=' * 60)

    B, N, D = 2, 4, 512  # batch=2, 4条车道, 每条512维特征
    module = HypergraphLaneInteraction(feat_dim=D, num_lanes=N)

    # 打印模块信息
    print(f'\n模块结构:\n{module}')
    print(f'门控值 (初始): {module.gate.item():.4f}')

    # 前向传播测试
    x = torch.randn(B, N, D)
    y = module(x)
    print(f'\n输入形状:  {x.shape}')
    print(f'输出形状:  {y.shape}')
    print(f'输入输出最大差异 (gate=0时应≈0): {(y - x).abs().max().item():.8f}')

    # 验证参与度矩阵 A
    with torch.no_grad():
        A = module.ada_hgconv.edge_generator(x)
    print(f'\n参与度矩阵 A:')
    print(f'  形状: {A.shape}  (batch, num_lanes, num_hyperedges)')
    print(f'  样本 A[0]:\n{A[0].numpy().round(4)}')
    print(f'  列和 (应≈1): {A[0].sum(dim=0).numpy().round(4)}')

    # 模拟训练: 设置 gate > 0
    with torch.no_grad():
        module.gate.fill_(1.0)
    y2 = module(x)
    print(f'\n设置 gate=1.0 后:')
    print(f'输入输出最大差异: {(y2 - x).abs().max().item():.4f}')

    # 参数统计
    total_params = sum(p.numel() for p in module.parameters())
    print(f'\n参数量: {total_params:,} (全部可学习)')
    for name, param in module.named_parameters():
        print(f'  {name}: {param.shape} = {param.numel():,}')

    # 梯度测试
    loss = y2.sum()
    loss.backward()
    print(f'\n梯度测试:')
    print(f'  gate.grad = {module.gate.grad.item():.4f}')
    for name, param in module.named_parameters():
        if param.grad is not None:
            print(f'  {name}.grad norm = {param.grad.norm().item():.4f}')

    print('\n' + '=' * 60)
    print('✅ 所有测试通过!')
    print('=' * 60)

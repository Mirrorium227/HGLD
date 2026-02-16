import torch
from model.backbone import resnet
import numpy as np
from utils.common import initialize_weights
from model.seg_model import SegHead
from model.layer import CoordConv
from model.hypergraph import HypergraphLaneInteraction

# 算法核心思想：
# 1. 将车道线检测转化为 "行-列双向的序数分类问题"
# 2. 使用混合锚点机制：
#    行锚点：预定义若干水平线（如72条），在每条线上预测车道的x坐标
#    列锚点：预定义若干垂直线（如81条），在每条线上预测车道的y坐标
# 3. 序数分类：将连续坐标离散化为网格单元，然后进行分类预测
# 4. 双向互补：行锚点适合竖直车道，列锚点适合弯曲车道

class parsingNet(torch.nn.Module):
    """
    UFLD V2 车道线检测网络
    
    参数说明(以CULane配置为例):
        pretrained: 是否使用ImageNet预训练的backbone
        backbone: 主干网络类型 ('18','34','50'等)
        
        行方向锚点配置
        num_grid_row: 行方向的网格单元数(CULane: 200)
                     用于将x坐标离散化为200个bin进行分类
        num_cls_row: 行锚点的数量(CULane: 72)
                    即在图像上预定义72条水平线
        num_lane_on_row: 每个行锚点上检测的车道数(CULane: 4)
        
        列方向锚点配置
        num_grid_col: 列方向的网格单元数(CULane: 100)
        num_cls_col: 列锚点的数量(CULane: 81)
        num_lane_on_col: 每个列锚点上检测的车道数(CULane: 4)
        
        其他配置
        use_aux: 是否使用辅助分割头(提升特征表达)
        input_height: 输入图像高度(CULane: 320)
        input_width: 输入图像宽度(CULane: 1600)
        fc_norm: 全连接层前是否使用LayerNorm
    """
    def __init__(self, pretrained=True, backbone='50', num_grid_row = None, num_cls_row = None, num_grid_col = None, num_cls_col = None, num_lane_on_row = None, num_lane_on_col = None, use_aux=False,input_height = None, input_width = None, fc_norm = False, use_hypergraph = False):
        super(parsingNet, self).__init__()
        # 保存配置参数
        self.num_grid_row = num_grid_row        # 行方向网格数：200
        self.num_cls_row = num_cls_row          # 行锚点数：72
        self.num_grid_col = num_grid_col        # 列方向网格数：100
        self.num_cls_col = num_cls_col          # 列锚点数：81
        self.num_lane_on_row = num_lane_on_row  # 行上车道数：4
        self.num_lane_on_col = num_lane_on_col  # 列上车道数：4
        self.use_aux = use_aux
        
        # 计算MLP输出维度：网络最终需要预测4个分支的输出
        # dim1: 行方向位置预测的维度
        #       = 200 (网格数) × 72 (行锚点) × 4 (车道数) = 57,600
        #       含义：对于72个行锚点，每个锚点上的4条车道，都要在200个网格中分类
        self.dim1 = self.num_grid_row * self.num_cls_row * self.num_lane_on_row
        
        # dim2: 列方向位置预测的维度
        #       = 100 × 81 × 4 = 32,400
        self.dim2 = self.num_grid_col * self.num_cls_col * self.num_lane_on_col
        
        # dim3: 行方向存在性预测的维度
        #       = 2 (二分类：存在/不存在) × 72 × 4 = 576
        #       含义：判断每个行锚点上的每条车道是否存在
        self.dim3 = 2 * self.num_cls_row * self.num_lane_on_row
        
        # dim4: 列方向存在性预测的维度
        #       = 2 × 81 × 4 = 648
        self.dim4 = 2 * self.num_cls_col * self.num_lane_on_col
        
        # total_dim: MLP最终输出的总维度
        #           = 57,600 + 32,400 + 576 + 648 = 91,224
        self.total_dim = self.dim1 + self.dim2 + self.dim3 + self.dim4
        # MLP的中间层维度
        mlp_mid_dim = 2048
        
        # 计算展平后的特征维度
        # backbone输出特征图降采样32倍，池化后通道数为8
        # 例如：320×1600 输入 -> 10×50 特征图 -> 8×10×50 = 4000维
        self.input_dim = input_height // 32 * input_width // 32 * 8

        # 主干网络：ResNet（提取视觉特征）
        self.model = resnet(backbone, pretrained=pretrained)

        # 实验性的池化方法（被注释）
        # self.pool = torch.nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        # self.pool = torch.nn.AdaptiveMaxPool2d(1)  # 全局最大池化

        # 坐标编码实验（被注释）：为特征图添加位置信息
        # self.register_buffer('coord', torch.stack([torch.linspace(0.5,9.5,10).view(-1,1).repeat(1,50), torch.linspace(0.5,49.5,50).repeat(10,1)]).view(1,2,10,50))

        # 分类头：MLP将展平特征映射到预测输出
        # 结构：[可选LayerNorm] -> Linear(4000->2048) -> ReLU -> [超图交互] -> Linear(2048->91224)
        # 使用ModuleList替代Sequential，以便在中间插入超图模块
        # 注意：ModuleList的state_dict key与Sequential完全相同(cls.0, cls.1...)，预训练权重可直接加载
        self.cls = torch.nn.ModuleList([
            torch.nn.LayerNorm(self.input_dim) if fc_norm else torch.nn.Identity(),
            torch.nn.Linear(self.input_dim, mlp_mid_dim),      # 第一层全连接
            torch.nn.ReLU(),                                    # 激活函数
            torch.nn.Linear(mlp_mid_dim, self.total_dim),      # 第二层全连接，输出所有预测
        ])
        
        # 超图车道交互模块（可选）
        # 在MLP中间层(2048维)将特征reshape为(num_lanes × feat_per_lane)
        # 通过超图卷积让车道之间交换信息，再reshape回去
        self.use_hypergraph = use_hypergraph
        self.mlp_mid_dim = mlp_mid_dim
        if use_hypergraph:
            self.num_lanes_hg = num_lane_on_row  # 超图节点数 = 车道数 (CULane=4)
            self.lane_feat_dim = mlp_mid_dim // self.num_lanes_hg  # 每条车道的特征维度 (2048/4=512)
            assert mlp_mid_dim % self.num_lanes_hg == 0, \
                f'mlp_mid_dim({mlp_mid_dim}) 必须能被 num_lanes({self.num_lanes_hg}) 整除'
            self.hypergraph = HypergraphLaneInteraction(
                feat_dim=self.lane_feat_dim,
                num_lanes=self.num_lanes_hg,
            )
        
        # 池化层：用1×1卷积降低特征维度
        # ResNet18/34: 512通道 -> 8通道
        # ResNet50及以上: 2048通道 -> 8通道
        # 目的：减少后续MLP的计算量，同时保留空间信息
        self.pool = torch.nn.Conv2d(512,8,1) if backbone in ['34','18', '34fca'] else torch.nn.Conv2d(2048,8,1)
        
        # 辅助分割头（可选）：额外的监督信号，帮助backbone学习更好的特征
        if self.use_aux:
            self.seg_head = SegHead(backbone, num_lane_on_row + num_lane_on_col)
        
        # 初始化分类头的权重
        initialize_weights(self.cls)
    def forward(self, x):
        """
        前向传播
        
        输入:
            x: [B, 3, 320, 1600] - 批量输入图像
        
        输出:
            pred_dict: 包含4个预测分支的字典
                loc_row: [B, 200, 72, 4] - 行方向位置（200个网格分类）
                loc_col: [B, 100, 81, 4] - 列方向位置（100个网格分类）
                exist_row: [B, 2, 72, 4] - 行方向存在性（二分类）
                exist_col: [B, 2, 81, 4] - 列方向存在性（二分类）
        """
        # 步骤1: 特征提取
        # x2: [B, C2, H/8, W/8]   - 浅层特征（用于辅助分割）
        # x3: [B, C3, H/16, W/16] - 中层特征（用于辅助分割）
        # fea: [B, 512/2048, H/32, W/32] - 深层特征，例如 [B, 512, 10, 50]
        x2, x3, fea = self.model(x)
        
        # 如果使用辅助分割头，提取分割结果（训练时用于额外监督）
        if self.use_aux:
            seg_out = self.seg_head(x2, x3, fea)
        
        # 步骤2: 特征降维
        # 使用1×1卷积将通道数降至8: [B, 512, 10, 50] -> [B, 8, 10, 50]
        fea = self.pool(fea)
        
        # （被注释）添加坐标编码的实验代码
        # fea = torch.cat([fea, self.coord.repeat(fea.shape[0],1,1,1)], dim = 1)
        
        # 步骤3: 展平并通过MLP分类（含超图交互）
        # 展平空间维度: [B, 8, 10, 50] -> [B, 4000]
        fea = fea.view(-1, self.input_dim)
        
        # MLP预测（含超图）: [B, 4000] -> [B, 91224]
        out = self._mlp_forward(fea)

        # 步骤4: 将输出切分并重塑为预测分支
        # MLP输出 [B, 91224] 按顺序包含：
        # [0:57600]              -> 行方向位置
        # [57600:90000]          -> 列方向位置
        # [90000:90576]          -> 行方向存在性
        # [90576:91224]          -> 列方向存在性
        
        pred_dict = {
            # loc_row: [B, 57600] -> [B, 200, 72, 4]
            # 含义：对于72个行锚点，每个锚点上的4条车道，在200个网格中的分类logits
            'loc_row': out[:, :self.dim1].view(-1, self.num_grid_row, self.num_cls_row, self.num_lane_on_row), 
            
            # loc_col: [B, 32400] -> [B, 100, 81, 4]
            # 含义：对于81个列锚点，每个锚点上的4条车道，在100个网格中的分类logits
            'loc_col': out[:, self.dim1:self.dim1+self.dim2].view(-1, self.num_grid_col, self.num_cls_col, self.num_lane_on_col),
            
            # exist_row: [B, 576] -> [B, 2, 72, 4]
            # 含义：对于72个行锚点，每个锚点上的4条车道，是否存在的二分类logits
            'exist_row': out[:, self.dim1+self.dim2:self.dim1+self.dim2+self.dim3].view(-1, 2, self.num_cls_row, self.num_lane_on_row), 
            
            # exist_col: [B, 648] -> [B, 2, 81, 4]
            # 含义：对于81个列锚点，每个锚点上的4条车道，是否存在的二分类logits
            'exist_col': out[:, -self.dim4:].view(-1, 2, self.num_cls_col, self.num_lane_on_col)
        }
        
        # 如果使用辅助分割，添加到输出字典
        if self.use_aux:
            pred_dict['seg_out'] = seg_out
        
        return pred_dict

    def forward_tta(self, x):
        """
        测试时增强的前向传播
        原理：通过对特征图进行4个方向的平移（左、右、上、下）
        生成5个增强版本（原始+4个平移），增加预测的鲁棒性
        
        这个方法仅在测试时使用，训练时没有发现调用
        """
        # 特征提取（同forward）
        x2, x3, fea = self.model(x)

        # 降维池化: [B, 512/2048, 10, 50] -> [B, 8, 10, 50]
        pooled_fea = self.pool(fea)
        n, c, h, w = pooled_fea.shape  # n=batch_size, c=8, h=10, w=50

        # 创建4个方向的平移增强版本
        left_pooled_fea = torch.zeros_like(pooled_fea)   # 左移：模拟相机向右偏移
        right_pooled_fea = torch.zeros_like(pooled_fea)  # 右移：模拟相机向左偏移
        up_pooled_fea = torch.zeros_like(pooled_fea)     # 上移：模拟相机向下偏移
        down_pooled_fea = torch.zeros_like(pooled_fea)   # 下移：模拟相机向上偏移

        # 左移：将特征图向左平移1个像素
        # 例如：原始第1列移到第0列，原始第2列移到第1列...
        # 最右侧用平均值填充（避免出现空白）
        left_pooled_fea[:, :, :, :w-1] = pooled_fea[:, :, :, 1:]
        left_pooled_fea[:, :, :, -1] = pooled_fea.mean(-1)
        
        # 右移：将特征图向右平移1个像素
        # 最左侧用平均值填充
        right_pooled_fea[:, :, :, 1:] = pooled_fea[:, :, :, :w-1]
        right_pooled_fea[:, :, :, 0] = pooled_fea.mean(-1)

        # 上移：将特征图向上平移1个像素
        # 最下侧用平均值填充
        up_pooled_fea[:, :, :h-1, :] = pooled_fea[:, :, 1:, :]
        up_pooled_fea[:, :, -1, :] = pooled_fea.mean(-2)

        # 下移：将特征图向下平移1个像素
        # 最上侧用平均值填充
        down_pooled_fea[:, :, 1:, :] = pooled_fea[:, :, :h-1, :]
        down_pooled_fea[:, :, 0, :] = pooled_fea.mean(-2)
        
        # 合并5个版本并进行批量预测
        # 沿batch维度拼接：[B, 8, 10, 50] × 5 -> [5B, 8, 10, 50]
        # 效果：一次性处理5个增强版本
        fea = torch.cat([pooled_fea, left_pooled_fea, right_pooled_fea, up_pooled_fea, down_pooled_fea], dim=0)
        
        # 展平：[5B, 8, 10, 50] -> [5B, 4000]
        fea = fea.view(-1, self.input_dim)

        # MLP预测（含超图）：[5B, 4000] -> [5B, 91224]
        out = self._mlp_forward(fea)

        # 切分输出（同forward），但现在batch维度是5B
        # 返回的每个张量第一维是5B，包含原始+4个增强版本的预测
        return {
            'loc_row': out[:, :self.dim1].view(-1, self.num_grid_row, self.num_cls_row, self.num_lane_on_row), 
            'loc_col': out[:, self.dim1:self.dim1+self.dim2].view(-1, self.num_grid_col, self.num_cls_col, self.num_lane_on_col),
            'exist_row': out[:, self.dim1+self.dim2:self.dim1+self.dim2+self.dim3].view(-1, 2, self.num_cls_row, self.num_lane_on_row), 
            'exist_col': out[:, -self.dim4:].view(-1, 2, self.num_cls_col, self.num_lane_on_col)
        }

    def _mlp_forward(self, fea):
        """
        MLP分类头前向传播（含超图交互）
        
        数据流:
          fea [B, 4000]
          → LayerNorm/Identity
          → Linear(4000→2048) → ReLU
          → [超图: reshape为(B,4,512) → 超图卷积 → reshape回(B,2048)]
          → Linear(2048→91224)
          → out [B, 91224]
        """
        fea = self.cls[0](fea)  # LayerNorm / Identity
        fea = self.cls[1](fea)  # Linear(4000 → 2048)
        fea = self.cls[2](fea)  # ReLU
        
        # 超图车道交互（仅当 use_hypergraph=True 时生效）
        if self.use_hypergraph:
            B = fea.shape[0]
            # (B, 2048) → (B, 4, 512): 每条车道512维特征
            fea = fea.view(B, self.num_lanes_hg, self.lane_feat_dim)
            # 超图卷积：车道之间交换信息
            fea = self.hypergraph(fea)
            # (B, 4, 512) → (B, 2048): 恢复原始形状
            fea = fea.view(B, self.mlp_mid_dim)
        
        out = self.cls[3](fea)  # Linear(2048 → 91224)
        return out

def get_model(cfg):
    """
    根据配置文件创建模型实例
    
    参数映射（CULane示例）：
        cfg.num_cell_row -> num_grid_row (200)
        cfg.num_row      -> num_cls_row (72)
        cfg.num_cell_col -> num_grid_col (100)
        cfg.num_col      -> num_cls_col (81)
        cfg.num_lanes    -> num_lane_on_row/col (4)
        cfg.train_height -> input_height (320)
        cfg.train_width  -> input_width (1600)
    """
    return parsingNet(
        pretrained=True, 
        backbone=cfg.backbone, 
        num_grid_row=cfg.num_cell_row,      # 行网格数
        num_cls_row=cfg.num_row,            # 行锚点数
        num_grid_col=cfg.num_cell_col,      # 列网格数
        num_cls_col=cfg.num_col,            # 列锚点数
        num_lane_on_row=cfg.num_lanes,      # 每行车道数
        num_lane_on_col=cfg.num_lanes,      # 每列车道数
        use_aux=cfg.use_aux,                # 是否使用辅助分割
        input_height=cfg.train_height,      # 输入高度
        input_width=cfg.train_width,        # 输入宽度
        fc_norm=cfg.fc_norm,                # 是否使用LayerNorm
        use_hypergraph=getattr(cfg, 'use_hypergraph', False)  # 是否使用超图车道交互
    ).cuda()
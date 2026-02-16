# UFLD-HGv1: Ultra Fast Lane Detection with Hypergraph Lane Interaction

基于 [UFLDv2](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2) 的改进版本，在 MLP 分类头中嵌入 **HyperACE**（Adaptive Hypergraph Correlation Enhancement）模块，通过超图卷积建模车道间的高阶交互关系。

## 核心改进

原始 UFLDv2 对每条车道独立分类  
UFLD-HGv1 在 MLP 分类头的中间层（2048维特征处）插入超图卷积模块，让 4 条车道的特征在分类前进行信息交换：

```
ResNet18 backbone → Pool → LayerNorm → Linear(→2048) → ReLU
                                                          ↓
                                              reshape 为 4 lanes × 512 dim
                                                          ↓
                                              HyperACE 超图卷积
                                              (自适应超边生成 + 超图消息传递)
                                                          ↓
                                              reshape 回 2048 dim
                                                          ↓
                                            Linear(→91224) → 分类输出
```

### HyperACE 模块架构

| 组件 | 功能 |
|------|------|
| `AdaHyperedgeGen` | 自适应超边生成器：根据输入特征动态生成超边（多头注意力 + 可学习原型） |
| `AdaHGConv` | 自适应超图卷积：聚合（节点→超边）+ 分发（超边→节点）|
| `HypergraphLaneInteraction` | 包装层：`output = input + gate × HGConv(input)`, gate 初始化为 0 |

- 新增参数：~2.9M（占总参数的 1.4%）
- 门控残差设计：gate=0 时输出与原始模型完全一致，保证即插即用

## CULane 实验结果

| 模型 | F-measure | 备注 |
|------|-----------|------|
| UFLDv2 ResNet18 (原始) | 0.7500 | 官方预训练权重 |
| **UFLD-HGv1 ResNet18** | **0.7542** | +0.42pp, Epoch 4 |

### 分场景 F-measure (最佳 Epoch 4)

| 场景 | F-measure |
|------|-----------|
| Normal | 0.9234 |
| Crowd | 0.7425 |
| Night | 0.7040 |
| No line | 0.4831 |
| Shadow | 0.7077 |
| Arrow | 0.8794 |
| Highlight | 0.6518 |
| Curve | 0.6969 |

## 环境要求

- Python 3.11
- PyTorch ≥ 2.0 (with CUDA)
- NVIDIA GPU (训练使用 RTX 5070 Ti 16GB)

```bash
conda create -n ufld python=3.11
conda activate ufld
pip install -r requirements.txt
```

### 编译 CUDA 插值扩展

```bash
cd my_interp && python setup.py install && cd ..
cp my_interp/build/lib.*/my_interp.*.so .
```

### 编译 CULane 评估工具（可选，评估 F-measure 需要）

```bash
sudo apt-get install -y libopencv-dev
cd evaluation/culane && make && cd ../..
```

## 数据准备

1. 下载 [CULane 数据集](https://xingangpan.github.io/projects/CULane.html)，放在 `/data/UFLD/CULane`（或修改配置文件中的 `data_root`）

2. 生成标注缓存（首次运行需要）：
```bash
python scripts/cache_culane_ponits.py --root /data/UFLD/CULane
```

## 使用方法

### 推理 Demo（生成可视化视频）

```bash
python demo.py configs/culane_res18_hyperace.py \
  --test_model model/ufld_hgv1_culane_res18.pth
```

输出：9 个 `.avi` 视频文件（对应 CULane 的 9 个测试场景），车道点以绿色圆点标注

### 训练

```bash
python train_hyperace.py configs/culane_res18_hyperace.py
```

训练策略：
- 加载 UFLDv2 官方预训练权重（`model/culane_res18.pth`）
- 冻结 backbone (ResNet18) + pool 层
- 只训练 MLP 分类头 + HyperACE 模块
- 15 epochs, SGD, lr=0.005, cosine annealing
- 每个 epoch 保存 checkpoint + 评估 F-measure
- 训练时间约 6.5 小时 (RTX 5070 Ti)

### 评估

```bash
python test.py configs/culane_res18_hyperace.py \
  --test_model model/ufld_hgv1_culane_res18.pth
```

## 文件结构

```
UFLD/
├── model/
│   ├── model_culane.py       # 核心模型 parsingNet（含 HyperACE 集成）
│   ├── hypergraph.py         # HyperACE 模块实现
│   │   ├── AdaHyperedgeGen   #   自适应超边生成器
│   │   ├── AdaHGConv         #   自适应超图卷积
│   │   └── HypergraphLaneInteraction  # 包装层（对外接口）
│   ├── culane_res18.pth      # UFLDv2 官方预训练权重（需自行下载）
│   └── backbone.py           # ResNet backbone
├── configs/
│   ├── culane_res18.py               # 原始训练配置
│   └── culane_res18_hyperace.py      # HyperACE 微调配置
├── train_hyperace.py         # HyperACE 微调训练脚本
├── train.py                  # 原始训练脚本
├── demo.py                   # 推理可视化（生成 .avi 视频）
├── test.py                   # 评估脚本
├── infer.py                  # ONNX 推理
├── data/
│   ├── dali_data.py          # NVIDIA DALI 数据管道
│   └── dataset.py            # PyTorch 数据集
├── evaluation/
│   └── culane/               # CULane 官方 C++ 评估工具
├── my_interp/                # CUDA 插值扩展源码
├── scripts/
│   └── cache_culane_ponits.py  # 生成标注缓存
├── utils/                    # 工具函数
├── Now.md                    # 开发日志（详细记录所有改动）
└── README.md            # 本文件
```

### 相比原始 UFLDv2 的改动文件

| 文件 | 改动 |
|------|------|
| `model/model_culane.py` | 新增 `use_hypergraph` 参数，在 `_mlp_forward()` 中插入超图模块 |
| `model/hypergraph.py` | **新增** HyperACE 完整实现 |
| `configs/culane_res18_hyperace.py` | **新增** 微调训练配置 |
| `train_hyperace.py` | **新增** 微调训练脚本（冻结 backbone，加载预训练权重） |
| `scripts/cache_culane_ponits.py` | 修复 NumPy 兼容性 + 缺失标注容错 |
| `evaluation/culane/Makefile` | 添加 OpenCV4 include 路径 |

其余文件均未修改。

## 致谢

- [Ultra-Fast-Lane-Detection-v2](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2) — 原始模型
- [CULane Dataset](https://xingangpan.github.io/projects/CULane.html) — 评估数据集
- [Ultralytics](https://github.com/ultralytics/ultralytics) — yolov13的HyperACE相关组件与思想

## License

遵循原始 UFLDv2 项目的 License。

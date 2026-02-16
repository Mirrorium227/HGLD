# CULane + ResNet18 + HyperACE 微调配置
# 基于 culane_res18.py，改动项用 # [HyperACE] 标记

dataset= 'CULane'
data_root= '/data/UFLD/CULane'

# ===== 训练参数 (与原始训练的区别) =====
epoch= 15                    # [HyperACE] 原始50 → 微调15 (够用，backbone已冻结)
batch_size= 32               # 不变 (RTX 5070 Ti 16GB 足够)
optimizer= 'SGD'             # 不变
learning_rate= 0.005         # [HyperACE] 原始0.05 → 降10倍 (微调不需要大lr)
weight_decay= 0.0001         # 不变
momentum= 0.9                # 不变
scheduler= 'cos'             # [HyperACE] 原始multi → 余弦退火 (微调更平滑)
steps= [25,38]               # cos调度器不用steps，保留兼容
gamma= 0.1                   # cos调度器不用gamma，保留兼容
warmup= 'linear'             # 不变
warmup_iters= 200            # [HyperACE] 原始695 → 缩短 (已有预训练基础)

# ===== HyperACE 开关 =====
use_hypergraph= True         # [HyperACE] 启用超图模块

# ===== 预训练权重路径 =====
pretrained_model= 'model/culane_res18.pth'  # [HyperACE] 用于加载完整预训练权重

# ===== 以下参数与原始配置完全一致 =====
use_aux= False
griding_num= 200
backbone= '18'
sim_loss_w= 0.0
shp_loss_w= 0.0
note= '_hyperace'            # [HyperACE] 日志目录标记
log_path= ''
finetune= None
resume= None
test_model=''
test_work_dir = ''
tta= True
num_lanes= 4
var_loss_power= 2.0
auto_backup= True
num_row= 72
num_col= 81
train_width= 1600
train_height= 320
num_cell_row= 200
num_cell_col= 100
mean_loss_w= 0.05
fc_norm= True
crop_ratio = 0.6

"""
HyperACE 微调训练脚本

与原始 train.py 的关键区别:
  1. 加载完整预训练权重 (不只是backbone)，HyperACE参数随机初始化
  2. 冻结 backbone (ResNet18) + pool层，只训练 MLP + HyperACE
  3. 每个 epoch 结束后保存 checkpoint (不依赖评估工具)
  4. 如果评估工具可用，额外保存最佳模型

用法:
  conda run -n ufld python train_hyperace.py configs/culane_res18_hyperace.py
"""

import torch, os, datetime, time

from utils.dist_utils import dist_print, dist_tqdm, synchronize, is_main_process
from utils.factory import get_metric_dict, get_loss_dict, get_optimizer, get_scheduler
from utils.metrics import update_metrics, reset_metrics
from utils.common import calc_loss, get_model, get_train_loader, inference, merge_config, save_model, cp_projects
from utils.common import get_work_dir, get_logger
from evaluation.eval_wrapper import eval_lane


def load_pretrained_weights(net, pretrained_path):
    """加载预训练权重，HyperACE 参数保持随机初始化"""
    dist_print(f'Loading pretrained weights from {pretrained_path}')
    state_dict = torch.load(pretrained_path, map_location='cpu')['model']

    compatible = {}
    for k, v in state_dict.items():
        compatible[k.replace('module.', '')] = v

    missing, unexpected = net.load_state_dict(compatible, strict=False)
    dist_print(f'  Loaded successfully: {len(compatible) - len(unexpected)} keys')
    dist_print(f'  Missing (HyperACE, randomly initialized): {len(missing)} keys')
    if missing:
        for k in missing:
            dist_print(f'    - {k}')
    if unexpected:
        dist_print(f'  Unexpected: {len(unexpected)} keys')
    return missing, unexpected


def freeze_backbone(net):
    """冻结 backbone + pool 层，只训练 MLP + HyperACE"""
    frozen_count = 0
    trainable_count = 0

    for name, param in net.named_parameters():
        # 冻结 backbone (ResNet) 和 pool (1×1 conv)
        if name.startswith('model.') or name.startswith('pool.'):
            param.requires_grad = False
            frozen_count += param.numel()
        else:
            # MLP (cls.*) 和 HyperACE (hypergraph.*) 保持可训练
            trainable_count += param.numel()

    dist_print(f'Parameter freeze summary:')
    dist_print(f'  Frozen (backbone+pool): {frozen_count:,} params')
    dist_print(f'  Trainable (MLP+HyperACE): {trainable_count:,} params')
    dist_print(f'  Trainable ratio: {trainable_count/(frozen_count+trainable_count)*100:.1f}%')

    # 详细列出可训练参数组
    dist_print(f'  Trainable parameter groups:')
    for name, param in net.named_parameters():
        if param.requires_grad:
            dist_print(f'    {name}: {param.shape}')


def save_checkpoint(net, optimizer, epoch, save_path, distributed, suffix='', lean=False):
    """保存 checkpoint. lean=True 时只保存模型权重(发布用), 否则含 optimizer(续训用)"""
    if is_main_process():
        model_state_dict = net.state_dict()
        if lean:
            state = {'model': model_state_dict}
        else:
            state = {'model': model_state_dict, 'optimizer': optimizer.state_dict(), 'epoch': epoch}
        model_path = os.path.join(save_path, f'ep{epoch:03d}{suffix}.pth')
        torch.save(state, model_path)
        dist_print(f'  Saved checkpoint: {model_path} ({"lean" if lean else "full"})')


def train_one_epoch(net, train_loader, loss_dict, optimizer, scheduler, logger, epoch, metric_dict, dataset):
    """单个 epoch 的训练循环 (与原始 train.py 基本一致)"""
    net.train()
    progress_bar = dist_tqdm(train_loader)
    for b_idx, data_label in enumerate(progress_bar):
        global_step = epoch * len(train_loader) + b_idx

        results = inference(net, data_label, dataset)
        loss = calc_loss(loss_dict, results, logger, global_step, epoch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step(global_step)

        if global_step % 20 == 0:
            reset_metrics(metric_dict)
            update_metrics(metric_dict, results)
            for me_name, me_op in zip(metric_dict['name'], metric_dict['op']):
                logger.add_scalar('metric/' + me_name, me_op.get(), global_step=global_step)
            logger.add_scalar('meta/lr', optimizer.param_groups[0]['lr'], global_step=global_step)

            if hasattr(progress_bar, 'set_postfix'):
                kwargs = {me_name: '%.3f' % me_op.get() for me_name, me_op in
                          zip(metric_dict['name'], metric_dict['op'])}
                new_kwargs = {k: v for k, v in kwargs.items() if 'lane' not in k}
                progress_bar.set_postfix(loss='%.3f' % float(loss), **new_kwargs)


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True

    args, cfg = merge_config()

    if args.local_rank == 0:
        work_dir = get_work_dir(cfg)

    distributed = False
    if 'WORLD_SIZE' in os.environ:
        distributed = int(os.environ['WORLD_SIZE']) > 1
    if distributed:
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend='nccl', init_method='env://')
        if args.local_rank == 0:
            with open('.work_dir_tmp_file.txt', 'w') as f:
                f.write(work_dir)
        else:
            while not os.path.exists('.work_dir_tmp_file.txt'):
                time.sleep(0.1)
            with open('.work_dir_tmp_file.txt', 'r') as f:
                work_dir = f.read().strip()

    synchronize()
    cfg.test_work_dir = work_dir
    cfg.distributed = distributed

    if args.local_rank == 0:
        os.system('rm -f .work_dir_tmp_file.txt')

    dist_print('=' * 60)
    dist_print('HyperACE Fine-tuning Training')
    dist_print('=' * 60)
    dist_print(datetime.datetime.now().strftime('[%Y/%m/%d %H:%M:%S]') + ' start training...')
    dist_print(cfg)
    assert cfg.backbone in ['18', '34', '50', '101', '152', '50next', '101next', '50wide', '101wide', '34fca']

    # ===== 1. 创建模型 (use_hypergraph=True) =====
    net = get_model(cfg)
    dist_print(f'Model created with use_hypergraph={getattr(cfg, "use_hypergraph", False)}')

    # ===== 2. 加载预训练权重 =====
    pretrained_path = getattr(cfg, 'pretrained_model', None)
    if pretrained_path is not None:
        load_pretrained_weights(net, pretrained_path)
    else:
        dist_print('WARNING: No pretrained_model specified, training from scratch!')

    # ===== 3. 冻结 backbone + pool =====
    freeze_backbone(net)

    if distributed:
        net = torch.nn.parallel.DistributedDataParallel(net, device_ids=[args.local_rank])

    # ===== 4. 优化器 (只包含 requires_grad=True 的参数) =====
    optimizer = get_optimizer(net, cfg)

    # 支持 resume
    resume_epoch = 0
    if cfg.resume is not None:
        dist_print('==> Resume from ' + cfg.resume)
        resume_dict = torch.load(cfg.resume, map_location='cpu')
        net.load_state_dict(resume_dict['model'])
        if 'optimizer' in resume_dict:
            optimizer.load_state_dict(resume_dict['optimizer'])
        resume_epoch = resume_dict.get('epoch', int(os.path.split(cfg.resume)[1][2:5])) + 1

    # ===== 5. 数据加载 + 调度器 + 损失 + 指标 =====
    train_loader = get_train_loader(cfg)
    scheduler = get_scheduler(optimizer, cfg, len(train_loader))
    metric_dict = get_metric_dict(cfg)
    loss_dict = get_loss_dict(cfg)
    logger = get_logger(work_dir, cfg)

    dist_print(f'Train loader length: {len(train_loader)}')
    dist_print(f'Total training steps: {cfg.epoch * len(train_loader)}')
    dist_print(f'Optimizer: {cfg.optimizer}, LR: {cfg.learning_rate}')
    dist_print(f'Scheduler: {cfg.scheduler}')
    dist_print('=' * 60)

    # ===== 6. 训练循环 =====
    max_res = 0
    eval_available = os.path.exists('./evaluation/culane/evaluate')

    if not eval_available:
        dist_print('WARNING: CULane evaluation tool not compiled!')
        dist_print('  Models will be saved every epoch.')
        dist_print('  To enable F-measure evaluation:')
        dist_print('    sudo apt-get install -y libopencv-dev')
        dist_print('    cd evaluation/culane && make')

    for epoch in range(resume_epoch, cfg.epoch):
        dist_print(f'\n--- Epoch {epoch}/{cfg.epoch-1} ---')

        train_one_epoch(net, train_loader, loss_dict, optimizer, scheduler,
                        logger, epoch, metric_dict, cfg.dataset)
        train_loader.reset()

        # 每个 epoch 都保存 checkpoint
        save_checkpoint(net, optimizer, epoch, work_dir, distributed)

        # 如果评估工具可用，额外评估并保存最佳模型
        if eval_available:
            res = eval_lane(net, cfg, ep=epoch, logger=logger)
            if res is not None:
                dist_print(f'  F-measure: {res:.4f} (best: {max_res:.4f})')
                if res > max_res:
                    max_res = res
                    save_checkpoint(net, optimizer, epoch, work_dir, distributed, suffix='_best', lean=True)
                logger.add_scalar('CuEval/X', max_res, global_step=epoch)
        else:
            dist_print('  Skipping evaluation (tool not compiled)')

    dist_print('=' * 60)
    dist_print(f'Training complete! Best F-measure: {max_res:.4f}')
    dist_print(f'Checkpoints saved in: {work_dir}')
    dist_print('=' * 60)
    logger.close()

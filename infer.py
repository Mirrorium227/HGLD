"""
UFLDv2 通用推理脚本
支持：单张图片、图片文件夹、视频文件
输出：保存带车道线标注的结果
"""
import torch
import cv2
import os
import argparse
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from utils.common import get_model
from utils.config import Config


def pred2coords(pred, row_anchor, col_anchor, local_width=1, original_image_width=1640, original_image_height=590):
    """将模型预测转换为车道线坐标"""
    batch_size, num_grid_row, num_cls_row, num_lane_row = pred['loc_row'].shape
    batch_size, num_grid_col, num_cls_col, num_lane_col = pred['loc_col'].shape

    max_indices_row = pred['loc_row'].argmax(1).cpu()
    valid_row = pred['exist_row'].argmax(1).cpu()
    max_indices_col = pred['loc_col'].argmax(1).cpu()
    valid_col = pred['exist_col'].argmax(1).cpu()

    pred['loc_row'] = pred['loc_row'].cpu()
    pred['loc_col'] = pred['loc_col'].cpu()

    coords = []
    row_lane_idx = [1, 2]
    col_lane_idx = [0, 3]

    for i in row_lane_idx:
        tmp = []
        if valid_row[0, :, i].sum() > num_cls_row / 2:
            for k in range(valid_row.shape[1]):
                if valid_row[0, k, i]:
                    all_ind = torch.tensor(list(range(
                        max(0, max_indices_row[0, k, i] - local_width),
                        min(num_grid_row - 1, max_indices_row[0, k, i] + local_width) + 1
                    )))
                    out_tmp = (pred['loc_row'][0, all_ind, k, i].softmax(0) * all_ind.float()).sum() + 0.5
                    out_tmp = out_tmp / (num_grid_row - 1) * original_image_width
                    tmp.append((int(out_tmp), int(row_anchor[k] * original_image_height)))
            coords.append(tmp)

    for i in col_lane_idx:
        tmp = []
        if valid_col[0, :, i].sum() > num_cls_col / 4:
            for k in range(valid_col.shape[1]):
                if valid_col[0, k, i]:
                    all_ind = torch.tensor(list(range(
                        max(0, max_indices_col[0, k, i] - local_width),
                        min(num_grid_col - 1, max_indices_col[0, k, i] + local_width) + 1
                    )))
                    out_tmp = (pred['loc_col'][0, all_ind, k, i].softmax(0) * all_ind.float()).sum() + 0.5
                    out_tmp = out_tmp / (num_grid_col - 1) * original_image_height
                    tmp.append((int(col_anchor[k] * original_image_width), int(out_tmp)))
            coords.append(tmp)

    return coords


def draw_lanes(img, coords, color=(0, 255, 0), thickness=5):
    """在图像上绘制车道线"""
    vis = img.copy()
    for lane in coords:
        for coord in lane:
            cv2.circle(vis, coord, thickness, color, -1)
        # 连接点形成线条
        if len(lane) > 1:
            for i in range(len(lane) - 1):
                cv2.line(vis, lane[i], lane[i + 1], color, 2)
    return vis


class LaneDetector:
    def __init__(self, config_path, model_path, device='cuda'):
        self.device = device
        
        # 加载配置
        self.cfg = Config.fromfile(config_path)
        
        # 设置 row_anchor 和 col_anchor
        if self.cfg.dataset == 'CULane':
            self.cfg.row_anchor = np.linspace(0.42, 1, self.cfg.num_row)
            self.cfg.col_anchor = np.linspace(0, 1, self.cfg.num_col)
            self.img_w, self.img_h = 1640, 590
        elif self.cfg.dataset == 'Tusimple':
            self.cfg.row_anchor = np.linspace(160, 710, self.cfg.num_row) / 720
            self.cfg.col_anchor = np.linspace(0, 1, self.cfg.num_col)
            self.img_w, self.img_h = 1280, 720
        elif self.cfg.dataset == 'CurveLanes':
            self.cfg.row_anchor = np.linspace(0.4, 1, self.cfg.num_row)
            self.cfg.col_anchor = np.linspace(0, 1, self.cfg.num_col)
            self.img_w, self.img_h = 2560, 1440
        
        # 加载模型
        self.net = get_model(self.cfg)
        state_dict = torch.load(model_path, map_location='cpu')['model']
        compatible_state_dict = {}
        for k, v in state_dict.items():
            if 'module.' in k:
                compatible_state_dict[k[7:]] = v
            else:
                compatible_state_dict[k] = v
        self.net.load_state_dict(compatible_state_dict, strict=False)
        self.net.to(device)
        self.net.eval()
        
        # 图像预处理
        self.img_transforms = transforms.Compose([
            transforms.Resize((int(self.cfg.train_height / self.cfg.crop_ratio), self.cfg.train_width)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        
        print(f"模型加载完成: {model_path}")
        print(f"数据集类型: {self.cfg.dataset}, 输入尺寸: {self.cfg.train_width}x{self.cfg.train_height}")

    def preprocess(self, img):
        """预处理图像"""
        if isinstance(img, np.ndarray):
            img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        
        # 保存原始尺寸
        orig_w, orig_h = img.size
        
        # 应用变换
        img_tensor = self.img_transforms(img)
        # 裁剪下半部分（车道线区域）
        img_tensor = img_tensor[:, -self.cfg.train_height:, :]
        img_tensor = img_tensor.unsqueeze(0)
        
        return img_tensor, (orig_w, orig_h)

    def infer(self, img):
        """对单张图像进行推理"""
        img_tensor, (orig_w, orig_h) = self.preprocess(img)
        img_tensor = img_tensor.to(self.device)
        
        with torch.no_grad():
            pred = self.net(img_tensor)
        
        coords = pred2coords(
            pred, 
            self.cfg.row_anchor, 
            self.cfg.col_anchor,
            original_image_width=orig_w,
            original_image_height=orig_h
        )
        return coords

    def infer_image(self, image_path, output_path=None, show=False):
        """推理单张图片"""
        img = cv2.imread(image_path)
        if img is None:
            print(f"无法读取图像: {image_path}")
            return None
        
        coords = self.infer(img)
        vis = draw_lanes(img, coords)
        
        if output_path:
            cv2.imwrite(output_path, vis)
            print(f"结果已保存: {output_path}")
        
        if show:
            cv2.imshow("Lane Detection", vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        return vis

    def infer_folder(self, input_folder, output_folder):
        """推理文件夹中的所有图片"""
        os.makedirs(output_folder, exist_ok=True)
        
        extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(extensions)]
        
        print(f"找到 {len(image_files)} 张图片")
        
        for i, filename in enumerate(image_files):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, f"result_{filename}")
            self.infer_image(input_path, output_path)
            print(f"[{i+1}/{len(image_files)}] 处理完成: {filename}")

    def infer_video(self, video_path, output_path=None, show=False):
        """推理视频文件"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"无法打开视频: {video_path}")
            return
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"视频信息: {width}x{height}, {fps}fps, 共{total_frames}帧")
        
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            coords = self.infer(frame)
            vis = draw_lanes(frame, coords)
            
            if writer:
                writer.write(vis)
            
            if show:
                cv2.imshow("Lane Detection", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"处理进度: {frame_count}/{total_frames} ({100*frame_count/total_frames:.1f}%)")
        
        cap.release()
        if writer:
            writer.release()
            print(f"视频已保存: {output_path}")
        
        if show:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='UFLDv2 通用推理脚本')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--model', type=str, required=True, help='模型文件路径')
    parser.add_argument('--input', type=str, required=True, help='输入路径（图片/文件夹/视频）')
    parser.add_argument('--output', type=str, default=None, help='输出路径')
    parser.add_argument('--show', action='store_true', help='是否显示结果')
    parser.add_argument('--device', type=str, default='cuda', help='设备 (cuda/cpu)')
    args = parser.parse_args()
    
    detector = LaneDetector(args.config, args.model, args.device)
    
    if os.path.isfile(args.input):
        # 判断是图片还是视频
        ext = os.path.splitext(args.input)[1].lower()
        if ext in ('.jpg', '.jpeg', '.png', '.bmp'):
            # 图片推理
            output = args.output or args.input.replace(ext, f'_result{ext}')
            detector.infer_image(args.input, output, args.show)
        elif ext in ('.mp4', '.avi', '.mov', '.mkv'):
            # 视频推理
            output = args.output or args.input.replace(ext, f'_result.mp4')
            detector.infer_video(args.input, output, args.show)
        else:
            print(f"不支持的文件格式: {ext}")
    elif os.path.isdir(args.input):
        # 文件夹批量推理
        output = args.output or args.input + '_results'
        detector.infer_folder(args.input, output)
    else:
        print(f"输入路径不存在: {args.input}")


if __name__ == "__main__":
    main()

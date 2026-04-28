import cv2
import numpy as np
from PIL import Image
import os
import argparse


def perfect_reflector(img, percentile=99):
    """
    完美反射算法 (Perfect Reflector Algorithm)
    假设图像中最亮的像素是白色（完美反射体），以此为参考进行白平衡校正。
    
    Args:
        img: 输入图像 (BGR格式, numpy数组)
        percentile: 用于确定最亮像素的百分比 (默认99%)
    
    Returns:
        白平衡校正后的图像
    """
    img_float = img.astype(np.float32)
    
    b, g, r = cv2.split(img_float)
    
    max_b = np.percentile(b, percentile)
    max_g = np.percentile(g, percentile)
    max_r = np.percentile(r, percentile)
    
    max_val = max(max_b, max_g, max_r)
    
    gain_b = max_val / max_b if max_b > 0 else 1.0
    gain_g = max_val / max_g if max_g > 0 else 1.0
    gain_r = max_val / max_r if max_r > 0 else 1.0
    
    b_corrected = np.clip(b * gain_b, 0, 255)
    g_corrected = np.clip(g * gain_g, 0, 255)
    r_corrected = np.clip(r * gain_r, 0, 255)
    
    result = cv2.merge([b_corrected, g_corrected, r_corrected])
    return result.astype(np.uint8)


def gray_world(img):
    """
    灰世界算法 (Gray World Algorithm)
    假设图像中所有像素的R、G、B通道平均值相等（灰色世界假设），以此进行白平衡校正。
    
    Args:
        img: 输入图像 (BGR格式, numpy数组)
    
    Returns:
        白平衡校正后的图像
    """
    img_float = img.astype(np.float32)
    
    b, g, r = cv2.split(img_float)
    
    avg_b = np.mean(b)
    avg_g = np.mean(g)
    avg_r = np.mean(r)
    
    avg_gray = (avg_b + avg_g + avg_r) / 3.0
    
    gain_b = avg_gray / avg_b if avg_b > 0 else 1.0
    gain_g = avg_gray / avg_g if avg_g > 0 else 1.0
    gain_r = avg_gray / avg_r if avg_r > 0 else 1.0
    
    b_corrected = np.clip(b * gain_b, 0, 255)
    g_corrected = np.clip(g * gain_g, 0, 255)
    r_corrected = np.clip(r * gain_r, 0, 255)
    
    result = cv2.merge([b_corrected, g_corrected, r_corrected])
    return result.astype(np.uint8)


def white_world(img, percentile=99):
    """
    白世界/亮斑算法 (White World/Brightest Spot Algorithm)
    类似完美反射算法，但考虑的是各通道的最亮区域，而非全局最亮。
    
    Args:
        img: 输入图像 (BGR格式, numpy数组)
        percentile: 用于确定亮斑的百分比 (默认99%)
    
    Returns:
        白平衡校正后的图像
    """
    img_float = img.astype(np.float32)
    
    b, g, r = cv2.split(img_float)
    
    max_b = np.percentile(b[b > 0], percentile) if np.any(b > 0) else 255.0
    max_g = np.percentile(g[g > 0], percentile) if np.any(g > 0) else 255.0
    max_r = np.percentile(r[r > 0], percentile) if np.any(r > 0) else 255.0
    
    gain_b = 255.0 / max_b if max_b > 0 else 1.0
    gain_g = 255.0 / max_g if max_g > 0 else 1.0
    gain_r = 255.0 / max_r if max_r > 0 else 1.0
    
    b_corrected = np.clip(b * gain_b, 0, 255)
    g_corrected = np.clip(g * gain_g, 0, 255)
    r_corrected = np.clip(r * gain_r, 0, 255)
    
    result = cv2.merge([b_corrected, g_corrected, r_corrected])
    return result.astype(np.uint8)


def dynamic_weight_fusion(img):
    """
    动态权重融合算法 (Dynamic Weight Fusion Algorithm)
    融合灰世界和白世界算法的结果，根据图像特性动态调整权重。
    
    Args:
        img: 输入图像 (BGR格式, numpy数组)
    
    Returns:
        白平衡校正后的图像
    """
    gray_world_result = gray_world(img)
    white_world_result = white_world(img)
    
    img_float = img.astype(np.float32)
    b, g, r = cv2.split(img_float)
    
    avg_b = np.mean(b)
    avg_g = np.mean(g)
    avg_r = np.mean(r)
    
    std_b = np.std(b)
    std_g = np.std(g)
    std_r = np.std(r)
    
    avg_diff = max(abs(avg_b - avg_g), abs(avg_b - avg_r), abs(avg_g - avg_r))
    std_avg = (std_b + std_g + std_r) / 3.0
    
    gray_world_weight = min(1.0, avg_diff / 50.0)
    white_world_weight = min(1.0, std_avg / 50.0)
    
    total_weight = gray_world_weight + white_world_weight
    if total_weight > 0:
        gray_world_weight /= total_weight
        white_world_weight /= total_weight
    else:
        gray_world_weight = 0.5
        white_world_weight = 0.5
    
    fused_result = (gray_world_result.astype(np.float32) * gray_world_weight + 
                    white_world_result.astype(np.float32) * white_world_weight)
    
    return np.clip(fused_result, 0, 255).astype(np.uint8)


def fix_oversaturation(img, threshold=240):
    """
    修复过饱和区域
    对过饱和的像素进行调整，恢复更多细节。
    
    Args:
        img: 输入图像 (BGR格式, numpy数组)
        threshold: 过饱和阈值 (默认240)
    
    Returns:
        修复后的图像
    """
    img_float = img.astype(np.float32)
    
    oversaturated_mask = (img_float > threshold).any(axis=2)
    
    if np.any(oversaturated_mask):
        for channel in range(3):
            channel_data = img_float[:, :, channel]
            oversaturated = channel_data > threshold
            
            if np.any(oversaturated):
                max_val = np.max(channel_data[~oversaturated]) if np.any(~oversaturated) else 255
                min_val = np.min(channel_data[~oversaturated]) if np.any(~oversaturated) else 0
                
                channel_data[oversaturated] = max_val - (channel_data[oversaturated] - threshold) * 0.5
                channel_data[oversaturated] = np.clip(channel_data[oversaturated], min_val, max_val)
    
    return np.clip(img_float, 0, 255).astype(np.uint8)


def adjust_levels(img, black_point=0, white_point=255, gamma=1.0):
    """
    调整色阶
    类似于Photoshop的色阶调整功能。
    
    Args:
        img: 输入图像 (BGR格式, numpy数组)
        black_point: 黑点值 (0-255)
        white_point: 白点值 (0-255)
        gamma: 伽马值 (>0)
    
    Returns:
        调整后的图像
    """
    img_float = img.astype(np.float32)
    
    scale = 255.0 / (white_point - black_point) if white_point > black_point else 1.0
    
    adjusted = np.clip((img_float - black_point) * scale, 0, 255)
    
    if gamma != 1.0:
        adjusted = 255.0 * np.power(adjusted / 255.0, 1.0 / gamma)
    
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def adjust_brightness_contrast(img, brightness=0, contrast=0):
    """
    调整亮度和对比度
    
    Args:
        img: 输入图像 (BGR格式, numpy数组)
        brightness: 亮度调整 (-100 to 100)
        contrast: 对比度调整 (-100 to 100)
    
    Returns:
        调整后的图像
    """
    img_float = img.astype(np.float32)
    
    brightness = np.clip(brightness, -100, 100)
    contrast = np.clip(contrast, -100, 100)
    
    if brightness != 0:
        img_float += brightness * 2.55
    
    if contrast != 0:
        contrast_factor = (259 * (contrast + 255)) / (255 * (259 - contrast))
        img_float = 128 + contrast_factor * (img_float - 128)
    
    return np.clip(img_float, 0, 255).astype(np.uint8)


def enhance_image(img):
    """
    综合图像增强
    修复过饱和、自动调整色阶和亮度曝光。
    
    Args:
        img: 输入图像 (BGR格式, numpy数组)
    
    Returns:
        增强后的图像
    """
    enhanced = fix_oversaturation(img)
    
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    
    black_point = np.percentile(gray, 2)
    white_point = np.percentile(gray, 98)
    
    enhanced = adjust_levels(enhanced, black_point, white_point, gamma=1.0)
    
    mean_brightness = np.mean(enhanced)
    target_brightness = 128
    
    if abs(mean_brightness - target_brightness) > 20:
        brightness_adjust = (target_brightness - mean_brightness) / 2.55
        enhanced = adjust_brightness_contrast(enhanced, brightness=brightness_adjust, contrast=10)
    
    return enhanced


def process_image(image_path, output_dir="output"):
    """
    处理单张图像，应用所有四种白平衡算法并保存结果。
    
    Args:
        image_path: 输入图像路径
        output_dir: 输出目录
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图像: {image_path}")
    
    filename = os.path.basename(image_path)
    name, ext = os.path.splitext(filename)
    
    print(f"正在处理图像: {filename}")
    
    print("  应用完美反射算法...")
    perfect_result = perfect_reflector(img)
    perfect_result = enhance_image(perfect_result)
    cv2.imwrite(os.path.join(output_dir, f"{name}_perfect_reflector{ext}"), perfect_result)
    
    print("  应用灰世界算法...")
    gray_result = gray_world(img)
    gray_result = enhance_image(gray_result)
    cv2.imwrite(os.path.join(output_dir, f"{name}_gray_world{ext}"), gray_result)
    
    print("  应用白世界/亮斑算法...")
    white_result = white_world(img)
    white_result = enhance_image(white_result)
    cv2.imwrite(os.path.join(output_dir, f"{name}_white_world{ext}"), white_result)
    
    print("  应用动态权重融合算法...")
    fusion_result = dynamic_weight_fusion(img)
    fusion_result = enhance_image(fusion_result)
    cv2.imwrite(os.path.join(output_dir, f"{name}_dynamic_fusion{ext}"), fusion_result)
    
    print(f"处理完成! 结果保存在: {output_dir}")
    print("\n生成的文件:")
    print(f"  1. {name}_perfect_reflector{ext} - 完美反射算法")
    print(f"  2. {name}_gray_world{ext} - 灰世界算法")
    print(f"  3. {name}_white_world{ext} - 白世界/亮斑算法")
    print(f"  4. {name}_dynamic_fusion{ext} - 动态权重融合算法")


def main():
    parser = argparse.ArgumentParser(description='图像白平衡修复工具')
    parser.add_argument('input', help='输入图像路径或目录')
    parser.add_argument('--output', default='output', help='输出目录 (默认: output)')
    
    args = parser.parse_args()
    
    input_path = args.input
    output_dir = args.output
    
    if os.path.isfile(input_path):
        process_image(input_path, output_dir)
    elif os.path.isdir(input_path):
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        for filename in os.listdir(input_path):
            ext = os.path.splitext(filename)[1].lower()
            if ext in image_extensions:
                image_path = os.path.join(input_path, filename)
                process_image(image_path, output_dir)
    else:
        print(f"错误: 输入路径不存在: {input_path}")


if __name__ == "__main__":
    main()

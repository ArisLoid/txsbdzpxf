import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFont
import cv2
import numpy as np
import os
import threading


class WhiteBalanceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("图像白平衡修复工具 - 可视化交互版")
        self.root.geometry("1600x900")
        self.root.minsize(1400, 800)
        
        self.original_image = None
        self.current_image_path = None
        self.processed_images = {}
        self.is_processing = False
        
        self.percentile_var = tk.DoubleVar(value=99.0)
        self.black_point_var = tk.IntVar(value=0)
        self.white_point_var = tk.IntVar(value=255)
        self.gamma_var = tk.DoubleVar(value=1.0)
        self.brightness_var = tk.IntVar(value=0)
        self.contrast_var = tk.IntVar(value=0)
        self.auto_enhance_var = tk.BooleanVar(value=True)
        self.selected_algorithm_var = tk.StringVar(value="all")
        
        self.setup_ui()
        
    def setup_ui(self):
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        control_frame = ttk.LabelFrame(main_frame, text="控制面板", padding="10")
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        self.setup_file_controls(control_frame)
        self.setup_algorithm_controls(control_frame)
        self.setup_parameter_controls(control_frame)
        self.setup_action_controls(control_frame)
        
        image_frame = ttk.Frame(main_frame)
        image_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.setup_image_display(image_frame)
        
        self.setup_status_bar()
        
    def setup_file_controls(self, parent):
        file_frame = ttk.LabelFrame(parent, text="文件操作", padding="5")
        file_frame.pack(fill=tk.X, pady=5)
        
        btn_frame = ttk.Frame(file_frame)
        btn_frame.pack(fill=tk.X)
        
        self.open_btn = ttk.Button(btn_frame, text="打开图像", command=self.open_image, width=15)
        self.open_btn.pack(side=tk.LEFT, padx=2)
        
        self.save_btn = ttk.Button(btn_frame, text="保存当前", command=self.save_current_image, width=15, state=tk.DISABLED)
        self.save_btn.pack(side=tk.LEFT, padx=2)
        
        self.save_all_btn = ttk.Button(btn_frame, text="保存全部", command=self.save_all_images, width=15, state=tk.DISABLED)
        self.save_all_btn.pack(side=tk.LEFT, padx=2)
        
        self.file_label = ttk.Label(file_frame, text="未选择文件", foreground="gray")
        self.file_label.pack(fill=tk.X, pady=5)
        
    def setup_algorithm_controls(self, parent):
        algo_frame = ttk.LabelFrame(parent, text="算法选择", padding="5")
        algo_frame.pack(fill=tk.X, pady=5)
        
        self.algo_radio_all = ttk.Radiobutton(
            algo_frame, text="显示所有算法（对比模式）",
            variable=self.selected_algorithm_var, value="all",
            command=self.on_algorithm_change
        )
        self.algo_radio_all.pack(anchor=tk.W, pady=2)
        
        algorithms = [
            ("perfect", "完美反射算法 (Perfect Reflector)"),
            ("gray", "灰世界算法 (Gray World)"),
            ("white", "白世界/亮斑算法 (White World)"),
            ("fusion", "动态权重融合算法 (Dynamic Fusion)"),
            ("original", "仅显示原图"),
        ]
        
        for value, text in algorithms:
            radio = ttk.Radiobutton(
                algo_frame, text=text,
                variable=self.selected_algorithm_var, value=value,
                command=self.on_algorithm_change
            )
            radio.pack(anchor=tk.W, pady=2)
            
    def setup_parameter_controls(self, parent):
        param_frame = ttk.LabelFrame(parent, text="参数调整", padding="5")
        param_frame.pack(fill=tk.X, pady=5)
        
        self.auto_enhance_check = ttk.Checkbutton(
            param_frame, text="自动增强（修复过饱和、色阶、亮度）",
            variable=self.auto_enhance_var,
            command=self.on_parameter_change
        )
        self.auto_enhance_check.pack(anchor=tk.W, pady=5)
        
        percentile_frame = ttk.Frame(param_frame)
        percentile_frame.pack(fill=tk.X, pady=3)
        ttk.Label(percentile_frame, text="百分位值:").pack(side=tk.LEFT)
        self.percentile_scale = ttk.Scale(
            percentile_frame, from_=90, to=100, variable=self.percentile_var,
            orient=tk.HORIZONTAL, command=self.on_parameter_change
        )
        self.percentile_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.percentile_label = ttk.Label(percentile_frame, text="99.0%", width=6)
        self.percentile_label.pack(side=tk.LEFT)
        
        advanced_frame = ttk.LabelFrame(param_frame, text="高级参数（仅手动模式）", padding="5")
        advanced_frame.pack(fill=tk.X, pady=5)
        
        gamma_frame = ttk.Frame(advanced_frame)
        gamma_frame.pack(fill=tk.X, pady=3)
        ttk.Label(gamma_frame, text="伽马值:").pack(side=tk.LEFT)
        self.gamma_scale = ttk.Scale(
            gamma_frame, from_=0.1, to=3.0, variable=self.gamma_var,
            orient=tk.HORIZONTAL, command=self.on_parameter_change
        )
        self.gamma_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.gamma_label = ttk.Label(gamma_frame, text="1.0", width=6)
        self.gamma_label.pack(side=tk.LEFT)
        
        brightness_frame = ttk.Frame(advanced_frame)
        brightness_frame.pack(fill=tk.X, pady=3)
        ttk.Label(brightness_frame, text="亮度:").pack(side=tk.LEFT)
        self.brightness_scale = ttk.Scale(
            brightness_frame, from_=-100, to=100, variable=self.brightness_var,
            orient=tk.HORIZONTAL, command=self.on_parameter_change
        )
        self.brightness_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.brightness_label = ttk.Label(brightness_frame, text="0", width=6)
        self.brightness_label.pack(side=tk.LEFT)
        
        contrast_frame = ttk.Frame(advanced_frame)
        contrast_frame.pack(fill=tk.X, pady=3)
        ttk.Label(contrast_frame, text="对比度:").pack(side=tk.LEFT)
        self.contrast_scale = ttk.Scale(
            contrast_frame, from_=-100, to=100, variable=self.contrast_var,
            orient=tk.HORIZONTAL, command=self.on_parameter_change
        )
        self.contrast_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.contrast_label = ttk.Label(contrast_frame, text="0", width=6)
        self.contrast_label.pack(side=tk.LEFT)
        
    def setup_action_controls(self, parent):
        action_frame = ttk.LabelFrame(parent, text="操作", padding="5")
        action_frame.pack(fill=tk.X, pady=5)
        
        self.process_btn = ttk.Button(
            action_frame, text="应用处理", command=self.process_images,
            state=tk.DISABLED
        )
        self.process_btn.pack(fill=tk.X, pady=5)
        
        self.reset_btn = ttk.Button(
            action_frame, text="重置参数", command=self.reset_parameters
        )
        self.reset_btn.pack(fill=tk.X, pady=5)
        
        info_frame = ttk.LabelFrame(parent, text="算法说明", padding="5")
        info_frame.pack(fill=tk.X, pady=5)
        
        info_text = """
完美反射: 假设最亮像素为白色
灰世界: 假设RGB平均值相等
白世界: 各通道独立映射到255
动态融合: 根据图像特性动态加权
        """
        info_label = ttk.Label(info_frame, text=info_text, justify=tk.LEFT, font=("Arial", 9))
        info_label.pack(anchor=tk.W)
        
    def setup_image_display(self, parent):
        notebook = ttk.Notebook(parent)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        self.comparison_frame = ttk.Frame(notebook)
        notebook.add(self.comparison_frame, text="算法对比视图")
        
        self.single_frame = ttk.Frame(notebook)
        notebook.add(self.single_frame, text="单图详细视图")
        
        self.setup_comparison_view(self.comparison_frame)
        self.setup_single_view(self.single_frame)
        
    def setup_comparison_view(self, parent):
        canvas_frame = ttk.Frame(parent)
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.canvas_frames = {}
        self.canvases = {}
        self.labels = {}
        
        positions = [
            ("original", "原图", 0, 0),
            ("perfect", "完美反射算法", 0, 1),
            ("gray", "灰世界算法", 1, 0),
            ("white", "白世界算法", 1, 1),
        ]
        
        for key, title, row, col in positions:
            frame = ttk.LabelFrame(canvas_frame, text=title, padding="5")
            frame.grid(row=row, column=col, sticky="nsew", padx=5, pady=5)
            
            canvas = tk.Canvas(frame, bg="#f0f0f0", highlightthickness=1, highlightbackground="#cccccc")
            canvas.pack(fill=tk.BOTH, expand=True)
            
            label = ttk.Label(frame, text="等待加载图像...", foreground="gray")
            label.pack(fill=tk.X, pady=2)
            
            self.canvas_frames[key] = frame
            self.canvases[key] = canvas
            self.labels[key] = label
            
        for i in range(2):
            canvas_frame.grid_rowconfigure(i, weight=1)
            canvas_frame.grid_columnconfigure(i, weight=1)
            
        fusion_frame = ttk.LabelFrame(canvas_frame, text="动态权重融合算法", padding="5")
        fusion_frame.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=5, pady=5)
        
        fusion_canvas = tk.Canvas(fusion_frame, bg="#f0f0f0", highlightthickness=1, highlightbackground="#cccccc")
        fusion_canvas.pack(fill=tk.BOTH, expand=True)
        
        fusion_label = ttk.Label(fusion_frame, text="等待加载图像...", foreground="gray")
        fusion_label.pack(fill=tk.X, pady=2)
        
        self.canvas_frames["fusion"] = fusion_frame
        self.canvases["fusion"] = fusion_canvas
        self.labels["fusion"] = fusion_label
        
        canvas_frame.grid_rowconfigure(2, weight=1)
        
    def setup_single_view(self, parent):
        control_frame = ttk.Frame(parent)
        control_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(control_frame, text="选择查看:").pack(side=tk.LEFT, padx=5)
        
        self.view_selector = ttk.Combobox(
            control_frame, 
            values=["原图", "完美反射算法", "灰世界算法", "白世界算法", "动态权重融合算法"],
            state="readonly",
            width=25
        )
        self.view_selector.current(0)
        self.view_selector.pack(side=tk.LEFT, padx=5)
        self.view_selector.bind("<<ComboboxSelected>>", self.on_view_change)
        
        self.zoom_var = tk.DoubleVar(value=1.0)
        ttk.Label(control_frame, text="缩放:").pack(side=tk.LEFT, padx=(20, 5))
        self.zoom_scale = ttk.Scale(
            control_frame, from_=0.1, to=2.0, variable=self.zoom_var,
            orient=tk.HORIZONTAL, command=self.on_zoom_change
        )
        self.zoom_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.zoom_label = ttk.Label(control_frame, text="100%", width=6)
        self.zoom_label.pack(side=tk.LEFT)
        
        canvas_frame = ttk.Frame(parent)
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.single_canvas = tk.Canvas(canvas_frame, bg="#f0f0f0", highlightthickness=1, highlightbackground="#cccccc")
        self.single_canvas.pack(fill=tk.BOTH, expand=True)
        
        self.single_info_label = ttk.Label(parent, text="等待加载图像...", foreground="gray")
        self.single_info_label.pack(fill=tk.X, padx=5, pady=5)
        
    def setup_status_bar(self):
        self.status_var = tk.StringVar(value="就绪 - 请打开一张图像开始处理")
        status_bar = ttk.Label(
            self.root, textvariable=self.status_var,
            relief=tk.SUNKEN, anchor=tk.W
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(
            self.root, variable=self.progress_var, maximum=100, mode='determinate'
        )
        
    def open_image(self):
        filetypes = [
            ("图像文件", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"),
            ("JPEG", "*.jpg *.jpeg"),
            ("PNG", "*.png"),
            ("所有文件", "*.*")
        ]
        
        filepath = filedialog.askopenfilename(
            title="选择图像文件",
            filetypes=filetypes
        )
        
        if filepath:
            try:
                self.current_image_path = filepath
                self.original_image = cv2.imread(filepath)
                
                if self.original_image is None:
                    messagebox.showerror("错误", f"无法读取图像文件: {filepath}")
                    return
                
                self.processed_images = {}
                self.processed_images["original"] = self.original_image.copy()
                
                filename = os.path.basename(filepath)
                self.file_label.config(text=filename)
                
                self.update_status(f"已加载: {filename}")
                
                self.save_btn.config(state=tk.NORMAL)
                self.save_all_btn.config(state=tk.NORMAL)
                self.process_btn.config(state=tk.NORMAL)
                
                self.display_images()
                
            except Exception as e:
                messagebox.showerror("错误", f"打开图像时出错: {str(e)}")
                
    def process_images(self):
        if self.original_image is None:
            return
            
        if self.is_processing:
            return
            
        self.is_processing = True
        self.progress_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=5)
        
        def process_thread():
            try:
                self.update_status("正在处理图像，请稍候...")
                self.progress_var.set(10)
                self.root.update_idletasks()
                
                percentile = self.percentile_var.get()
                
                self.progress_var.set(25)
                self.root.update_idletasks()
                perfect = self.apply_algorithm(self.original_image, "perfect", percentile)
                self.processed_images["perfect"] = perfect
                
                self.progress_var.set(45)
                self.root.update_idletasks()
                gray = self.apply_algorithm(self.original_image, "gray", percentile)
                self.processed_images["gray"] = gray
                
                self.progress_var.set(65)
                self.root.update_idletasks()
                white = self.apply_algorithm(self.original_image, "white", percentile)
                self.processed_images["white"] = white
                
                self.progress_var.set(85)
                self.root.update_idletasks()
                fusion = self.apply_algorithm(self.original_image, "fusion", percentile)
                self.processed_images["fusion"] = fusion
                
                self.progress_var.set(100)
                self.root.update_idletasks()
                
                self.root.after(0, self.processing_complete)
                
            except Exception as e:
                self.root.after(0, lambda: self.processing_error(str(e)))
                
        thread = threading.Thread(target=process_thread)
        thread.daemon = True
        thread.start()
        
    def processing_complete(self):
        self.is_processing = False
        self.progress_bar.pack_forget()
        self.progress_var.set(0)
        self.update_status("图像处理完成！")
        self.display_images()
        messagebox.showinfo("完成", "所有图像处理完成！")
        
    def processing_error(self, error_msg):
        self.is_processing = False
        self.progress_bar.pack_forget()
        self.progress_var.set(0)
        self.update_status(f"处理出错")
        messagebox.showerror("错误", f"图像处理时出错: {error_msg}")
        
    def apply_algorithm(self, img, algorithm, percentile):
        result = img.copy()
        
        if algorithm == "perfect":
            result = self.perfect_reflector(result, percentile)
        elif algorithm == "gray":
            result = self.gray_world(result)
        elif algorithm == "white":
            result = self.white_world(result, percentile)
        elif algorithm == "fusion":
            result = self.dynamic_weight_fusion(result, percentile)
            
        if self.auto_enhance_var.get():
            result = self.enhance_image(result)
        else:
            if self.gamma_var.get() != 1.0 or self.brightness_var.get() != 0 or self.contrast_var.get() != 0:
                result = self.adjust_levels(result, gamma=self.gamma_var.get())
                result = self.adjust_brightness_contrast(
                    result, 
                    brightness=self.brightness_var.get(),
                    contrast=self.contrast_var.get()
                )
                
        return result
        
    def perfect_reflector(self, img, percentile=99):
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
        
    def gray_world(self, img):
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
        
    def white_world(self, img, percentile=99):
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
        
    def dynamic_weight_fusion(self, img, percentile=99):
        gray_world_result = self.gray_world(img)
        white_world_result = self.white_world(img, percentile)
        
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
        
        gray_world_weight = min(1.0, avg_diff / 50.0) if avg_diff > 0 else 0.5
        white_world_weight = min(1.0, std_avg / 50.0) if std_avg > 0 else 0.5
        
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
        
    def enhance_image(self, img):
        img_float = img.astype(np.float32)
        
        threshold = 240
        oversaturated_mask = (img_float > threshold).any(axis=2)
        
        if np.any(oversaturated_mask):
            for channel in range(3):
                channel_data = img_float[:, :, channel]
                oversaturated = channel_data > threshold
                
                if np.any(oversaturated):
                    non_oversaturated = ~oversaturated
                    if np.any(non_oversaturated):
                        max_val = np.max(channel_data[non_oversaturated])
                        min_val = np.min(channel_data[non_oversaturated])
                    else:
                        max_val = 255
                        min_val = 0
                        
                    channel_data[oversaturated] = max_val - (channel_data[oversaturated] - threshold) * 0.5
                    channel_data[oversaturated] = np.clip(channel_data[oversaturated], min_val, max_val)
                    
        enhanced = np.clip(img_float, 0, 255).astype(np.uint8)
        
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        
        black_point = np.percentile(gray, 2)
        white_point = np.percentile(gray, 98)
        
        enhanced = self.adjust_levels(enhanced, black_point, white_point, gamma=1.0)
        
        mean_brightness = np.mean(enhanced)
        target_brightness = 128
        
        if abs(mean_brightness - target_brightness) > 20:
            brightness_adjust = (target_brightness - mean_brightness) / 2.55
            enhanced = self.adjust_brightness_contrast(enhanced, brightness=brightness_adjust, contrast=10)
            
        return enhanced
        
    def adjust_levels(self, img, black_point=0, white_point=255, gamma=1.0):
        img_float = img.astype(np.float32)
        
        scale = 255.0 / (white_point - black_point) if white_point > black_point else 1.0
        
        adjusted = np.clip((img_float - black_point) * scale, 0, 255)
        
        if gamma != 1.0:
            adjusted = 255.0 * np.power(adjusted / 255.0, 1.0 / gamma)
            
        return np.clip(adjusted, 0, 255).astype(np.uint8)
        
    def adjust_brightness_contrast(self, img, brightness=0, contrast=0):
        img_float = img.astype(np.float32)
        
        brightness = np.clip(brightness, -100, 100)
        contrast = np.clip(contrast, -100, 100)
        
        if brightness != 0:
            img_float += brightness * 2.55
            
        if contrast != 0:
            contrast_factor = (259 * (contrast + 255)) / (255 * (259 - contrast))
            img_float = 128 + contrast_factor * (img_float - 128)
            
        return np.clip(img_float, 0, 255).astype(np.uint8)
        
    def display_images(self):
        if self.original_image is None:
            return
            
        selected_algo = self.selected_algorithm_var.get()
        
        if selected_algo == "all":
            for key in ["original", "perfect", "gray", "white", "fusion"]:
                if key in self.processed_images:
                    self.display_on_canvas(self.canvases[key], self.processed_images[key], key)
                    self.labels[key].config(text=f"已显示", foreground="green")
                else:
                    self.labels[key].config(text="未处理", foreground="orange")
        else:
            if selected_algo in self.processed_images:
                self.display_on_canvas(self.canvases[selected_algo], self.processed_images[selected_algo], selected_algo)
                self.labels[selected_algo].config(text=f"已显示", foreground="green")
                
        self.update_single_view()
        
    def display_on_canvas(self, canvas, img_bgr, key):
        try:
            canvas.update()
            canvas_width = canvas.winfo_width()
            canvas_height = canvas.winfo_height()
            
            if canvas_width < 10 or canvas_height < 10:
                canvas_width = 400
                canvas_height = 300
                
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            
            img_height, img_width = img_rgb.shape[:2]
            
            scale = min(canvas_width / img_width, canvas_height / img_height)
            new_width = int(img_width * scale)
            new_height = int(img_height * scale)
            
            img_resized = cv2.resize(img_rgb, (new_width, new_height), interpolation=cv2.INTER_AREA)
            
            img_pil = Image.fromarray(img_resized)
            
            draw = ImageDraw.Draw(img_pil)
            try:
                font = ImageFont.truetype("arial.ttf", 12)
            except:
                font = ImageFont.load_default()
                
            info_text = f"{img_width}x{img_height}"
            draw.text((10, 10), info_text, fill=(255, 255, 255), font=font)
            draw.text((9, 9), info_text, fill=(0, 0, 0), font=font)
            
            canvas.image = ImageTk.PhotoImage(img_pil)
            
            canvas.delete("all")
            
            x_offset = (canvas_width - new_width) // 2
            y_offset = (canvas_height - new_height) // 2
            
            canvas.create_image(x_offset, y_offset, anchor=tk.NW, image=canvas.image)
            
        except Exception as e:
            print(f"显示图像出错: {e}")
            
    def update_single_view(self):
        if self.original_image is None:
            return
            
        selected_index = self.view_selector.current()
        algo_map = {
            0: "original",
            1: "perfect",
            2: "gray",
            3: "white",
            4: "fusion"
        }
        
        selected_key = algo_map.get(selected_index, "original")
        
        if selected_key in self.processed_images:
            img = self.processed_images[selected_key]
            zoom = self.zoom_var.get()
            
            try:
                self.single_canvas.update()
                canvas_width = self.single_canvas.winfo_width()
                canvas_height = self.single_canvas.winfo_height()
                
                if canvas_width < 10 or canvas_height < 10:
                    canvas_width = 800
                    canvas_height = 600
                    
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                img_height, img_width = img_rgb.shape[:2]
                
                fit_scale = min(canvas_width / img_width, canvas_height / img_height)
                display_scale = fit_scale * zoom
                
                new_width = int(img_width * display_scale)
                new_height = int(img_height * display_scale)
                
                img_resized = cv2.resize(img_rgb, (new_width, new_height), interpolation=cv2.INTER_AREA)
                
                img_pil = Image.fromarray(img_resized)
                
                self.single_canvas.image = ImageTk.PhotoImage(img_pil)
                
                self.single_canvas.delete("all")
                
                x_offset = (canvas_width - new_width) // 2
                y_offset = (canvas_height - new_height) // 2
                
                self.single_canvas.create_image(x_offset, y_offset, anchor=tk.NW, image=self.single_canvas.image)
                
                algo_names = {
                    "original": "原图",
                    "perfect": "完美反射算法",
                    "gray": "灰世界算法",
                    "white": "白世界算法",
                    "fusion": "动态权重融合算法"
                }
                
                self.single_info_label.config(
                    text=f"{algo_names.get(selected_key, selected_key)} - 尺寸: {img_width}x{img_height} - 缩放: {int(zoom * 100)}%",
                    foreground="black"
                )
                
            except Exception as e:
                print(f"更新单图视图出错: {e}")
        else:
            self.single_info_label.config(text="该算法尚未处理", foreground="orange")
            
    def save_current_image(self):
        if not self.processed_images:
            return
            
        selected_index = self.view_selector.current()
        algo_map = {
            0: "original",
            1: "perfect",
            2: "gray",
            3: "white",
            4: "fusion"
        }
        
        selected_key = algo_map.get(selected_index, "original")
        
        if selected_key not in self.processed_images:
            messagebox.showwarning("警告", "请先处理图像")
            return
            
        filetypes = [
            ("PNG图像", "*.png"),
            ("JPEG图像", "*.jpg *.jpeg"),
            ("BMP图像", "*.bmp"),
            ("所有文件", "*.*")
        ]
        
        default_name = self.get_save_filename(selected_key)
        
        filepath = filedialog.asksaveasfilename(
            title="保存图像",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=filetypes
        )
        
        if filepath:
            try:
                cv2.imwrite(filepath, self.processed_images[selected_key])
                self.update_status(f"已保存: {os.path.basename(filepath)}")
                messagebox.showinfo("成功", f"图像已保存到:\n{filepath}")
            except Exception as e:
                messagebox.showerror("错误", f"保存图像时出错: {str(e)}")
                
    def save_all_images(self):
        if not self.processed_images or len(self.processed_images) <= 1:
            messagebox.showwarning("警告", "请先处理图像")
            return
            
        directory = filedialog.askdirectory(title="选择保存目录")
        
        if directory:
            try:
                base_name = os.path.splitext(os.path.basename(self.current_image_path))[0]
                
                saved_count = 0
                for key, img in self.processed_images.items():
                    if key == "original":
                        continue
                        
                    suffix = self.get_suffix(key)
                    filename = f"{base_name}_{suffix}.png"
                    filepath = os.path.join(directory, filename)
                    
                    cv2.imwrite(filepath, img)
                    saved_count += 1
                    
                self.update_status(f"已保存 {saved_count} 张图像到: {directory}")
                messagebox.showinfo("成功", f"已保存 {saved_count} 张处理后的图像到:\n{directory}")
                
            except Exception as e:
                messagebox.showerror("错误", f"保存图像时出错: {str(e)}")
                
    def get_save_filename(self, key):
        base_name = os.path.splitext(os.path.basename(self.current_image_path))[0]
        suffix = self.get_suffix(key)
        return f"{base_name}_{suffix}.png"
        
    def get_suffix(self, key):
        suffix_map = {
            "original": "original",
            "perfect": "perfect_reflector",
            "gray": "gray_world",
            "white": "white_world",
            "fusion": "dynamic_fusion"
        }
        return suffix_map.get(key, "processed")
        
    def on_algorithm_change(self):
        if self.processed_images and len(self.processed_images) > 1:
            self.display_images()
            
    def on_parameter_change(self, *args):
        self.percentile_label.config(text=f"{self.percentile_var.get():.1f}%")
        self.gamma_label.config(text=f"{self.gamma_var.get():.1f}")
        self.brightness_label.config(text=f"{self.brightness_var.get()}")
        self.contrast_label.config(text=f"{self.contrast_var.get()}")
        
        if self.auto_enhance_var.get():
            self.gamma_scale.config(state=tk.DISABLED)
            self.brightness_scale.config(state=tk.DISABLED)
            self.contrast_scale.config(state=tk.DISABLED)
        else:
            self.gamma_scale.config(state=tk.NORMAL)
            self.brightness_scale.config(state=tk.NORMAL)
            self.contrast_scale.config(state=tk.NORMAL)
            
    def on_view_change(self, event=None):
        self.update_single_view()
        
    def on_zoom_change(self, *args):
        zoom = self.zoom_var.get()
        self.zoom_label.config(text=f"{int(zoom * 100)}%")
        self.update_single_view()
        
    def reset_parameters(self):
        self.percentile_var.set(99.0)
        self.black_point_var.set(0)
        self.white_point_var.set(255)
        self.gamma_var.set(1.0)
        self.brightness_var.set(0)
        self.contrast_var.set(0)
        self.auto_enhance_var.set(True)
        self.zoom_var.set(1.0)
        
        self.on_parameter_change()
        self.update_status("参数已重置")
        
    def update_status(self, message):
        self.status_var.set(message)


def main():
    root = tk.Tk()
    
    try:
        root.tk.call('tk', 'scaling', 1.0)
    except:
        pass
        
    app = WhiteBalanceApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

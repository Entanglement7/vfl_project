import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from data_preprocessing_demo import generate_synthetic_data, data_cleaning_and_split
from performance_metrics import calculate_top1_accuracy, calculate_f1_score


class AttackerModel(nn.Module):
    """攻击者模型"""
    def __init__(self, input_dim, num_classes):
        super(AttackerModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, num_classes)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class MaliciousOptimizer(optim.Optimizer):
    """恶意本地优化器"""
    def __init__(self, params, lr=1e-3, maliciousness=0.5):
        defaults = dict(lr=lr, maliciousness=maliciousness)
        super(MaliciousOptimizer, self).__init__(params, defaults)
    
    def step(self, closure=None):
        """执行恶意优化步骤"""
        loss = None
        if closure is not None:
            loss = closure()
        
        for group in self.param_groups:
            lr = group['lr']
            maliciousness = group['maliciousness']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                # 正常的梯度更新
                grad = p.grad.data
                
                # 注入恶意噪声
                noise = torch.randn_like(grad) * maliciousness
                malicious_grad = grad + noise
                
                # 更新参数
                p.data = p.data - lr * malicious_grad
        
        return loss


class AttackVisualizer:
    """攻击可视化器"""
    def __init__(self, root):
        self.root = root
        self.root.title("VFL Attack Visualizer")
        self.root.geometry("900x700")
        
        # 生成数据
        self.X, self.y = generate_synthetic_data()
        self.X_train_1, self.X_train_2, self.y_train, self.X_test_1, self.X_test_2, self.y_test = data_cleaning_and_split(self.X, self.y)
        self.input_dim = self.X_train_1.shape[1]
        self.num_classes = len(np.unique(self.y_train))
        
        # 创建主框架
        self.main_frame = ttk.Frame(self.root, padding="10")
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 创建选项卡
        self.notebook = ttk.Notebook(self.main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # 创建被动攻击选项卡
        self.passive_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.passive_tab, text="Passive Attack")
        
        # 创建主动攻击选项卡
        self.active_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.active_tab, text="Active Attack")
        
        # 创建辅助数据实验选项卡
        self.aux_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.aux_tab, text="Aux Data Experiment")
        
        # 初始化选项卡内容
        self.init_passive_tab()
        self.init_active_tab()
        self.init_aux_tab()
    
    def init_passive_tab(self):
        """初始化被动攻击选项卡"""
        # 创建控件
        ttk.Label(self.passive_tab, text="Passive Label Inference Attack").pack(pady=10)
        
        # 训练参数
        param_frame = ttk.LabelFrame(self.passive_tab, text="Training Parameters")
        param_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(param_frame, text="Epochs:").grid(row=0, column=0, padx=5, pady=5)
        self.passive_epochs = ttk.Entry(param_frame, width=10)
        self.passive_epochs.insert(0, "50")
        self.passive_epochs.grid(row=0, column=1, padx=5, pady=5)
        
        # 训练按钮
        self.train_passive_btn = ttk.Button(self.passive_tab, text="Train Model", command=self.train_passive)
        self.train_passive_btn.pack(pady=10)
        
        # 结果显示
        self.passive_results = ttk.Label(self.passive_tab, text="Results will be displayed here")
        self.passive_results.pack(pady=10)
        
        # 图表
        self.passive_fig, self.passive_ax = plt.subplots(figsize=(8, 4))
        self.passive_canvas = FigureCanvasTkAgg(self.passive_fig, master=self.passive_tab)
        self.passive_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, pady=10)
    
    def init_active_tab(self):
        """初始化主动攻击选项卡"""
        # 创建控件
        ttk.Label(self.active_tab, text="Active Label Inference Attack").pack(pady=10)
        
        # 训练参数
        param_frame = ttk.LabelFrame(self.active_tab, text="Training Parameters")
        param_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(param_frame, text="Epochs:").grid(row=0, column=0, padx=5, pady=5)
        self.active_epochs = ttk.Entry(param_frame, width=10)
        self.active_epochs.insert(0, "50")
        self.active_epochs.grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Label(param_frame, text="Maliciousness:").grid(row=0, column=2, padx=5, pady=5)
        self.maliciousness = ttk.Entry(param_frame, width=10)
        self.maliciousness.insert(0, "0.5")
        self.maliciousness.grid(row=0, column=3, padx=5, pady=5)
        
        # 训练按钮
        self.train_active_btn = ttk.Button(self.active_tab, text="Train Model", command=self.train_active)
        self.train_active_btn.pack(pady=10)
        
        # 结果显示
        self.active_results = ttk.Label(self.active_tab, text="Results will be displayed here")
        self.active_results.pack(pady=10)
        
        # 图表
        self.active_fig, self.active_ax = plt.subplots(figsize=(8, 4))
        self.active_canvas = FigureCanvasTkAgg(self.active_fig, master=self.active_tab)
        self.active_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, pady=10)
    
    def init_aux_tab(self):
        """初始化辅助数据实验选项卡"""
        # 创建控件
        ttk.Label(self.aux_tab, text="Auxiliary Data Amount Experiment").pack(pady=10)
        
        # 实验参数
        param_frame = ttk.LabelFrame(self.aux_tab, text="Experiment Parameters")
        param_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(param_frame, text="Epochs:").grid(row=0, column=0, padx=5, pady=5)
        self.aux_epochs = ttk.Entry(param_frame, width=10)
        self.aux_epochs.insert(0, "50")
        self.aux_epochs.grid(row=0, column=1, padx=5, pady=5)
        
        # 运行按钮
        self.run_aux_btn = ttk.Button(self.aux_tab, text="Run Experiment", command=self.run_aux_experiment)
        self.run_aux_btn.pack(pady=10)
        
        # 结果显示
        self.aux_results = ttk.Label(self.aux_tab, text="Results will be displayed here")
        self.aux_results.pack(pady=10)
        
        # 图表
        self.aux_fig, (self.aux_ax1, self.aux_ax2) = plt.subplots(1, 2, figsize=(8, 4))
        self.aux_canvas = FigureCanvasTkAgg(self.aux_fig, master=self.aux_tab)
        self.aux_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, pady=10)
    
    def train_passive(self):
        """训练被动攻击模型"""
        try:
            epochs = int(self.passive_epochs.get())
            
            # 初始化模型
            model = AttackerModel(self.input_dim, self.num_classes)
            optimizer = optim.Adam(model.parameters(), lr=1e-3)
            criterion = nn.CrossEntropyLoss()
            
            # 训练
            model.train()
            X_tensor = torch.tensor(self.X_train_1, dtype=torch.float32)
            y_tensor = torch.tensor(self.y_train, dtype=torch.long)
            
            losses = []
            accuracies = []
            
            for epoch in range(epochs):
                output = model(X_tensor)
                loss = criterion(output, y_tensor)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                acc = calculate_top1_accuracy(output, y_tensor)
                losses.append(loss.item())
                accuracies.append(acc)
            
            # 评估
            model.eval()
            with torch.no_grad():
                output_train = model(X_tensor)
                output_test = model(torch.tensor(self.X_test_1, dtype=torch.float32))
                
                train_acc = calculate_top1_accuracy(output_train, y_tensor)
                test_acc = calculate_top1_accuracy(output_test, torch.tensor(self.y_test, dtype=torch.long))
                
                train_f1 = calculate_f1_score(output_train, y_tensor, average='macro')
                test_f1 = calculate_f1_score(output_test, torch.tensor(self.y_test, dtype=torch.long), average='macro')
            
            # 更新结果
            result_text = f"Train Accuracy: {train_acc:.4f}, Test Accuracy: {test_acc:.4f}\n"
            result_text += f"Train F1 Score: {train_f1:.4f}, Test F1 Score: {test_f1:.4f}"
            self.passive_results.config(text=result_text)
            
            # 更新图表
            self.passive_ax.clear()
            self.passive_ax.plot(range(epochs), losses, label='Loss')
            self.passive_ax.plot(range(epochs), accuracies, label='Accuracy')
            self.passive_ax.set_xlabel('Epoch')
            self.passive_ax.set_ylabel('Value')
            self.passive_ax.set_title('Training Progress')
            self.passive_ax.legend()
            self.passive_canvas.draw()
            
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")
    
    def train_active(self):
        """训练主动攻击模型"""
        try:
            epochs = int(self.active_epochs.get())
            maliciousness = float(self.maliciousness.get())
            
            # 初始化模型
            model = AttackerModel(self.input_dim, self.num_classes)
            optimizer = MaliciousOptimizer(model.parameters(), lr=1e-3, maliciousness=maliciousness)
            criterion = nn.CrossEntropyLoss()
            
            # 训练
            model.train()
            X_tensor = torch.tensor(self.X_train_1, dtype=torch.float32)
            y_tensor = torch.tensor(self.y_train, dtype=torch.long)
            
            losses = []
            accuracies = []
            
            for epoch in range(epochs):
                output = model(X_tensor)
                loss = criterion(output, y_tensor)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                acc = calculate_top1_accuracy(output, y_tensor)
                losses.append(loss.item())
                accuracies.append(acc)
            
            # 评估
            model.eval()
            with torch.no_grad():
                output_train = model(X_tensor)
                output_test = model(torch.tensor(self.X_test_1, dtype=torch.float32))
                
                train_acc = calculate_top1_accuracy(output_train, y_tensor)
                test_acc = calculate_top1_accuracy(output_test, torch.tensor(self.y_test, dtype=torch.long))
                
                train_f1 = calculate_f1_score(output_train, y_tensor, average='macro')
                test_f1 = calculate_f1_score(output_test, torch.tensor(self.y_test, dtype=torch.long), average='macro')
            
            # 更新结果
            result_text = f"Train Accuracy: {train_acc:.4f}, Test Accuracy: {test_acc:.4f}\n"
            result_text += f"Train F1 Score: {train_f1:.4f}, Test F1 Score: {test_f1:.4f}"
            self.active_results.config(text=result_text)
            
            # 更新图表
            self.active_ax.clear()
            self.active_ax.plot(range(epochs), losses, label='Loss')
            self.active_ax.plot(range(epochs), accuracies, label='Accuracy')
            self.active_ax.set_xlabel('Epoch')
            self.active_ax.set_ylabel('Value')
            self.active_ax.set_title('Training Progress')
            self.active_ax.legend()
            self.active_canvas.draw()
            
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")
    
    def run_aux_experiment(self):
        """运行辅助数据实验"""
        try:
            epochs = int(self.aux_epochs.get())
            
            # 定义辅助数据量比例
            aux_ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            
            # 存储结果
            train_accuracies = []
            test_accuracies = []
            train_f1s = []
            test_f1s = []
            
            # 运行实验
            for ratio in aux_ratios:
                # 计算辅助数据量
                n_aux = int(len(self.X_train_1) * ratio)
                
                # 随机选择辅助数据
                np.random.seed(42)
                aux_indices = np.random.choice(len(self.X_train_1), n_aux, replace=False)
                X_aux = self.X_train_1[aux_indices]
                y_aux = self.y_train[aux_indices]
                
                # 初始化并训练模型
                model = AttackerModel(self.input_dim, self.num_classes)
                optimizer = optim.Adam(model.parameters(), lr=1e-3)
                criterion = nn.CrossEntropyLoss()
                
                # 训练
                model.train()
                X_tensor = torch.tensor(X_aux, dtype=torch.float32)
                y_tensor = torch.tensor(y_aux, dtype=torch.long)
                
                for epoch in range(epochs):
                    output = model(X_tensor)
                    loss = criterion(output, y_tensor)
                    
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                
                # 评估
                model.eval()
                with torch.no_grad():
                    output_train = model(torch.tensor(self.X_train_1, dtype=torch.float32))
                    output_test = model(torch.tensor(self.X_test_1, dtype=torch.float32))
                    
                    train_acc = calculate_top1_accuracy(output_train, torch.tensor(self.y_train, dtype=torch.long))
                    test_acc = calculate_top1_accuracy(output_test, torch.tensor(self.y_test, dtype=torch.long))
                    
                    train_f1 = calculate_f1_score(output_train, torch.tensor(self.y_train, dtype=torch.long), average='macro')
                    test_f1 = calculate_f1_score(output_test, torch.tensor(self.y_test, dtype=torch.long), average='macro')
                
                # 存储结果
                train_accuracies.append(train_acc)
                test_accuracies.append(test_acc)
                train_f1s.append(train_f1)
                test_f1s.append(test_f1)
            
            # 更新结果
            max_acc_idx = np.argmax(test_accuracies)
            result_text = f"Best Test Accuracy: {test_accuracies[max_acc_idx]:.4f} (at ratio: {aux_ratios[max_acc_idx]:.1f})\n"
            result_text += f"Best Test F1 Score: {test_f1s[max_acc_idx]:.4f} (at ratio: {aux_ratios[max_acc_idx]:.1f})"
            self.aux_results.config(text=result_text)
            
            # 更新图表
            self.aux_ax1.clear()
            self.aux_ax1.plot(aux_ratios, train_accuracies, label='Train Accuracy')
            self.aux_ax1.plot(aux_ratios, test_accuracies, label='Test Accuracy')
            self.aux_ax1.set_xlabel('Auxiliary Data Ratio')
            self.aux_ax1.set_ylabel('Accuracy')
            self.aux_ax1.set_title('Effect on Accuracy')
            self.aux_ax1.legend()
            
            self.aux_ax2.clear()
            self.aux_ax2.plot(aux_ratios, train_f1s, label='Train F1 Score')
            self.aux_ax2.plot(aux_ratios, test_f1s, label='Test F1 Score')
            self.aux_ax2.set_xlabel('Auxiliary Data Ratio')
            self.aux_ax2.set_ylabel('F1 Score')
            self.aux_ax2.set_title('Effect on F1 Score')
            self.aux_ax2.legend()
            
            self.aux_fig.tight_layout()
            self.aux_canvas.draw()
            
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")


def main():
    root = tk.Tk()
    app = AttackVisualizer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
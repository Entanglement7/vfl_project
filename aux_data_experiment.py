import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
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


class PassiveAttack:
    """被动攻击实现"""
    def __init__(self, input_dim, num_classes):
        self.attacker_model = AttackerModel(input_dim, num_classes)
        self.optimizer = optim.Adam(self.attacker_model.parameters(), lr=1e-3)
        self.criterion = nn.CrossEntropyLoss()
    
    def train(self, X, y, epochs=50):
        """训练攻击者模型"""
        self.attacker_model.train()
        
        # 转换为张量
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        
        for epoch in range(epochs):
            # 前向传播
            output = self.attacker_model(X_tensor)
            loss = self.criterion(output, y_tensor)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
    
    def evaluate(self, X, y):
        """评估攻击效果"""
        self.attacker_model.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32)
            y_tensor = torch.tensor(y, dtype=torch.long)
            output = self.attacker_model(X_tensor)
            
            top1 = calculate_top1_accuracy(output, y_tensor)
            f1 = calculate_f1_score(output, y_tensor, average='macro')
            
            return top1, f1


def run_aux_data_experiment():
    """运行辅助数据量梯度实验"""
    print("=== Auxiliary Data Amount Gradient Experiment ===")
    
    # 生成合成数据
    X, y = generate_synthetic_data()
    
    # 数据清洗与垂直切分
    X_train_1, X_train_2, y_train, X_test_1, X_test_2, y_test = data_cleaning_and_split(X, y)
    
    input_dim = X_train_1.shape[1]
    num_classes = len(np.unique(y_train))
    
    # 定义辅助数据量比例
    aux_ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    # 存储实验结果
    results = {
        'aux_ratios': aux_ratios,
        'train_accuracy': [],
        'test_accuracy': [],
        'train_f1': [],
        'test_f1': []
    }
    
    # 运行实验
    for ratio in aux_ratios:
        print(f"\nTesting with auxiliary data ratio: {ratio:.1f}")
        
        # 计算辅助数据量
        n_aux = int(len(X_train_1) * ratio)
        
        # 随机选择辅助数据
        np.random.seed(42)
        aux_indices = np.random.choice(len(X_train_1), n_aux, replace=False)
        X_aux = X_train_1[aux_indices]
        y_aux = y_train[aux_indices]
        
        # 初始化并训练攻击者模型
        attack = PassiveAttack(input_dim, num_classes)
        attack.train(X_aux, y_aux, epochs=50)
        
        # 评估攻击效果
        train_acc, train_f1 = attack.evaluate(X_train_1, y_train)
        test_acc, test_f1 = attack.evaluate(X_test_1, y_test)
        
        # 存储结果
        results['train_accuracy'].append(train_acc)
        results['test_accuracy'].append(test_acc)
        results['train_f1'].append(train_f1)
        results['test_f1'].append(test_f1)
        
        print(f"Train Accuracy: {train_acc:.4f}, Test Accuracy: {test_acc:.4f}")
        print(f"Train F1 Score: {train_f1:.4f}, Test F1 Score: {test_f1:.4f}")
    
    # 绘制结果
    plot_results(results)
    
    # 输出结果到文件
    with open('aux_data_experiment_results.txt', 'w') as f:
        f.write("=== Auxiliary Data Amount Gradient Experiment Results ===\n\n")
        f.write("Aux Ratio | Train Acc | Test Acc | Train F1 | Test F1\n")
        f.write("----------|-----------|----------|----------|----------\n")
        
        for i, ratio in enumerate(aux_ratios):
            f.write(f"{ratio:.1f}       | {results['train_accuracy'][i]:.4f}    | {results['test_accuracy'][i]:.4f}   | {results['train_f1'][i]:.4f}   | {results['test_f1'][i]:.4f}\n")
    
    print("\n=== Results saved to 'aux_data_experiment_results.txt' ===")


def plot_results(results):
    """绘制实验结果"""
    plt.figure(figsize=(12, 6))
    
    # 准确率曲线
    plt.subplot(1, 2, 1)
    plt.plot(results['aux_ratios'], results['train_accuracy'], label='Train Accuracy')
    plt.plot(results['aux_ratios'], results['test_accuracy'], label='Test Accuracy')
    plt.xlabel('Auxiliary Data Ratio')
    plt.ylabel('Accuracy')
    plt.title('Effect of Auxiliary Data Amount on Accuracy')
    plt.legend()
    plt.grid(True)
    
    # F1 Score曲线
    plt.subplot(1, 2, 2)
    plt.plot(results['aux_ratios'], results['train_f1'], label='Train F1 Score')
    plt.plot(results['aux_ratios'], results['test_f1'], label='Test F1 Score')
    plt.xlabel('Auxiliary Data Ratio')
    plt.ylabel('F1 Score')
    plt.title('Effect of Auxiliary Data Amount on F1 Score')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('aux_data_experiment_results.png')
    print("\n=== Results plot saved to 'aux_data_experiment_results.png' ===")


def main():
    run_aux_data_experiment()


if __name__ == "__main__":
    main()
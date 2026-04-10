import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from data_preprocessing_demo import generate_synthetic_data, data_cleaning_and_split
from performance_metrics import calculate_top1_accuracy, calculate_f1_score


class MaliciousOptimizer(optim.Optimizer):
    """恶意本地优化器，用于主动攻击"""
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
                p.data.add_(-lr, malicious_grad)
        
        return loss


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


class ActiveAttack:
    """主动攻击实现"""
    def __init__(self, input_dim, num_classes, maliciousness=0.5):
        self.attacker_model = AttackerModel(input_dim, num_classes)
        self.optimizer = MaliciousOptimizer(self.attacker_model.parameters(), lr=1e-3, maliciousness=maliciousness)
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
            
            if (epoch + 1) % 10 == 0:
                top1 = calculate_top1_accuracy(output, y_tensor)
                print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}, Top-1 Accuracy: {top1:.4f}")
    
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
            
            if (epoch + 1) % 10 == 0:
                top1 = calculate_top1_accuracy(output, y_tensor)
                print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}, Top-1 Accuracy: {top1:.4f}")
    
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


def compare_attacks():
    """对比被动攻击与主动攻击"""
    print("=== Comparing Passive vs Active Attacks ===")
    
    # 生成合成数据
    X, y = generate_synthetic_data()
    
    # 数据清洗与垂直切分
    X_train_1, X_train_2, y_train, X_test_1, X_test_2, y_test = data_cleaning_and_split(X, y)
    
    input_dim = X_train_1.shape[1]
    num_classes = len(np.unique(y_train))
    
    print("\n=== Passive Attack ===")
    passive_attack = PassiveAttack(input_dim, num_classes)
    passive_attack.train(X_train_1, y_train, epochs=50)
    passive_train_acc, passive_train_f1 = passive_attack.evaluate(X_train_1, y_train)
    passive_test_acc, passive_test_f1 = passive_attack.evaluate(X_test_1, y_test)
    
    print("\n=== Active Attack ===")
    active_attack = ActiveAttack(input_dim, num_classes, maliciousness=0.5)
    active_attack.train(X_train_1, y_train, epochs=50)
    active_train_acc, active_train_f1 = active_attack.evaluate(X_train_1, y_train)
    active_test_acc, active_test_f1 = active_attack.evaluate(X_test_1, y_test)
    
    # 输出结果
    print("\n=== Attack Comparison Results ===")
    print("Passive Attack:")
    print(f"Training Accuracy: {passive_train_acc:.4f}, F1 Score: {passive_train_f1:.4f}")
    print(f"Test Accuracy: {passive_test_acc:.4f}, F1 Score: {passive_test_f1:.4f}")
    
    print("\nActive Attack:")
    print(f"Training Accuracy: {active_train_acc:.4f}, F1 Score: {active_train_f1:.4f}")
    print(f"Test Accuracy: {active_test_acc:.4f}, F1 Score: {active_test_f1:.4f}")
    
    # 分析差异
    print("\n=== Performance Analysis ===")
    acc_diff = active_test_acc - passive_test_acc
    f1_diff = active_test_f1 - passive_test_f1
    
    if acc_diff > 0:
        print(f"Active attack outperforms passive attack by {acc_diff:.4f} in accuracy.")
    elif acc_diff < 0:
        print(f"Passive attack outperforms active attack by {-acc_diff:.4f} in accuracy.")
    else:
        print("Both attacks have similar accuracy.")
    
    if f1_diff > 0:
        print(f"Active attack outperforms passive attack by {f1_diff:.4f} in F1 score.")
    elif f1_diff < 0:
        print(f"Passive attack outperforms active attack by {-f1_diff:.4f} in F1 score.")
    else:
        print("Both attacks have similar F1 score.")
    
    # 输出结果到文件
    with open('attack_comparison_results.txt', 'w') as f:
        f.write("=== Passive vs Active Attack Comparison ===\n\n")
        
        f.write("Passive Attack Results:\n")
        f.write(f"Training Accuracy: {passive_train_acc:.4f}\n")
        f.write(f"Training F1 Score: {passive_train_f1:.4f}\n")
        f.write(f"Test Accuracy: {passive_test_acc:.4f}\n")
        f.write(f"Test F1 Score: {passive_test_f1:.4f}\n\n")
        
        f.write("Active Attack Results:\n")
        f.write(f"Training Accuracy: {active_train_acc:.4f}\n")
        f.write(f"Training F1 Score: {active_train_f1:.4f}\n")
        f.write(f"Test Accuracy: {active_test_acc:.4f}\n")
        f.write(f"Test F1 Score: {active_test_f1:.4f}\n\n")
        
        f.write("Performance Differences:\n")
        f.write(f"Accuracy Difference (Active - Passive): {acc_diff:.4f}\n")
        f.write(f"F1 Score Difference (Active - Passive): {f1_diff:.4f}\n")
    
    print("\n=== Results saved to 'attack_comparison_results.txt' ===")


def main():
    compare_attacks()


if __name__ == "__main__":
    main()
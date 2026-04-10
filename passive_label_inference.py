import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from data_preprocessing_demo import generate_synthetic_data, data_cleaning_and_split
from performance_metrics import calculate_top1_accuracy, calculate_top5_accuracy, calculate_f1_score


class AttackerModel(nn.Module):
    """攻击者模型，用于从部分特征推断标签"""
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


class PassiveLabelInferenceAttack:
    """被动标签推理攻击实现"""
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
    
    def attack(self, X):
        """执行标签推理攻击"""
        self.attacker_model.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32)
            output = self.attacker_model(X_tensor)
            _, predicted = output.max(1)
            return predicted.cpu().numpy()
    
    def evaluate(self, X, y):
        """评估攻击效果"""
        self.attacker_model.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32)
            y_tensor = torch.tensor(y, dtype=torch.long)
            output = self.attacker_model(X_tensor)
            
            top1 = calculate_top1_accuracy(output, y_tensor)
            
            # 只有当类别数量大于等于5时才计算Top-5准确率
            num_classes = output.shape[1]
            if num_classes >= 5:
                top5 = calculate_top5_accuracy(output, y_tensor)
            else:
                top5 = None
            
            f1 = calculate_f1_score(output, y_tensor, average='macro')
            
            return top1, top5, f1


def main():
    print("=== Passive Label Inference Attack ===")
    print("This attack demonstrates the severity of privacy breaches in VFL")
    
    # 生成合成数据
    X, y = generate_synthetic_data()
    
    # 数据清洗与垂直切分
    X_train_1, X_train_2, y_train, X_test_1, X_test_2, y_test = data_cleaning_and_split(X, y)
    
    print("\n=== Attack Setup ===")
    print(f"Attacker has access to: {X_train_1.shape[1]} features")
    print(f"Target labels: {len(np.unique(y_train))} classes")
    
    # 初始化攻击者模型
    input_dim = X_train_1.shape[1]
    num_classes = len(np.unique(y_train))
    attack = PassiveLabelInferenceAttack(input_dim, num_classes)
    
    # 训练攻击者模型
    print("\n=== Training Attacker Model ===")
    attack.train(X_train_1, y_train, epochs=50)
    
    # 评估攻击效果
    print("\n=== Attack Evaluation ===")
    train_top1, train_top5, train_f1 = attack.evaluate(X_train_1, y_train)
    test_top1, test_top5, test_f1 = attack.evaluate(X_test_1, y_test)
    
    print("\n=== Attack Results ===")
    print("Training Set:")
    print(f"Top-1 Accuracy: {train_top1:.4f}")
    if train_top5 is not None:
        print(f"Top-5 Accuracy: {train_top5:.4f}")
    else:
        print("Top-5 Accuracy: N/A (only 2 classes)")
    print(f"F1 Score: {train_f1:.4f}")
    
    print("\nTest Set:")
    print(f"Top-1 Accuracy: {test_top1:.4f}")
    if test_top5 is not None:
        print(f"Top-5 Accuracy: {test_top5:.4f}")
    else:
        print("Top-5 Accuracy: N/A (only 2 classes)")
    print(f"F1 Score: {test_f1:.4f}")
    
    # 展示攻击严重性
    print("\n=== Attack Severity Analysis ===")
    if test_top1 > 0.8:
        print("SEVERE PRIVACY BREACH: Attacker can predict labels with high accuracy!")
        print("The attacker can infer private labels using only a subset of features.")
    elif test_top1 > 0.5:
        print("MODERATE PRIVACY BREACH: Attacker can predict labels with moderate accuracy.")
    else:
        print("LOW PRIVACY BREACH: Attacker has limited ability to predict labels.")
    
    # 示例攻击
    print("\n=== Attack Demo ===")
    sample_idx = 0
    sample_feature = X_test_1[sample_idx: sample_idx+1]
    true_label = y_test[sample_idx]
    predicted_label = attack.attack(sample_feature)[0]
    
    print(f"Sample feature shape: {sample_feature.shape}")
    print(f"True label: {true_label}")
    print(f"Predicted label: {predicted_label}")
    print(f"Attack successful: {predicted_label == true_label}")


if __name__ == "__main__":
    main()
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from performance_metrics import calculate_top1_accuracy, calculate_top5_accuracy, calculate_f1_score


def generate_correlated_data():
    """生成具有相关性的合成数据"""
    print("Generating correlated synthetic data...")
    
    # 生成1000个样本
    np.random.seed(42)
    n_samples = 1000
    
    # 生成具有相关性的特征
    # 前15个特征与标签高度相关，后15个特征与标签相关性较低
    X = np.zeros((n_samples, 30))
    y = np.random.randint(0, 2, n_samples)
    
    # 为每个类别生成不同的特征分布
    for i in range(n_samples):
        if y[i] == 0:
            # 类别0的特征分布
            X[i, :15] = np.random.normal(0, 0.5, 15)
            X[i, 15:] = np.random.normal(0, 1.0, 15)
        else:
            # 类别1的特征分布
            X[i, :15] = np.random.normal(1, 0.5, 15)
            X[i, 15:] = np.random.normal(0, 1.0, 15)
    
    print(f"Synthetic data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Class 0 samples: {np.sum(y == 0)}")
    print(f"Class 1 samples: {np.sum(y == 1)}")
    return X, y


def data_cleaning_and_split(X, y):
    """数据清洗与垂直切分"""
    print("Cleaning and splitting data...")
    
    # 数据标准化
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # 分割训练集和测试集
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 垂直切分特征
    # 将30个特征平均分为两部分
    split_point = X_train.shape[1] // 2
    X_train_1 = X_train[:, :split_point]  # 前15个特征（与标签高度相关）
    X_train_2 = X_train[:, split_point:]  # 后15个特征（与标签相关性较低）
    X_test_1 = X_test[:, :split_point]
    X_test_2 = X_test[:, split_point:]
    
    print(f"Original feature shape: {X_train.shape}")
    print(f"Split feature 1 shape: {X_train_1.shape} (highly correlated with labels)")
    print(f"Split feature 2 shape: {X_train_2.shape} (low correlation with labels)")
    
    return X_train_1, X_train_2, y_train, X_test_1, X_test_2, y_test


class AttackerModel(nn.Module):
    """攻击者模型，用于从部分特征推断标签"""
    def __init__(self, input_dim, num_classes):
        super(AttackerModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, num_classes)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = self.fc4(x)
        return x


class PassiveLabelInferenceAttack:
    """被动标签推理攻击实现"""
    def __init__(self, input_dim, num_classes):
        self.attacker_model = AttackerModel(input_dim, num_classes)
        self.optimizer = optim.Adam(self.attacker_model.parameters(), lr=1e-3)
        self.criterion = nn.CrossEntropyLoss()
    
    def train(self, X, y, epochs=100):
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
            
            if (epoch + 1) % 20 == 0:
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
    print("=== Passive Label Inference Attack (Advanced) ===")
    print("This attack demonstrates the severity of privacy breaches in VFL")
    
    # 生成具有相关性的合成数据
    X, y = generate_correlated_data()
    
    # 数据清洗与垂直切分
    X_train_1, X_train_2, y_train, X_test_1, X_test_2, y_test = data_cleaning_and_split(X, y)
    
    print("\n=== Attack Setup ===")
    print(f"Attacker has access to: {X_train_1.shape[1]} features (highly correlated with labels)")
    print(f"Target labels: {len(np.unique(y_train))} classes")
    
    # 初始化攻击者模型
    input_dim = X_train_1.shape[1]
    num_classes = len(np.unique(y_train))
    attack = PassiveLabelInferenceAttack(input_dim, num_classes)
    
    # 训练攻击者模型
    print("\n=== Training Attacker Model ===")
    attack.train(X_train_1, y_train, epochs=100)
    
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
        print("This demonstrates the critical privacy risks in vertical federated learning.")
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
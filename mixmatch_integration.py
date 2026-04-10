import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from passive_label_inference_advanced import generate_correlated_data, data_cleaning_and_split
from performance_metrics import calculate_top1_accuracy, calculate_f1_score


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


class MixMatch:
    """MixMatch算法实现"""
    def __init__(self, model, input_dim, num_classes, alpha=0.75, lambda_u=100):
        self.model = model
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.alpha = alpha
        self.lambda_u = lambda_u
        self.optimizer = optim.Adam(model.parameters(), lr=1e-3)
        self.criterion = nn.CrossEntropyLoss()
    
    def mixup(self, x1, y1, x2, y2):
        """MixUp数据增强"""
        batch_size = x1.size(0)
        lam = np.random.beta(self.alpha, self.alpha, batch_size)
        lam = torch.tensor(lam, dtype=torch.float32).unsqueeze(1)
        
        mixed_x = lam * x1 + (1 - lam) * x2
        mixed_y = lam * y1 + (1 - lam) * y2
        
        return mixed_x, mixed_y
    
    def train(self, X_labeled, y_labeled, X_unlabeled, epochs=100):
        """使用MixMatch训练模型"""
        self.model.train()
        
        # 转换为张量
        X_labeled_tensor = torch.tensor(X_labeled, dtype=torch.float32)
        y_labeled_tensor = torch.tensor(y_labeled, dtype=torch.long)
        X_unlabeled_tensor = torch.tensor(X_unlabeled, dtype=torch.float32)
        
        # 生成标签的one-hot编码
        y_labeled_onehot = torch.zeros(len(y_labeled), self.num_classes)
        y_labeled_onehot.scatter_(1, y_labeled_tensor.unsqueeze(1), 1)
        
        for epoch in range(epochs):
            # 处理有标签数据
            indices = torch.randperm(len(X_labeled_tensor))
            batch_size = min(32, len(indices))
            batch_indices = indices[:batch_size]
            x_labeled = X_labeled_tensor[batch_indices]
            y_labeled = y_labeled_onehot[batch_indices]
            
            # 处理无标签数据
            unlabeled_indices = torch.randperm(len(X_unlabeled_tensor))
            unlabeled_batch_size = batch_size
            unlabeled_batch_indices = unlabeled_indices[:unlabeled_batch_size]
            x_unlabeled = X_unlabeled_tensor[unlabeled_batch_indices]
            
            # 对无标签数据进行预测，生成伪标签
            with torch.no_grad():
                self.model.eval()
                output = self.model(x_unlabeled)
                p = torch.softmax(output, dim=1)
                # 计算伪标签（取平均）
                q = p
                self.model.train()
            
            # 数据增强：对无标签数据进行扰动
            x_unlabeled_aug = x_unlabeled + torch.randn_like(x_unlabeled) * 0.1
            
            # MixUp
            x_mixed, y_mixed = self.mixup(x_labeled, y_labeled, x_unlabeled_aug, q)
            
            # 前向传播
            output = self.model(x_mixed)
            loss = self.criterion(output, y_mixed)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            if (epoch + 1) % 20 == 0:
                # 计算有标签数据的准确率
                with torch.no_grad():
                    output_labeled = self.model(X_labeled_tensor)
                    top1 = calculate_top1_accuracy(output_labeled, y_labeled_tensor)
                print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}, Top-1 Accuracy: {top1:.4f}")
    
    def evaluate(self, X, y):
        """评估模型性能"""
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32)
            y_tensor = torch.tensor(y, dtype=torch.long)
            output = self.model(X_tensor)
            
            top1 = calculate_top1_accuracy(output, y_tensor)
            f1 = calculate_f1_score(output, y_tensor, average='macro')
            
            return top1, f1


def main():
    print("=== MixMatch Integration for Passive Label Inference Attack ===")
    print("This demonstrates the use of MixMatch for model fine-tuning")
    
    # 生成具有相关性的合成数据
    X, y = generate_correlated_data()
    
    # 数据清洗与垂直切分
    X_train_1, X_train_2, y_train, X_test_1, X_test_2, y_test = data_cleaning_and_split(X, y)
    
    # 准备有标签和无标签数据
    # 使用20%的数据作为有标签数据，80%作为无标签数据
    labeled_ratio = 0.2
    n_labeled = int(len(X_train_1) * labeled_ratio)
    
    # 随机选择有标签数据
    np.random.seed(42)
    labeled_indices = np.random.choice(len(X_train_1), n_labeled, replace=False)
    unlabeled_indices = np.array([i for i in range(len(X_train_1)) if i not in labeled_indices])
    
    X_labeled = X_train_1[labeled_indices]
    y_labeled = y_train[labeled_indices]
    X_unlabeled = X_train_1[unlabeled_indices]
    
    print("\n=== Data Preparation ===")
    print(f"Total training samples: {len(X_train_1)}")
    print(f"Labeled samples: {len(X_labeled)}")
    print(f"Unlabeled samples: {len(X_unlabeled)}")
    print(f"Test samples: {len(X_test_1)}")
    
    # 初始化攻击者模型
    input_dim = X_train_1.shape[1]
    num_classes = len(np.unique(y_train))
    model = AttackerModel(input_dim, num_classes)
    
    # 初始化MixMatch
    mixmatch = MixMatch(model, input_dim, num_classes)
    
    # 使用MixMatch训练模型
    print("\n=== Training with MixMatch ===")
    mixmatch.train(X_labeled, y_labeled, X_unlabeled, epochs=100)
    
    # 评估模型性能
    print("\n=== Evaluation ===")
    train_top1, train_f1 = mixmatch.evaluate(X_train_1, y_train)
    test_top1, test_f1 = mixmatch.evaluate(X_test_1, y_test)
    
    print("\n=== Results ===")
    print("Training Set:")
    print(f"Top-1 Accuracy: {train_top1:.4f}")
    print(f"F1 Score: {train_f1:.4f}")
    
    print("\nTest Set:")
    print(f"Top-1 Accuracy: {test_top1:.4f}")
    print(f"F1 Score: {test_f1:.4f}")
    
    # 分析结果
    print("\n=== Analysis ===")
    if test_top1 > 0.9:
        print("SUCCESS: MixMatch significantly improved the attack performance!")
        print("The attacker can now predict labels with very high accuracy using limited labeled data.")
    elif test_top1 > 0.7:
        print("GOOD: MixMatch improved the attack performance.")
    else:
        print("MIXMATCH: No significant improvement observed.")


if __name__ == "__main__":
    main()
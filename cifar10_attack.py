import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
from performance_metrics import calculate_top1_accuracy, calculate_top5_accuracy, calculate_f1_score


class AttackerModel(nn.Module):
    """攻击者模型，用于从部分特征推断标签"""
    def __init__(self, input_channels, input_size, num_classes):
        super(AttackerModel, self).__init__()
        # 卷积层
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        
        # 计算全连接层输入维度
        # 输入尺寸：(3, 32, 16)
        # 经过两次池化后：(32, 16) → (16, 8) → (8, 4)
        # 所以展平后的维度是：64 * 8 * 4 = 2048
        self.fc_input_size = 64 * 8 * 4
        
        # 全连接层
        self.fc1 = nn.Linear(self.fc_input_size, 128)
        self.fc2 = nn.Linear(128, num_classes)
    
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        # 动态计算展平后的维度
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class PassiveLabelInferenceAttack:
    """被动标签推理攻击实现"""
    def __init__(self, input_channels, input_size, num_classes):
        self.attacker_model = AttackerModel(input_channels, input_size, num_classes)
        self.optimizer = optim.Adam(self.attacker_model.parameters(), lr=1e-3)
        self.criterion = nn.CrossEntropyLoss()
    
    def train(self, X, y, epochs=20):
        """训练攻击者模型"""
        self.attacker_model.train()
        
        # 转换为张量
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        
        # 创建数据加载器
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
        
        for epoch in range(epochs):
            running_loss = 0.0
            running_acc = 0.0
            
            for batch_X, batch_y in dataloader:
                # 前向传播
                output = self.attacker_model(batch_X)
                loss = self.criterion(output, batch_y)
                
                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                # 计算准确率
                acc = calculate_top1_accuracy(output, batch_y)
                running_loss += loss.item() * batch_X.size(0)
                running_acc += acc * batch_X.size(0)
            
            epoch_loss = running_loss / len(dataset)
            epoch_acc = running_acc / len(dataset)
            
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}, Top-1 Accuracy: {epoch_acc:.4f}")
    
    def evaluate(self, X, y):
        """评估攻击效果"""
        self.attacker_model.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X, dtype=torch.float32)
            y_tensor = torch.tensor(y, dtype=torch.long)
            
            # 创建数据加载器
            dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
            dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False)
            
            total_top1 = 0
            total_top5 = 0
            total_f1 = 0
            total_samples = 0
            
            for batch_X, batch_y in dataloader:
                output = self.attacker_model(batch_X)
                
                # 计算指标
                top1 = calculate_top1_accuracy(output, batch_y)
                top5 = calculate_top5_accuracy(output, batch_y)
                f1 = calculate_f1_score(output, batch_y, average='macro')
                
                # 累加结果
                batch_size = batch_y.size(0)
                total_top1 += top1 * batch_size
                total_top5 += top5 * batch_size
                total_f1 += f1 * batch_size
                total_samples += batch_size
            
            # 计算平均值
            avg_top1 = total_top1 / total_samples
            avg_top5 = total_top5 / total_samples
            avg_f1 = total_f1 / total_samples
            
            return avg_top1, avg_top5, avg_f1


def split_data_vertically(data, split_ratio=0.5):
    """垂直切分数据"""
    # 按宽度维度切分
    split_point = int(data.shape[3] * split_ratio)
    data_a = data[:, :, :, :split_point]
    data_b = data[:, :, :, split_point:]
    return data_a, data_b


def main():
    print("=== CIFAR-10 Passive Label Inference Attack ===")
    
    # 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # 加载CIFAR-10数据集
    print("Loading CIFAR-10 dataset...")
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    
    # 转换为numpy数组
    train_data = torch.stack([trainset[i][0] for i in range(len(trainset))])
    train_labels = torch.tensor([trainset[i][1] for i in range(len(trainset))])
    test_data = torch.stack([testset[i][0] for i in range(len(testset))])
    test_labels = torch.tensor([testset[i][1] for i in range(len(testset))])
    
    print(f"Train data shape: {train_data.shape}")
    print(f"Test data shape: {test_data.shape}")
    
    # 垂直切分数据
    print("\nSplitting data vertically...")
    train_data_a, train_data_b = split_data_vertically(train_data.numpy())
    test_data_a, test_data_b = split_data_vertically(test_data.numpy())
    
    print(f"Split train data A shape: {train_data_a.shape}")
    print(f"Split train data B shape: {train_data_b.shape}")
    print(f"Split test data A shape: {test_data_a.shape}")
    print(f"Split test data B shape: {test_data_b.shape}")
    
    # 初始化攻击者模型
    print("\nInitializing attacker model...")
    input_channels = train_data_a.shape[1]
    input_size = train_data_a.shape[2]
    num_classes = 10
    attack = PassiveLabelInferenceAttack(input_channels, input_size, num_classes)
    
    # 训练攻击者模型
    print("\nTraining attacker model...")
    attack.train(train_data_a, train_labels.numpy(), epochs=20)
    
    # 评估攻击效果
    print("\nEvaluating attack performance...")
    train_top1, train_top5, train_f1 = attack.evaluate(train_data_a, train_labels.numpy())
    test_top1, test_top5, test_f1 = attack.evaluate(test_data_a, test_labels.numpy())
    
    print("\n=== Attack Results ===")
    print("Training Set:")
    print(f"Top-1 Accuracy: {train_top1:.4f}")
    print(f"Top-5 Accuracy: {train_top5:.4f}")
    print(f"F1 Score: {train_f1:.4f}")
    
    print("\nTest Set:")
    print(f"Top-1 Accuracy: {test_top1:.4f}")
    print(f"Top-5 Accuracy: {test_top5:.4f}")
    print(f"F1 Score: {test_f1:.4f}")
    
    # 分析攻击严重性
    print("\n=== Attack Severity Analysis ===")
    if test_top1 > 0.7:
        print("SEVERE PRIVACY BREACH: Attacker can predict labels with high accuracy!")
        print("The attacker can infer private labels using only a subset of features.")
    elif test_top1 > 0.4:
        print("MODERATE PRIVACY BREACH: Attacker can predict labels with moderate accuracy.")
    else:
        print("LOW PRIVACY BREACH: Attacker has limited ability to predict labels.")


if __name__ == "__main__":
    main()
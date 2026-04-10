import torch
import torch.nn as nn
import torch.optim as optim


class BottomModel(nn.Module):
    """底部模型，用于处理部分特征"""
    def __init__(self, input_channels, output_dim):
        super(BottomModel, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.fc = nn.Linear(32 * 8 * 4, output_dim)
    
    def forward(self, x):
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class TopModel(nn.Module):
    """顶部模型，用于聚合底部模型的输出"""
    def __init__(self, input_dim, num_classes):
        super(TopModel, self).__init__()
        self.fc1 = nn.Linear(input_dim * 2, 64)
        self.fc2 = nn.Linear(64, num_classes)
    
    def forward(self, x1, x2):
        x = torch.cat([x1, x2], dim=1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class VFLFramework:
    """VFL框架，管理整个联邦学习过程"""
    def __init__(self, input_channels=3, output_dim=10, num_classes=10):
        self.bottom_model_a = BottomModel(input_channels, output_dim)
        self.bottom_model_b = BottomModel(input_channels, output_dim)
        self.top_model = TopModel(output_dim, num_classes)
        
        # 优化器
        self.optimizer_a = optim.Adam(self.bottom_model_a.parameters(), lr=1e-3)
        self.optimizer_b = optim.Adam(self.bottom_model_b.parameters(), lr=1e-3)
        self.optimizer_top = optim.Adam(self.top_model.parameters(), lr=1e-3)
        
        # 损失函数
        self.criterion = nn.CrossEntropyLoss()
    
    def forward(self, x1, x2):
        """前向传播"""
        output_a = self.bottom_model_a(x1)
        output_b = self.bottom_model_b(x2)
        output = self.top_model(output_a, output_b)
        return output
    
    def train_step(self, x1, x2, target):
        """训练步骤"""
        # 前向传播
        output = self.forward(x1, x2)
        loss = self.criterion(output, target)
        
        # 反向传播
        self.optimizer_a.zero_grad()
        self.optimizer_b.zero_grad()
        self.optimizer_top.zero_grad()
        loss.backward()
        
        # 更新参数
        self.optimizer_a.step()
        self.optimizer_b.step()
        self.optimizer_top.step()
        
        return loss.item()


def split_data(data, split_ratio=0.5):
    """将数据垂直拆分为两部分"""
    # 假设数据形状为 (batch_size, channels, height, width)
    # 按宽度维度拆分
    split_point = int(data.shape[3] * split_ratio)
    data_a = data[:, :, :, :split_point]
    data_b = data[:, :, :, split_point:]
    return data_a, data_b
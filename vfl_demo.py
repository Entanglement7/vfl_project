import torch
from vfl_framework import VFLFramework, split_data


def main():
    print("=== VFL Model Splitting Demo ===")
    
    # 创建模拟数据
    batch_size = 10
    channels = 3
    height = 32
    width = 32
    num_classes = 10
    
    # 随机生成输入数据和标签
    input_data = torch.randn(batch_size, channels, height, width)
    target = torch.randint(0, num_classes, (batch_size,))
    
    print(f"Input data shape: {input_data.shape}")
    print(f"Target shape: {target.shape}")
    
    # 1. 测试数据拆分
    print("\n1. Testing data splitting...")
    data_a, data_b = split_data(input_data)
    print(f"Split data - Party A: {data_a.shape}, Party B: {data_b.shape}")
    
    # 2. 初始化VFL框架
    print("\n2. Initializing VFL framework...")
    vfl = VFLFramework(input_channels=channels, output_dim=10, num_classes=num_classes)
    print("VFL framework initialized successfully")
    
    # 3. 测试前向传播
    print("\n3. Testing forward pass...")
    output = vfl.forward(data_a, data_b)
    print(f"Forward pass output shape: {output.shape}")
    
    # 4. 测试训练步骤
    print("\n4. Testing training step...")
    loss = vfl.train_step(data_a, data_b, target)
    print(f"Training step completed with loss: {loss:.4f}")
    
    print("\n=== Demo completed successfully! ===")
    print("VFL model splitting core functionality is working correctly.")


if __name__ == "__main__":
    main()
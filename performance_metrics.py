import torch
import numpy as np
from sklearn.metrics import f1_score


def calculate_top1_accuracy(output, target):
    """计算Top-1准确率"""
    _, predicted = output.max(1)
    correct = predicted.eq(target).sum().item()
    accuracy = correct / target.size(0)
    return accuracy


def calculate_top5_accuracy(output, target, k=5):
    """计算Top-5准确率"""
    _, topk = output.topk(k, 1, True, True)
    topk = topk.t()
    correct = topk.eq(target.view(1, -1).expand_as(topk))
    correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
    accuracy = correct_k.item() / target.size(0)
    return accuracy


def calculate_f1_score(output, target, average='binary'):
    """计算F1 Score"""
    _, predicted = output.max(1)
    f1 = f1_score(target.cpu().numpy(), predicted.cpu().numpy(), average=average)
    return f1


def evaluate_model(model, dataloader, device='cpu'):
    """评估模型性能"""
    model.eval()
    total_top1 = 0
    total_top5 = 0
    total_f1 = 0
    total_samples = 0
    
    with torch.no_grad():
        for batch in dataloader:
            # 处理不同类型的数据加载器输出
            if isinstance(batch[0], tuple):
                # 对于垂直切分的数据
                x1, x2 = batch[0]
                y = batch[1]
                x1, x2, y = x1.to(device), x2.to(device), y.to(device)
                output = model(x1, x2)
            else:
                # 对于普通数据
                x, y = batch
                x, y = x.to(device), y.to(device)
                output = model(x)
            
            # 计算指标
            top1 = calculate_top1_accuracy(output, y)
            top5 = calculate_top5_accuracy(output, y)
            f1 = calculate_f1_score(output, y)
            
            # 累加结果
            batch_size = y.size(0)
            total_top1 += top1 * batch_size
            total_top5 += top5 * batch_size
            total_f1 += f1 * batch_size
            total_samples += batch_size
    
    # 计算平均值
    avg_top1 = total_top1 / total_samples
    avg_top5 = total_top5 / total_samples
    avg_f1 = total_f1 / total_samples
    
    return avg_top1, avg_top5, avg_f1


def print_metrics(top1, top5, f1):
    """打印性能指标"""
    print(f"Top-1 Accuracy: {top1:.4f}")
    print(f"Top-5 Accuracy: {top5:.4f}")
    print(f"F1 Score: {f1:.4f}")


def main():
    """演示性能指标计算"""
    print("=== Performance Metrics Calculation Demo ===")
    
    # 创建模拟数据
    batch_size = 10
    num_classes = 10
    
    # 随机生成模型输出和目标标签
    output = torch.randn(batch_size, num_classes)
    target = torch.randint(0, num_classes, (batch_size,))
    
    print(f"Output shape: {output.shape}")
    print(f"Target shape: {target.shape}")
    print(f"Target: {target.tolist()}")
    
    # 计算指标
    top1 = calculate_top1_accuracy(output, target)
    top5 = calculate_top5_accuracy(output, target)
    f1 = calculate_f1_score(output, target, average='macro')
    
    # 打印结果
    print("\nCalculated metrics:")
    print_metrics(top1, top5, f1)


if __name__ == "__main__":
    main()
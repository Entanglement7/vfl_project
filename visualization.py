import matplotlib.pyplot as plt
import numpy as np
import torch
from passive_label_inference_advanced import generate_correlated_data, data_cleaning_and_split
from passive_label_inference import PassiveLabelInferenceAttack
from mixmatch_integration import MixMatch, AttackerModel
from performance_metrics import calculate_top1_accuracy, calculate_f1_score


def train_with_vanilla(X, y, epochs=100):
    """使用普通方法训练模型"""
    input_dim = X.shape[1]
    num_classes = len(np.unique(y))
    attack = PassiveLabelInferenceAttack(input_dim, num_classes)
    
    # 转换为张量
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)
    
    losses = []
    accuracies = []
    
    for epoch in range(epochs):
        # 前向传播
        output = attack.attacker_model(X_tensor)
        loss = attack.criterion(output, y_tensor)
        
        # 反向传播
        attack.optimizer.zero_grad()
        loss.backward()
        attack.optimizer.step()
        
        # 计算准确率
        top1 = calculate_top1_accuracy(output, y_tensor)
        
        losses.append(loss.item())
        accuracies.append(top1)
    
    return losses, accuracies, attack


def train_with_mixmatch(X_labeled, y_labeled, X_unlabeled, input_dim, num_classes, epochs=100):
    """使用MixMatch训练模型"""
    model = AttackerModel(input_dim, num_classes)
    mixmatch = MixMatch(model, input_dim, num_classes)
    
    # 转换为张量
    X_labeled_tensor = torch.tensor(X_labeled, dtype=torch.float32)
    y_labeled_tensor = torch.tensor(y_labeled, dtype=torch.long)
    
    losses = []
    accuracies = []
    
    # 生成标签的one-hot编码
    y_labeled_onehot = torch.zeros(len(y_labeled), num_classes)
    y_labeled_onehot.scatter_(1, y_labeled_tensor.unsqueeze(1), 1)
    
    X_unlabeled_tensor = torch.tensor(X_unlabeled, dtype=torch.float32)
    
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
            model.eval()
            output = model(x_unlabeled)
            p = torch.softmax(output, dim=1)
            q = p
            model.train()
        
        # 数据增强：对无标签数据进行扰动
        x_unlabeled_aug = x_unlabeled + torch.randn_like(x_unlabeled) * 0.1
        
        # MixUp
        batch_size = x_labeled.size(0)
        lam = np.random.beta(0.75, 0.75, batch_size)
        lam = torch.tensor(lam, dtype=torch.float32).unsqueeze(1)
        mixed_x = lam * x_labeled + (1 - lam) * x_unlabeled_aug
        mixed_y = lam * y_labeled + (1 - lam) * q
        
        # 前向传播
        output = model(mixed_x)
        loss = mixmatch.criterion(output, mixed_y)
        
        # 反向传播
        mixmatch.optimizer.zero_grad()
        loss.backward()
        mixmatch.optimizer.step()
        
        # 计算准确率
        with torch.no_grad():
            output_labeled = model(X_labeled_tensor)
            top1 = calculate_top1_accuracy(output_labeled, y_labeled_tensor)
        
        losses.append(loss.item())
        accuracies.append(top1)
    
    return losses, accuracies, mixmatch


def plot_training_curves(vanilla_losses, vanilla_accs, mixmatch_losses, mixmatch_accs):
    """绘制训练曲线"""
    plt.figure(figsize=(12, 6))
    
    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(vanilla_losses, label='Vanilla Training')
    plt.plot(mixmatch_losses, label='MixMatch Training')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # 准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(vanilla_accs, label='Vanilla Training')
    plt.plot(mixmatch_accs, label='MixMatch Training')
    plt.title('Training Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_curves.png')
    print("Training curves saved as 'training_curves.png'")


def plot_attack_performance(vanilla_test_acc, mixmatch_test_acc, vanilla_test_f1, mixmatch_test_f1):
    """绘制攻击性能对比"""
    plt.figure(figsize=(10, 6))
    
    labels = ['Top-1 Accuracy', 'F1 Score']
    vanilla_values = [vanilla_test_acc, vanilla_test_f1]
    mixmatch_values = [mixmatch_test_acc, mixmatch_test_f1]
    
    x = np.arange(len(labels))
    width = 0.35
    
    plt.bar(x - width/2, vanilla_values, width, label='Vanilla Attack')
    plt.bar(x + width/2, mixmatch_values, width, label='MixMatch Attack')
    
    plt.ylabel('Score')
    plt.title('Attack Performance Comparison')
    plt.xticks(x, labels)
    plt.ylim(0, 1.1)
    plt.legend()
    
    # 添加数值标签
    for i, v in enumerate(vanilla_values):
        plt.text(i - width/2, v + 0.02, f'{v:.4f}', ha='center')
    for i, v in enumerate(mixmatch_values):
        plt.text(i + width/2, v + 0.02, f'{v:.4f}', ha='center')
    
    plt.tight_layout()
    plt.savefig('attack_performance.png')
    print("Attack performance comparison saved as 'attack_performance.png'")


def main():
    print("=== Visualization of Passive Label Inference Attack Results ===")
    
    # 生成具有相关性的合成数据
    X, y = generate_correlated_data()
    
    # 数据清洗与垂直切分
    X_train_1, X_train_2, y_train, X_test_1, X_test_2, y_test = data_cleaning_and_split(X, y)
    
    # 准备有标签和无标签数据
    labeled_ratio = 0.2
    n_labeled = int(len(X_train_1) * labeled_ratio)
    
    # 随机选择有标签数据
    np.random.seed(42)
    labeled_indices = np.random.choice(len(X_train_1), n_labeled, replace=False)
    unlabeled_indices = np.array([i for i in range(len(X_train_1)) if i not in labeled_indices])
    
    X_labeled = X_train_1[labeled_indices]
    y_labeled = y_train[labeled_indices]
    X_unlabeled = X_train_1[unlabeled_indices]
    
    print("\n=== Training Models ===")
    print("1. Training with vanilla method...")
    vanilla_losses, vanilla_accs, vanilla_attack = train_with_vanilla(X_labeled, y_labeled, epochs=100)
    
    print("2. Training with MixMatch...")
    input_dim = X_train_1.shape[1]
    num_classes = len(np.unique(y_train))
    mixmatch_losses, mixmatch_accs, mixmatch = train_with_mixmatch(X_labeled, y_labeled, X_unlabeled, input_dim, num_classes, epochs=100)
    
    # 评估模型
    print("\n=== Evaluating Models ===")
    vanilla_train_acc, _, vanilla_train_f1 = vanilla_attack.evaluate(X_labeled, y_labeled)
    vanilla_test_acc, _, vanilla_test_f1 = vanilla_attack.evaluate(X_test_1, y_test)
    
    mixmatch_train_acc, mixmatch_train_f1 = mixmatch.evaluate(X_train_1, y_train)
    mixmatch_test_acc, mixmatch_test_f1 = mixmatch.evaluate(X_test_1, y_test)
    
    # 绘制训练曲线
    print("\n=== Generating Visualizations ===")
    plot_training_curves(vanilla_losses, vanilla_accs, mixmatch_losses, mixmatch_accs)
    
    # 绘制攻击性能对比
    plot_attack_performance(vanilla_test_acc, mixmatch_test_acc, vanilla_test_f1, mixmatch_test_f1)
    
    print("\n=== Visualization completed! ===")
    print("Check the generated PNG files for visualizations.")


if __name__ == "__main__":
    main()
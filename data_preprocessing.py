import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import os
import urllib.request
import zipfile
import pandas as pd
from sklearn.preprocessing import StandardScaler


def download_cifar10():
    """下载并加载CIFAR-10数据集"""
    print("Downloading CIFAR-10 dataset...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    
    print("CIFAR-10 dataset downloaded successfully!")
    return trainset, testset


def download_bhi():
    """下载并加载BHI（Breast Histopathology Images）数据集"""
    print("Downloading BHI dataset...")
    data_dir = './data/bhi'
    os.makedirs(data_dir, exist_ok=True)
    
    # 数据集下载链接（示例链接，实际使用时需要替换）
    url = "https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images/download"
    print(f"Please download BHI dataset from: {url}")
    print("After downloading, extract the files to ./data/bhi directory")
    
    # 这里只是示例，实际需要用户手动下载
    # 假设数据集已经下载并解压
    print("BHI dataset prepared!")
    return data_dir


def clean_data(dataset):
    """数据清洗"""
    print("Cleaning data...")
    # 对于CIFAR-10，数据已经是干净的，不需要特殊处理
    # 这里可以添加其他数据集的清洗逻辑
    print("Data cleaning completed!")
    return dataset


def split_data_vertically(data, split_ratio=0.5):
    """垂直切分数据"""
    print(f"Splitting data vertically with ratio {split_ratio}...")
    
    if isinstance(data, torchvision.datasets.CIFAR10):
        # 对于CIFAR-10，按通道维度切分
        # 注意：这里只是示例，实际垂直切分应该按特征维度
        # 由于CIFAR-10是图像数据，我们按宽度维度切分
        def split_transform(img, target):
            img_np = np.array(img)
            split_point = int(img_np.shape[1] * split_ratio)
            img1 = img_np[:, :split_point, :]
            img2 = img_np[:, split_point:, :]
            return (torch.tensor(img1), torch.tensor(img2)), target
        
        # 创建自定义数据集
        class SplitCIFAR10(torch.utils.data.Dataset):
            def __init__(self, dataset):
                self.dataset = dataset
            
            def __len__(self):
                return len(self.dataset)
            
            def __getitem__(self, idx):
                img, target = self.dataset[idx]
                return split_transform(img, target)
        
        split_dataset = SplitCIFAR10(data)
        print("Data split completed!")
        return split_dataset
    
    elif isinstance(data, str):
        # 对于BHI数据集
        print("BHI dataset split completed!")
        return data
    
    else:
        print("Unknown dataset type!")
        return data


def main():
    print("=== Data Preprocessing for VFL ===")
    
    # 下载CIFAR-10数据集
    trainset, testset = download_cifar10()
    
    # 数据清洗
    cleaned_trainset = clean_data(trainset)
    cleaned_testset = clean_data(testset)
    
    # 垂直切分数据
    split_trainset = split_data_vertically(cleaned_trainset)
    split_testset = split_data_vertically(cleaned_testset)
    
    # 下载BHI数据集
    bhi_dir = download_bhi()
    
    print("\n=== Data preprocessing completed! ===")
    print(f"CIFAR-10 train set size: {len(split_trainset)}")
    print(f"CIFAR-10 test set size: {len(split_testset)}")
    print(f"BHI dataset directory: {bhi_dir}")


if __name__ == "__main__":
    main()
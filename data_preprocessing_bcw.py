import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os


def download_and_process_bcw():
    """下载并处理BCW数据集"""
    print("Downloading and processing BCW dataset...")
    
    # 数据集URL
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
    
    # 下载数据集
    import urllib.request
    data_dir = './data'
    os.makedirs(data_dir, exist_ok=True)
    file_path = os.path.join(data_dir, 'wdbc.data')
    
    if not os.path.exists(file_path):
        print("Downloading BCW dataset...")
        urllib.request.urlretrieve(url, file_path)
        print("Download completed!")
    else:
        print("BCW dataset already exists.")
    
    # 读取数据集
    column_names = ['id', 'diagnosis'] + [f'feature_{i}' for i in range(1, 31)]
    df = pd.read_csv(file_path, names=column_names)
    
    print(f"BCW dataset shape: {df.shape}")
    return df


def data_cleaning_and_split(df):
    """数据清洗与垂直切分"""
    print("Cleaning and splitting data...")
    
    # 数据清洗
    # 移除ID列
    df = df.drop('id', axis=1)
    
    # 将诊断结果转换为数字（M=1, B=0）
    df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})
    
    # 分离特征和标签
    X = df.drop('diagnosis', axis=1).values
    y = df['diagnosis'].values
    
    # 数据标准化
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # 分割训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 垂直切分特征
    # 将30个特征平均分为两部分
    split_point = X_train.shape[1] // 2
    X_train_1 = X_train[:, :split_point]
    X_train_2 = X_train[:, split_point:]
    X_test_1 = X_test[:, :split_point]
    X_test_2 = X_test[:, split_point:]
    
    print(f"Original feature shape: {X_train.shape}")
    print(f"Split feature 1 shape: {X_train_1.shape}")
    print(f"Split feature 2 shape: {X_train_2.shape}")
    
    return X_train_1, X_train_2, y_train, X_test_1, X_test_2, y_test


def main():
    print("=== Data Preprocessing for VFL ===")
    
    # 下载并处理BCW数据集
    df = download_and_process_bcw()
    
    # 数据清洗与垂直切分
    X_train_1, X_train_2, y_train, X_test_1, X_test_2, y_test = data_cleaning_and_split(df)
    
    print("\n=== Data preprocessing completed! ===")
    print(f"Training set size: {len(y_train)}")
    print(f"Test set size: {len(y_test)}")
    print(f"Feature 1 dimensions: {X_train_1.shape[1]}")
    print(f"Feature 2 dimensions: {X_train_2.shape[1]}")


if __name__ == "__main__":
    main()
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def generate_synthetic_data():
    """生成合成数据"""
    print("Generating synthetic data...")
    
    # 生成1000个样本，每个样本有30个特征
    np.random.seed(42)
    X = np.random.randn(1000, 30)
    
    # 生成二分类标签
    y = np.random.randint(0, 2, 1000)
    
    print(f"Synthetic data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    return X, y


def data_cleaning_and_split(X, y):
    """数据清洗与垂直切分"""
    print("Cleaning and splitting data...")
    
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
    
    # 生成合成数据
    X, y = generate_synthetic_data()
    
    # 数据清洗与垂直切分
    X_train_1, X_train_2, y_train, X_test_1, X_test_2, y_test = data_cleaning_and_split(X, y)
    
    print("\n=== Data preprocessing completed! ===")
    print(f"Training set size: {len(y_train)}")
    print(f"Test set size: {len(y_test)}")
    print(f"Feature 1 dimensions: {X_train_1.shape[1]}")
    print(f"Feature 2 dimensions: {X_train_2.shape[1]}")


if __name__ == "__main__":
    main()
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import time


# --- 1. 定义模型架构 ---
class MLP(nn.Module):
    def __init__(self, input_size=784, hidden_size1=256, hidden_size2=128, num_classes=10):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_size2, num_classes)

    def forward(self, x):
        # 注意：MLP 直接处理 784 维的向量，不需要 .view() 来重塑
        out = self.fc1(x)
        out = self.relu1(out)
        out = self.fc2(out)
        out = self.relu2(out)
        out = self.fc3(out)
        return out


# --- 2. 设置参数和加载数据 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 定义超参数
batch_size = 64
learning_rate = 0.001
epochs = 15  # 训练15轮

print("Loading train.csv...")
# 加载数据
try:
    train_df = pd.read_csv('train.csv')
except FileNotFoundError:
    print("错误：'train.csv' 文件未找到。")
    print("请确保 'train.csv' 和此脚本在同一个文件夹中。")
    exit()

# 分离标签 (y) 和特征 (X)
y = train_df['label']
X = train_df.drop('label', axis=1)

# --- 3. 数据预处理 ---
print("Preprocessing data...")
# a. 将 Pandas DataFrame 转换为 Numpy 数组
X_np = X.values
y_np = y.values

# b. 归一化 (将像素值从 0-255 缩放到 0-1)
# 注意：MLP 模型直接使用 784 维的扁平数据，不需要重塑为 (1, 28, 28)
X_np = X_np / 255.0

# c. 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X_np, y_np, test_size=0.1, random_state=42)

# d. 转换为 PyTorch Tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)

# e. 创建 DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

print("Data loaded and preprocessed successfully.")

# --- 4. 初始化模型、损失函数和优化器 ---
model = MLP().to(device)  # 确保这里用的是 MLP()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# --- 5. 训练循环 ---
print("Starting training...")
start_time = time.time()
best_val_loss = float('inf')  # 用于保存最佳模型

for epoch in range(epochs):
    model.train()  # 设置为训练模式
    running_loss = 0.0

    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        # 1. 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 2. 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    # --- 6. 验证 ---
    model.eval()  # 设置为评估模式
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_train_loss = running_loss / len(train_loader)
    epoch_val_loss = val_loss / len(val_loader)
    val_accuracy = 100 * correct / total

    print(f"Epoch [{epoch + 1}/{epochs}], "
          f"Train Loss: {epoch_train_loss:.4f}, "
          f"Val Loss: {epoch_val_loss:.4f}, "
          f"Val Accuracy: {val_accuracy:.2f}%")

    # 保存验证损失最低的模型
    if epoch_val_loss < best_val_loss:
        best_val_loss = epoch_val_loss
        output_model_path = "mlp_model.pth"
        torch.save(model.state_dict(), output_model_path)
        print(f"Validation loss decreased. Saving model to {output_model_path}")

end_time = time.time()
print(f"Training finished in {(end_time - start_time):.2f} seconds.")
print(f"Best model saved to mlp_model.pth")


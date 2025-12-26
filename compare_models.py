import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("Starting model comparison...")

# --- 1. 定义模型架构 (必须和训练脚本一致) ---
# 必须先定义类，才能加载权重

# A. MLP 模型 (来自 train.py)
class MLP(nn.Module):
    def __init__(self, input_size=784, hidden_size1=256, hidden_size2=128, num_classes=10):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_size2, num_classes)
    def forward(self, x):
        out = self.fc1(x); out = self.relu1(out); out = self.fc2(out)
        out = self.relu2(out); out = self.fc3(out); return out

# B. CNN 模型 (来自 train_cnn.py)
class CNN_Net(nn.Module):
    def __init__(self):
        super(CNN_Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10) 
        self.dropout = nn.Dropout(0.5)
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))); x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7); x = F.relu(self.fc1(self.dropout(x)))
        x = self.fc2(x); return x

# --- 2. 加载模型 ---
device = torch.device("cpu") # 对比时用 CPU 即可
model_mlp = MLP().to(device)
model_cnn = CNN_Net().to(device)

try:
    print("Loading models...")
    model_mlp.load_state_dict(torch.load("mlp_model.pth", map_location=device))
    model_cnn.load_state_dict(torch.load("cnn_model.pth", map_location=device))
    model_knn = joblib.load("knn_model.joblib")
except FileNotFoundError as e:
    print(f"错误: 找不到模型文件 {e.filename}。")
    print("请确保你已经成功运行了 train.py, train_cnn.py 和 train_knn.py。")
    exit()

model_mlp.eval()
model_cnn.eval()

print("All models loaded successfully.")

# --- 3. 加载和准备“同一份”验证数据 ---
# 我们从 train.csv 中划分出 10% 作为验证集，和训练时保持一致
print("Loading validation data...")
train_df = pd.read_csv('train.csv')
y = train_df['label']
X = train_df.drop('label', axis=1)

X_np = X.values / 255.0
y_np = y.values

# 和训练时用一样的 random_state 来确保是同一份验证集
_, X_val, _, y_val = train_test_split(X_np, y_np, test_size=0.1, random_state=42)

# 准备 3 种格式的数据给 3 个模型
# A. KNN: (N, 784) numpy array 
X_val_knn_mlp = X_val

# B. MLP: (N, 784) torch tensor
X_val_mlp_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)

# C. CNN: (N, 1, 28, 28) torch tensor
X_val_cnn_tensor = torch.tensor(X_val.reshape(-1, 1, 28, 28), dtype=torch.float32).to(device)

print(f"Validation data loaded. Total samples: {len(y_val)}")

# --- 4. 运行所有模型进行预测 ---
print("Running predictions...")
# KNN
pred_knn = model_knn.predict(X_val_knn_mlp)

# MLP
with torch.no_grad():
    outputs_mlp = model_mlp(X_val_mlp_tensor)
    _, pred_mlp = torch.max(outputs_mlp.data, 1)
    pred_mlp = pred_mlp.cpu().numpy()

# CNN
with torch.no_grad():
    outputs_cnn = model_cnn(X_val_cnn_tensor)
    _, pred_cnn = torch.max(outputs_cnn.data, 1)
    pred_cnn = pred_cnn.cpu().numpy()

# --- 5. 定量对比：生成混淆矩阵 ---
print("Generating confusion matrices...")
cm_knn = confusion_matrix(y_val, pred_knn)
cm_mlp = confusion_matrix(y_val, pred_mlp)
cm_cnn = confusion_matrix(y_val, pred_cnn)

acc_knn = accuracy_score(y_val, pred_knn)
acc_mlp = accuracy_score(y_val, pred_mlp)
acc_cnn = accuracy_score(y_val, pred_cnn)

# 绘图
plt.figure(figsize=(24, 7))
class_names = list(range(10))

# KNN 混淆矩阵
plt.subplot(1, 3, 1)
sns.heatmap(cm_knn, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title(f'KNN (10k samples)\nAccuracy: {acc_knn*100:.2f}%')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

# MLP 混淆矩阵
plt.subplot(1, 3, 2)
sns.heatmap(cm_mlp, annot=True, fmt='d', cmap='Greens', xticklabels=class_names, yticklabels=class_names)
plt.title(f'MLP (Full data)\nAccuracy: {acc_mlp*100:.2f}%')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

# CNN 混淆矩阵
plt.subplot(1, 3, 3)
sns.heatmap(cm_cnn, annot=True, fmt='d', cmap='Oranges', xticklabels=class_names, yticklabels=class_names)
plt.title(f'CNN (Full data)\nAccuracy: {acc_cnn*100:.2f}%')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

plt.tight_layout()
output_fig_cm = "confusion_matrices.png"
plt.savefig(output_fig_cm)
print(f"Saved confusion matrices to {output_fig_cm}")
plt.close() # 关闭当前图像，准备画下一个

# --- 6. 定性对比：找出“错误”或“有争议”的 10 张图 ---
print("Generating error comparison plot...")

# 找出所有模型中至少有一个出错的索引
errors = np.where((pred_knn != y_val) | (pred_mlp != y_val) | (pred_cnn != y_val))[0]

# 创建保存图片的文件夹
output_dir = "comparison_images"
os.makedirs(output_dir, exist_ok=True) # if exist 文件夹

# 创建一个 2x5 的大图
plt.figure(figsize=(18, 9))

# 随机选 10 个错误案例
if len(errors) > 10:
    error_indices = np.random.choice(errors, 10, replace=False)
else:
    error_indices = errors # 如果错误少于10个

for i, idx in enumerate(error_indices):
    plt.subplot(2, 5, i + 1)
    
    # 从 (N, 784) 的数据中取出图像
    image = X_val_knn_mlp[idx].reshape(28, 28)
    
    # 获取真实标签和 3 个模型的预测
    true_label = y_val[idx]
    p_knn = pred_knn[idx]
    p_mlp = pred_mlp[idx]
    p_cnn = pred_cnn[idx]
    
    plt.imshow(image, cmap='gray')
    
    # 创建复杂的标题，标红错误
    title = f"True: {true_label}\n"
    title += f"KNN: {p_knn}" + (" (X)" if p_knn != true_label else "") + "\n"
    title += f"MLP: {p_mlp}" + (" (X)" if p_mlp != true_label else "") + "\n"
    title += f"CNN: {p_cnn}" + (" (X)" if p_cnn != true_label else "")
    
    plt.title(title, color='red' if (p_knn != true_label or p_mlp != true_label or p_cnn != true_label) else 'green')
    plt.axis('off')

    # --- 满足你的“保存10张独立图片”的需求 ---
    # 我们顺便把这张小图单独保存
    # 文件名用索引 + 正确标签
    individual_filename = f"{output_dir}/index_{idx}_true_{true_label}.png"
    
    # 单独保存这张小图
    fig_single = plt.figure()
    plt.imshow(image, cmap='gray')
    plt.title(title)
    plt.axis('off')
    fig_single.savefig(individual_filename)
    plt.close(fig_single) # 关闭这张小图

plt.suptitle("Model Disagreements and Errors (10 Random Samples)", fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
output_fig_errors = "error_comparison.png"
plt.savefig(output_fig_errors)
print(f"Saved error comparison plot to {output_fig_errors}")
print(f"Individual error images saved to '{output_dir}' folder.")
print("Comparison finished.")

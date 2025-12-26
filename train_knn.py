import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import time
import joblib 

print("Loading train.csv...")
try:
    train_df = pd.read_csv('train.csv')
except FileNotFoundError:
    print("错误：'train.csv' 文件未找到。")
    exit()

# --- 数据准备 ---
# KNN 训练非常慢，我们只取 10000 个样本作为演示
sample_df = train_df.sample(n=10000, random_state=42)

y = sample_df['label']
X = sample_df.drop('label', axis=1)

# 归一化
X = X / 255.0

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Data ready. Training on {len(X_train)} samples, validating on {len(X_val)} samples.")

# --- 训练 KNN 模型 ---
# n_neighbors=5 表示看最近的 5 个邻居
model = KNeighborsClassifier(n_neighbors=5)

print("Starting KNN training... (This might take a minute)")
start_time = time.time()

model.fit(X_train, y_train)

end_time = time.time()
print(f"Training finished in {end_time - start_time:.2f} seconds.")

# --- 评估模型 ---
print("Evaluating model...")
y_pred = model.predict(X_val)
accuracy = accuracy_score(y_val, y_pred)

print("---" * 10)
print(f"KNN 模型 (n=10000) 验证准确率: {accuracy * 100:.2f}%")
print("---" * 10)

# --- 保存模型 ---
output_model_path = "knn_model.joblib"
joblib.dump(model, output_model_path)
print(f"KNN model saved to {output_model_path}")


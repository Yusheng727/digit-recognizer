import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import time

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  
plt.rcParams['axes.unicode_minus'] = False    

# --- 加载数据 ---
try:
    test_df = pd.read_csv('test.csv')
except FileNotFoundError:
    print("错误: 找不到 'test.csv'。")
    exit()

try:
    submission_df = pd.read_csv('submission.csv')
except FileNotFoundError:
    print("错误: 找不到 'submission.csv'。")
    print("请先确保你已经成功运行了 infer.ipynb！")
    exit()

print("test.csv 和 submission.csv 加载成功！")


# 使用系统当前时间设置随机种子
random.seed(int(time.time()))

# --- 随机选一张图 ---
# 从 0 到 27999 之间随机选一个整数
image_index = random.randint(0, 27999)

# --- 从 test.csv 中提取图像数据 ---
# .values 会把 DataFrame 变成 numpy 数组
# [image_index] 选中那一行
# .reshape(28, 28) 把它从 784 个像素点变回 28x28 的图片
image_data = test_df.iloc[image_index].values.reshape(28, 28)

# --- 从 submission.csv 中获取预测结果 ---
# .iloc[image_index] 选中对应的行
# ['Label'] 获取 'Label' 这一列的值
predicted_label = submission_df.iloc[image_index]['Label']

# --- 使用 matplotlib  ---
plt.imshow(image_data, cmap='gray') # 以灰度图模式显示
plt.title(f"图像索引: {image_index}\n模型预测: {predicted_label}")
plt.axis('off') 
plt.show() 
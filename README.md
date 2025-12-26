# From Pixels to Digits: Handwritten Digit Recognition

# 从像素到数字：手写数字识别器

## 📖 项目简介 (Introduction)

本项目是《人工智能导论》课程的结题项目。我们基于 Kaggle 的 [Digit Recognizer](https://www.kaggle.com/c/digit-recognizer) (MNIST) 数据集，完整复现了从传统机器学习到现代深度学习的技术演进之路。

项目实现了三种不同范式的算法，并在同一验证集上进行了严格的性能对比：

1. **KNN (K-Nearest Neighbors):** 传统机器学习基线。
2. **MLP (Multilayer Perceptron):** 基础全连接神经网络。
3. **CNN (Convolutional Neural Network):** 专为图像设计的深度学习模型（核心）。

## 📊 核心成果 (Results)

我们在 4200 张验证集图片上取得了以下测试结果：

| 模型    | 验证集准确率 (Accuracy) | 训练耗时 | 备注                                   |
| ------- | ----------------------- | -------- | -------------------------------------- |
| **KNN** | 95.43%                  | ~50s     | 预测速度慢，受限于像素距离             |
| **MLP** | 96.66%                  | **31s**  | 速度最快，但丢失空间特征               |
| **CNN** | **99.00%**              | 90s      | **性能最佳**，准确识别相似数字(如4和9) |

### 结果可视化

![confusion_matrices](F:\pycharm\digit-recognizer\digit-recognizer\results\confusion_matrices.png)

*图：三种模型在验证集上的混淆矩阵对比*

## 🛠️ 环境依赖 (Requirements)

本项目基于 Python 开发，核心依赖库如下：

- **PyTorch**: 深度学习框架
- **Scikit-learn**: 传统机器学习算法
- **Pandas**: 数据处理
- **Matplotlib/Seaborn**: 绘图与可视化

安装命令：

```
pip install -r requirements.txt
```

## 🚀 快速运行 (How to Run)

### 1. 准备数据

请确保项目根目录下存在 `data/` 文件夹，并包含 Kaggle 下载的 `train.csv` 和 `test.csv`。 *(注：由于文件较大，未直接上传至 GitHub，请自行下载放置)*

### 2. 运行模型

你可以分别运行以下脚本来复现我们的实验结果：

**运行 KNN (基线模型):**

```
python train_knn.py
```

**运行 MLP (多层感知机):**

```
python train_mlp.py
```

**运行 CNN (卷积神经网络 - 推荐):**

```
python train_cnn.py
```

*运行结束后，程序将自动保存模型权重至 `models/` 目录，并生成可视化图表至 `results/` 目录。*

## 📂 项目结构 (File Structure)

```
├── data/                  # 数据集目录 (需自行放入 train.csv)
├── models/                # 训练好的模型权重 (.pth, .joblib)
├── results/               # 结果可视化图片 (混淆矩阵、错误案例)
├── docs/                  # 项目汇报PPT、课程报告
├── train_knn.py           # KNN 训练与评估脚本
├── train_mlp.py           # MLP 训练与评估脚本
├── train_cnn.py           # CNN 训练与评估脚本 (主程序)
├── requirements.txt       # 依赖列表
└── README.md              # 项目说明文档
```

## 📝 引用与致谢 (Acknowledgments)

感谢《人工智能导论》课程组的指导。 数据集来源：[Kaggle Digit Recognizer](https://www.kaggle.com/c/digit-recognizer)
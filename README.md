CUB-200-2011 鸟类数据集的训练及应用 鸟类识别
@[toc]
以下文字及代码仅供参考学习使用。

CUB-200-2011 数据集，
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5c50615d506b428086e0b5f1fd97cce0.png)

数据集描述
基础信息：包含200种鸟类，11,788张图像，训练集5,994张，测试集5,794张。每张图都有边界框和15个关键部位坐标，还有312个二进制属性，
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fcc304798b064a71938c3c05ff8d0b53.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/df227fbbfd5a4c3896a615c877dfb6f5.png)

CUB-200-2011 是一个广泛用于细粒度图像分类任务的经典数据集，包含 200 种鸟类，共 11,788 张图像，并提供边界框、关键部位标注和 312 个二进制属性。非常适合研究细粒度分类、可解释性、特征学习等任务。



---

## 🧰 一、环境搭建

### 1. 安装 Python 虚拟环境（推荐使用 Conda）

```bash
conda create -n cub200 python=3.9
conda activate cub200
```

### 2. 安装必要依赖

```bash
pip install torch torchvision torchaudio
pip install numpy pandas matplotlib scikit-learn tqdm
pip install tensorboard
```

---

## 📁 二、数据集结构与准备

解压后数据结构如下：

```
CUB_200_2011/
├── images/
│   └── 001.Black_footed_Albatross/
│       └── Black_footed_Albatross_0001_796111.jpg
├── images.txt                 # 图像ID到图像路径的映射
├── train_test_split.txt       # 训练/测试划分
├── bounding_boxes.txt         # 边界框标注
├── parts/
│   ├── part_locs.txt          # 关键点坐标
│   └── part_names.txt         # 关键点名称
└── attributes/
    ├── image_attribute_labels.txt  # 312个二进制属性
    └── attribute_names.txt         # 属性名称
```

### 3. 构建 PyTorch Dataset

```python
import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms

class CUB200Dataset(Dataset):
    def __init__(self, root_dir, train=True, transform=None):
        self.root_dir = root_dir
        self.train = train
        self.transform = transform

        img_txt_path = os.path.join(root_dir, 'images.txt')
        train_test_split_path = os.path.join(root_dir, 'train_test_split.txt')
        label_path = os.path.join(root_dir, 'image_class_labels.txt')

        self.img_names = pd.read_csv(img_txt_path, sep=' ', header=None, index_col=0).iloc[:, 1]
        self.train_test_split = pd.read_csv(train_test_split_path, sep=' ', header=None, index_col=0).iloc[:, 0].astype(bool)
        self.labels = pd.read_csv(label_path, sep=' ', header=None, index_col=0).iloc[:, 0]

        self.image_ids = self.train_test_split[self.train_test_split == self.train].index.tolist()

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_name = self.img_names.loc[image_id]
        image_path = os.path.join(self.root_dir, 'images', image_name)
        image = Image.open(image_path).convert('RGB')

        label = self.labels.loc[image_id] - 1  # 从0开始的类别编号

        if self.transform:
            image = self.transform(image)

        return image, label
```

---

## 🏋️‍♂️ 三、构建模型并训练

### 1. 使用预训练 ResNet50 进行微调

```python
import torch.nn as nn
import torchvision.models as models

def build_model(num_classes=200):
    model = models.resnet50(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
```

### 2. 数据预处理与加载

```python
transform_train = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

dataset_train = CUB200Dataset(root_dir='CUB_200_2011', train=True, transform=transform_train)
dataset_test = CUB200Dataset(root_dir='CUB_200_2011', train=False, transform=transform_train)

train_loader = torch.utils.data.DataLoader(dataset_train, batch_size=32, shuffle=True, num_workers=4)
test_loader = torch.utils.data.DataLoader(dataset_test, batch_size=32, shuffle=False, num_workers=4)
```

### 3. 完整训练代码

```python
import torch.optim as optim
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

def train(model, epochs=50):
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in tqdm(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        acc = 100. * correct / total
        print(f"Epoch {epoch+1}/{epochs} | Loss: {running_loss:.4f} | Acc: {acc:.2f}%")

        # 每5个epoch验证一次
        if (epoch + 1) % 5 == 0:
            evaluate(model)

def evaluate(model):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    acc = 100. * correct / total
    print(f"Validation Acc: {acc:.2f}%")

train(model)
```

---

## 📊 四、使用属性和关键点（可选）

### 1. 加载属性标签（image_attribute_labels.txt）

该文件中每行表示一个图像的 312 个二进制属性（如羽毛颜色、喙形状等），可用于辅助分类或可解释性分析。

```python
attr_path = os.path.join('CUB_200_2011', 'attributes', 'image_attribute_labels.txt')
attributes = pd.read_csv(attr_path, sep=' ', header=None, names=['img_id', 'attr_id', 'is_present', 'certainty', 'no_anno'])
```

### 2. 加载关键点坐标（part_locs.txt）

每张图像有 15 个关键点（如喙尖、眼睛、翅膀等），可用于姿态估计或注意力机制。

```python
parts_path = os.path.join('CUB_200_2011', 'parts', 'part_locs.txt')
parts = pd.read_csv(parts_path, sep=' ', header=None, names=['img_id', 'part_id', 'x', 'y', 'visible'])
```

---


---
探讨如何使用这个数据集进行研究或开发。以下是基于上述信息的一些扩展内容：

### 数据预处理

在使用该数据集之前，可能需要对图像和标注信息进行一些预处理。比如，可以将边界框、部位标注和属性标注的信息整合到图像数据中，以便于后续的模型训练。

```python
import pandas as pd

# 加载并解析各类标注文件
bounding_boxes = pd.read_csv('path_to_bounding_boxes.txt', sep=' ', header=None)
parts_loc = pd.read_csv('path_to_parts/part_locs.txt', sep=' ', header=None)
attributes = pd.read_csv('path_to_attributes/image_attribute_labels.txt', sep=' ', header=None)
```

### 使用属性进行零样本学习（Zero-Shot Learning）

由于CUB-200-2011数据集提供了312个细粒度属性，这些属性可以作为语义描述来帮助实现零样本学习。以下是一个简单的示例框架：

```python
class ZeroShotLearningModel(nn.Module):
    def __init__(self, attr_dim, num_classes):
        super(ZeroShotLearningModel, self).__init__()
        # 假设我们有一个特征提取器，这里简化为一个线性层
        self.feature_extractor = nn.Linear(in_features=..., out_features=attr_dim)
        # 属性空间到类别空间的映射
        self.attr_to_class = nn.Parameter(torch.randn(attr_dim, num_classes))

    def forward(self, x):
        features = self.feature_extractor(x)
        logits = torch.mm(features, self.attr_to_class)
        return logits
```

### 部位检测与关键点检测

对于关键部位检测任务，可以考虑使用热图回归或者直接预测坐标位置的方法。下面给出一个简单示例：

```python
def keypoint_loss(predicted_keypoints, target_keypoints, visible):
    # 仅计算可见的关键点损失
    loss = F.mse_loss(predicted_keypoints[visible], target_keypoints[visible])
    return loss
```

### 多任务学习

结合分类、检测、属性预测等任务，可以通过多任务学习框架同时优化多个目标。这通常涉及到设计共享的特征提取器以及特定任务的分支。

### 结论

CUB-200-2011数据集不仅适用于细粒度分类研究，还支持多种计算机视觉任务的学习与发展，包括但不限于目标检测、属性学习、部位检测、多任务学习等。通过充分利用其丰富的标注信息，研究人员能够探索更复杂的模型和算法，推动相关领域的发展。

、

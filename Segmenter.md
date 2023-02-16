# 建立环境
```bash
conda create -n segmenter python=3.9
conda activate segmenter 
pip install pyyaml numpy click timm opencv-python
pip install einops python-hostlist tqdm requests 
pip install mmcv==1.3.8 mmsegmentation==0.14.1
nvidia-smi  #CUDA Version: 11.7 
# 到路径C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\ 去看有哪些版本，自己目前最高版本为 v11.3
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu113
```
# 文件夹结构和数据
```none
├── seg_tiny_mask
├── segmenter-master
│   ├── build
│   ├── dataset
│   ├── gifs
│   ├── seg_tiny_mask
│   ├── segm
│   ├── segm.egg-info
```
**seg_tiny_mask** : Train完模型后，模型的weight会被自动保存在此（也可以自己先建好）。 我们Inference实验用的输入图和输出结果计划放在这里。

**dataset**： 训练用的家具数据集
 
以上两个要从Baidu网盘下载并解压：链接：https://pan.baidu.com/s/1pOuHQi5I0KWj5nRrs8WgKw   提取码：8888 


# 运行 Train
Steps：
1. 按照readme 把路径和数据下载好
2. 把Script里带segm的import 引用找到，并删掉前缀
比如：`from segm.utils.distributed import sync_model` 改成 `from utils.distributed import sync_model`
3. 找到train.py
```python
@click.option("--log-dir", type=str, help="logging directory",default="seg_tiny_mask")
@click.option("--dataset", type=str,default="ade20k")
@click.option("--backbone", default="vit_tiny_patch16_384", type=str)
@click.option("--decoder", default="mask_transformer", type=str)
```

4. 如果用的Windows电脑，会报错：
Windows RuntimeError: Distributed package doesn‘t have NCCL built in
因此要改代码，把backend赋值为gloo
```python
dist.init_process_group(backend='gloo') 
#这里是报错的地方，但是源代码的错误根本在main function
```
找到train.py:
	main function 里的第一行(line 71)更改为`distributed.init_process(backend='gloo')`

5. 如果是单片GPU，建议将batch_size 换成 1.
6. 然后可以train了。

```python
@click.command(help="")
@click.option("--log-dir", type=str, help="logging directory",default="../seg_tiny_mask")
@click.option("--dataset", type=str,default="ade20k")
@click.option("--im-size", default=None, type=int, help="dataset resize size")
@click.option("--crop-size", default=None, type=int)
@click.option("--window-size", default=None, type=int)
@click.option("--window-stride", default=None, type=int)
@click.option("--backbone", default="vit_tiny_patch16_384", type=str)
@click.option("--decoder", default="mask_transformer", type=str)
@click.option("--optimizer", default="sgd", type=str)
@click.option("--scheduler", default="polynomial", type=str)
@click.option("--weight-decay", default=0.0, type=float)
@click.option("--dropout", default=0.0, type=float)
@click.option("--drop-path", default=0.1, type=float)
@click.option("--batch-size", default=4, type=int)
@click.option("--epochs", default=None, type=int)
@click.option("-lr", "--learning-rate", default=None, type=float)
@click.option("--normalization", default=None, type=str)
@click.option("--eval-freq", default=None, type=int)
@click.option("--amp/--no-amp", default=False, is_flag=True)
@click.option("--resume/--no-resume", default=True, is_flag=True)
```

> ERROR:root:No token file found. Also make sure that a [prod] section with a 'token = value' assignment exists.
这个Error与`from utils import distributed`有关。它应该是为了注意：distributed.init_process(backend='gloo') 里 `backend='gloo'` 
建议重装Conda 环境。

## Operators

### 1.  
``` python
amp_autocast = suppress
amp_autocast = torch.cuda.amp.autocast
```
[torch.autocast](https://pytorch.org/docs/stable/amp.html#torch.autocast)

### 2. 输入的图片做padding

原因： # make the image sizes divisible by patch_size

### 3.  patch img
```
self.proj = nn.Conv2d(channels(3), embed_dim(192), kernel_size=patch_size(16), stride=patch_size(16))
```
Conv2d(3, 192, kernel_size=(16, 16), stride=(16, 16))

### 4. self.distilled
额外的帮助训练的方式, 可自选。可以看作是class token 的增强信息
``` python
dist_tokens = self.dist_token.expand(B, -1, -1)
x = torch.cat((cls_tokens, dist_tokens, x), dim=1)
```

### 5. @ operator
```python
patches = patches @ self.proj_patch
cls_seg_feat = cls_seg_feat @ self.proj_classes
```


### Train 里的结构
 <img src='https://github.com/Remosy/Sega/blob/main/segmenter_train.png' width=720/>

# 修改
## Data
在 `segm\data` 添加关于Fish的所有辅助文件。只用Copy ADE20K的就好，比较好改。

在 `segm\config.yml` 添加关于Fish的数据信息

增加以下文件
```none
├── trainFish.py
├── data
│   ├── fish.py (FishSegmentation)
│   ├── config
|        ├── fish.yml 
|        ├── fish.py
│   ├── factory.py (增加选项)
│   ├── __init__ (增加customised class)
```
增加处理自己数据的文件：processData.py 

在 segm/config.yml 加入：
```
fish:
    epochs: 64
    eval_freq: 4
    batch_size: 8
    learning_rate: 0.001
    im_size: 1280
    crop_size: 1280
    window_size: 1280
    window_stride: 720
```

## 将自己数据集加入mmseg 全家桶
**参考链接：**

https://github.com/open-mmlab/mmsegmentation/issues/113
https://mmsegmentation.readthedocs.io/en/latest/tutorials/customize_datasets.html
https://github.com/open-mmlab/mmdetection/blob/master/docs/en/tutorials/customize_dataset.md

### 运行到`class BaseMMSeg(Dataset)`里的代码时会报错

报错的地方：
> dataset = build_from_cfg(cfg, DATASETS, default_args)

报错：
> 'FishSegmentation is not in the dataset registry'

Solution：

1. 找到`C:\ProgramData\Anaconda3\envs\segmenter\Lib\site-packages\mmseg\datasets\__init__.py`,在 `__all__`里添加 ‘FishSegmentation’

2. 
```
cd C:\ProgramData\Anaconda3\envs\segmenter\Lib\site-packages\mmseg\datasets
```
copy 一份 'ade.py' 改名 ‘fish.py’，更改里面的class名称，和一些和自己数据集相关的内容。

## 数据集
数据集的mask 要灰度图。即，Image 的 Bit depth 为8，而不是24

## 不做normalisation
Int image to Float image

class Normalize(object) --> class PatchEmbed(BaseModule)

### 在mmsegmentation 里的操作:

由于PatchEmbed接收的是Float, 如果不做Normalisation, 那么应该在class Normalize(object)里对image做float如下：




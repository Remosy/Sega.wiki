# 建立环境
```bash
conda create -n geoseg python=3.9 
conda activate geoseg
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu113
pip install -r GeoSeg/requirements.txt
```

# 下载数据
1. https://uavid.nl/
2. 选择图片的数据集：https://eostore.itc.utwente.nl:5001/sharing/2Fu3x8Grb， password:uavid2020

数据量还行，不是很大，但图片Size为：2160x4096

# 修改文件夹
按照Repo里，文件夹框架增加另外几个folders
对于“uavid”,下载解压后有三个文件夹分别为train, val,和test。根据框架，我们要新建一个folder 叫做“uavid_train_val”，然后copy train和val 文件夹的内容到“uavid_train_val”


# 运行数据的preprocess
找到‘tools\uavid_patch_split.py’，文件的来源和处理图像成Transformer的patch，在这个script里有详细的步骤

`parse_args()`：里用于设置数据来源，output, 以及patch的参数

"train_val"是一个新生成的文件夹，用于放处理后的图片和mask

主要代码：
``` python
import multiprocessing.pool as mpp
import multiprocessing as mp
inp = [(input_dir, seq, imgs_output_dir, masks_output_dir,  mode, split_size, stride)
           for seq in seqs]
inp = [[input_dir1, seq1,...],[input_dir2, seq2,...],[input_dir3, seq3,...],.....]
mpp.Pool(processes=mp.cpu_count()).map(patch_format, inp)
```
这里的`patch_format`虽然只在pool里放了一次，但因为inp是个包含很多属于function`patch_format` 的paramerters的list,，pool会自动将所有收集到的数据集 seq1, seq2, seq3 等按照function`patch_format` 进行数据集分块存好。

```bash
python code/tools/uavid_patch_split.py --input-dir "data/uavid/uavid_train_val" --output-img-dir "data/uavid/train_val/images" --output-mask-dir "data/uavid/train_val/masks" --mode 'train' --split-size-h 1024 --split-size-w 1024 --stride-h 1024 --stride-w 1024
```

```bash
python code/tools/uavid_patch_split.py --input-dir "data/uavid/uavid_train" --output-img-dir "data/uavid/train/images" --output-mask-dir "data/uavid/train/masks" --mode 'train' --split-size-h 1024 --split-size-w 1024 --stride-h 1024 --stride-w 1024
```

```bash
python code/tools/uavid_patch_split.py --input-dir "data/uavid/uavid_val" --output-img-dir "data/uavid/val/images" --output-mask-dir "data/uavid/val/masks" --mode 'val' --split-size-h 1024 --split-size-w 1024 --stride-h 1024 --stride-w 1024
```

# Train
```
python code/train_supervision.py -c code/config/uavid/unetformer.py
```
`unetformer.py`相当于configure 的yaml文件,只不过这个是用python写的


# Test
``` bash
python code/inference_uavid.py -i 'data/uavid/uavid_test' -c code/config/uavid/unetformer.py -o fig_results/uavid/unetformer_r18 -t 'lr' -ph 1152 -pw 1024 -b 2 -d "uavid"
```
## Issues
### 1. 在parse 里增加 default 的参数
> 发生异常: SystemExit 2
**异常重现：**
``` python
arg("-c", "--config_path", default='code/config/uavid/unetformer.py', type=Path, required=True, help="Path to  config")
arg("-o", "--output_path", default='fig_results/uavid/unetformer_r18', type=Path, help="Path to save resulting masks.", required=True)
```
错误原因：以上两个config需要的是 required=True,但我们不用terminal跑，用的是default,它不认
**改正：** 将`required=True`删了。
```bash
conda create --name segm python=3.9 -y
conda activate segm
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu113
pip install -U openmim
mim install mmcv-full==1.6.2 
```

# Demo
在 image_demo.py 里添加
```
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
```

# Edit
根据segmenter里的内容更改相应的内容

# edit test and train
将tool/test 和 tool/train 里的文件的args从
```parser.add_argument('config',  help='test config file path')```
改成
```parser.add_argument('--config',  help='test config file path')```
再执行，不然会报错： `Exist 2`

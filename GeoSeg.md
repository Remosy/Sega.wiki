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

# 修改文件夹
按照Repo里的文件夹框架增加另外的几个folders


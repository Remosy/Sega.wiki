```
sh tools/dist_train.sh configs/segformer/segformer_mit-b0_512x512_160k_ade20k.py 'work_dirs/segformer_mit-b0_512x512_160k_ade20k/'

python -m segm.train --log-dir seg_tiny_mask --dataset ade20k --backbone vit_tiny_patch16_384 --decoder mask_transformer
```
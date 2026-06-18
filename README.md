# [MICCAI 2026] MedPro: Dual-view Propagation and Prototypical Assessment for Training-free Medical Segmentation

## Getting Strated
### Framework
![Framework](./framework.png)

### Data preparation
We follow the data preparation pipeline from [FS_MedSAM2](https://github.com/deepmed-lab-ecnu/fs_medsam2). The original project does not provide a complete 5-fold cross-validation setup and excludes the CMR dataset. 
So we reproceesed the data to ensure full 5-fold cross-validation across all categories.

You can obtain the data by following steps, or directly obtain the data by [Baidu Cloud](https://pan.baidu.com/s/1R3oXuQh8twN3-89eiLDBHw?pwd=ax4x) (password: ax4x).

You can skip the following steps if you have download the datasets:
1. Follow [SSL_ALPNet](https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation/tree/2f2a22b74890cb9ad5e56ac234ea02b9f1c7a535) to create SSL_ALPNet project at  `/path/to/SSL_ALPNet`;
2. Process Synapse-CT and CHAOS-MRI datasets follow SSL_ALPNet;
3. Process CMR dataset follow [RPT](https://github.com/YazhouZhu19/RPT)
5. Replace the folder `SSL_ALPNet/examples` with the corresponding folders.
6. Run the files in the folder `SSL_ALPNet/examples` to get the final data for inference.
```
bash /path/to/SSL_ALPNet/test_ssl_abdominal_ct.sh
bash /path/to/SSL_ALPNet/test_ssl_abdominal_mri.sh
bash /path/to/SSL_ALPNet/test_ssl_abdominal_cmr.sh
```

### Experiments Reproduction

1. Based on the official repository of [SAM2](https://github.com/facebookresearch/segment-anything-2), deploy SAM2 locally at `/path/to/SAM2`;
2. Move the files and folders from this repository, `/sam2` and those under `/notebooks`, to the corresponding folder at `/path/to/SAM2/sam2` and `/path/to/SAM2/notebooks`.
3. Update the data paths in the `config.yaml`. Run the following commands to reproduce the results.
```
cd /path/to/SAM2/notebooks
python infer_dino.py
```
### Related Repositories
This repository is built upon the foundations of [SAM2](https://github.com/facebookresearch/sam2), [DINOv2](https://github.com/facebookresearch/dinov2),[FS_MedSAM2](https://github.com/deepmed-lab-ecnu/fs_medsam2),[SSL_ALPNet](https://github.com/cheng-01037/Self-supervised-Fewshot-Medical-Image-Segmentation/tree/2f2a22b74890cb9ad5e56ac234ea02b9f1c7a535) and [RPT](https://github.com/YazhouZhu19/RPT). We are very grateful for their contribution!
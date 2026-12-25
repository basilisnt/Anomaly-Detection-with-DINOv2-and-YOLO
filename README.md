# Anomaly Detection with DINOv2 and YOLO

A detector that learns what healthy wood looks like and marks anything that looks different. It needs no defect labels and no training: it compares the features of a new image with the features of healthy ones.

I built it to understand how DINOv2 features behave, how they compare with a YOLO backbone, and what happens outside a benchmark.

![Scratched board with its mask, heatmap and overlay](images/scratches_mvtec.jpg)

## How it works

1. Each image goes through a frozen DINOv2 ViT-S/14, which returns one embedding for each of its 1369 patches.
2. The patches of 247 healthy images are stored in a memory bank.
3. Each patch of a new image is scored by its average distance to the 5 nearest patches in the bank (k-NN).
4. The patch scores form a heatmap. The mean of the top 1% is the score of the image.

The same steps are repeated with features from a YOLO11n backbone. The approach is very similar to [PatchCore](https://arxiv.org/abs/2106.08265) and [AnomalyDINO](https://arxiv.org/abs/2405.14529).

## Results

Wood category of MVTec AD, 79 test images (19 healthy, 60 damaged):

| | DINOv2 ViT-S/14 | YOLO11n backbone |
|---|---|---|
| Image AUROC | 0.995 | 0.976 |
| Pixel AUROC | 0.944 | 0.939 |
| Memory bank | 519 MB | 405 MB |
| CPU time per image | 12.3 s | 9.7 s |

With 224 px images instead of 518 px, DINOv2 takes 0.5 s per image and keeps an AUROC of 0.993.

With a threshold set on held-out healthy training images, it catches all 60 damaged boards but also flags 7 of the 19 healthy ones.

## Where it fails

I also tested it on 22 images from outside the dataset, some of them AI-generated. The image AUROC dropped to 0.667. The main reason is light: shadows and reflections look like defects to the model.

![Two boards with shadows, their heatmaps and overlays](images/shadows_new_images.jpg)

Other known limits:

- The threshold does not carry over to the new images. All 22 are flagged.
- Tall photos are squeezed into a square, which distorts the grain.
- Only the wood category was tested.

## Run it

Open the notebook in Google Colab with a GPU and run it from top to bottom. MVTec AD is downloaded through `kagglehub`.

The last section uses my own images from Google Drive, which are not in this repository. Skip it, or change `my_test_path` and `my_test_root` to a folder with the subfolders `good`, `hole`, `liquid` and `scratch`.

## Next steps

- Add healthy boards with shadows and reflections to the memory bank
- Crop or pad tall images instead of squeezing them
- Build a small live page where anyone can upload a photo of wood

## Credits

- [DINOv2](https://github.com/facebookresearch/dinov2) by Meta
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)
- [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), licensed under CC BY-NC-SA 4.0. The first figure and several images in the notebook come from this dataset.

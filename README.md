# DeepLearning

A CNN that predicts two CelebA attributes, male and smiling, with a live camera demo.
Run all commands from the repo root.

## Setup

```
uv sync
```

Put the aligned CelebA images, converted to PNG, in `face_recognition/celeba/img/img_align_celeba_png/`.
The annotations and the train/val/test split are already in the repo. After replacing them with fresh
CelebA files, rebuild them once, in this order (the second command needs the images and opens three plot
windows, close each one to continue):

```
uv run python -m face_recognition.data_parsers   # Anno/list_attr_celeba.txt -> CSV
uv run python -m face_recognition.dataset        # .jpg -> .png in the split file, dataset plots
```

## Run

```
uv run python -m face_recognition.main                # training and test
uv run python face_recognition/real-time/camera.py    # live demo, press q to quit
```

Switches such as `EXPERIMENTAL_VALIDATION` (architecture grid search) and `FULL_TRAINING` are at the top
of `face_recognition/main.py`. With the defaults, training overwrites
`face_recognition/models/best_*.pth` and `face_recognition/results/best_summary.png`.

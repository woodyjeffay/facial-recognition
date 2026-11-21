"""Image classification from scratch. Built for face recognition on LFW, but
every module except the LFW defaults is general-purpose.

Modules
-------
data.py      Any "one folder per class" image dataset: splits, caching,
             augmentation, DataLoaders, class-imbalance handling.
models.py    Model architectures plus a registry: build_model("simple_cnn", ...).
engine.py    Task-agnostic training: train_one_epoch, evaluate, fit
             (best-checkpoint saving, early stopping, LR schedule, plots).
train.py     Command-line script that wires the three together.
download.py  Download files and safely unpack archives.

Reusing it for a new image problem
----------------------------------
1. Put images in data/<name>/<class>/*.jpg (one folder per class).
2. Optionally explore:  scripts/explore_lfw.py --data-root data/<name>
3. Train:               src/facerec/train.py --data-root data/<name> --name <run>
   Adjust --load-size/--window/--crop/--img-size to your images, and use
   --no-hflip if mirroring changes the meaning (text, digits, signs).

For non-image data (audio, tabular...), write your own Dataset that yields
(tensor, label) and a model for it. engine.fit() works unchanged.
"""

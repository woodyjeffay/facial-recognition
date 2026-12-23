# Face Recognition from Scratch

A face recognition model trained from scratch in PyTorch (no pretrained recognition weights), wrapped in a local web app that names the faces in photos, videos and a live webcam feed.

It is a learning project: the ResNet, the ArcFace loss, the training loop and the evaluation are all written by hand, and everything was trained on an 8 GB Apple M2.

## Results

Final model (`lm_arcface`) on LFW (Labeled Faces in the Wild), which was not used for training:

| Test | Result |
|---|---|
| LFW verification pairs ("same person?") | **96.9%** accuracy, 0.996 AUC |
| Enrol 629 new people, then identify them from another photo | **83.5%** top-1, 93.0% top-5 |
| ...and also accepted above the "unknown" threshold | 67.7% correct, 1.7% wrong person |
| Strangers wrongly accepted at that threshold | 5.4% |

How top-1 enrolment accuracy improved:

| Step | Top-1 |
|---|---|
| ResNet + ArcFace trained on LFW (423 people) | 39.0% |
| Trained on CelebA instead (5,624 people) | 70.3% |
| + averaging each face with its mirror image | 71.1% |
| + fine-tuned on CelebA and IMDb photos (12,210 people) | 80.6% |
| + landmark alignment | 81.9% |
| + fine-tuned with a larger ArcFace margin | **83.5%** |

![Similarity scores for known people and strangers](docs/open_set.png)

*Best-match similarity for known people (blue: correct match, orange: wrong match) and strangers (green). The app uses a slightly higher threshold, 0.675, tuned on the enrolment test.*

## How it works

1. **Detect and align.** OpenCV's YuNet finds each face and five landmarks, and the face is rotated and scaled to a standard position. YuNet is the one pretrained part; it finds faces but does not identify them.
2. **Embed.** A ResNet (2.8M parameters) turns the 112×112 crop into 128 numbers. ArcFace training pulls photos of one person together and pushes different people apart.
3. **Match.** The embedding is compared with everyone in a SQLite gallery by cosine similarity. Below the threshold, the answer is "unknown".

New people can be enrolled from a few photos, with no retraining. In video, faces are tracked and each track is named from its averaged embedding.

## Setup

Needs Python 3.11 or newer. It uses an Apple or NVIDIA GPU if there is one, otherwise the CPU.

```bash
git clone https://github.com/woodyjeffay/facial-recognition.git
cd facial-recognition
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -e .
```

**Trained weights and photos are not included**, because the datasets are licensed for research and don't allow redistribution. The app needs a trained model, so train one first.

## Train a model

The quickest route uses only LFW (about 270 MB):

```bash
.venv/bin/python scripts/download_lfw.py
.venv/bin/python src/facerec/train.py --model resnet_arcface --optimizer adamw --weight-decay 5e-4 --cosine --epochs 60 --name resnet_arcface
.venv/bin/python src/facerec/evaluate.py runs/resnet_arcface/best.pt
```

This reproduces the setup of the 39.0% model in the table above. The larger CelebA and IMDb runs took hours each on the M2; their commands and settings are in [docs/PLAN.md](docs/PLAN.md).

## Run the app

```bash
.venv/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. The first start with a new model takes a minute or more while it embeds the gallery.

## Project layout

```
src/facerec/   data pipeline, models, ArcFace loss, training, evaluation, gallery, video
app/           FastAPI server and single-page frontend
scripts/       dataset download, preparation and checks
docs/PLAN.md   lab notes: every experiment, result and bug found
data/, runs/   datasets and trained models (git-ignored)
```

The `forgery/*` branches hold a separate experiment, a GAN that repaints drawings as classical paintings.

## Limitations

- **Not for real identification or security.** It makes mistakes, and accuracy across demographic groups has not been measured. The training data is celebrity photos, which do not represent people in general.
- The "unknown" threshold was tuned on a gallery of a few hundred people. With tens of thousands of people, strangers are more likely to be given someone's name.
- CelebA identities are anonymous, so some may also appear in LFW. That could make the LFW scores slightly optimistic.

## Privacy and data

Face embeddings are biometric data. The app listens only on your own machine, processes everything locally, requires a consent tick to enrol someone, and deletes their photos and embeddings on request. Only enrol yourself or people who have agreed.

Datasets: LFW, [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) (non-commercial research only) and [IMDB-WIKI](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/) (academic research only). Check their terms before using them.

## Licence

The code is released under the [MIT Licence](LICENSE). This does not cover the datasets, which have their own terms (see above).

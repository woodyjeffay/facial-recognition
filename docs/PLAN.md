# Face Recognition from Scratch: Plan and Lab Notes

**Goal:** train a face recognition model from scratch, without pretrained weights, so the ML can be understood end to end. Given a new photo of someone in the dataset, the model should say who it is. A local web app wraps the model: upload a photo and get the top matches.

**Task type:** closed-set identification. Every query person is in the training set, but the query photo itself was never seen in training.

## Machine constraints
- Apple M2 with 8 GB RAM. PyTorch 2.8 is installed and the MPS (Apple GPU) backend is available.
- **Disk: only about 7 GB free.** This rules out large datasets such as CASIA-WebFace and VGGFace2, and makes CelebA a squeeze. Free up some space before attempting CelebA.
- Images are kept small (112×112) and models modest (ResNet-18 scale), so that one epoch takes minutes, not hours.

## Dataset: LFW (Labeled Faces in the Wild)
- About 13k photos of 5,749 people, 266 MB on disk. We use the "funneled" (roughly aligned) version.
- Most people have only one photo, so train only on people with **5 or more photos** (about 420 people, about 6k images).
- **Split per person, not per image pool.** For each identity, hold out 20% of their photos as a test set. This tests exactly the stated goal: an unseen photo of a known person.
- Optional later scale-up: CelebA (10k identities, about 200k images, about 1.5 GB). More data is the single biggest lever for accuracy.

## Milestones

### 0. Setup and data exploration ✅
- `.venv` reuses the system torch to save disk. `requirements.txt` and `scripts/download_lfw.py` are in place.
- **Got the "funneled" variant, not "deep-funneled":** the UMass server is gone, so the data came from the figshare mirror. Alignment is slightly looser, which is fine.
- `scripts/explore_lfw.py` writes figures to `runs/explore/`. Findings:
  - 13,233 images of 5,749 people, each 250×250. 4,069 people have only 1 image (median 1).
  - **Keeping people with ≥5 images gives 423 people and 5,985 images.** This confirms the plan.
  - **Heavy imbalance:** George W. Bush alone has 530 images, about 9% of the ≥5 set, and the top 10 people hold 24%. A model that always answers "Bush" would score about 9%. Treat that as the trivial baseline to beat, and report **per-class (balanced) accuracy** as well as plain accuracy.
  - **Crop:** a centre 120×120 box, resized to 112×112, frames the face from eyebrows to chin (`runs/explore/model_inputs.png`). It also removes backgrounds and clothing, which the model could otherwise use as shortcuts (the same suit, the same event).
- **Learn:** class imbalance, and why splitting per person matters.

### 1. Data pipeline ✅
- `src/facerec/data.py`. The repo installs as an editable package (`pip install -e .`).
- **Split:** each person's photos are split 70/15/15 into train/val/test, with at least 1 val and 1 test photo each. That gives **train 4,129 / val 928 / test 928**, and all 423 people appear in every part. Saved to `data/splits/lfw_min5_seed0.json` (seed 0).
  - **Val** is for tuning. **Test** is touched only for final numbers.
- **Cache:** every JPEG is decoded once into a 136px centre window and stored as a 332 MB array (`data/cache/`). One epoch of data loading with augmentation takes about 5.5 s on the CPU.
- **Normalisation:** per-channel mean and std are computed from the train set only. Mean is [0.585, 0.448, 0.364] and std is [0.237, 0.201, 0.192].
  - *Bug found and fixed:* a float32 `.mean()` over about 59M values stalls at 2²⁴ and returned 0.282 for every channel. The stats are now accumulated in chunked float64.
- **Augmentation (train only):** rotate ±10° (before cropping, to avoid black corners), random 120px crop (±8px shift), resize to 112, horizontal flip, colour jitter, and 10% grayscale. Val and test get a plain centre crop. Preview: `runs/data_check/augmentations.png`.
- **Imbalance options** in `make_loaders(imbalance=...)`. The share of training samples that are George W. Bush under each:
  - `none` (9.0%)
  - `cap` at 50 per person (1.4%, 3,578 samples)
  - `balanced` sampler (0.3%)

  Default is `cap`. Compare all three in milestone 2.
- **Trivial baselines to beat:** always answering "Bush" scores 8.6% accuracy but only 0.24% balanced accuracy (1 in 423).
- Sanity checks (no leakage between parts, shapes, normalisation, speed): `scripts/check_data.py`.
- **Learn:** augmentation as regularisation, train-time vs test-time transforms, and numerical precision.

### 2. Baseline: small CNN and softmax classifier ✅
- **First run** (`runs/baseline/`: 30 epochs, Adam at lr 1e-3, `cap` imbalance, about 14 s per epoch):
  - val top-1 48.1%, top-5 72.4%, **balanced 25.9%**
  - beats the trivial baselines (8.6% accuracy, 0.24% balanced)
- **It did not overfit yet: the model is *underfitting*.** Val loss was still falling at epoch 30.
  - Train accuracy (34%) is *below* val accuracy (48%). That's expected: training images are augmented and Dropout is on, so training is harder than evaluation.
  - The large gap between top-1 (48%) and balanced (26%) means the model does far better on people with many photos.
- **Next:** train longer (around 100 epochs) to find where overfitting starts, then compare the `none`, `cap` and `balanced` imbalance strategies.
- The code was refactored into reusable modules (see the repo layout below). The new code reproduces the first epoch of the original exactly.

Original plan:
- Build a CNN of 4 conv blocks and train it with cross-entropy over about 420 classes.
- Track train and test loss, plus top-1 and top-5 accuracy, per epoch.
- Expect heavy overfitting. That is the lesson of this milestone.
- **Learn:** the training loop, optimisers, learning rate, and reading loss curves.

### 3. A better backbone ✅
- `models.py` has a hand-written ResNet:
  - `BasicBlock`: two 3×3 convs with BatchNorm, plus a shortcut that adds the input back
  - `ResNetBackbone`: stem, then 4 stages of 2 blocks each (32, 64, 128, 256 channels), then global average pooling
  - 2.9M parameters
  - the model name is `resnet`
- `train.py` has new flags: `--optimizer adam|adamw|sgd`, `--weight-decay`, `--cosine` (learning-rate schedule) and `--patience` (early stopping).
- 1–2 epoch smoke test: it trains. Epochs take about 25 s alone, and up to 50 s while another run shares the GPU.
- **Run it:**
  `.venv/bin/python src/facerec/train.py --model resnet --optimizer adamw --weight-decay 5e-4 --cosine --epochs 60 --name resnet 2>&1 | tee runs/resnet.log`
- **Learn:** why residual connections and normalisation help, and the regularisation toolbox.

### 4. Embeddings and metric learning ✅
- **`losses.py`:** `ArcFaceHead` (s=30, m=0.3). The model is `resnet_arcface`: ResNet, then a 128-d embedding, then ArcFace.
  - Its training accuracy reads low because it is measured with the margin. Watch val instead.
- **`models.py`:** every model has `embed(x)`, so the baseline works in the gallery too.
- **`gallery.py`:**
  - `rank_identities()` does centroid or nearest-neighbour matching.
  - `Embedder` wraps a checkpoint with the exact training preprocessing.
  - `Gallery` is a SQLite store: people, faces, and embeddings tagged by model. A new model re-embeds the stored faces automatically.
- **`evaluate.py`:** the only script that touches the test set. It reports:
  - classifier accuracy
  - gallery identification (centroid and nearest-neighbour)
  - open-set: strangers are the ~5,300 LFW people outside training, with a threshold set at 5% stranger acceptance and saved to `threshold.json`
  - LFW pairs, also restricted to pairs of untrained people
  - a t-SNE plot
- **Baseline (30 epochs) on test:**

  | Measure | Result |
  |---|---|
  | Classifier | 49.4% top-1, 28.0% balanced |
  | Gallery, centroid | 50.9% top-1, **39.6% balanced** |
  | LFW pairs, untrained people | 84.3% accuracy, AUC 0.908 |
  | Open-set | only 15.7% of known people accepted and correct at 6% stranger acceptance |

  - Embedding matching already beats the classifier on balanced accuracy.
  - But the baseline's features are all positive (they come after a ReLU), so every match scores 0.7–0.9, and unknowns are hard to reject. ArcFace should fix this.
- **Results on test** (`baseline_100` = 100-epoch SimpleCNN, `resnet_arcface` = 60 epochs, best at epoch 52):

  | Measure | baseline_100 | resnet_arcface |
  |---|---|---|
  | Classifier top-1 / balanced | 68.1% / 48.9% | 78.4% / 64.0% |
  | Gallery (centroid) top-1 / balanced | 66.4% / 54.1% | **81.6% / 72.2%** |
  | Open-set: threshold / strangers accepted / known correct | 0.879 / 6.0% / 31.4% | 0.728 / 5.6% / **55.6%** |
  | LFW pairs, untrained people (accuracy, AUC) | 86.7%, 0.932 | **90.2%, 0.954** |
  | Enrol 20 unseen people (3 photos each), query a 4th: top-1 / top-3 | — (30-epoch baseline: 3/20, 6/20) | **8/20, 13/20** |

  - With ArcFace, the known-person and stranger score distributions separate (`open_set.png`). With the baseline they overlapped almost completely.
  - Before enrolling, all 20 strangers were correctly called "unknown". After enrolling, only 4/20 scored above the threshold as themselves, even though 8/20 were the top-1 match.
  - **Why:** the threshold is tuned against LFW people whose gallery photos the model *trained on*, so their scores run high. Enrolled people's photos were never trained on, so they score lower.
  - **Fix (next):** tune the threshold on simulated enrolments of unseen people.
- **Run it:**
  `.venv/bin/python src/facerec/train.py --model resnet_arcface --optimizer adamw --weight-decay 5e-4 --cosine --epochs 60 --name resnet_arcface 2>&1 | tee runs/resnet_arcface.log`
  then `.venv/bin/python src/facerec/evaluate.py runs/resnet_arcface/best.pt`
- **Learn:** the difference between classification and embedding, cosine similarity, margins, and open-set vs closed-set.

### 5. Local web app ✅ (works; accuracy depends on the model)
- **`faces.py`:** OpenCV Haar detector (bundled, never sees identities) plus calibration measured on LFW.
  - The detector box is 47.6% of the LFW frame width, centred. An upload's box is mapped back to an LFW-style 250px frame, so uploads go through exactly the training preprocessing.
  - The orientation that phone photos store in metadata is applied.
  - *Bug found:* `equalizeHist` cut detection from 60/60 to 45/60, so it was removed.
- **`app/server.py` (FastAPI):** `/api/identify`, `/api/enroll`, `/api/people`, `DELETE /api/people/{id}`, face thumbnails, and status. Binds to 127.0.0.1 only.
  - Model: `FACEREC_CKPT`, or the best that exists of resnet_arcface → resnet → baseline_100 → baseline.
  - The "unknown" threshold comes from `threshold.json`.
- **Enrolment (self-upload):**
  - name, up to 20 photos, and a required consent checkbox
  - aligned crops saved to `data/enrolled/<id>/` (random filenames), embeddings to `data/gallery.db`, both git-ignored
  - delete button removes the database rows and the files
  - LFW people can't be deleted through the API
- **`app/static/index.html`:**
  - Identify tab: drag, drop or paste a photo; face box overlay; "what the model sees"; decision banner; top-5 with score bars and the threshold marker
  - Enrol and Enrolled-people tabs
  - light and dark modes
- **Tested:**
  - API end to end: identify, enrol, the 3 error cases, and deletion
  - all 3 tabs in a browser
  - 20 LFW strangers each enrolled with 3 photos and queried with a 4th: faces found 20/20; with the *baseline* model, top-1 3/20 and top-3 6/20
- **Run it:** `.venv/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port 8000`, then open http://127.0.0.1:8000. The first start per model takes about 1 minute to embed the gallery.

### 6a. Scale-up to CelebA ✅
- **Trained:** `runs/celeba_arcface`: 5,624 identities, 30 epochs, 78.7% val balanced accuracy on CelebA. It never saw any LFW person.
- **Results on LFW, compared with the LFW-trained ArcFace** (`evaluate.py` now handles non-LFW models and adds the enrolment simulation):

  | Measure | resnet_arcface (LFW) | celeba_arcface |
  |---|---|---|
  | Gallery (centroid) top-1 / balanced | 81.6% / 72.2% | **93.0% / 92.0%** |
  | Open-set: known correct at ~5% strangers accepted | 55.6% | **78.8%** |
  | LFW pairs (all unseen for CelebA) | 90.9%, AUC 0.967 | **94.8%, AUC 0.990** |
  | Enrolment sim, 629 unseen people: top-1 / top-5 | 39.0% / 56.6% | **70.3% / 82.0%** |
  | Enrolment: accepted correctly at ~5% strangers | 16.4% | **46.6%** |

  - Caveat: CelebA and LFW are both celebrity photos, so some people may appear in both datasets.
- **Threshold:** `threshold.json` now comes from the enrolment simulation (5% of strangers accepted), so it matches how the app is used.
- **App:** prefers `celeba_arcface`. The gallery is **all of LFW**, 5,749 named people with 13,233 photos (`Gallery.populate_from_folder`).
  - CelebA identities are unnamed numbers, so they're not in the gallery.
  - **IMDb added** (`scripts/prepare_imdb.py`, IMDB-WIKI, academic use only, photos up to 2015):
    - streams the 7 GB archive without saving it, and can resume
    - up to 10 single-face photos per person, newest first
    - model-based cleaning removed 2,589 mismatched photos (5.6%)
    - result: 51,862 faces of 13,221 actors
    - people in both datasets merge by folder name
  - **Gallery now: 18,070 named people, 65,101 faces.** The site's "Update gallery" button (`POST /api/gallery/sync`) picks up added or deleted dataset files without a restart.
  - The threshold was tuned with a 423-person gallery, so with 5,749 people strangers may be accepted a little more often. A `frame_geometry()` fix makes CelebA models frame LFW and enrolled faces correctly.

Original notes:
- **Why:** with only 423 training identities, embeddings don't generalise. Only 35–38% of enrolled unseen people ranked first in a simulation of about 630 enrolments, and no threshold fixes that.
- **Data:** CelebA from the Hugging Face mirror `flwrlabs/celeba`: 10,177 identities and about 200k images. Licence: non-commercial research, no redistribution.
- **`scripts/prepare_celeba.py`:**
  - downloads the 25 files (11.7 GB) one at a time
  - aligns each face with the app's LFW-calibrated detector
  - saves 136px crops to `data/celeba/faces/<id>/`, about 1.2 GB
  - deletes each download after processing; peak disk about 2 GB
  - can be stopped and restarted
- **Train (medium run, ~2.5 h):** `--data-root data/celeba/faces --dataset-name celeba --min-images 20 --cap 15 --load-size 136 --window 136 --crop 120 --img-size 112 --no-cache`, with the resnet_arcface settings and `--name celeba_arcface`.
- **Code changes this needed (since done):**
  - `evaluate.py` and `app/server.py` assume the model was trained on LFW. For a CelebA model:
    - use LFW-frame geometry (load 250) for LFW and enrolled frames
    - always build the gallery from the LFW split
    - skip the classifier metric
    - treat all LFW people as unseen
    - add `celeba_arcface` to the app's candidate models
  - Add the enrolment simulation (scratchpad `thr_explore.py` logic) to `evaluate.py` as the headline metric.

### 6b. Overnight fine-tune on CelebA + IMDb ✅
- **Results on LFW** (all with flip averaging):

  | Measure | celeba_arcface | **combined_arcface** |
  |---|---|---|
  | Enrolment: top-1 / top-5 | 71.1% / 83.6% | **80.6% / 91.6%** |
  | Enrolment: accepted correctly (~5% strangers accepted) | 50.6% | **63.3%** |
  | Enrolment: wrong person accepted | 3.5% | **1.9%** |
  | Open-set: known people accepted and correct | 80.6% | **90.4%** |
  | Gallery balanced | 92.7% | **96.4%** |
  | LFW pairs | 95.1% | **96.2%**, AUC 0.994 |

  - Flip averaging alone moved celeba_arcface's enrolment from 70.3% to 71.1% top-1, and accepted-correct from 46.6% to 50.6%.
- Val balanced accuracy on the combined set (69.6%) is *not* comparable with CelebA's 78.7%: twice as many classes, plus noisier IMDb labels.

Setup notes:
- **`scripts/build_combined.py`** builds `data/combined/faces`, with LFW names excluded so LFW stays unseen:
  - CelebA people with 10+ photos (symlinked): 8,175
  - IMDb actors with 5+ photos (re-cropped to 136px): 4,035
  - total 12,210 people and 213,952 photos
- **`train.py --init`:** fine-tune from a checkpoint. Every weight that fits is loaded; the new class layer starts fresh.
- **Flip averaging** in `embed_loader` and `Embedder`: each embedding is averaged with its mirror image. The gallery tag gets `+flip`, so the gallery re-embeds once.
- **Command (about 4 hours, 15 epochs at about 14 min plus val):**
  `.venv/bin/python src/facerec/train.py --data-root data/combined/faces --dataset-name combined --min-images 5 --imbalance none --load-size 136 --window 136 --crop 120 --img-size 112 --no-cache --model resnet_arcface --optimizer adamw --lr 5e-4 --weight-decay 5e-4 --cosine --epochs 15 --init runs/celeba_arcface/best.pt --name combined_arcface 2>&1 | tee runs/combined_arcface.log`
- **Morning:** `evaluate.py runs/combined_arcface/best.pt`. For a fair before/after, also re-run `evaluate.py runs/celeba_arcface/best.pt`, since flip averaging changed its numbers too.

### 7. Video mode with a spy-style tracker ✅
- **Done:**
  - `src/facerec/video.py`: sample at ~8 fps, detect all faces, track by overlap, recognise each track by its averaged embedding, drop tracks seen in fewer than 3 frames
  - `POST /api/video`: up to 300 MB, first 3 minutes analysed, uploads deleted after processing
  - **Video** tab:
    - canvas overlay with lock-on brackets, crosshairs, a typed name with match %, and red "UNKNOWN SUBJECT"
    - up to 3 "ENHANCE" zoom insets
    - REC/timecode HUD and a scan-line vignette
    - a clickable track list that jumps to each person's first appearance
- **Tested:** a synthetic 6 s clip (`runs/test_video.mp4`). Tony Blair was identified at 92%, MC Hammer was labelled unknown, and analysis took 1.2 s.
- **Untested:** real phone footage.

Original notes:
- `POST /api/video`: OpenCV reads the video at 5–10 fps, detects and aligns faces with the existing pipeline, and links boxes into tracks with a simple overlap tracker.
- Each track is recognised by **averaging its frames' embeddings**, which is more robust than a single photo. The response is JSON of tracks: per-frame boxes, plus name and score.
- The frontend plays the `<video>` with a canvas overlay synced to `currentTime`: corner brackets, a zoomed inset of the face, scan lines, the name typed out with its confidence, and "UNKNOWN SUBJECT" when below the threshold.
- No new training needed. Limits: Haar is frontal-only and misses faces under about 40px; consider OpenCV YuNet if that's a problem, which would need recalibration.
- Names only for gallery people (LFW or consenting enrolees); everyone else is "unknown"; processing stays local.

### 9. Landmark alignment (YuNet) ✅
- **Detector:** YuNet (OpenCV model zoo, 227 KB, MIT) in `faces.py`, giving faces plus 5 landmarks. Each face is fitted to a template measured on LFW (eyes at (102, 113) and (148, 113) in the 250px frame) with a similarity transform, and edges are filled by edge-replication rather than black. `Aligner("box" | "landmark")` is the single interface; Haar is the fallback.
- **Landmarks found:** 800/800 LFW photos when building the template, 13,233/13,233 LFW photos, and 213,702/213,952 training photos (`scripts/realign.py` → `data/lfw_lm`, `data/combined_lm`).
- **Matching the model:** each checkpoint records `--align`; the app, gallery embedder and `evaluate.py` follow it. Old checkpoints default to box.
- **Free win before retraining:** the same combined model on landmark-aligned faces (`runs/combined_arcface_lm`) scores enrolment top-1 80.6% → 81.9%, accepted correctly 63.3% → 64.7%, LFW pairs 96.2% → 96.7%.
- **Overnight:** fine-tune on `data/combined_lm` with ArcFace margin 0.5, saving to `runs/lm_arcface`. The app prefers `lm_arcface`, then `combined_arcface_lm`.
  `.venv/bin/python src/facerec/train.py --data-root data/combined_lm/faces --dataset-name combined_lm --min-images 5 --imbalance none --load-size 136 --window 136 --crop 120 --img-size 112 --no-cache --model resnet_arcface --arcface-m 0.5 --align landmark --optimizer adamw --lr 2e-4 --weight-decay 5e-4 --cosine --epochs 15 --init runs/combined_arcface/best.pt --name lm_arcface`
- **Result (`runs/lm_arcface`, 15 epochs, about 27 min each; val balanced 68.0% → ~69%+):**

  | | combined_arcface | combined_arcface_lm | **lm_arcface** |
  |---|---|---|---|
  | Enrolment top-1 / top-5 | 80.6% / – | 81.9% / – | **83.5% / 93.0%** |
  | Accepted correctly | 63.3% | 64.7% | **67.7%** (thr 0.675) |
  | Wrong person accepted | 1.9% | – | **1.7%** |
  | LFW pairs (AUC) | 96.2% (0.994) | 96.7% (0.995) | **96.9% (0.996)** |

  The bigger margin pushed identities further apart, so more unseen people are accepted with fewer wrong matches. Detection is unchanged (YuNet); this only improves recognition.

### 8. Multi-face photos and live mode ✅
- **Photos:** `/api/identify` returns *every* face (up to 20), each with its top-5 matches. The UI draws a labelled box per face (green = recognised, red = unknown), with a card per face; click either to highlight the pair.
- **Live (`/ws/live` WebSocket + `LiveTracker` in `video.py`):**
  - the browser sends about 8 JPEG frames per second, each with a timestamp, waiting for each reply (backpressure)
  - the server detects, tracks by overlap, and names a face once it has 3+ sightings, from the average of its last 30 embeddings
  - about 30–100 ms per frame on the M2
- **Live tab** replaces the old upload-and-wait video tab:
  - **looping video:** the first pass analyses as it plays, and brackets lock on as faces are recognised. The video waits on its first frame while the model warms up. Later loops replay the recorded results, so the video plays in any format the browser supports.
  - **webcam:** `getUserMedia`, drawing the latest result; yellow "ACQUIRING TARGET" until a face is named
- **Tested:** multi-face photo and looping video in the browser. **Webcam untested** (the test browser has no camera).

### 6. Stretch goals
- Grad-CAM saliency maps showing which pixels drove a match.
- Scale up to CelebA and compare.
- Hard-example mining, and a triplet loss vs ArcFace comparison.
- Export to ONNX or Core ML for fast inference.

## Repo layout
```
facial-recognition/
  data/            # downloaded datasets (git-ignored)
  runs/            # checkpoints, logs, plots (git-ignored)
  src/facerec/     # general-purpose: works for any one-folder-per-class image dataset
    data.py        # splits, cache (or lazy disk loading), ImageGeometry, transforms, imbalance
    models.py      # SimpleCNN, ResNet, EmbeddingNet (linear/ArcFace head) + MODELS registry
    engine.py      # task-agnostic: train/evaluate/fit, optimisers, embed_loader, load_model, plots
    train.py       # CLI wiring data + model + engine (--data-root for other datasets)
    evaluate.py    # final test-set evaluation: classifier, gallery ID, open-set, LFW pairs, t-SNE
    losses.py      # ArcFace head
    gallery.py     # Embedder, rank_identities, SQLite Gallery
    faces.py       # face detection + LFW-calibrated alignment for uploads
    download.py    # fetch with mirrors, safe archive extraction
  app/
    server.py      # FastAPI: identify, enrol, people, delete
    static/index.html
  scripts/         # download_lfw.py, explore_lfw.py (any dataset), check_data.py
```
**Reuse for another image task:** put the images in `data/<name>/<class>/*.jpg` and run `train.py --data-root data/<name>`, adjusting the geometry flags. Tested on a synthetic non-face dataset with mixed sizes and formats.

## Honest expectations
- LFW is small for training from scratch. Rough targets for identification on held-out photos: about 30–50% top-1 for the baseline, and about 60–80% top-1 (90%+ top-5) for the ResNet with ArcFace. Commercial systems reach 99%+ only with millions of training images.
- Hitting a ceiling is part of the lesson. It shows why data scale dominates.

## Privacy
LFW is a public research dataset of public figures. If you enrol real people through the app, use only those who consent. Embeddings are biometric data, so keep the gallery local and git-ignored.

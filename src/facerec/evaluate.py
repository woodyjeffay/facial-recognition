"""Final evaluation of a trained checkpoint (milestone 4). Uses the TEST set.

Reports four things, written to runs/<name>/eval.json plus figures:

1. Classifier      top-1 / top-5 / balanced accuracy from the model's own
                   class scores. Comparable across every milestone.
2. Gallery ID      identification by embedding similarity: the train photos
                   form the gallery, test photos are the queries. This is how
                   the web app works, and how new people can be added without
                   retraining. Reported for "centroid" and "nn" matching.
3. Open-set        what happens with people the model has never seen? LFW has
                   ~5,300 people with < 5 photos who are not in training. A good
                   system says "unknown" for them. We pick a similarity
                   threshold on val + half the unseen people so that 5% of
                   strangers are wrongly accepted, then report the other halves.
                   The threshold is saved to threshold.json for the web app.
4. LFW pairs       the standard benchmark: 6,000 photo pairs, "same person or
                   not?", 10-fold accuracy and ROC AUC. Caveat: many pair people
                   are in our training set, so we also report pairs where
                   neither person was trained on. That's the honest number.

Plus t-SNE: a 2-D map of the embeddings for the 15 most frequent people.

Usage:  .venv/bin/python src/facerec/evaluate.py runs/resnet_arcface/best.pt
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from facerec.data import (
    LFW_IMAGES,
    ImageDataset,
    ImageGeometry,
    build_cache,
    eval_transform,
    list_images,
    load_split,
)
from facerec.engine import embed_loader, evaluate, load_model, pick_device
from facerec.gallery import frame_geometry, rank_identities, trained_on_lfw

PAIRS = LFW_IMAGES.parent / "pairs.txt"


# --------------------------------------------------------------------------- helpers


def id_metrics(top_ids: torch.Tensor, labels: torch.Tensor, num_classes: int) -> dict:
    """top1 / top5 / balanced accuracy from ranked identity predictions."""
    hit1 = top_ids[:, 0] == labels
    hit5 = (top_ids[:, :5] == labels[:, None]).any(dim=1)
    per_class = torch.zeros(num_classes).index_add_(0, labels, hit1.float())
    counts = torch.bincount(labels, minlength=num_classes).float()
    seen = counts > 0
    return {
        "top1": hit1.float().mean().item(),
        "top5": hit5.float().mean().item(),
        "balanced": (per_class[seen] / counts[seen]).mean().item(),
    }


def lazy_loader(root: Path, rel_paths: list[str], tf, geom, batch: int = 256) -> DataLoader:
    """DataLoader that reads images from disk (labels are dummies)."""
    ds = ImageDataset([(p, 0) for p in rel_paths], tf, root=root, geom=geom)
    return DataLoader(ds, batch_size=batch)


def parse_pairs(path: Path) -> list[tuple[str, str, int, int]]:
    """pairs.txt -> [(img_a, img_b, same(1/0), fold)]. Format: header "10 300", then
    per fold 300 same-person lines "name i j" and 300 different "name1 i name2 j"."""
    lines = path.read_text().strip().splitlines()
    n_folds, n = map(int, lines[0].split())
    img = lambda name, i: f"{name}/{name}_{int(i):04d}.jpg"  # noqa: E731
    out, row = [], 1
    for fold in range(n_folds):
        for _ in range(n):
            name, i, j = lines[row].split()
            out.append((img(name, i), img(name, j), 1, fold))
            row += 1
        for _ in range(n):
            a, i, b, j = lines[row].split()
            out.append((img(a, i), img(b, j), 0, fold))
            row += 1
    return out


def best_threshold(scores: np.ndarray, same: np.ndarray) -> float:
    """Threshold maximising verification accuracy (score >= t means "same person")."""
    cands = np.unique(scores)
    accs = [((scores >= t) == same).mean() for t in cands]
    return float(cands[int(np.argmax(accs))])


def kfold_accuracy(scores, same, folds) -> float:
    """Standard LFW protocol: pick the threshold on 9 folds, test on the 10th, average."""
    accs = []
    for f in np.unique(folds):
        t = best_threshold(scores[folds != f], same[folds != f])
        m = folds == f
        accs.append(((scores[m] >= t) == same[m]).mean())
    return float(np.mean(accs))


# --------------------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt", type=Path, help="path to best.pt")
    p.add_argument("--far", type=float, default=0.05, help="target false-accept rate for strangers")
    p.add_argument("--unseen", type=int, default=2000, help="how many unseen-person images to use")
    p.add_argument("--no-tsne", action="store_true")
    args = p.parse_args()

    device = pick_device()
    model, ck = load_model(args.ckpt, device)
    out = args.ckpt.parent
    run_args = ck.get("args", {})
    # Evaluate on LFW aligned the same way the model was trained (box or landmark).
    # Same file names either way, so the split and pairs are identical.
    align = run_args.get("align", "box")
    LFW = LFW_IMAGES if align == "box" else LFW_IMAGES.parent.parent / "lfw_lm" / "images"
    lfw_model = trained_on_lfw(ck)  # False for e.g. a CelebA model: then every LFW person is unseen
    min_images = int(run_args.get("min_images", 5)) if lfw_model else 5
    seed = int(run_args.get("seed", 0)) if lfw_model else 0
    geom = frame_geometry(ImageGeometry(**ck.get("geom", {})))  # LFW images are 250px frames
    tf = eval_transform(ck["mean"], ck["std"], geom)
    split = load_split(LFW_IMAGES, "lfw", min_images, seed)  # LFW gallery/queries, whatever the model trained on
    classes = split["classes"]
    C = len(classes)
    images, index = build_cache(split, "lfw" if align == "box" else "lfw_lm", geom, root=LFW)
    results: dict = {"ckpt": str(args.ckpt), "epoch": ck.get("epoch"), "trained_on_lfw": lfw_model}
    print(f"model trained on {'LFW' if lfw_model else run_args.get('dataset_name') or run_args.get('data_root')}")

    def cached(part):  # eval-transformed loader over a split part (no augmentation)
        return DataLoader(ImageDataset(split[part], tf, images, index), batch_size=256)

    # ---- 1. classifier on test (only meaningful if the model's classes are these LFW people)
    if lfw_model:
        results["classifier_test"] = evaluate(model, cached("test"), nn.CrossEntropyLoss(), device, C)
        print(f"1. classifier (test):  {fmt(results['classifier_test'])}")
    else:
        print("1. classifier: skipped (model's classes are not LFW people)")

    # ---- 2. gallery identification: train = gallery, test = queries
    E_tr, y_tr = embed_loader(model, cached("train"), device)
    E_va, y_va = embed_loader(model, cached("val"), device)
    E_te, y_te = embed_loader(model, cached("test"), device)
    results["gallery_test"] = {}
    for method in ("centroid", "nn"):
        ids, _ = rank_identities(E_te, E_tr, y_tr, k=5, method=method)
        results["gallery_test"][method] = id_metrics(ids, y_te, C)
        print(f"2. gallery {method:8s}:   {fmt(results['gallery_test'][method])}")

    # ---- 3. open-set: strangers (people not in training)
    rng = random.Random(seed)
    known = set(classes)
    stranger_files = [
        f"{d.name}/{f.name}" for d in sorted(LFW.iterdir()) if d.is_dir() and d.name not in known for f in list_images(d)
    ]
    stranger_files = rng.sample(stranger_files, min(args.unseen, len(stranger_files)))
    E_un, _ = embed_loader(model, lazy_loader(LFW, stranger_files, tf, geom), device)
    half = len(E_un) // 2
    _, s_un = rank_identities(E_un, E_tr, y_tr, k=1)
    s_un = s_un[:, 0].numpy()

    ids_va, s_va = rank_identities(E_va, E_tr, y_tr, k=1)
    ids_te, s_te = rank_identities(E_te, E_tr, y_tr, k=1)
    # threshold so that only `far` of strangers (first half) score above it
    thr = float(np.quantile(s_un[:half], 1 - args.far))
    correct_te = (ids_te[:, 0] == y_te).numpy()
    results["open_set"] = {
        "threshold": thr,
        "target_far": args.far,
        "test_far_strangers": float((s_un[half:] >= thr).mean()),  # strangers wrongly accepted
        "test_dir": float((correct_te & (s_te[:, 0].numpy() >= thr)).mean()),  # known: right AND accepted
        "test_rejected_known": float((s_te[:, 0].numpy() < thr).mean()),
    }
    print(
        f"3. open-set @ thr {thr:.3f}: strangers accepted {results['open_set']['test_far_strangers']:.1%}, "
        f"known correctly identified {results['open_set']['test_dir']:.1%}, "
        f"known rejected {results['open_set']['test_rejected_known']:.1%}"
    )
    plot_open_set(s_te[:, 0].numpy(), correct_te, s_un[half:], thr, out / "open_set.png")

    # ---- 4. LFW pairs verification
    if PAIRS.exists():
        pairs = parse_pairs(PAIRS)
        files = sorted({f for a, b, _, _ in pairs for f in (a, b)})
        E_p, _ = embed_loader(model, lazy_loader(LFW, files, tf, geom), device)
        pos = {f: i for i, f in enumerate(files)}
        scores = np.array([(E_p[pos[a]] @ E_p[pos[b]]).item() for a, b, _, _ in pairs])
        same = np.array([s for _, _, s, _ in pairs])
        folds = np.array([f for *_, f in pairs])
        trained = known if lfw_model else set()  # people the model saw in training
        unseen_mask = np.array([a.split("/")[0] not in trained and b.split("/")[0] not in trained for a, b, _, _ in pairs])
        results["lfw_pairs"] = {
            "accuracy_10fold": kfold_accuracy(scores, same, folds),
            "auc": float(roc_auc_score(same, scores)),
            "unseen_pairs": int(unseen_mask.sum()),
            "auc_unseen_only": float(roc_auc_score(same[unseen_mask], scores[unseen_mask])),
            "accuracy_unseen_only": kfold_accuracy(scores[unseen_mask], same[unseen_mask], folds[unseen_mask]),
        }
        r = results["lfw_pairs"]
        print(
            f"4. LFW pairs: accuracy {r['accuracy_10fold']:.1%}, AUC {r['auc']:.3f} | "
            f"{r['unseen_pairs']} pairs of untrained people: accuracy {r['accuracy_unseen_only']:.1%}, AUC {r['auc_unseen_only']:.3f}"
        )

    # ---- 5. enrolment simulation: how the app is really used
    # LFW people outside the gallery with >= 2 photos are "enrolled" with up to 3
    # photos and queried with one held-out photo. People with exactly 1 photo are
    # strangers. Half A picks the threshold (5% of strangers accepted); half B reports.
    people = {d.name: list_images(d) for d in sorted(LFW.iterdir()) if d.is_dir() and d.name not in known}
    multi = [n for n, f in people.items() if len(f) >= 2]
    single = [n for n, f in people.items() if len(f) == 1]
    rng.shuffle(multi)
    rng.shuffle(single)

    def emb(files):
        rel = [f"{p.parent.name}/{p.name}" for p in files]
        return embed_loader(model, lazy_loader(LFW, rel, tf, geom), device)[0]

    def simulate(names, strangers):
        en_files, en_ids, queries = [], [], []
        for i, n in enumerate(names):
            fs = people[n][:]
            rng.shuffle(fs)
            queries.append(fs[0])
            en_files += fs[1:4]
            en_ids += [C + i] * len(fs[1:4])
        E = torch.cat([E_tr, emb(en_files)])
        ids = torch.cat([y_tr, torch.tensor(en_ids)])
        tq, sq = rank_identities(emb(queries), E, ids, k=5)
        _, ss = rank_identities(emb([people[n][0] for n in strangers]), E, ids, k=1)
        truth = torch.arange(C, C + len(names))
        return (tq[:, 0] == truth).numpy(), (tq == truth[:, None]).any(1).numpy(), sq[:, 0].numpy(), ss[:, 0].numpy()

    h, hs = len(multi) // 2, min(1000, len(single) // 2)
    cA, _, sqA, ssA = simulate(multi[:h], single[:hs])
    cB, c5B, sqB, ssB = simulate(multi[h:], single[hs : 2 * hs])
    thr_en = float(np.quantile(ssA, 1 - args.far))
    results["enrolment"] = {
        "enrolled_people": len(multi) - h,
        "top1": float(cB.mean()),
        "top5": float(c5B.mean()),
        "threshold": thr_en,
        "accepted_correct": float((cB & (sqB >= thr_en)).mean()),
        "wrong_person_accepted": float((~cB & (sqB >= thr_en)).mean()),
        "strangers_accepted": float((ssB >= thr_en).mean()),
    }
    r = results["enrolment"]
    print(
        f"5. enrolment ({r['enrolled_people']} unseen people, 1-3 photos each): top-1 {r['top1']:.1%}, top-5 {r['top5']:.1%} | "
        f"@ thr {thr_en:.3f}: accepted correctly {r['accepted_correct']:.1%}, wrong person {r['wrong_person_accepted']:.1%}, "
        f"strangers {r['strangers_accepted']:.1%}"
    )
    # The app's "unknown" threshold comes from this realistic setting
    (out / "threshold.json").write_text(json.dumps({"threshold": thr_en, "method": "centroid", "far": args.far}, indent=1))

    # ---- t-SNE of the 15 most frequent people
    if not args.no_tsne:
        plot_tsne(torch.cat([E_tr, E_te]), torch.cat([y_tr, y_te]), classes, out / "tsne.png", seed)

    (out / "eval.json").write_text(json.dumps(results, indent=1))
    print(f"\nSaved eval.json, threshold.json, open_set.png{'' if args.no_tsne else ', tsne.png'} to {out}")


def fmt(m: dict) -> str:
    return "  ".join(f"{k} {v:6.1%}" for k, v in m.items() if k != "loss")


def plot_open_set(s_known, correct, s_strangers, thr, path):
    """Histogram of best-match scores: known people (right / wrong match) vs strangers."""
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(-0.2, 1, 50)
    ax.hist(s_known[correct], bins, alpha=0.6, label="known person, correct match", density=True)
    ax.hist(s_known[~correct], bins, alpha=0.6, label="known person, wrong match", density=True)
    ax.hist(s_strangers, bins, alpha=0.6, label="stranger (not in gallery)", density=True)
    ax.axvline(thr, color="k", ls="--", label=f"threshold {thr:.2f}")
    ax.set_xlabel("best cosine similarity to the gallery")
    ax.set_title("Open-set: can a threshold separate known people from strangers?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_tsne(E, y, classes, path, seed):
    """2-D map of embeddings. Good embeddings = tight, separate clusters per person."""
    top = torch.bincount(y).argsort(descending=True)[:15]
    m = torch.isin(y, top)
    xy = TSNE(n_components=2, init="pca", random_state=seed, perplexity=30).fit_transform(E[m].numpy())
    fig, ax = plt.subplots(figsize=(9, 7))
    cmap = plt.get_cmap("tab20")
    for i, c in enumerate(top.tolist()):
        sel = (y[m] == c).numpy()
        ax.scatter(xy[sel, 0], xy[sel, 1], s=8, color=cmap(i), label=classes[c].replace("_", " "))
    ax.legend(fontsize=7, markerscale=2, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.set_title("t-SNE of embeddings (15 most frequent people)")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()

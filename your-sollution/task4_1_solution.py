"""Task 4.1. Run with Python 3.10+ and scikit-learn >= 1.7.

From a clone: python your-sollution/task4_1_solution.py
In Colab: %run task4_1_solution.py --root . --download
"""

import argparse
import csv
import hashlib
from collections import deque
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.collections import LineCollection
from scipy.linalg import eigh
from scipy.sparse import diags, triu
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import kneighbors_graph
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

SEED = 42
CLASSES = np.array(["ACB", "ASW", "ESN", "GWD", "LWK", "MSL", "YRI"])
DIMS = (4, 8, 16, 32, 64)
DATA_URL = ("https://raw.githubusercontent.com/AI-is-out-there/"
            "check-your-biomed-datascience-skills-review/"
            "91ecf02e1b96abce21252ea4819450badbb15e57/dataset/task4_1/")
HASHES = {"train.txt": "e6e2db4dd1be4e1861ccfe3a01727e2ac9f1005388f04a7c0c64dc98a17307ea",
          "test_features.txt": "9c9d9c34dc2f2528456a7f10fbee0643664e7bf1158a2e2888917d62bf356d7f"}


def read_data(path, labelled, download):
    if download and not path.exists():
        with urlopen(DATA_URL + path.name, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != HASHES[path.name]:
            raise ValueError(f"Checksum mismatch for {path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    offset = 3 if labelled else 2
    ids, labels, calls = [], [], []
    with path.open("rb") as stream:
        for i, line in enumerate(stream, 1):
            fields = line.split()
            if len(fields) != offset + 10101:
                raise ValueError(f"{path}:{i}: expected {offset + 10101} fields")
            row = b"".join(fields[offset:])
            if len(row) != 10101 or row.translate(None, b"ACGT"):
                raise ValueError(f"{path}:{i}: invalid nucleotide")
            ids.append(fields[0].decode())
            if labelled:
                labels.append(fields[2].decode())
            calls.append(np.frombuffer(row, dtype=np.uint8))
    return ids, np.array(labels), np.stack(calls)


def principal_components(calls):
    # All unlabelled features are available together in this transductive task.
    bases = np.frombuffer(b"ACGT", dtype=np.uint8)
    counts = np.stack([(calls == base).sum(axis=0) for base in bases])
    n_alleles = (counts > 0).sum(axis=0)
    if np.any(n_alleles > 2):
        raise ValueError("The supplied dataset is expected to be biallelic")
    variable = n_alleles == 2
    common = bases[counts[:, variable].argmax(axis=0)]
    x = (calls[:, variable] != common).astype(np.float64)
    x = StandardScaler(copy=False).fit_transform(x)
    gram = x @ x.T / x.shape[1]
    values, vectors = eigh(gram, subset_by_index=(len(x) - max(DIMS), len(x) - 1))
    scores = vectors * np.sqrt(np.maximum(values, 0) * len(x))
    return scores[:, ::-1], x.shape[1]


def graph_features(pc):
    directed = kneighbors_graph(pc, n_neighbors=5, mode="connectivity", include_self=False)
    edges = directed.maximum(directed.T).tocsr()
    degree = np.asarray(edges.sum(axis=1)).ravel()
    neighbors = diags(1 / degree) @ edges @ pc
    # Mean GraphSAGE layer: ReLU( W_self h_i + W_neigh mean(h_j) + b ).
    # Concatenating the two inputs lets one dense layer learn both weight blocks.
    return edges, np.column_stack((pc, neighbors))


def train_model(features, y, train, valid):
    x = StandardScaler().fit(features[train]).transform(features)
    model = MLPClassifier(hidden_layer_sizes=(32,), solver="adam", alpha=0.1,
                          learning_rate_init=0.005, batch_size=len(train),
                          random_state=SEED, shuffle=False)
    weights = compute_sample_weight("balanced", y[train])
    history, best_f1, best_epoch = [], -1., 0
    for epoch in range(1, 301):
        model.partial_fit(x[train], y[train], classes=CLASSES, sample_weight=weights)
        predictions = model.predict(x)
        f_train = f1_score(y[train], predictions[train], average="macro")
        f_valid = f1_score(y[valid], predictions[valid], average="macro")
        history.append((f_train, f_valid))
        if f_valid > best_f1:
            best_f1, best_epoch = f_valid, epoch
            best_predictions = predictions.copy()
        if epoch - best_epoch >= 35:
            break
    return dict(pred=best_predictions, score=best_f1, epoch=best_epoch, history=np.array(history))


def select_models(pc, y, train, valid):
    best = {}
    for dim in DIMS:
        features = pc[:, :dim]
        edges, aggregated = graph_features(features)
        for name, x in (("graph", aggregated), ("baseline", features)):
            result = train_model(x, y, train, valid)
            if name not in best or result["score"] > best[name]["score"]:
                best[name] = dict(result, dim=dim, edges=edges)
    return best["graph"], best["baseline"]


def sample_subgraph(edges, y):
    # Grow one neighbourhood per class in turn; only labelled nodes can be coloured.
    rng = np.random.default_rng(SEED)
    queues = [deque([rng.choice(np.flatnonzero(y == label))]) for label in CLASSES]
    chosen = set()
    while len(chosen) < 100 and any(queues):
        for queue in queues:
            while queue and queue[0] in chosen:
                queue.popleft()
            if not queue:
                continue
            node = queue.popleft()
            chosen.add(node)
            neighbours = edges.indices[edges.indptr[node]:edges.indptr[node + 1]]
            queue.extend(i for i in rng.permutation(neighbours) if i < len(y) and i not in chosen)
            if len(chosen) == 100:
                break
    if len(chosen) != 100:
        raise ValueError("Could not sample 100 labelled nodes")
    return np.array(sorted(chosen))


def draw_results(out, pc, y, graph, matrix):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), layout="constrained",
                             gridspec_kw={"width_ratios": [1.15, 1, 1.15]})
    nodes = sample_subgraph(graph["edges"], y)
    xy = pc[nodes, :2]
    sub = triu(graph["edges"][nodes][:, nodes], k=1).tocoo()
    ax = axes[0]
    ax.add_collection(LineCollection(np.stack((xy[sub.row], xy[sub.col]), axis=1),
                                    colors="#8593a2", alpha=.55, linewidths=.8))
    for label, color in zip(CLASSES, sns.color_palette("colorblind", len(CLASSES))):
        selected = xy[y[nodes] == label]
        ax.scatter(*selected.T, s=27, color=color, label=label, edgecolors="white", linewidths=.45)
    ax.set(title="Генетическое сходство · 100 узлов", xlabel="Главная компонента 1",
           ylabel="Главная компонента 2")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.18), fontsize=8,
              handletextpad=.1, columnspacing=.6, frameon=False)
    ax = axes[1]
    epochs = np.arange(len(graph["history"])) + 1
    for line, label, color in zip(graph["history"].T, ("Обучение", "Валидация"),
                                  ("#24577a", "#b75418")):
        ax.plot(epochs, line, label=label, color=color, linewidth=1.8)
    ax.axvline(graph["epoch"], color="#626978", ls="--", lw=1, label="Выбранная эпоха")
    ax.set(title="Обучение графовой модели", xlabel="Эпоха", ylabel="Macro F1", ylim=(0, 1.03))
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax = axes[2]
    sns.heatmap(matrix, ax=ax, cmap="Blues", square=True, annot=True, fmt="d", cbar=False,
                xticklabels=CLASSES, yticklabels=CLASSES)
    ax.set(title="Ошибки на внутреннем тесте", xlabel="Прогноз", ylabel="Истинный класс")
    ax.tick_params(axis="both", labelrotation=0)
    fig.savefig(out / "task4_1_results.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


def write_report(out, graph, baseline, y, split, n_loci, matrix, n_external):
    train, valid, test = split
    pred = graph["pred"][test]
    stats = classification_report(y[test], pred, labels=CLASSES, output_dict=True, zero_division=0)
    acc = accuracy_score(y[test], pred)
    base_f1 = f1_score(y[test], baseline["pred"][test], average="macro")
    weakest = sorted(CLASSES, key=lambda label: stats[label]["f1-score"])[:2]
    errors = sorted(((matrix[i, j], CLASSES[i], CLASSES[j]) for i, j in zip(*matrix.nonzero())
                     if i != j), reverse=True)[:3]
    report = [
        "# Задание 4.1 · Классификация популяций", "",
        f"Из 10 101 позиции {n_loci} вариабельны. Частый аллель закодирован 0, другой — 1. "
        "Позиции стандартизированы перед PCA. Пол и ID исключены из признаков.",
        "", f"Из {len(y)} размеченных образцов {len(train)} вошли в обучение, {len(valid)} в "
        f"валидацию и {len(test)} во внутренний тест. Разбиение стратифицировано (seed 42). "
        f"Все {len(y) + n_external} узлов участвовали в PCA и графе без меток (трансдукция).",
        "", "Каждый узел связан с пятью ближайшими по евклидову расстоянию в PCA; связи "
        "симметризованы. Слой GraphSAGE объединяет признаки узла и среднее по соседям, "
        "затем применяет 32 ReLU и softmax. Вес класса обратно пропорционален его частоте "
        "в обучении. По macro F1 валидации выбраны размерность из 4, 8, 16, 32, 64 "
        f"({graph['dim']}) и эпоха {graph['epoch']} (F1 {graph['score']:.3f}, терпение 35 эпох).",
        "", f"**Внутренний тест.** Accuracy {acc:.3f}, macro F1 {stats['macro avg']['f1-score']:.3f}. "
        f"MLP той же ширины без соседей: macro F1 {base_f1:.3f} ({baseline['dim']} компонент).",
        "", "| Класс | Precision | Recall | F1 | n |", "|---|---:|---:|---:|---:|",
    ]
    for label in CLASSES:
        r = stats[label]
        report.append(f"| {label} | {r['precision']:.2f} | {r['recall']:.2f} | "
                      f"{r['f1-score']:.2f} | {int(r['support'])} |")
    pairs = ", ".join(f"{a} → {b} ({n})" for n, a, b in errors)
    report.extend(["", f"Самый низкий F1 у {' и '.join(weakest)}. Частые ошибки "
                   f"(истинный класс → прогноз): {pairs}. Похожие профили в этих классах "
                   "трудно разделить. Оценка получена на одном разбиении, перенос на другие "
                   f"выборки не проверен. Для {n_external} внешних строк метки скрыты.",
                   "", "![Граф, кривые F1 и матрица ошибок](task4_1_results.png)"])
    (out / "task4_1_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--download", action="store_true", help="Download missing inputs from GitHub")
    args = parser.parse_args()
    data, out = args.root / "dataset/task4_1", args.root / "outputs"
    ids, y, x = read_data(data / "train.txt", True, args.download)
    external_ids, _, external_x = read_data(data / "test_features.txt", False, args.download)
    if len(set(ids + external_ids)) != len(ids) + len(external_ids):
        raise ValueError("Sample IDs must be unique across the two files")
    if set(y) != set(CLASSES):
        raise ValueError("Unexpected population labels")
    pool, test = train_test_split(np.arange(len(y)), test_size=.2, random_state=SEED, stratify=y)
    train, valid = train_test_split(pool, test_size=.2, random_state=SEED, stratify=y[pool])
    with threadpool_limits(limits=2):
        pc, n_loci = principal_components(np.vstack((x, external_x)))
        graph, baseline = select_models(pc, y, train, valid)
    out.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(y[test], graph["pred"][test], labels=CLASSES)
    draw_results(out, pc, y, graph, matrix)
    write_report(out, graph, baseline, y, (train, valid, test), n_loci, matrix, len(external_ids))
    with (out / "task4_1_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sample_id", "prediction"])
        writer.writerows(zip(external_ids, graph["pred"][len(y):], strict=True))
    print((out / "task4_1_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

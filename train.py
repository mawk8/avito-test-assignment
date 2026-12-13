import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from lightgbm import LGBMRanker
from torch import nn

from features import KEY, add_semantic, extra, prepare, repetitions


DISCOUNT = 1 / np.log2(np.arange(2, 12))


def dcg(y, score, group):
    # Строки внутри группы изначально упорядочены по item_id.
    order = np.lexsort((-score, group))
    starts = np.flatnonzero(np.r_[True, np.diff(group) != 0])
    pos = np.arange(len(y)) - starts[group]
    top = pos < 10
    return np.bincount(group[top], weights=y[order[top]] * DISCOUNT[pos[top]])


def ndcg(y, score, group):
    ideal = dcg(y, y, group)
    valid = ideal > 0
    if not valid.any():
        raise ValueError("Нет выдач с действиями")
    return (dcg(y, score, group)[valid] / ideal[valid]).mean()


def groups(df):
    return np.cumsum(df.start.to_numpy(), dtype=np.int32) - 1


def train(df, loss, iterations, seed):
    g = groups(df)
    y = df.y.to_numpy(dtype=float)
    x = df.drop(columns=["day", "start", "y"])
    params = dict(
        iterations=iterations,
        depth=7,
        learning_rate=0.09,
        l2_leaf_reg=3,
        random_seed=seed,
        border_count=64,
        thread_count=8,
        allow_writing_files=False,
        verbose=50,
    )
    if loss == "CrossEntropy":
        # При таком таргете сортируем по ожидаемому вкладу в NDCG до скидки за место.
        target = y / dcg(y, y, g)[g]
        model = CatBoostClassifier(loss_function=loss, **params)
        model.fit(x, target)
    else:
        model = CatBoostRanker(loss_function=loss, **params)
        model.fit(Pool(x, y, group_id=g))
    return model


def predict(model, df, trees):
    x = df[model.feature_names_]
    if isinstance(model, CatBoostClassifier):
        return model.predict(x, prediction_type="RawFormulaVal", ntree_end=trees)
    return model.predict(x, ntree_end=trees)


def fit_lgb(df, trees=180, seed=42):
    x = df.drop(columns=["start", "day", "y"])
    model = LGBMRanker(
        objective="lambdarank",
        label_gain=[0, 1, 2, 3],
        lambdarank_truncation_level=13,
        n_estimators=trees,
        colsample_bytree=0.85,
        learning_rate=0.045,
        num_leaves=31,
        reg_lambda=5,
        min_child_samples=120,
        max_bin=95,
        n_jobs=6,
        random_state=seed,
        verbosity=-1,
        force_col_wise=True,
    )
    model.fit(x, df.y.astype(int), group=np.bincount(groups(df)))
    return model


def predict_lgb(model, df, trees=None):
    return model.predict(df[model.feature_name_], num_iteration=trees)


class ListNet(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(n_features, 64), nn.GELU(), nn.LayerNorm(64))
        layer = nn.TransformerEncoderLayer(
            64, 4, 128, dropout=0.1, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.score = nn.Linear(64, 1)

    def forward(self, x, pad):
        h = self.encoder(self.project(x), src_key_padding_mask=pad)
        return self.score(h).squeeze(-1).masked_fill(pad, -1e6)


def fit_predict(train, valid, test, epochs=8, seed=42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    columns = [c for c in train if c not in ("y", "start", "day")]
    # Масштаб оцениваем на обучении. asinh сжимает длинные хвосты цен и счётчиков.
    sample = train.sample(min(len(train), 100000), random_state=seed)[columns]
    q = sample.replace([np.inf, -np.inf], np.nan).quantile([0.1, 0.5, 0.9]).fillna(0)
    center = torch.tensor(q.iloc[1].values, dtype=torch.float32, device=device)
    scale = q.iloc[2] - q.iloc[0]
    scale = torch.tensor(scale.where(scale > 0, 1).values, dtype=torch.float32, device=device)

    def prepare(df):
        x = torch.as_tensor(df[columns].to_numpy("float32"), device=device)
        x = torch.asinh((x - center) / scale).clamp_(-5, 5).nan_to_num_(nan=-6)
        starts = np.flatnonzero(df.start.to_numpy())
        if not len(starts) or starts[0] != 0:
            raise ValueError("Ожидается хотя бы одна полная выдача")
        return x, starts, np.diff(np.r_[starts, len(df)])

    def batches(data, shuffle=False):
        x, starts, lengths = data
        # Близкие по длине выдачи требуют меньше заполнения.
        order = rng.permutation(len(starts)) if shuffle else np.arange(len(starts))
        order = order[np.argsort(lengths[order], kind="stable")]
        blocks = list(range(0, len(order), 128))
        if shuffle:
            rng.shuffle(blocks)
        for offset in blocks:
            ids = order[offset : offset + 128]
            pos = np.arange(lengths[ids].max())
            pad = pos >= lengths[ids, None]
            idx = np.where(pad, 0, starts[ids, None] + pos)
            idx = torch.as_tensor(idx, device=device)
            yield x[idx], idx, torch.as_tensor(pad, device=device)

    model = ListNet(len(columns)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    @torch.no_grad()
    def predict(data):
        model.eval()
        result = torch.empty(len(data[0]), device=device)
        for x, idx, pad in batches(data):
            result[idx[~pad]] = model(x, pad)[~pad]
        return result.cpu().numpy()

    tr, va = prepare(train), prepare(valid)
    y = torch.as_tensor(train.y.to_numpy("float32"), device=device)
    truth, g = valid.y.to_numpy(float), groups(valid)
    best = -1
    for epoch in range(epochs):
        model.train()
        for x, idx, pad in batches(tr, shuffle=True):
            target = y[idx].masked_fill(pad, 0)
            # Веса 1 и 3 нормируем на идеальный DCG каждой выдачи.
            top = target.topk(min(10, target.size(1))).values
            discount = torch.log2(torch.arange(top.size(1), device=device) + 2)
            ideal = (top / discount).sum(1).clamp_min(1)
            log_p = model(x, pad).log_softmax(1)
            loss = (-(target * log_p).sum(1) / ideal).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        val = predict(va)
        metric = ndcg(truth, val, g)
        print(f"ListNet epoch {epoch + 1}: NDCG@10 {metric:.6f}", flush=True)
        if metric > best:
            best, scores = metric, val
            state = copy.deepcopy(model.state_dict())

    # Один и тот же чекпойнт для валидации и теста сохраняет масштаб смеси.
    model.load_state_dict(state)
    del tr
    return scores, predict(prepare(test))


def standardize(x, g):
    size = np.bincount(g)
    z = x - (np.bincount(g, x) / size)[g]
    scale = np.sqrt(np.bincount(g, z * z) / size)
    return z / np.maximum(scale[g], 1e-6)


def submit(data, score, output):
    sample = pd.read_csv(data / "sample_submission.csv", dtype=str, usecols=KEY)
    keys = pd.read_csv(data / "test.csv.gz", dtype=str, usecols=KEY)
    if not keys.equals(sample) or keys.duplicated().any():
        raise ValueError("Проверьте пары и порядок строк в шаблоне")
    if len(score) != len(keys) or not np.isfinite(score).all():
        raise ValueError("Нужен ровно один конечный прогноз на пару")
    sample["score"] = score
    sample[KEY + ["score"]].to_csv(output, index=False, mode="x")


def blend(base, lgb, query, attention, group):
    scores = [base, lgb, query, attention]
    return sum(w * standardize(s, group) for w, s in zip([0.30, 0.30, 0.10, 0.30], scores))


def main(data, output):
    output.mkdir(parents=True, exist_ok=True)
    df = prepare(data, "train")
    test = prepare(data, "test")
    # Первый прогноз строился на всех пяти днях до добавления E5.
    clf = train(df, "CrossEntropy", 175, 42)
    ranker = train(df, "QuerySoftMax", 175, 42)
    base = 0.2 * predict(clf, test, 175) + 0.8 * predict(ranker, test, 175)
    del clf, ranker
    for part, name in [(df, "train"), (test, "test")]:
        add_semantic(part, data, output, name)
    # В тесте выдач за день втрое меньше. На проверке считаем повторы в трёх частях дня.
    valid = df[df.day == 3].copy()
    stats = repetitions(data, "train", validation=True)
    valid[stats.columns] = stats.to_numpy()
    df, test, valid = extra(df), extra(test), extra(valid)
    _, attention = fit_predict(df[df.day < 3], valid, test)
    history = df[df.day < 4]
    lgb = predict_lgb(fit_lgb(history, 140), test)
    query = predict(train(history, "QuerySoftMax", 175, 42), test, 175)
    scores = blend(base, lgb, query, attention, groups(test))
    submit(data, scores, output / "submission.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("result"))
    args = parser.parse_args()
    main(args.data, args.output)

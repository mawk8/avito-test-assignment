import re
from collections import Counter
from math import log
from hashlib import sha256
from functools import lru_cache

import numpy as np
import pandas as pd

KEY = ["search_id", "item_id"]
TOKEN = re.compile(r"[а-яa-z]+|\d+")


@lru_cache(30000)
def words(text):
    return TOKEN.findall(text.lower().replace("ё", "е"))


def match(query, title):
    q, t = words(query), words(title)
    qs, ts = set(q), set(t)
    common = len(qs & ts)
    numbers = {w for w in qs if w.isdigit()}
    # Короткие основы помогают при разнице в окончаниях.
    stems = {w[:4] for w in qs}
    return (
        len(q),
        len(t),
        len(title),
        common,
        common / max(len(qs), 1),
        common / max(len(ts), 1),
        len(stems & {w[:4] for w in ts}),
        len(numbers - ts),
        len(numbers & ts),
        sum(w.isdigit() for w in t),
        int(bool(q) and q == t[: len(q)]),
        int(bool(q) and qs == ts),
        int("[скрыто]" in title),
    )


def features(df):
    x = df.drop(columns=KEY + ["query", "title", "target", "day"], errors="ignore").copy()
    x["log_price"] = np.log1p(df.price.clip(lower=0))
    x["user_price_gap"] = df.price_vs_user_logcat_median_7d.abs()
    x["seen"] = (df.user_item_views_7d > 0).astype(int)
    names = [
        "query_words",
        "title_words",
        "chars",
        "common",
        "recall",
        "precision",
        "stems",
        "missing_num",
        "matched_num",
        "numbers",
        "prefix",
        "exact",
        "hidden",
    ]
    text = [match(q, t) for q, t in zip(df["query"].fillna(""), df.title.fillna(""))]
    x[names] = np.asarray(text, dtype="float32")

    sid = df.search_id
    size = sid.groupby(sid, sort=False).transform("size")
    x["size"] = size
    for col in ["location_id", "price", "title"]:
        x[col + "_share"] = (
            df.groupby(["search_id", col], sort=False, dropna=False).search_id.transform("size")
            / size
        )

    for col in [
        "pctr",
        "log_price",
        "item_age_days",
        "recall",
        "user_price_gap",
        "user_logcat_view_share_7d",
        "user_logcat_hours_since_view",
    ]:
        g = x[col].groupby(sid, sort=False)
        x[col + "_rank"] = g.rank(pct=True)
        x[col + "_diff"] = x[col] - g.transform("median")
    p = df.pctr.groupby(sid, sort=False)
    x["from_best"] = p.transform("max") - df.pctr
    x["position"] = p.rank(ascending=False)
    x["relative_pctr"] = df.pctr / (p.transform("mean") + 1e-6)
    x["spread"] = p.transform("std")
    x["seen_count"] = x.seen.groupby(sid, sort=False).transform("sum")
    x["local_price"] = x.log_price - x.groupby(
        [sid, df.location_id], sort=False
    ).log_price.transform("median")
    return x.astype("float32")


def batches(path):
    # В исходных файлах выдачи идут подряд. Переносим последнюю в следующий блок.
    tail = None
    for part in pd.read_csv(path, chunksize=80000, dtype=dict.fromkeys(KEY, str)):
        df = pd.concat([tail, part], ignore_index=True)
        if not df.search_id.is_monotonic_increasing:
            raise ValueError("Отсортируйте данные по search_id")
        last = df.search_id == df.search_id.iloc[-1]
        tail = df[last].copy()
        if not last.all():
            yield df[~last].copy()
    yield tail


@lru_cache(40000)
def tokens(s):
    line = " ".join(words(s))
    grams = {line[i : i + 3] for i in range(len(line) - 2)}
    return set(words(s)), grams, line.replace(" ", "")


def compare(query, titles):
    q, qgrams, line = tokens(query)
    docs = [tokens(t) for t in titles]
    counts = Counter(w for doc, _, _ in docs for w in doc)
    n = len(docs)
    weights = {w: log((n + 1) / (counts[w] + 0.5)) for w in q}
    for doc, grams, name in docs:
        hit = q & doc
        yield (
            sum(weights[w] for w in sorted(hit)),
            sum(counts[w] for w in doc) / (n * max(len(doc), 1)),
            sum(counts[w] == 1 for w in doc),
            len(qgrams & grams) / max(len(qgrams), 1),
            len(qgrams & grams) / max(len(grams), 1),
            int(bool(line) and line in name),
            len(name) - len(line),
        )


def context(df):
    rows = []
    for _, part in df.groupby("search_id", sort=False):
        rows.extend(compare(part["query"].iloc[0], part.title))
    x = pd.DataFrame(
        rows,
        columns=[
            "idf",
            "typical",
            "rare",
            "trigram_recall",
            "trigram_precision",
            "contains",
            "length_diff",
        ],
    )
    sid = df.search_id.to_numpy()
    for col in ["idf", "typical", "trigram_recall", "trigram_precision"]:
        x[col + "_gap"] = x[col].groupby(sid, sort=False).transform("max") - x[col]
    x["last_seen"] = (df.user_item_hours_since_view == df.user_logcat_hours_since_view).to_numpy()
    # Сравниваем цену с объявлениями, для которых доступна та же история категории.
    price = np.log1p(df.price.clip(lower=0))
    x["cat_price"] = (
        price - price.groupby([sid, df.user_logcat_views_7d], sort=False).transform("median")
    ).to_numpy()
    return x.astype("float32")


def repetitions(data, split, validation=False):
    cols = [
        "day",
        "item_id",
        "search_id",
        "pctr",
        "item_age_days",
        "user_views_7d",
        "user_logcat_views_7d",
    ]
    if split == "train":
        cols.append("target")
    parts = []
    for df in pd.read_csv(data / f"{split}.csv.gz", usecols=cols, chunksize=150000):
        if validation:
            df = df[df.day == 3].copy()
            df["day"] = df.search_id.map(lambda s: int(s[:8], 16) % 3)
        # Первых 15 hex-символов достаточно для группировки, экономим память на строках.
        for col in ["item_id", "search_id"]:
            df[col] = df[col].map(lambda s: int(s[:15], 16))
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    del parts
    g = df.groupby(["day", "item_id"], sort=False).pctr
    count = g.transform("size")
    # В тесте меньше выдач за день. Пересчитываем частоту на тысячу выдач.
    n = df.groupby("day").search_id.transform("nunique")
    x = pd.DataFrame(
        {
            "freq": (count - 1) * 1000 / n,
            "pctr_to_mean": df.pctr - g.transform("mean"),
            "pctr_to_max": df.pctr - g.transform("max"),
        }
    )
    if split == "train":
        x = x[df.groupby("search_id", sort=False).target.transform("max") > 0]
    # Возраст одного и того же объявления меняется на время между показами.
    df = df.sort_values(["day", "item_id", "item_age_days"])
    spans = {}
    changes = {}
    logit = np.log((df.pctr + 1e-6) / (1 - df.pctr + 1e-6))
    for prefix, keys in [
        ("item", ["day", "item_id"]),
        ("history", ["day", "item_id", "user_views_7d", "user_logcat_views_7d"]),
    ]:
        g = df.groupby(keys, sort=False)
        for name, step in [("prev", 1), ("next", -1)]:
            spans[prefix + "_" + name] = (g.item_age_days.diff(step).abs() * 1440).astype("float32")
            spans[prefix + "_" + name + "_diff"] = g.pctr.diff(step).astype("float32")
            if prefix == "item":
                # Сопоставляем только объявления, общие для двух выдач.
                other = g.search_id.shift(step, fill_value=-1)
                mask = other != -1
                delta = logit.groupby([df.day, df.item_id], sort=False).diff(step)[mask]
                shared = delta.groupby([df.search_id[mask], other[mask]], sort=False)
                changes[name + "_shared"] = shared.transform("size")
                changes[name + "_relative"] = delta - shared.transform("median")
                changes[name + "_rank"] = shared.rank(pct=True)
                changes[name + "_delta"] = delta
                changes[name + "_spread"] = shared.transform("std")
    change = pd.DataFrame(changes).reindex(x.index)
    times = pd.DataFrame(spans).loc[x.index]
    return pd.concat([x, times, change], axis=1).reset_index(drop=True).astype("float32")


def prepare(data, split):
    frames = []
    for df in batches(data / f"{split}.csv.gz"):
        if split == "train":
            # Нулевые выдачи оставляем в статистике показов, но не обучаемся на них.
            df = df[df.groupby("search_id").target.transform("max") > 0]
        if df.empty:
            continue
        if not pd.MultiIndex.from_frame(df[KEY]).is_monotonic_increasing:
            raise ValueError("Нужна сортировка по search_id, item_id")
        x = features(df).reset_index(drop=True)
        x["start"] = df.search_id.ne(df.search_id.shift()).to_numpy()
        x["day"] = df.day.to_numpy()
        x["y"] = df.target.to_numpy() if split == "train" else 0.0
        text = context(df.fillna({"query": "", "title": ""}))
        frames.append(pd.concat([x, text], axis=1))
    main = pd.concat(frames, ignore_index=True)
    del frames
    return pd.concat([main, repetitions(data, split)], axis=1)


MODEL = "intfloat/multilingual-e5-small"
MAX_LENGTH = 64


def make_encoder():
    import torch
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Для расчёта E5 нужна CUDA")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval().half().cuda()

    @torch.inference_mode()
    def encode(texts):
        # Соседние тексты близкой длины требуют меньше паддинга.
        order = np.argsort([len(t) for t in texts])
        result = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
        for i in range(0, len(order), 256):
            idx = order[i : i + 256]
            batch = tokenizer(
                [texts[j] for j in idx],
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to("cuda")
            hidden = model(**batch).last_hidden_state.float()
            mask = batch["attention_mask"].unsqueeze(-1)
            mean = (hidden * mask).sum(1) / mask.sum(1)
            result[idx] = torch.nn.functional.normalize(mean, dim=1).cpu().numpy()
        return result

    return encode


def similarity(rows, encode):
    # Внутри одной выдачи запрос повторяется почти в каждой строке.
    q, queries = pd.factorize(rows["query"].fillna(""))
    t, titles = pd.factorize(rows["title"].fillna(""))
    query = encode(["query: " + s for s in queries])
    title = encode(["passage: " + s for s in titles])
    score = np.empty(len(rows), dtype=np.float32)
    for i in range(0, len(rows), 4096):
        part = slice(i, i + 4096)
        score[part] = np.einsum("ij,ij->i", query[q[part]], title[t[part]])
    score[rows[["query", "title"]].isna().any(axis=1).to_numpy()] = 0
    # Сравниваем цену с тремя наиболее похожими по смыслу заголовками.
    price = np.log1p(rows.price.clip(lower=0).to_numpy(float))
    neighbors = np.zeros((len(rows), 3), dtype=np.float32)
    starts = np.flatnonzero(rows.search_id.ne(rows.search_id.shift()))
    for left, right in zip(starts, np.r_[starts[1:], len(rows)]):
        n = right - left
        if n < 2:
            continue
        h = title[t[left:right]]
        sim = h @ h.T
        np.fill_diagonal(sim, -2)
        k = min(3, n - 1)
        idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        neighbors[left:right, 0] = sim.max(1)
        neighbors[left:right, 1] = (sim.sum(1) + 2) / (n - 1)
        p = price[left:right]
        neighbors[left:right, 2] = np.nan_to_num(p - np.median(p[idx], axis=1))
    return np.column_stack([score, neighbors])


def add_semantic(df, data, cache, split):
    if split not in ("train", "test"):
        raise ValueError(split)
    folder = cache / (split + "_e5")
    folder.mkdir(parents=True, exist_ok=True)
    encode = None
    offset = 0
    scores = np.empty((len(df), 4), dtype=np.float32)
    for i, rows in enumerate(batches(data / f"{split}.csv.gz")):
        if split == "train":
            rows = rows[rows.groupby("search_id").target.transform("max") > 0]
        if rows.empty:
            continue
        end = offset + len(rows)
        base = df.iloc[offset:end]
        starts = rows.search_id.ne(rows.search_id.shift())
        if (
            not np.array_equal(base.start, starts)
            or not np.array_equal(base.day, rows.day)
            or not np.array_equal(base.pctr, rows.pctr.astype("float32"), equal_nan=True)
            or (split == "train" and not np.array_equal(base.y, rows.target))
        ):
            raise ValueError(f"Порядок строк отличается от prepare.py: {split}, блок {i}")

        keys = pd.util.hash_pandas_object(rows[KEY + ["query", "title", "price"]], index=False)
        digest = sha256(keys.to_numpy().tobytes() + f"{MODEL}:{MAX_LENGTH}".encode()).hexdigest()
        path = folder / f"{i:04}-{digest}.npz"
        if path.exists():
            with np.load(path) as saved:
                score = saved["score"]
        else:
            if encode is None:
                encode = make_encoder()
            score = similarity(rows, encode)
        if score.shape != (len(rows), 4) or not np.isfinite(score).all():
            raise ValueError(f"Некорректные прогнозы E5 в блоке {i}")
        if not path.exists():
            np.savez(path, score=score)
        scores[offset:end] = score
        offset = end
        print(split, "E5", offset, "/", len(df), flush=True)

    if offset != len(df):
        raise ValueError("Не совпало число строк с признаками E5")
    df[["e5", "e5_nearest", "e5_typical", "e5_price_gap"]] = scores
    group = df.e5.groupby(df.start.cumsum(), sort=False)
    df["e5_rank"] = group.rank(pct=True).astype("float32")
    df["e5_gap"] = group.transform("max") - df.e5
    df["e5_diff"] = df.e5 - group.transform("mean")
    return df


def extra(df):
    """Признаки внутри выдачи, не зависят от целевой переменной."""
    g = df.start.cumsum().to_numpy()
    x = {}
    price = df.price
    for step in [10, 100, 1000]:
        x[f"round_{step}"] = price % step == 0
    x["price_tail"] = price % 100
    x["price_digits"] = np.floor(np.log10(price.clip(lower=1)))
    x["price_scale"] = price / 10 ** x["price_digits"]
    x["price_stub"] = price.isin([0, 1, 11, 111, 1111, 123, 1234, 12345, 99999])
    x["price_exact"] = df.user_price_gap < 0.01
    x["abs_log_price"] = df.log_price_diff.abs()
    x["fresh"] = df.item_age_days < 1
    x["num_conflict"] = (df.missing_num > 0) & (df.numbers > df.matched_num)
    x["f1"] = 2 * df.common / (df.query_words + df.title_words).clip(lower=1)
    x["char_f1"] = (
        2
        * df.trigram_recall
        * df.trigram_precision
        / (df.trigram_recall + df.trigram_precision + 1e-6)
    )
    for name in ["char_f1", "f1", "abs_log_price"]:
        x[name + "_rank"] = x[name].groupby(g, sort=False).rank(pct=True)

    # На выдачах с несколькими повторными показами важна величина
    # изменения pctr относительно остальных кандидатов.
    delta = df.next_relative
    x["next_min"] = delta.groupby(g, sort=False).transform("min")
    x["next_gap"] = delta - x["next_min"]
    x["next_order"] = delta.groupby(g, sort=False).rank()
    x["next_z"] = delta / (df.next_spread + 0.001)
    x["next_fraction"] = df.next_shared / df["size"]
    x["next_count"] = delta.notna().groupby(g, sort=False).transform("sum")
    x["next_drop"] = (delta < -0.08).groupby(g, sort=False).transform("sum")
    x["recent"] = (df.item_next < 30) & (df.next_shared >= 3)
    x["next_agree"] = df.item_next == df.history_next
    x["revisited"] = df.history_next.notna() & df.history_prev.notna()
    return pd.concat([df, pd.DataFrame(x, index=df.index).astype("float32")], axis=1)

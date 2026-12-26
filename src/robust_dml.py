"""店舗と時間の構造を考慮したDMLの部品（ノートブックと各スクリプトから使う）。

手順
1. 店舗×ブランドの平均を引く（固定効果を取り除く）
2. 店舗ごとにfoldを分けて、残差をcross-fittingで作る
3. 残差から、弾力性（ATE）とEBMのCATEを推定する
"""
from pathlib import Path

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingRegressor
from lightgbm import LGBMRegressor

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
RESULTS = Path(__file__).resolve().parent.parent / "results"
SEED = 0
N_FOLDS = 5
MIN_D_RES = 0.005   # 価格の残差がほぼ0の行は、割り算が暴れるのでEBMの学習から除く

BRANDS = {1: "Tropicana Premium 64oz", 2: "Tropicana Premium 96oz", 3: "Florida's Natural 64oz",
          4: "Tropicana 64oz", 5: "Minute Maid 64oz", 6: "Minute Maid 96oz", 7: "Citrus Hill 64oz",
          8: "Tree Fresh 64oz", 9: "Florida Gold 64oz", 10: "Dominick's 64oz", 11: "Dominick's 128oz"}
DEMO_COLS = ["AGE60", "EDUC", "ETHNIC", "INCOME", "HHLARGE", "WORKWOM",
             "HVAL150", "SSTRDIST", "SSTRVOL", "CPDIST5", "CPWVOL5"]
X_COLS = ["store", "brand", "week", "deal", "feat", "log_comp_price"] + DEMO_COLS
Z_COLS = ["INCOME", "brand_name", "AGE60", "EDUC", "ETHNIC", "HHLARGE", "WORKWOM", "HVAL150",
          "SSTRDIST", "SSTRVOL", "CPDIST5", "CPWVOL5", "week", "deal", "feat", "log_comp_price"]


# ---------- データ ----------
def load_data():
    yx = pd.read_csv(RAW / "oj_yx.csv").astype(float)
    demo = pd.read_csv(RAW / "oj_storedemo.csv").astype(float).rename(columns={"STORE": "store"})
    df = yx.merge(demo, on="store")
    for c in ["store", "brand", "week"]:
        df[c] = df[c].astype(int)
    df["brand_name"] = df["brand"].map(BRANDS)

    prices = df[[f"price{i}" for i in range(1, 12)]].values
    idx = df["brand"].values - 1
    df["log_price"] = np.log(prices[np.arange(len(df)), idx])
    others = np.where(np.eye(11, dtype=bool)[idx], np.nan, prices)
    df["log_comp_price"] = np.log(np.nanmean(others, axis=1))
    return df


def demean(df, values):
    """店舗×ブランドの平均を引く。平均は自分の店のデータだけで計算するので、foldをまたいで漏れない。"""
    v = pd.Series(np.asarray(values, float), index=df.index)
    return (v - v.groupby([df["store"], df["brand"]]).transform("mean")).values


def original_features(df):
    """元の分析と同じ特徴量（店舗とブランドはカテゴリ）。"""
    X = df[X_COLS].copy()
    X["store"] = X["store"].astype("category")
    X["brand"] = X["brand"].astype("category")
    return X


def panel_features(df):
    """平均を引いたあとの予想に使う特徴量。

    平均を引くと店舗の水準は消えるので、店舗番号は外す。
    週ごとに変わる交絡（販促と競合価格）は、店舗×ブランドの平均と、平均からのずれを足す。
    """
    X = original_features(df).drop(columns="store")
    for c in ["deal", "feat", "log_comp_price"]:
        X[c + "_dev"] = demean(df, df[c])
        X[c + "_mean"] = df[c] - X[c + "_dev"]
    return X


# ---------- foldの分け方 ----------
def store_fold_ids(df, seed=SEED, n_folds=N_FOLDS):
    """各行のfold番号。同じ店舗の行は、必ず同じfoldに入る。"""
    stores = df["store"].unique()
    order = np.random.default_rng(seed).permutation(len(stores))
    return df["store"].map(pd.Series(order % n_folds, index=stores)).values


def store_splits(df, seed=SEED):
    fold = store_fold_ids(df, seed)
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(N_FOLDS)]


def week_splits(df, n_blocks=20, gap=4):
    """連続した週のかたまりで分ける。学習からは、前後gap週も除く。"""
    weeks = np.sort(df["week"].unique())
    block = np.arange(len(weeks)) * n_blocks // len(weeks)
    fold = df["week"].map(pd.Series(block % N_FOLDS, index=weeks)).values
    splits = []
    for k in range(N_FOLDS):
        held = weeks[block % N_FOLDS == k]
        near = np.unique(np.concatenate([held + g for g in range(-gap, gap + 1)]))
        splits.append((np.where(~df["week"].isin(near))[0], np.where(fold == k)[0]))
    return splits


# ---------- 残差とATE ----------
def crossfit_residuals(X, target, splits, weight=None, n_jobs=-1):
    """各行の残差を、その行のfoldを学習に使っていないモデルで作る。"""
    target = np.asarray(target, float)
    pred = np.full(len(target), np.nan)
    for train, test in splits:
        if weight is not None:
            train = train[weight[train] > 0]
        model = LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=63,
                              random_state=SEED, verbose=-1, n_jobs=n_jobs)
        model.fit(X.iloc[train], target[train],
                  sample_weight=None if weight is None else weight[train])
        pred[test] = model.predict(X.iloc[test])
    return target - pred


def slope(d_res, y_res, weight=None):
    w = 1.0 if weight is None else weight
    return (w * d_res * y_res).sum() / (w * d_res ** 2).sum()


def slope_with_se(d_res, y_res, store, week):
    """傾きと標準誤差。店舗だけのクラスタと、店舗と週の2方向クラスタの両方を返す。"""
    theta = slope(d_res, y_res)
    g = pd.DataFrame({"s": np.asarray(store), "w": np.asarray(week),
                      "score": d_res * (y_res - theta * d_res)})
    var = lambda keys: (g.groupby(keys)["score"].sum() ** 2).sum()
    denom = (d_res ** 2).sum()
    v_store = var("s")
    v_two = max(v_store + var("w") - var(["s", "w"]), 0)
    return {"theta": theta, "se_store": np.sqrt(v_store) / denom, "se_twoway": np.sqrt(v_two) / denom}


# ---------- EBMのCATE ----------
def fit_ebm(Z, y_res, d_res, rows=None, weight=None, **kwargs):
    """弾力性そのものを学習する（目的変数：販売の残差÷価格の残差、重み：価格の残差の2乗）。"""
    rows = np.arange(len(Z)) if rows is None else rows
    ok = np.abs(d_res[rows]) > MIN_D_RES
    if weight is not None:
        ok &= weight[rows] > 0
    rows = rows[ok]
    w = d_res[rows] ** 2 * (1.0 if weight is None else weight[rows])
    params = dict(interactions=0, max_bins=16, smoothing_rounds=500, random_state=SEED)
    ebm = ExplainableBoostingRegressor(**{**params, **kwargs})
    return ebm.fit(Z.iloc[rows], y_res[rows] / d_res[rows], sample_weight=w)


def ebm_out_of_fold(Z, y_res, d_res, splits):
    """各店舗の弾力性を、その店舗を学習に使っていないEBMで予測する。"""
    pred = np.full(len(Z), np.nan)
    for train, test in splits:
        pred[test] = fit_ebm(Z, y_res, d_res, rows=train).predict(Z.iloc[test])
    return pred


def cate_quality(cate, y_res, d_res):
    """CATEの予測がどれだけ当たっているか。

    gain        ：弾力性を一定とした場合に比べて、2乗誤差が減った割合
    calibration ：予測の差が本物なら1。1より小さいほど、差を大げさに言っている
    """
    theta = slope(d_res, y_res)
    loss = lambda c: ((y_res - c * d_res) ** 2).sum()
    w = d_res ** 2
    centered = cate - (cate * w).sum() / w.sum()
    coef = np.linalg.lstsq(np.column_stack([d_res, centered * d_res]), y_res, rcond=None)[0]
    return {"gain": 1 - loss(cate) / loss(theta), "calibration": coef[1]}


def by_quintile(cate, y_res, d_res):
    """予測した弾力性の順に5グループに分け、予測と実際（残差回帰の傾き）を比べる。"""
    q = pd.qcut(cate, 5, labels=False)
    rows = []
    for k in range(5):
        m = q == k
        rows.append({"group": k + 1,
                     "predicted": (cate[m] * d_res[m] ** 2).sum() / (d_res[m] ** 2).sum(),
                     "actual": slope(d_res[m], y_res[m])})
    return pd.DataFrame(rows)


# ---------- グループ別の値とShape ----------
def group_masks(df):
    masks = {("brand", name): (df["brand_name"] == name).values for name in BRANDS.values()}
    masks[("flyer", "with flyer")] = (df["feat"] >= 0.5).values
    masks[("flyer", "without flyer")] = (df["feat"] < 0.5).values
    tercile = pd.qcut(df["INCOME"], 3, labels=["lowest third", "middle third", "highest third"])
    for g in tercile.cat.categories:
        masks[("income", g)] = (tercile == g).values
    return masks


def shape_grid(Z, n=40):
    """Shapeを読み取る点。連続変数は1〜99%点の間をn等分する。"""
    grid = pd.DataFrame({c: np.linspace(*Z[c].quantile([0.01, 0.99]), n)
                         for c in Z.columns if c != "brand_name"})
    names = list(BRANDS.values())
    grid["brand_name"] = [names[i % len(names)] for i in range(n)]
    return grid[list(Z.columns)]


def shapes(ebm, grid):
    """各変数のShape（切片を足して弾力性の目盛りにしたもの）。"""
    return pd.DataFrame(ebm.eval_terms(grid) + ebm.intercept_, columns=ebm.term_names_)


def summarize(df, Z, grid, masks, y_res, d_res, weight=None, **ebm_kwargs):
    """ATE、グループ別、EBMのShapeを、1列の表にまとめる（ブートストラップの1回分）。"""
    w = np.ones(len(df)) if weight is None else weight
    out = {"ate|all": slope(d_res, y_res, w)}
    for (kind, name), m in masks.items():
        out[f"{kind}|{name}"] = slope(d_res[m], y_res[m], w[m])
    s = shapes(fit_ebm(Z, y_res, d_res, weight=weight, **ebm_kwargs), grid)
    for c in s.columns:
        n_points = len(BRANDS) if c == "brand_name" else len(grid)
        for i in range(n_points):
            out[f"shape:{c}|{i}"] = s[c].iloc[i]
    return pd.Series(out)

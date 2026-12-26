"""正解のわかる模擬データで、残差の作り方（4通り）を比べる。

実際の価格と交絡はそのまま使い、販売数だけを作り直す。
    販売数 = 正解の弾力性 × 価格 + 店舗×ブランドの水準 + ブランド×週の動き
             + ブランドごとの販促と競合価格の影響 + 時間的に続くノイズ
ノイズ以外の大きさは、実データに合わせて推定する。正解を知っているので、
それぞれの方法のずれ（バイアス）を直接測れる。

使い方： python simulate_splits.py
結果： results/simulation.csv
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

import robust_dml as rd

TRUTHS = [-2.5, -3.5]
N_REPS = 3
RHO = 0.5   # ノイズのうち、前の週から残る割合


def two_way_demean(df, M, n_iter=50):
    """店舗×ブランドの平均と、ブランド×週の平均を、交互に引いて両方取り除く。"""
    cell = df.groupby(["store", "brand"]).ngroup().values
    week = df.groupby(["brand", "week"]).ngroup().values
    M = pd.DataFrame(np.asarray(M, float))
    for _ in range(n_iter):
        for g in (cell, week):
            M = M - M.groupby(g).transform("mean")
    return M.values


def controls(df):
    """販促と競合価格（影響の大きさはブランドごとに違ってよい）。"""
    brand = pd.get_dummies(df["brand"]).values.astype(float)
    return np.column_stack([brand * df[[c]].values for c in ["deal", "feat", "log_comp_price"]])


def confounding_part(df, target):
    """targetを、交絡で決まる部分と、残りに分ける。"""
    C = controls(df)
    C_w, t_w = two_way_demean(df, C), two_way_demean(df, target[:, None])[:, 0]
    fit = LinearRegression(fit_intercept=False).fit(C_w, t_w)
    noise = t_w - fit.predict(C_w)
    return target - noise, noise


def ar1_noise(df, rng, sd):
    """店舗×ブランドごとに、前の週の影響が残るノイズ。"""
    cell = df.groupby(["store", "brand"]).ngroup().values
    t = (df["week"] - df["week"].min()).values
    e = np.zeros((cell.max() + 1, t.max() + 1))
    e[:, 0] = rng.normal(0, sd, len(e))
    for k in range(1, e.shape[1]):
        e[:, k] = RHO * e[:, k - 1] + rng.normal(0, sd * np.sqrt(1 - RHO ** 2), len(e))
    return e[cell, t]


def main():
    df = rd.load_data()
    Y, D = df["logmove"].values, df["log_price"].values
    X0, X1 = rd.original_features(df), rd.panel_features(df)
    same = lambda v: v
    within = lambda v: rd.demean(df, v)
    random = list(KFold(5, shuffle=True, random_state=rd.SEED).split(X0))
    designs = {"random rows (original)": (X0, same, random),
               "week blocks": (X0, same, rd.week_splits(df)),
               "stores held out": (X0, same, rd.store_splits(df)),
               "demean + stores held out (new)": (X1, within, rd.store_splits(df))}
    # 価格は作り直さないので、価格の残差は1回だけ計算すればよい
    d_res = {k: rd.crossfit_residuals(X, f(D), s) for k, (X, f, s) in designs.items()}

    # 参考：実データで、固定効果を入れた線形回帰（MLを使わない推定）
    d_noise, y_noise = confounding_part(df, D)[1], confounding_part(df, Y)[1]
    print("two-way fixed effects regression on the real data:",
          {k: round(float(v), 3) for k, v in rd.slope_with_se(d_noise, y_noise, df["store"], df["week"]).items()})

    rows = []
    for truth in TRUTHS:
        g, noise = confounding_part(df, Y - truth * D)
        for r in range(N_REPS):
            Y_sim = truth * D + g + ar1_noise(df, np.random.default_rng(r), noise.std())
            for k, (X, f, s) in designs.items():
                est = rd.slope(d_res[k], rd.crossfit_residuals(X, f(Y_sim), s))
                rows.append({"truth": truth, "rep": r, "design": k, "estimate": est})
    out = pd.DataFrame(rows)
    out["bias"] = out["estimate"] - out["truth"]
    rd.RESULTS.mkdir(exist_ok=True)
    out.round(4).to_csv(rd.RESULTS / "simulation.csv", index=False)
    print(out.groupby(["truth", "design"], sort=False)[["estimate", "bias"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()

"""店舗単位のブートストラップ：残差の推定からEBMまで、毎回すべてやり直す。

使い方： python bootstrap_stores.py 200
83店舗を重複ありで引き直し、選ばれた回数を重みにする。途中で止めても、続きから再開できる。
結果： results/bootstrap_draws.csv
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import robust_dml as rd

OUT = rd.RESULTS / "bootstrap_draws.csv"


def setup():
    global df, X, Yd, Dd, Z, grid, masks
    df = rd.load_data()
    X = rd.panel_features(df)
    Yd, Dd = rd.demean(df, df["logmove"]), rd.demean(df, df["log_price"])
    Z = df[rd.Z_COLS]
    grid, masks = rd.shape_grid(Z), rd.group_masks(df)


def one_draw(b):
    stores = df["store"].unique()
    picked = np.random.default_rng(1000 + b).choice(stores, len(stores), replace=True)
    count = pd.Series(picked).value_counts()
    weight = df["store"].map(count).fillna(0).values.astype(float)
    # foldも毎回引き直す。同じ店が複数回選ばれても、必ず同じfoldに入る
    splits = rd.store_splits(df, seed=1000 + b)
    y_res = rd.crossfit_residuals(X, Yd, splits, weight, n_jobs=1)
    d_res = rd.crossfit_residuals(X, Dd, splits, weight, n_jobs=1)
    # 時間短縮のため、EBM内部のバギングは14回ではなく4回にする
    return b, rd.summarize(df, Z, grid, masks, y_res, d_res, weight, outer_bags=4, n_jobs=1)


if __name__ == "__main__":
    n_draws = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rd.RESULTS.mkdir(exist_ok=True)
    done = pd.read_csv(OUT, index_col="draw") if OUT.exists() else pd.DataFrame()
    todo = [b for b in range(n_draws) if b not in done.index]
    with ProcessPoolExecutor(os.cpu_count(), initializer=setup) as pool:
        for job in as_completed([pool.submit(one_draw, b) for b in todo]):
            b, row = job.result()
            done = pd.concat([done, row.to_frame(b).T])
            done.sort_index().rename_axis("draw").round(5).to_csv(OUT)
            print(f"{len(done)}/{n_draws}", flush=True)

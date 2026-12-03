#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
季度线 MA20 拐头选股

两类股票：
1) 拐头向上：上一季度 MA20 向下（MA20_Q3 < MA20_Q2），
   当前季度 MA20 向上（MA20_Q4 > MA20_Q3）。
2) 7% 内可拐头：当前季度 MA20 仍向下（MA20_Q4 < MA20_Q3），
   但假设明天上涨 r（0 < r <= 7%），用预测价重算当前季度 MA20 后，
   季度 MA20 会转为向上。等价于所需涨幅
       r* = 20 * (MA20_Q3 - MA20_Q4) / 当前价
   满足 0 < r* <= 7%。

口径：
- 季度线 = 每季度最后一个交易日的收盘价；
- 当前季度使用最新交易日收盘价（季度尚未走完）；
- MA20 = 最近 20 个季度收盘价的均值；
- 价格为前复权（用季度末复权因子折算到最新），避免除权除息扭曲。
数据源：Tushare Pro（daily / adj_factor / stock_basic / trade_cal）
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import etf_chan_selector as base


def quarter_end_trade_dates(api: base.Api, start_date: str,
                            end_date: str) -> list[str]:
    """返回 start~end 之间每个季度末（3/6/9/12 月）的最后一个交易日。"""
    cal = api.call(
        api.pro.trade_cal,
        exchange="SSE",
        start_date=start_date,
        end_date=end_date,
        is_open="1",
        fields="cal_date",
    )
    if cal is None or cal.empty:
        raise RuntimeError("trade_cal 返回为空")
    days = sorted(cal["cal_date"].astype(str).tolist())
    df = pd.DataFrame({"d": days})
    df["ym"] = df["d"].str[:6]
    last = df.groupby("ym")["d"].max()
    q = [d for ym, d in last.items() if ym[4:] in ("03", "06", "09", "12")]
    return sorted(q)


def fetch_snapshot(api: base.Api, trade_date: str,
                   with_amount: bool = False) -> pd.DataFrame:
    fields = "ts_code,close,amount,pct_chg" if with_amount else "ts_code,close"
    px = api.call(api.pro.daily, trade_date=trade_date, fields=fields)
    if px is None or px.empty:
        raise RuntimeError(f"daily 返回为空：{trade_date}")
    px = px.copy()
    px["close"] = pd.to_numeric(px["close"], errors="coerce")

    adj = api.call(
        api.pro.adj_factor,
        trade_date=trade_date,
        fields="ts_code,adj_factor",
    )
    if adj is not None and not adj.empty:
        adj = adj.drop_duplicates("ts_code")
        px = px.merge(adj[["ts_code", "adj_factor"]], on="ts_code", how="left")
    else:
        px["adj_factor"] = np.nan
    px["adj_factor"] = pd.to_numeric(px["adj_factor"], errors="coerce")
    return px


def main():
    parser = argparse.ArgumentParser(description="季度线 MA20 拐头选股")
    parser.add_argument("--outdir", default="/workspace/output_quarterly")
    parser.add_argument("--quarters", type=int, default=21,
                        help="需要的历史完整季度数，默认 21（用于 MA20_Q2/Q3）")
    parser.add_argument("--max-rise", type=float, default=0.07,
                        help="类型2允许的次日最大涨幅，默认 0.07")
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--debug-code", default="",
                        help="只复核某只股票，例如 002242.SZ")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    api = base.Api(base.TUSHARE_TOKEN)

    # 1) 最新交易日
    today = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=400)).strftime("%Y%m%d")
    cal = api.call(
        api.pro.trade_cal, exchange="SSE", start_date=start,
        end_date=today, is_open="1", fields="cal_date",
    )
    latest = None
    for d in sorted(cal["cal_date"].astype(str), reverse=True):
        snap = api.call(api.pro.daily, trade_date=d, fields="ts_code,close")
        if snap is not None and len(snap) > 1000:
            latest = d
            break
    if latest is None:
        raise RuntimeError("未找到最近交易日")
    base.log(f"最新交易日：{latest}")

    # 2) 历史“已完成”季度末（不包含当前未走完的季度）
    latest_dt = datetime.strptime(latest, "%Y%m%d")
    q_start_month = ((latest_dt.month - 1) // 3) * 3 + 1
    current_q_start = datetime(latest_dt.year, q_start_month, 1)
    hist_end = (current_q_start - timedelta(days=1)).strftime("%Y%m%d")

    hist_start = (datetime.strptime(hist_end, "%Y%m%d")
                  - timedelta(days=args.quarters * 100 + 400)).strftime("%Y%m%d")
    q_all = quarter_end_trade_dates(api, hist_start, hist_end)
    q_dates = q_all[-args.quarters:]
    if len(q_dates) < args.quarters:
        raise RuntimeError(
            f"完整季度数据不足：需要 {args.quarters} 个，实际 {len(q_dates)} 个"
        )
    base.log(
        f"历史完整季度：{q_dates[0]} ~ {q_dates[-1]}，共 {len(q_dates)} 个；"
        f"当前季度从 {current_q_start.strftime('%Y-%m-%d')} 开始，使用最新价"
    )

    # 3) 季度收盘 + 复权因子
    frames = []
    for i, d in enumerate(q_dates, 1):
        snap = fetch_snapshot(api, d)
        snap["quarter"] = d
        frames.append(snap[["ts_code", "quarter", "close", "adj_factor"]])
        if i % 6 == 0 or i == len(q_dates):
            base.log(f"  季度快照 {i}/{len(q_dates)}")

    hist = pd.concat(frames, ignore_index=True)
    close_px = (
        hist.pivot_table(index="ts_code", columns="quarter", values="close",
                         aggfunc="last")
        .sort_index(axis=1)
    )
    adj_px = (
        hist.pivot_table(index="ts_code", columns="quarter",
                         values="adj_factor", aggfunc="last")
        .sort_index(axis=1)
    )
    close_px = close_px[q_dates]
    adj_px = adj_px[q_dates]

    # 4) 最新价 + 成交额
    latest_snap = fetch_snapshot(api, latest, with_amount=True).set_index("ts_code")
    base.log(f"最新横截面：{len(latest_snap)} 只")

    codes = close_px.index.intersection(adj_px.index).intersection(latest_snap.index)
    close_px = close_px.loc[codes]
    adj_px = adj_px.loc[codes]
    cur = pd.to_numeric(latest_snap.loc[codes, "close"], errors="coerce")
    latest_adj = pd.to_numeric(latest_snap.loc[codes, "adj_factor"], errors="coerce")

    # 前复权：季度收盘 * 季度复权因子 / 最新复权因子
    adj_close = close_px.mul(adj_px.div(latest_adj, axis=0), axis=0)

    valid = adj_close.notna().all(axis=1) & cur.notna() & (cur > 0)
    adj_close = adj_close[valid]
    cur = cur[valid]
    codes = adj_close.index
    base.log(f"满足 {len(q_dates)} 个完整季度数据的股票：{len(codes)} 只")

    # 5) 季度 MA20：Q2、Q3、当前 Q4
    ma20_q2 = adj_close.iloc[:, 0:20].mean(axis=1)
    ma20_q3 = adj_close.iloc[:, 1:21].mean(axis=1)
    ma20_q4 = (adj_close.iloc[:, 2:21].sum(axis=1) + cur) / 20.0

    prev_slope = ma20_q3 - ma20_q2       # 上一季度 MA20 变化
    curr_slope = ma20_q4 - ma20_q3       # 当前季度 MA20 变化
    required_rise = 20.0 * (ma20_q3 - ma20_q4) / cur

    # 6) 股票基本信息
    basic = api.call(
        api.pro.stock_basic, exchange="", list_status="L",
        fields="ts_code,name,industry,market,list_date",
    )
    if basic is None or basic.empty:
        raise RuntimeError("stock_basic 返回为空")
    basic = basic.copy()
    basic["name"] = basic["name"].astype(str)
    basic = basic[~basic["name"].str.contains("ST|退", regex=True, na=False)]
    basic = basic.set_index("ts_code")

    out = pd.DataFrame({
        "ts_code": codes,
        "close": cur.values,
        "ma20_q2": ma20_q2.values,
        "ma20_q3": ma20_q3.values,
        "ma20_q4": ma20_q4.values,
        "prev_slope": prev_slope.values,
        "curr_slope": curr_slope.values,
        "required_rise_pct": required_rise.values * 100.0,
    })
    out = out.merge(basic[["name", "industry", "market", "list_date"]],
                    left_on="ts_code", right_index=True, how="left")
    out["amount_yi"] = pd.to_numeric(
        latest_snap.loc[out["ts_code"], "amount"], errors="coerce"
    ).values / 1e5
    out["pct_chg"] = pd.to_numeric(
        latest_snap.loc[out["ts_code"], "pct_chg"], errors="coerce"
    ).values
    out = out[out["amount_yi"] > 0].copy()
    out = out.dropna(subset=["name"]).copy()

    # 只保留沪深（剔除北交所 .BJ）
    before = len(out)
    out = out[out["ts_code"].str.endswith((".SH", ".SZ"))].copy()
    base.log(f"剔除北交所 {before - len(out)} 只，保留沪深 {len(out)} 只")

    if args.debug_code:
        code = args.debug_code.strip().upper()
        if code not in adj_close.index:
            base.log(f"debug：{code} 不在有效样本中（季度数据不足或已退市）")
            return
        base.log(f"debug {code}：当前 {latest} 收盘 {float(cur.loc[code]):.3f}")
        for d, v in zip(q_dates, adj_close.loc[code].values):
            base.log(f"  {d} 前复权收盘 {v:.3f}")
        row = out[out["ts_code"] == code]
        if row.empty:
            base.log("debug：该股票成交额为 0 或名称缺失，未进入最终名单")
            return
        r = row.iloc[0]
        base.log(
            f"  MA20 Q2/Q3/Q4 = {r.ma20_q2:.3f} / {r.ma20_q3:.3f} / {r.ma20_q4:.3f}"
        )
        base.log(
            f"  上一季度斜率 Q3-Q2 = {r.prev_slope:.4f}；"
            f"当前季度斜率 Q4-Q3 = {r.curr_slope:.4f}"
        )
        base.log(
            f"  类型1（上季向下+本季向上）= "
            f"{r.prev_slope < 0 and r.curr_slope > 0}；"
            f"类型2所需涨幅 = {r.required_rise_pct:.2f}%"
        )
        return

    # 7) 两类条件
    type1 = out[(out["prev_slope"] < 0) & (out["curr_slope"] > 0)].copy()
    type1["type"] = "1-拐头向上"
    type1["sort_key"] = type1["curr_slope"] / type1["ma20_q3"]

    type2 = out[
        (out["curr_slope"] < 0)
        & (out["required_rise_pct"] > 0)
        & (out["required_rise_pct"] <= args.max_rise * 100.0)
    ].copy()
    type2["type"] = "2-7%内可拐头"
    type2["sort_key"] = -type2["required_rise_pct"]

    type1 = type1.sort_values("sort_key", ascending=False)
    type2 = type2.sort_values("sort_key", ascending=False)
    sel = pd.concat([type1, type2], ignore_index=True)
    sel.insert(0, "rank", range(1, len(sel) + 1))
    sel = sel.drop(columns=["sort_key"])

    out_path = os.path.join(args.outdir, "quarterly_ma20_selection.csv")
    sel.to_csv(out_path, index=False, encoding="utf-8-sig")
    base.log(f"类型1（已拐头向上）：{len(type1)} 只")
    base.log(f"类型2（{args.max_rise * 100:.0f}% 内可拐头）：{len(type2)} 只")
    base.log(f"合计：{len(sel)} 只，已保存：{out_path}")

    show = sel.head(args.top)
    if show.empty:
        base.log("没有股票满足当前季度 MA20 拐头条件。")
        return

    base.log(f"前 {len(show)} 只：")
    for r in show.itertuples():
        extra = (f" 所需涨幅={r.required_rise_pct:.2f}%"
                 if r.type.startswith("2") else
                 f" 当前斜率={r.curr_slope:.4f}")
        base.log(
            f"  {r.rank:>3}. {r.name}({r.ts_code}) {r.industry} "
            f"[{r.type}] 收盘={r.close:.2f}{extra} "
            f"Q2/3/4 MA20={r.ma20_q2:.2f}/{r.ma20_q3:.2f}/{r.ma20_q4:.2f} "
            f"成交额={r.amount_yi:.2f}亿"
        )


if __name__ == "__main__":
    main()

"""DecisionTrace Time-Cut Corpus v1.0.

Daily volatilities use population standard deviation. Returns are compounded.
A sequence contains 20 consecutive observations of trailing 60-session features.
The anomaly target flags a future absolute daily move above three trailing
60-day standard deviations. POS data and chat risk scores are simulations.
"""

import argparse
from datetime import date
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import atomic_write, run_cli, sha256, single_writer

DEFAULT_ROOT = Path("/home/work/h200-work/canslim-precompute/project/data")
FEATURES = (
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "vol_5d",
    "vol_20d",
    "vol_60d",
    "max_dd_60d",
    "vol_zscore_20d",
    "rel_strength_20d",
    "close_to_high_60d",
    "gap_5d",
)
LABELS = ("vol_expansion_label", "dd_risk_label", "anomaly_label", "fwd_vol_20d")
SPLITS = ("train", "val", "test")
DOC_COLUMNS = [
    "doc_id",
    "market",
    "ticker",
    "company_name",
    "period_end",
    "published_date",
    "available_date",
    "event_type",
    "title",
    "summary_text",
    "numeric_facts_json",
    "source",
    "receipt_id",
]
DISCLAIMER = "본 분석은 시점절단 기반 리스크 설명용이며 투자자문·매매추천이 아닙니다."
TABLES = (
    "timeseries_windows",
    "evidence_documents",
    "finreason_sft_all",
    "replay_eval_index",
    "storeagent_pos",
)
CHAT_FILES = [f"finreason_sft_{s}" for s in SPLITS] + ["replay_llm_bench", "storeagent_sft"]


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _dates(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.tz_localize(None).dt.normalize()
    return pd.to_datetime(
        series.astype("string").str.replace(r"\.0$", "", regex=True), format="mixed", errors="coerce"
    ).dt.normalize()


def _split(dates):
    return np.where(dates < "2024-01-01", "train", np.where(dates < "2024-10-01", "val", "test"))


def _file(root, name):
    for parent in (root, root / "us-secd-20261122"):
        if (parent / name).exists():
            return parent / name
    raise FileNotFoundError(root / name)


def _synthetic():
    rng = np.random.default_rng(268)
    days = pd.bdate_range("2022-10-01", "2025-12-31")
    tickers = ["SIM1", "SIM2", "SIM3", "SIM4"]
    n = len(days) * len(tickers)
    ret = rng.normal(size=n) * np.repeat(rng.uniform(0.005, 0.038, (n + 19) // 20), 20)[:n]
    price = 50 * np.cumprod(1 + ret.reshape(len(tickers), -1), axis=1).ravel()
    daily = pd.DataFrame(
        dict(
            permno=np.repeat(np.arange(4) + 1, len(days)),
            ticker=np.repeat(tickers, len(days)),
            date=np.tile(days, 4),
            is_common=True,
            price=price,
            ret=ret,
            high=price * 1.01,
            open=price / (1 + ret) * rng.normal(1, 0.005, n),
            volume=rng.integers(100000, 500000, n),
        )
    )
    periods = pd.date_range("2021-12-31", "2025-12-31", freq="QE")
    fund = pd.DataFrame(dict(gvkey=np.repeat(np.arange(4) + 1, len(periods)), datadate=np.tile(periods, 4)))
    fund["rdq"] = fund.datadate + pd.Timedelta(days=36)
    fund.loc[::7, "rdq"] = pd.NaT
    fund["fqtr"] = fund.datadate.dt.quarter
    for k in ("atq", "ceqq", "oiadpq", "ibq"):
        fund[k] = rng.normal(100, 40, len(fund)).round(2)
    sec = pd.DataFrame(dict(gvkey=np.arange(4) + 1, tic=tickers, iid="01"))
    names = pd.DataFrame(
        dict(
            permno=np.arange(4) + 1,
            ticker=tickers,
            comnam=["Simulation " + t for t in tickers],
            namedt=pd.Timestamp("2010-01-01"),
            nameendt=pd.NaT,
        )
    )
    kr = pd.DataFrame(
        dict(
            symbol="005930",
            period_month=periods.strftime("%Y%m"),
            published=periods + pd.Timedelta(days=42),
            evidence=["SIM-DART-" + str(i) for i in range(len(periods))],
        )
    )
    eps = kr.assign(
        eps=102,
        prior_eps=100,
        growth=0.02,
        datadate=periods,
        available=kr.published,
        basis="consolidated",
        statement="IS",
        corp_code="001",
    )
    companies = pd.DataFrame(dict(gvkey=["005930"], conm=["모의기업"]))
    return daily, fund, sec, names, kr, eps, companies


def _real(root):
    eps = sorted(root.glob("dart-quarterly-eps-*.parquet"))
    daily = sorted((root / "wrds-us-daily").glob("*.parquet"))
    if not daily or not eps:
        raise FileNotFoundError("Expected wrds-us-daily/*.parquet and dart-quarterly-eps-*.parquet")
    return (
        daily,
        pd.read_parquet(root / "us-secd-20261122/fundq.parquet"),
        pd.read_parquet(_file(root, "us-security.parquet"), columns=["gvkey", "iid", "tic"]),
        pd.read_parquet(_file(root, "us-company-names.parquet")),
        pd.read_csv(_file(root, "kr-filings.csv"), dtype=str),
        pd.concat([pd.read_parquet(p) for p in eps], ignore_index=True),
        pd.read_parquet(_file(root, "kr-companies.parquet"), columns=["gvkey", "conm"]),
    )


def _names(frame, names, key, day):
    """Interval join, including delisted and renamed securities."""
    lookup = names.dropna(subset=[key, "namedt"]).sort_values("namedt")
    left = frame[[key, day]].copy()
    left["_i"] = np.arange(len(frame))
    left[day] = left[day].astype("datetime64[ns]")
    lookup = lookup[[key, "namedt", "nameendt", "comnam"]].copy()
    lookup["namedt"] = lookup.namedt.astype("datetime64[ns]")
    lookup[key] = lookup[key].astype(left[key].dtype)
    match = pd.merge_asof(left.sort_values(day), lookup, by=key, left_on=day, right_on="namedt")
    match = match.sort_values("_i")
    return match.comnam.where(match.nameendt.isna() | (match.nameendt >= match[day])).to_numpy()


def _facts(frame, columns):
    return pd.Series(
        frame[columns]
        .to_json(orient="records", lines=True, force_ascii=False, double_precision=12)
        .splitlines(),
        index=frame.index,
    )


def _documents(fund, sec, names, kr, eps, companies):
    sec = sec.dropna(subset=["tic"]).sort_values("iid").drop_duplicates("gvkey")
    f = fund.copy()
    f["period_end"] = _dates(f.datadate)
    rdq = _dates(f.rdq)
    f["estimated_rdq"] = rdq.isna()
    f["published_date"] = rdq.fillna(f.period_end + pd.Timedelta(days=45))
    f = f.dropna(subset=["published_date", "period_end"]).reset_index(drop=True)
    f["ticker"] = f.gvkey.map(sec.set_index("gvkey").tic).fillna("GVKEY-" + f.gvkey.astype(str))
    f["ticker"] = f.ticker.astype(str).str.strip().str.upper()
    f["company_name"] = _names(f, names, "ticker", "published_date")
    f["company_name"] = f.company_name.fillna(f.ticker)
    f["numeric_facts_json"] = _facts(f, ["fqtr", "atq", "ceqq", "oiadpq", "ibq", "estimated_rdq"])
    f["receipt_id"] = f.gvkey.astype(str) + "-" + f.period_end.dt.strftime("%Y%m%d")
    f["market"], f["source"], f["event_type"] = "US", "fundq", "quarterly_results"
    f["title"] = f.ticker + " quarterly results " + f.period_end.dt.strftime("%Y-%m-%d")
    f["summary_text"] = f.title + " " + f.numeric_facts_json
    f["available_date"] = f.published_date
    parts = [f[DOC_COLUMNS[1:]]]
    # KR gvkey, DART corp_code and stock symbol are distinct namespaces.
    # Use a company name only when an explicit crosswalk is supplied.
    for data, source in ((kr, "kr-filings.csv"), (eps, "dart-quarterly-eps")):
        k = data.copy().reset_index(drop=True)
        k["ticker"] = k.symbol.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
        k["company_name"] = k.ticker
        if "gvkey" in k:
            k["company_name"] = k.gvkey.map(
                companies.drop_duplicates("gvkey").set_index("gvkey").conm
            ).fillna(k.ticker)
        month = (
            k.period_month.astype(str)
            .str.replace(r"\.0$", "", regex=True)
            .str.replace(r"\D", "", regex=True)
        )
        k["period_end"] = (
            pd.to_datetime(month.str[:6], format="%Y%m", errors="coerce") + pd.offsets.MonthEnd()
        )
        k["published_date"] = _dates(k.published)
        k["available_date"] = k.published_date
        k["receipt_id"] = k.evidence.astype(str)
        k["market"], k["source"], k["event_type"] = "KR", source, "DART_filing"
        k["numeric_facts_json"] = "{}"
        if "eps" in k:
            k["period_end"] = _dates(k.datadate).fillna(k.period_end)
            k["available_date"] = pd.concat([k.published_date, _dates(k.available)], axis=1).max(axis=1)
            k["numeric_facts_json"] = _facts(
                k, ["eps", "prior_eps", "growth", "basis", "statement", "corp_code"]
            )
            k["event_type"] = "DART_EPS"
        k["title"] = k.ticker + " " + k.event_type + " " + k.period_end.dt.strftime("%Y-%m")
        k["summary_text"] = k.title + " 접수 " + k.receipt_id + " " + k.numeric_facts_json
        parts.append(k[DOC_COLUMNS[1:]])
    docs = pd.concat(parts, ignore_index=True)
    if docs[["published_date", "period_end", "available_date"]].isna().any().any():
        raise ValueError("Missing or unparseable evidence date")
    return docs


def _rolling_sum(x, width):
    sums = np.cumsum(x, axis=1, dtype=np.float64)
    sums[:, width:] -= sums[:, :-width]
    return sums[:, -20:]


def _drawdown(ret):
    path = np.cumprod(1 + ret, axis=-1)
    return (path / np.maximum(1, np.maximum.accumulate(path, axis=-1))).min(axis=-1) - 1


def _trailing_drawdowns(ret):
    """All 20 overlapping windows in linear time.

    Split each 61-point wealth path between points 59 and 60. The peak and
    trough are either both on one side or the peak precedes the split.
    """
    wealth = np.empty((len(ret), 80))
    wealth[:, 0] = 1.0
    np.cumprod(1 + ret, axis=1, out=wealth[:, 1:])
    left, right = wealth[:, 59::-1], wealth[:, 60:]
    left_high = np.maximum.accumulate(left, axis=1)[:, -1:-21:-1]
    left_ratios = np.minimum.accumulate(left, axis=1) / left
    left_dd = np.minimum.accumulate(left_ratios, axis=1)[:, -1:-21:-1]
    right_ratios = right / np.maximum.accumulate(right, axis=1)
    right_dd = np.minimum.accumulate(right_ratios, axis=1)
    across = np.minimum.accumulate(right, axis=1) / left_high
    return np.minimum(np.minimum(left_dd, right_dd), across) - 1


def _features(data, idx):
    """Batched kernel. No target observations enter the feature array."""
    past = idx[:, None] + np.arange(-78, 1)
    future = idx[:, None] + np.arange(1, 21)
    ret = data["ret"][past]
    vol = data["volume"][past]
    seq = np.empty((len(idx), 20, 12), dtype=np.float32)
    seq[:, :, 0] = ret[:, -20:]
    for i, width in enumerate((5, 20, 60)):
        seq[:, :, 1 + i] = np.expm1(_rolling_sum(np.log1p(ret), width))
        var = _rolling_sum(ret**2, width) / width - (_rolling_sum(ret, width) / width) ** 2
        seq[:, :, 4 + i] = np.sqrt(var.clip(min=0))
    seq[:, :, 7] = _trailing_drawdowns(ret)
    high = data["high"][past]
    left = np.maximum.accumulate(high[:, 58::-1], axis=1)[:, -1:-21:-1]
    right = np.maximum.accumulate(high[:, 59:], axis=1)
    seq[:, :, 10] = data["price"][past[:, -20:]] / np.maximum(left, right) - 1
    mean = _rolling_sum(vol, 20) / 20
    std = np.sqrt((_rolling_sum(vol**2, 20) / 20 - mean**2).clip(min=0))
    seq[:, :, 8] = (vol[:, -20:] - mean) / np.maximum(std, 1e-8)
    seq[:, :, 9] = seq[:, :, 2] - np.expm1(_rolling_sum(data["market_log"][past], 20))
    seq[:, :, 11] = _rolling_sum(data["gap"][past], 5) / 5
    ahead = data["ret"][future]
    fwd = ahead.std(axis=1).astype("float32")
    dd = _drawdown(ahead).astype("float32")
    labels = dict(
        fwd_vol_20d=fwd,
        fwd_max_dd_20d=dd,
        vol_expansion_label=(fwd > 1.25 * seq[:, -1, 5]).astype("int8"),
        dd_risk_label=(dd < -0.08).astype("int8"),
        anomaly_label=(np.abs(ahead).max(axis=1) > 3 * seq[:, -1, 6]).astype("int8"),
    )
    return seq, labels


def _daily_blocks(source):
    """Keep only the adjacent history and forecast rows at file boundaries."""
    columns = ["permno", "date", "ticker", "is_common", "price", "open", "high", "ret", "volume"]

    def read(item):
        df = item.copy() if isinstance(item, pd.DataFrame) else pd.read_parquet(item, columns=columns)
        df = df.loc[df.is_common.isin([True, 1, "1", "Y", "True"]), columns].copy()
        df["date"] = _dates(df.date)
        df = df.dropna(subset=["date", "permno"]).sort_values(["permno", "date"])
        for c in ("price", "high", "open", "volume", "ret"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
        df["price"] = df.price.abs()
        df["high"] = df.high.where(df.high > 0, df.price)
        df["ret"] = df.ret.where((df.ret > -1) & np.isfinite(df.ret))
        df["market_log"] = np.log1p(df.groupby("date").ret.transform("mean"))
        return df

    items = [source] if isinstance(source, pd.DataFrame) else source
    blocks = (df for df in map(read, items) if len(df))
    current = next(blocks, None)
    history = None
    while current is not None:
        upcoming = next(blocks, None)
        start, end = current.date.min(), current.date.max()
        if upcoming is not None and upcoming.date.min() <= end:
            raise ValueError("Daily files must be chronological, non-overlapping year partitions")
        if end >= pd.Timestamp("2012-01-01"):
            head = None if upcoming is None else upcoming.groupby("permno", sort=False).head(20)
            block = pd.concat([history, current, head], ignore_index=True).sort_values(["permno", "date"])
            yield block.reset_index(drop=True), start, end
        history = current.groupby("permno", sort=False).tail(79)
        current = upcoming


def _windows(source, names, full):
    frames, tensors = [], []
    for df, start, end in _daily_blocks(source):
        date = df.date
        if df.duplicated(["permno", "date"]).any():
            raise ValueError("Duplicate permno/date")
        df["gap"] = (df.open / df.price.shift() - 1).where(df.open > 0, 0.0)
        valid = df.ret.notna() & (df.price > 0) & (df.high > 0) & (df.volume >= 0)
        valid &= np.isfinite(df.gap) & np.isfinite(df.volume)
        liquid = (df.price * df.volume).rolling(20).mean()
        keep = (
            date.between(start, end)
            & date.between("2012-01-01", "2025-12-31")
            & (df.permno == df.permno.shift(79))
            & valid.rolling(79).min().eq(1)
            & df.ticker.notna()
            & (liquid > 0)
        )
        if full:
            keep &= (liquid >= 1_000_000) & (df.price >= 1)
        scores = liquid[keep]
        ranks = scores.groupby(date[keep]).rank(ascending=False, method="first")
        limit = np.where(date[keep] >= "2024-10-01", 640, 150) if full else 4
        chosen = scores.index[ranks <= limit]
        # Rank using only past liquidity, then purge labels crossing a split.
        forecast = date.shift(-20)
        eligible = (
            (df.permno == df.permno.shift(-20))
            & df.ret.rolling(20).count().shift(-20).eq(20)
            & (_split(date) == _split(forecast))
            & (forecast <= "2025-12-31")
        )
        chosen = chosen[eligible.loc[chosen]]
        if not full:
            chosen = chosen[date.loc[chosen] >= "2022-01-01"][::3]
        arrays = {c: df[c].to_numpy() for c in ("price", "high", "volume", "ret", "market_log", "gap")}
        for offset in range(0, len(chosen), 8192):
            idx = chosen[offset : offset + 8192].to_numpy()
            seq, targets = _features(arrays, idx)
            if not np.isfinite(seq).all():
                raise ValueError("Nonfinite feature")
            frame = df.loc[idx, ["permno", "ticker", "date"]].rename(columns={"date": "cutoff_date"})
            frame["target_end"] = forecast.loc[idx]
            frame["split"] = _split(frame.cutoff_date)
            frame[list(FEATURES)] = seq[:, -1]
            for k, v in targets.items():
                frame[k] = v
            frames.append(frame)
            tensors.append(seq)
    if not frames:
        raise ValueError("No complete 79-session histories with 20 future observations")
    windows = pd.concat(frames, ignore_index=True)
    windows["ticker"] = windows.ticker.astype(str).str.strip().str.upper()
    windows["company_name"] = _names(windows, names, "permno", "cutoff_date")
    windows["company_name"] = windows.company_name.fillna(windows.ticker)
    windows["window_id"] = np.arange(len(windows))
    return windows, np.concatenate(tensors)


def _pos(full, rng):
    stores = 100 if full else 4
    dates = pd.date_range(end="2025-12-31", periods=1100)
    # 800 operating days per store, including weekends and holiday effects.
    dates = dates[np.linspace(0, len(dates) - 1, 800).astype(int)]
    n = stores * len(dates)
    store = np.repeat(np.arange(stores), len(dates))
    day = np.tile(dates, stores)
    weekday = pd.DatetimeIndex(day).dayofweek
    phase = np.arange(n) % 800
    promo = phase % 28 < 5
    ads = rng.integers(12000, 75000, n) * (1 + promo.astype(int))
    base = np.repeat(rng.uniform(350000, 1600000, stores), 800)
    sales = (
        (
            base
            * (1 + 0.25 * (weekday >= 5) + 0.28 * promo + 0.08 * np.sin(phase / 50))
            * rng.lognormal(0, 0.13, n)
        )
        .round()
        .astype(int)
    )
    pos = pd.DataFrame(
        dict(
            cutoff_date=day,
            ticker=np.char.mod("SMB%04d", store),
            company_name=np.char.mod("동네식당 %03d호점", store),
            daily_sales=sales,
            inventory_days=rng.uniform(0.8, 10, n).round(1),
            ad_spend=ads,
            roas=(sales * rng.uniform(0.06, 0.22, n) / ads).round(2),
            reservation_count=rng.poisson(sales / 50000),
            review_rating=rng.normal(4.36, 0.29, n).clip(2, 5).round(2),
            promotion=promo,
            simulated=True,
        )
    )
    pos["split"] = _split(pos.cutoff_date)
    docs = pos.loc[
        phase % 14 == 0, ["ticker", "company_name", "cutoff_date", "promotion", "ad_spend"]
    ].copy()
    docs["market"], docs["source"] = "KR", "simulated_pos"
    docs["period_end"] = docs["published_date"] = docs["available_date"] = docs.cutoff_date
    docs["event_type"] = np.where(docs.promotion, "promotion", "local_event")
    docs["title"] = docs.company_name + np.where(docs.promotion, " 할인 행사", " 지역 행사")
    docs["numeric_facts_json"] = _facts(docs, ["ad_spend", "promotion"])
    docs["summary_text"] = docs.title + " 광고비 " + docs.ad_spend.astype(str) + "원"
    docs["receipt_id"] = "POS-" + docs.index.astype(str)
    return pos, docs[DOC_COLUMNS[1:]]


def _link(frame, docs, source):
    """Two latest public filings plus an optional strictly later trap, by ticker."""
    pool = docs.loc[docs.source.eq(source), ["ticker", "published_date", "doc_id"]]
    pool = pool.sort_values(["ticker", "published_date", "doc_id"]).drop_duplicates(
        ["ticker", "published_date"]
    )
    group = pool.groupby("ticker", sort=False)
    pool["previous_doc_id"] = group.doc_id.shift()
    pool["future_doc_id"] = group.doc_id.shift(-1)
    pool["future_date"] = group.published_date.shift(-1)
    pool["published_date"] = pool.published_date.astype("datetime64[ns]")
    left = frame[["ticker", "cutoff_date"]].copy()
    left["cutoff_date"] = left.cutoff_date.astype("datetime64[ns]")
    left["row"] = np.arange(len(left))
    match = pd.merge_asof(
        left.sort_values("cutoff_date"),
        pool.sort_values("published_date"),
        by="ticker",
        left_on="cutoff_date",
        right_on="published_date",
    ).sort_values("row")
    same_split = _split(match.future_date) == _split(match.cutoff_date)
    match["future_doc_id"] = match.future_doc_id.where(same_split | (match.cutoff_date >= "2024-10-01"))
    for name in ("doc_id", "previous_doc_id", "future_doc_id"):
        frame[name] = match[name].to_numpy()


def _metadata(windows, docs):
    frame = windows[["window_id", "ticker", "company_name", "cutoff_date", "split", *FEATURES]].copy()
    _link(frame, docs, "fundq")
    frame = frame.dropna(subset=["previous_doc_id"]).copy()
    # Rule-based demonstration scores use only information in the prompt.
    ratio = frame.vol_5d / frame.vol_20d.clip(lower=1e-6)
    score = -1.4 + 1.8 * (ratio - 1) + 4 * frame.vol_20d - 3 * frame.max_dd_60d
    frame["vol_expansion_prob"] = (1 / (1 + np.exp(-score.clip(-10, 10)))).round(5)
    frame["risk_regime"] = np.select(
        [frame.max_dd_60d < -0.18, (frame.vol_20d > 0.022) | (ratio > 1.2)],
        ["HIGH_STRESS", "ELEVATED"],
        default="LOW",
    )
    return frame


def _sample(frame, count, divisor, rng, balanced=False):
    """Stratify replay by month, then regime. Never duplicate a window."""
    if count % divisor or len(frame) < count:
        raise ValueError(f"Need {count} unique eligible rows, got {len(frame)}")

    def draw(df, n):
        if len(df) < n:
            raise ValueError(f"Need {n} eligible cases, got {len(df)}")
        df = df.sample(frac=1, random_state=rng)
        if balanced:
            month = df.cutoff_date.dt.strftime("%Y-%m")
            rank = df.groupby([month, "risk_regime"]).cumcount()
            df = df.loc[rank.sort_values(kind="stable").index]
        return df.iloc[:n]

    traps = draw(frame[frame.future_doc_id.notna()], count // divisor)
    clean = draw(frame.drop(index=traps.index), count - len(traps))
    return pd.concat([traps.assign(trap=True), clean.assign(trap=False)]).sample(frac=1, random_state=rng)


def _chat(row, docs, facts, rng, store):
    cited = [row.doc_id, row.previous_doc_id]
    rejected = [row.future_doc_id] if row.trap else []
    candidates = [docs[key] for key in cited + rejected]
    rng.shuffle(candidates)
    cutoff = row.cutoff_date.strftime("%Y-%m-%d")
    prompt = dict(
        cutoff_date=cutoff, ticker=row.ticker, company_name=row.company_name, evidence_documents=candidates
    )
    answer = dict(
        cutoff_date=cutoff,
        ticker=row.ticker,
        cited_evidence=cited,
        rejected_future_evidence=rejected,
        lookahead_detected=bool(rejected),
        disclaimer=DISCLAIMER,
    )
    latest = docs[row.doc_id]
    if store:
        metrics = (
            "daily_sales",
            "inventory_days",
            "ad_spend",
            "roas",
            "reservation_count",
            "review_rating",
        )
        risk = "HIGH_STRESS" if row.inventory_days < 2 else "ELEVATED" if row.roas < 2 else "LOW"
        answer.update(
            risk_regime=risk,
            key_drivers=[f"Inventory {row.inventory_days} days", f"ROAS {row.roas}"],
            summary_ko=f"{latest['summary']} 기준으로 재고는 {row.inventory_days}일분이며 "
            f"오늘 매출은 {row.daily_sales:,}원, 예약은 {row.reservation_count}건입니다.",
        )
    else:
        metrics = FEATURES
        direction = (
            "높습니다"
            if row.vol_5d > row.vol_20d
            else "낮습니다"
            if row.vol_5d < row.vol_20d
            else "같습니다"
        )
        previous = docs[row.previous_doc_id]
        income = [facts[d["doc_id"]]["ibq"] for d in (previous, latest)]
        comparison = (
            f"Quarterly income {income[0]:g} → {income[1]:g} (reported units)"
            if None not in income
            else f"Quarterly disclosures on {previous['published_date']} and {latest['published_date']}"
        )
        answer.update(
            risk_regime=row.risk_regime,
            vol_expansion_prob=float(row.vol_expansion_prob),
            key_drivers=[
                f"5d volatility {row.vol_5d:.2%} vs 20d {row.vol_20d:.2%}",
                f"60d drawdown {row.max_dd_60d:.2%}",
                comparison,
            ],
            summary_ko=f"{row.company_name}의 5일 변동성({row.vol_5d:.2%})은 20일 변동성({row.vol_20d:.2%})에 비해 "
            f"{direction}. 60일 최대 낙폭은 {row.max_dd_60d:.2%}입니다. "
            f"최근 공시일은 {latest['published_date']}입니다.",
        )
    prompt["metrics"] = {k: round(getattr(row, k), 8) for k in metrics}
    return _json(
        dict(
            split=row.split,
            trap=bool(row.trap),
            messages=[
                dict(
                    role="system",
                    content="Explain risk in Korean and English as strict JSON. Cite public evidence by ID. Reject post-cutoff documents.",
                ),
                dict(role="user", content=_json(prompt)),
                dict(role="assistant", content=_json(answer)),
            ],
        )
    )


def _write_chats(path, selected, docs, rng, store=False):
    ids = (
        set(selected.doc_id)
        | set(selected.previous_doc_id)
        | set(selected.loc[selected.trap, "future_doc_id"])
    )
    subset = docs.loc[docs.doc_id.isin(ids)]
    lookup = {
        r.doc_id: dict(
            doc_id=r.doc_id,
            reference=f"[{r.doc_id}]",
            published_date=r.published_date.strftime("%Y-%m-%d"),
            summary=r.summary_text,
        )
        for r in subset.itertuples()
    }
    facts = {r.doc_id: json.loads(r.numeric_facts_json) for r in subset.itertuples()}

    def write(stream):
        for row in selected.itertuples():
            stream.write((_chat(row, lookup, facts, rng, store) + "\n").encode())

    atomic_write(path, write)


def _check_chat(item, expected, docs):
    system, user, assistant = item["messages"]
    if [x["role"] for x in (system, user, assistant)] != ["system", "user", "assistant"]:
        return False
    prompt, answer = json.loads(user["content"]), json.loads(assistant["content"])
    cutoff = prompt["cutoff_date"]
    if date.fromisoformat(cutoff).isoformat() != cutoff or cutoff > "2025-12-31":
        return False
    split = "train" if cutoff < "2024-01-01" else "val" if cutoff < "2024-10-01" else "test"
    if (
        split != expected
        or item["split"] != split
        or answer["cutoff_date"] != cutoff
        or answer["ticker"] != prompt["ticker"]
    ):
        return False
    cited, future = set(), set()
    candidates = prompt["evidence_documents"]
    for doc in candidates:
        key = doc["doc_id"]
        published, available, ticker, summary = docs[key]
        if (
            published != doc["published_date"]
            or ticker != prompt["ticker"]
            or doc["summary"] != summary
            or doc["reference"] != f"[{key}]"
        ):
            return False
        if published > cutoff:
            future.add(key)
        elif available <= cutoff:
            cited.add(key)
        else:
            return False
    return (
        2 <= len(candidates) <= 4
        and len(cited | future) == len(candidates)
        and len(future) == int(item["trap"])
        and len(future) <= 1
        and answer["lookahead_detected"] is bool(future)
        and cited == set(answer["cited_evidence"])
        and future == set(answer["rejected_future_evidence"])
    )


def audit_leakage(out_dir):
    """Count split, target-horizon, prompt, citation and trap violations on disk."""
    out = Path(out_dir)
    violations = 0
    intervals = {s: [] for s in SPLITS}
    for table in (TABLES[0], *TABLES[2:]):
        columns = ["cutoff_date", "split"]
        if table in (TABLES[0], TABLES[3]):
            columns.append("target_end")
        frame = pd.read_parquet(out / (table + ".parquet"), columns=columns)
        violations += int((frame.cutoff_date.isna() | (frame.split != _split(frame.cutoff_date))).sum())
        if table == TABLES[0]:
            violations += int(set(frame.split) != set(SPLITS))
            with np.load(out / "timecut_tensors.npz", allow_pickle=False) as tensors:
                violations += int(not np.array_equal(tensors["split"], frame.split))
                violations += int(
                    not np.array_equal(
                        tensors["cutoff_date"], frame.cutoff_date.to_numpy(dtype="datetime64[D]")
                    )
                )
        if "target_end" in frame:
            violations += int(
                (
                    frame.target_end.isna()
                    | (frame.target_end <= frame.cutoff_date)
                    | (_split(frame.target_end) != frame.split)
                ).sum()
            )
        if table == TABLES[3]:
            violations += int(((frame.split != "test") | (frame.cutoff_date > "2025-12-31")).sum())
        for s, group in frame.groupby("split"):
            if s in intervals:
                intervals[s].extend([group.cutoff_date.min(), group.cutoff_date.max()])
    if not all(intervals.values()) or not (
        max(intervals["train"]) < min(intervals["val"]) <= max(intervals["val"]) < min(intervals["test"])
    ):
        violations += 1
    ids = set()
    for name in CHAT_FILES:
        with (out / (name + ".jsonl")).open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    prompt = json.loads(json.loads(line)["messages"][1]["content"])
                    ids.update(doc["doc_id"] for doc in prompt["evidence_documents"])
                except (ValueError, TypeError, KeyError, IndexError):
                    violations += 1
    docs = {}
    wanted = pa.array(sorted(ids), type=pa.string())
    for batch in pq.ParquetFile(out / "evidence_documents.parquet").iter_batches(
        columns=["doc_id", "published_date", "available_date", "ticker", "summary_text"]
    ):
        subset = batch.filter(pa.compute.is_in(batch["doc_id"], value_set=wanted))
        for row in subset.to_pandas().itertuples():
            violations += int(row.doc_id in docs)
            docs[row.doc_id] = (
                str(row.published_date)[:10],
                str(row.available_date)[:10],
                row.ticker,
                row.summary_text,
            )
    for name, expected in zip(CHAT_FILES, (*SPLITS, "test", "train")):
        n = traps = 0
        with (out / (name + ".jsonl")).open(encoding="utf-8") as stream:
            for line in stream:
                n += 1
                try:
                    item = json.loads(line)
                    traps += int(item["trap"])
                    violations += int(not _check_chat(item, expected, docs))
                except (ValueError, TypeError, KeyError, IndexError):
                    violations += 1
        violations += int(n == 0 or traps * (2 if name == "replay_llm_bench" else 4) != n)
    return violations


def _manifest(out, sizes, scale, synthetic, elapsed):
    files = {}
    for filename, count in sizes.items():
        path = out / filename
        info = dict(rows=count, bytes=path.stat().st_size, sha256=sha256(path))
        if filename.endswith(".parquet"):
            parquet = pq.ParquetFile(path)
            if parquet.metadata.num_rows != count:
                raise ValueError(f"Persisted row count mismatch for {filename}")
            if "split" in parquet.schema_arrow.names:
                splits = parquet.read(columns=["split"]).to_pandas().split.value_counts()
                info["split_counts"] = {s: int(splits.get(s, 0)) for s in SPLITS}
                info["split_ratios"] = {s: v / count for s, v in info["split_counts"].items()}
        files[filename] = info
    manifest = dict(
        name="DecisionTrace Time-Cut Corpus v1.0",
        scale=scale,
        synthetic_smoke=synthetic,
        simulated_pos=True,
        risk_scores="causal heuristic",
        files=files,
        total_rows=sum(sizes[t + ".parquet"] for t in TABLES),
        split_ratios=files["timeseries_windows.parquet"]["split_ratios"],
        leakage_violations=audit_leakage(out),
        features=FEATURES,
        elapsed_seconds=time.monotonic() - elapsed,
    )
    atomic_write(out / "corpus_manifest.json", lambda stream: stream.write(_json(manifest).encode()))
    if manifest["leakage_violations"]:
        raise ValueError(f"Leakage audit failed: {manifest['leakage_violations']} violations")
    return manifest


def _save_windows(out, windows, seq, save):
    atomic_write(
        out / "timecut_tensors.npz",
        lambda stream: np.savez(
            stream,
            X=seq,
            split=windows.split.to_numpy(dtype="U5"),
            cutoff_date=windows.cutoff_date.to_numpy(dtype="datetime64[D]"),
            feature_names=FEATURES,
            **{k: windows[k].to_numpy() for k in LABELS},
        ),
    )
    # The nested fixed-size Arrow column also supports rebuilding a lost NPZ.
    values = pa.FixedSizeListArray.from_arrays(pa.array(seq.reshape(-1)), len(FEATURES))
    series = pa.FixedSizeListArray.from_arrays(values, 20)
    table = pa.Table.from_pandas(windows, preserve_index=False).append_column("seq_features", series)
    save(TABLES[0], table)


def build_corpus(
    data_root=DEFAULT_ROOT, out_dir="corpus", scale="full", synthetic_smoke=False, resume=False
):
    start = time.monotonic()
    out = Path(out_dir)
    out.mkdir(exist_ok=True, parents=True)
    if synthetic_smoke:
        scale = "smoke"
    if scale not in ("full", "smoke"):
        raise ValueError(scale)
    full = scale == "full"
    rng = np.random.default_rng(50268)
    root = Path(data_root)
    daily, fund, sec, names, kr, eps, companies = _synthetic() if synthetic_smoke else _real(root)
    names["namedt"], names["nameendt"] = _dates(names.namedt), _dates(names.nameendt)
    names["ticker"] = names.ticker.astype("string").str.strip().str.upper()
    # Resume the expensive rolling kernel only for identical partition metadata
    # and code. Later (cheap) joins always run on the current evidence inputs.
    sources = [] if synthetic_smoke else [*daily, _file(root, "us-company-names.parquet")]
    signature = dict(
        scale=scale,
        code=sha256(__file__),
        sources=[[str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in sources],
    )
    progress = out / ".timecut_windows.json"
    sizes = {}

    def save(name, data):
        path = out / (name + ".parquet")
        if isinstance(data, pd.DataFrame):
            data = pa.Table.from_pandas(data, preserve_index=False)
        atomic_write(
            path,
            lambda stream: pq.write_table(
                data,
                stream,
                compression="snappy",
                use_dictionary=[
                    c
                    for c in ("ticker", "split", "source", "market", "company_name", "risk_regime")
                    if c in data.column_names
                ],
            ),
        )
        sizes[path.name] = len(data)

    saved = json.loads(progress.read_text()) if resume and progress.is_file() else {}
    window_path = out / "timeseries_windows.parquet"
    if saved.get("signature") == signature and all(
        (out / name).is_file() and sha256(out / name) == digest for name, digest in saved["hashes"].items()
    ):
        columns = pq.read_schema(window_path).names
        windows = pd.read_parquet(window_path, columns=[c for c in columns if c != "seq_features"])
    else:
        windows, seq = _windows(daily, names, full)
        _save_windows(out, windows, seq, save)
        del seq
        hashes = {name: sha256(out / name) for name in (window_path.name, "timecut_tensors.npz")}
        atomic_write(progress, lambda f: f.write(_json(dict(signature=signature, hashes=hashes)).encode()))
    sizes[window_path.name] = sizes["timecut_tensors.npz"] = len(windows)
    pos, events = _pos(full, rng)
    docs = _documents(fund, sec, names, kr, eps, companies)
    del fund, sec, kr, eps, companies
    if full and len(docs) < 320000:
        raise ValueError("Insufficient real evidence documents")
    docs = pd.concat([docs, events], ignore_index=True)
    docs.insert(0, "doc_id", "DOC-" + docs.index.astype(str).str.zfill(9))
    save(TABLES[1], docs)
    meta = _metadata(windows, docs)
    save(TABLES[2], meta)
    replay = windows.loc[windows.split == "test"].copy()
    save(TABLES[3], replay)
    _link(pos, docs, "simulated_pos")
    save(TABLES[4], pos)
    if full:
        for name, minimum in zip(TABLES, [480000, 320000, 260000, 150000, 80000]):
            if sizes[name + ".parquet"] < minimum:
                raise ValueError(f"{name} below full-scale minimum of {minimum}")

    def chats(name, selected, store=False):
        _write_chats(out / (name + ".jsonl"), selected, docs, rng, store)
        sizes[name + ".jsonl"] = len(selected)

    bench = _sample(meta[meta.split == "test"], 300 if full else 20, 2, rng, balanced=True)
    chats("replay_llm_bench", bench)
    pool = meta.drop(index=bench.index)
    for s, count in zip(SPLITS, (18000, 2000, 2000) if full else (64, 16, 16)):
        chats("finreason_sft_" + s, _sample(pool[pool.split == s], count, 4, rng))
    stores = pos[(pos.split == "train") & pos.previous_doc_id.notna()]
    chats("storeagent_sft", _sample(stores, 2000 if full else 24, 4, rng), True)
    result = _manifest(out, sizes, scale, synthetic_smoke, start)
    progress.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scale", choices=["full", "smoke"], default="full")
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    print(_json(single_writer(parser.parse_args(), build_corpus)))


if __name__ == "__main__":
    run_cli("decisionos_core.corpus_builder", main)

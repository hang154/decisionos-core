"""Shared daily TimeCut encoder and publication-time evidence gate.

Both domains use the same ordered, bounded channels. Scale constants are
fixed before the series starts. No statistic is fitted on the full window.
The LLM hook receives only accepted evidence and can rank validated findings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, timedelta
from math import isfinite, sin, tanh, prod
from random import Random
import re
from statistics import fmean, pstdev
from typing import Callable, Iterable, Mapping, Sequence


def day(value: str | date) -> str:
    if type(value) is date:
        return value.isoformat()
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("Expected YYYY-MM-DD")
    return value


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


@dataclass(frozen=True)
class TimeCutSeriesPoint:
    date: str
    features: tuple[float, ...]

    def __post_init__(self):
        day(self.date)
        if len(self.features) != 12 or not all(-1 <= x <= 1 for x in self.features):
            raise ValueError("Expected 12 normalized features")


@dataclass(frozen=True)
class EvidenceDoc:
    doc_id: str
    published_date: str
    title: str
    text: str
    source: str = "POS"
    ticker: str = ""
    available_date: str | None = None

    def __post_init__(self):
        day(self.published_date)
        if self.available_date is not None:
            day(self.available_date)
        if not re.fullmatch(r"[A-Za-z0-9._:-]{1,100}", self.doc_id):
            raise ValueError("Invalid evidence ID")


@dataclass(frozen=True)
class TimeCutAnalysisRequest:
    ticker: str
    cutoff_date: str
    query: str = ""
    inject_future_trap: bool = False

    def __post_init__(self):
        day(self.cutoff_date)


@dataclass(frozen=True)
class GroundedRiskReport:
    summary: str
    risks: list[dict]
    citations: list[str]
    actions: list[str]
    disclaimer: str
    engine: str = "deterministic"


def encode(observations, *, raw_output=None):
    """TimeCut v1 trailing features, with partial history during warm-up.

    Inputs are date, close, activity, high, opening gap and benchmark return.
    The public vector uses a fixed tanh transform. The native encoder gets
    pre-transform rows for its own train-only mean/std normalization.
    """
    points, changes, volumes, highs, gaps, market = [], [], [], [], [], []
    previous = None
    for stamp, close, volume, high, gap, benchmark in observations:
        if points and stamp <= points[-1].date:
            raise ValueError("Duplicate or unordered observation")
        if min(close, volume, high) < 0 or not all(map(isfinite, (close, volume, high, gap, benchmark))):
            raise ValueError("Invalid observation")
        changes.append(close / previous - 1 if previous else 0.0)
        previous = close
        volumes.append(volume)
        highs.append(high)
        gaps.append(gap)
        market.append(benchmark)
        path = peak = 1.0
        drawdown = 0.0
        for change in changes[-60:]:
            path *= 1 + change
            peak = max(peak, path)
            drawdown = min(drawdown, path / peak - 1)
        returns = [prod(1 + x for x in changes[-n:]) - 1 for n in (1, 5, 20, 60)]
        vol = [pstdev(changes[-n:]) for n in (5, 20, 60)]
        z = (volume - fmean(volumes[-20:])) / max(pstdev(volumes[-20:]), 1e-8)
        relative = returns[2] - (prod(1 + x for x in market[-20:]) - 1)
        raw = (
            *returns,
            *vol,
            drawdown,
            z,
            relative,
            close / max(max(highs[-60:]), 1e-8) - 1,
            fmean(gaps[-5:]),
        )
        if raw_output is not None:
            raw_output.append(raw)
        points.append(TimeCutSeriesPoint(stamp, tuple(round(tanh(x), 8) for x in raw)))
    return points


def retrieve(request: TimeCutAnalysisRequest, documents: Iterable[EvidenceDoc]):
    """Gate BEFORE query ranking. Blocked material is only for the audit view."""
    accepted, blocked = [], []
    seen = set()
    for doc in documents:
        if doc.ticker not in ("", "*", "ALL", "GLOBAL", request.ticker):
            continue
        if doc.doc_id in seen:
            raise ValueError("Duplicate evidence ID")
        seen.add(doc.doc_id)
        (
            accepted
            if max(doc.published_date, doc.available_date or "") <= request.cutoff_date
            else blocked
        ).append(doc)
    terms = set(request.query.lower().split())

    def score(doc):
        content = (doc.title + " " + doc.text).lower()
        return sum(word in content for word in terms), doc.published_date

    accepted.sort(key=score, reverse=True)
    blocked.sort(key=lambda d: d.published_date)
    return accepted, blocked


@dataclass(frozen=True)
class StoreRecord:
    date: str
    revenue: float
    order_count: int
    inventory_days: float
    ad_spend: float
    roas: float
    reservation_count: int
    review_rating: float | None = None
    review_text: str = ""
    published_date: str | None = None

    def __post_init__(self):
        day(self.date)
        if self.published_date is not None and day(self.published_date) < self.date:
            raise ValueError("Publication precedes observation")
        for x in (
            self.revenue,
            self.order_count,
            self.inventory_days,
            self.ad_spend,
            self.roas,
            self.reservation_count,
        ):
            if not isfinite(x) or x < 0:
                raise ValueError("Invalid store metric")
        if self.review_rating is not None and not 0 <= self.review_rating <= 5:
            raise ValueError("Invalid rating")

    @property
    def doc_id(self):
        return "POS-" + self.date.replace("-", "")

    def evidence(self, store_id):
        return EvidenceDoc(
            self.doc_id,
            self.published_date or self.date,
            f"{self.date} 매장 마감",
            f"매출 {self.revenue:,.0f}원 · 주문 {self.order_count}건 · 재고 {self.inventory_days:g}일 · "
            f"광고비 {self.ad_spend:,.0f}원 · ROAS {self.roas:g}배 · 예약 {self.reservation_count}건 · "
            f"평점 {self.review_rating if self.review_rating is not None else '없음'} {self.review_text}",
            "POS",
            store_id,
        )


@dataclass
class StoreWindow:
    request: TimeCutAnalysisRequest
    rows: list[StoreRecord]
    series: list[TimeCutSeriesPoint]
    documents: list[EvidenceDoc]
    blocked: list[EvidenceDoc]


class StoreAgentConverter:
    def convert(
        self,
        records: Iterable[StoreRecord | Mapping],
        cutoff_date: str,
        documents=(),
        *,
        store_id="store",
        query="",
    ) -> StoreWindow:
        request = TimeCutAnalysisRequest(store_id, day(cutoff_date), query)
        rows = []
        for record in records:
            if isinstance(record, StoreRecord):
                rows.append(record)
                continue
            if "daily_sales" in record:
                # DecisionTrace storeagent_pos uses cutoff_date and daily_sales.
                if record.get("ticker", store_id) != store_id:
                    continue
                stamp = str(record["cutoff_date"])[:10]
                record = dict(
                    date=stamp,
                    revenue=record["daily_sales"],
                    order_count=record.get("order_count", 0),
                    published_date=record.get("published_date"),
                    review_text=record.get("review_text", ""),
                    **{
                        k: record[k]
                        for k in (
                            "inventory_days",
                            "ad_spend",
                            "roas",
                            "reservation_count",
                            "review_rating",
                        )
                    },
                )
            rows.append(StoreRecord(**record))
        docs = [d if isinstance(d, EvidenceDoc) else EvidenceDoc(**d) for d in documents]
        docs.extend(r.evidence(store_id) for r in rows)
        accepted, blocked = retrieve(request, docs)
        visible = sorted(
            (r for r in rows if (r.published_date or r.date) <= request.cutoff_date),
            key=lambda r: r.date,
        )

        # POS sales stand in for close, orders for volume. Inventory shortfalls
        # widen distance to capacity. Paid ROAS and review deviations proxy
        # opening gaps. Reservations provide a demand benchmark.
        def observations():
            previous = None
            for r in visible:
                capacity = r.revenue * (1 + max(0, 3 - r.inventory_days) / 3)
                gap = (r.roas / 4 - 1) * r.ad_spend / max(1, r.revenue)
                if r.review_rating is not None:
                    gap += (r.review_rating - 4) / 10
                demand = (r.reservation_count + 1) / (previous + 1) - 1 if previous is not None else 0
                previous = r.reservation_count
                yield r.date, r.revenue, r.order_count, capacity, gap, demand

        points = encode(observations())
        return StoreWindow(request, visible, points, accepted, blocked)


RULES = {
    "STOCKOUT_RISK": ("재고 부족 위험", "잔여 재고와 납품일을 대조하고 긴급 발주량을 확인하세요."),
    "REVIEW_SENTIMENT_SHOCK": (
        "리뷰·고객문의 이상징후",
        "낮은 평점의 주문을 찾아 불만 유형을 분류하고 먼저 연락하세요.",
    ),
    "REVENUE_DROP": ("매출 급감", "시간대별 주문 건수와 객단가를 직전 7일과 비교하세요."),
    "ROAS_DEGRADATION": (
        "광고 효율 저하",
        "광고 소재별 전환과 추적 누락을 확인한 뒤 예산을 조정하세요.",
    ),
}


class StoreAgentAnalyzer:
    def __init__(self, llm: Callable[[dict], Sequence[str]] | None = None):
        self.llm = llm

    def analyze(self, records, cutoff_date, documents=(), *, store_id="store", query=""):
        window = StoreAgentConverter().convert(
            records, cutoff_date, documents, store_id=store_id, query=query
        )
        rows = window.rows
        if not rows:
            raise ValueError("No published store data at cutoff")
        last, previous = rows[-1], rows[-8:-1]
        findings = []

        def add(code, detail, baseline=False):
            ids = [last.doc_id] + ([r.doc_id for r in previous] if baseline else [])
            findings.append(
                dict(
                    code=code, label=RULES[code][0], detail=detail, citations=ids, action=RULES[code][1]
                )
            )

        if last.inventory_days <= 2:
            add("STOCKOUT_RISK", f"재고가 {last.inventory_days:g}일분 남았습니다.")
        ratings = [r.review_rating for r in previous if r.review_rating is not None]
        shock = last.review_rating is not None and (
            last.review_rating <= 3 or (ratings and fmean(ratings) - last.review_rating >= 1)
        )
        if shock or re.search("환불|불량|불친절|항의|지연|불만", last.review_text):
            add(
                "REVIEW_SENTIMENT_SHOCK",
                f"평점 {last.review_rating if last.review_rating is not None else '없음'} · {last.review_text}",
                bool(ratings),
            )
        if len(previous) == 7:
            sales = fmean(r.revenue for r in previous)
            roas = (
                fmean(r.roas for r in previous if r.ad_spend) if any(r.ad_spend for r in previous) else 0
            )
            if sales and last.revenue <= sales * 0.75:
                add(
                    "REVENUE_DROP",
                    f"직전 7회 평균보다 매출이 {1 - last.revenue / sales:.1%} 감소했습니다.",
                    True,
                )
            if last.ad_spend and roas and last.roas <= roas * 0.7:
                add(
                    "ROAS_DEGRADATION",
                    f"광고 집행일 평균 {roas:.2f}배에서 {last.roas:g}배로 낮아졌습니다.",
                    True,
                )
        context = [d for d in window.documents if d.source != "POS"][:2]
        engine = "deterministic"
        if self.llm and findings:
            payload = dict(
                query=query,
                risks=[r["code"] for r in findings],
                evidence=[asdict(d) for d in window.documents],
            )
            try:
                order = list(self.llm(payload))
                if sorted(order) == sorted(r["code"] for r in findings):
                    findings.sort(key=lambda r: order.index(r["code"]))
                    engine = "llm_prioritized"
            except (ValueError, TypeError, RuntimeError, OSError):
                pass  # Unavailable or malformed ranker cannot add facts or remove risks.
        cited = list(
            dict.fromkeys(
                [
                    last.doc_id,
                    *(i for r in findings for i in r["citations"]),
                    *(d.doc_id for d in context),
                ]
            )
        )
        summary = f"{last.date} 매출 {last.revenue:,.0f}원, 주문 {last.order_count}건 [{last.doc_id}]. "
        summary += (
            "우선 점검 항목은 " + findings[0]["label"] + "입니다."
            if findings
            else "현재 관측값에서 경보 기준을 넘은 항목이 없습니다."
        )
        summary += "".join(f" {d.title} [{d.doc_id}]" for d in context)
        report = GroundedRiskReport(
            summary,
            findings,
            cited,
            [r["action"] for r in findings] or ["다음 마감 시점의 지표를 확인하세요."],
            "매장 운영 점검용이며 원인은 추가 확인이 필요합니다.",
            engine,
        )
        return dict(
            store_id=store_id,
            cutoff_date=window.request.cutoff_date,
            series=[asdict(p) for p in window.series],
            latest=asdict(last),
            evidence=[asdict(d) for d in window.documents if d.doc_id in cited],
            blocked_docs=[asdict(d) for d in window.blocked],
            blocked_count=len(window.blocked),
            report=asdict(report),
        )


def generate_demo_stores(start="2025-03-10", days=173):
    """Reproducible synthetic Korean SMB daily ledgers and context documents."""
    profiles = [
        (
            "cafe",
            "성수 온기 베이커리",
            "카페·베이커리",
            168,
            8900,
            7,
            "비가 내려 테라스 운영 축소",
            "포장 대기가 길어요",
        ),
        (
            "diner",
            "전주 마루밥상",
            "한식당",
            112,
            14800,
            21,
            "인근 단체 예약 행사",
            "반찬 구성이 좋아요",
        ),
        (
            "mart",
            "송도 하루24",
            "무인편의점",
            241,
            5200,
            0,
            "야간 결제 단말기 점검",
            "결제 오류로 환불 요청",
        ),
        (
            "beauty",
            "연남 결 살롱",
            "뷰티살롱",
            23,
            69000,
            20,
            "지역 신규 고객 쿠폰 배포",
            "예약 안내 지연으로 불편해요",
        ),
        (
            "smart",
            "소담 리빙마켓",
            "온라인 스마트스토어",
            86,
            32100,
            0,
            "검색 광고 소재 교체",
            "배송 지연 문의",
        ),
    ]
    stores = {}
    for k, (key, name, sector, orders, basket, bookings, event, review) in enumerate(profiles):
        rng = Random(2025 + k)
        records, docs = [], []
        for i in range(days):
            stamp = date.fromisoformat(start) + timedelta(days=i)
            weekend = stamp.weekday() >= 5
            active = 5 <= (i - 87) % 28 <= 12
            demand = (1.12 if weekend else 1) * (1 + 0.07 * sin(i / 6)) * rng.uniform(0.93, 1.07)
            if active and k in (0, 3):
                demand *= 0.53
            count = round(orders * demand)
            inventory = 1.4 if active and k in (1, 4) else round(9 - i % 6 + rng.random(), 1)
            efficiency = 1.35 if active and k in (3, 4) else round(rng.uniform(3.6, 4.8), 2)
            negative = active and k in (2, 3, 4)
            record = StoreRecord(
                stamp.isoformat(),
                round(count * basket * rng.uniform(0.95, 1.05), -2),
                count,
                inventory,
                round((18000 + 20000 * k) * rng.uniform(0.9, 1.2), -2),
                efficiency,
                round(bookings * demand),
                2.6 if negative else round(rng.uniform(4.2, 5), 1),
                review if active else "다시 이용하고 싶어요",
            )
            records.append(asdict(record))
            if (i - 87) % 28 == 5 or i == 0:
                docs.append(
                    asdict(
                        EvidenceDoc(
                            f"LOCAL-{i}",
                            record.date,
                            event if i else "정상 영업 개시",
                            f"{name} 운영 일지",
                            "날씨" if k == 0 else "지역·프로모션",
                            key,
                        )
                    )
                )
        stores[key] = dict(name=name, sector=sector, records=records, documents=docs)
    return stores

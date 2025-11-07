"""Market price benchmarking powered by resilient web scraping."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Iterable, List, Optional

from flask import Flask, current_app

from expenseai_ai.web_scraper import SearchDocument, search_web

_NUMBER_PATTERN = re.compile(r"-?\d+(?:[\.,]\d+)?")
_CURRENCY_PATTERN = re.compile(r"(INR|USD|EUR|GBP|JPY|AUD|CAD|CNY|SGD|AED|SAR|₹|\$|€|£)", re.IGNORECASE)
_MAX_SEARCH_RESULTS = 8


@dataclass
class PriceSignal:
    amount: Decimal
    currency: str
    source: str
    context: str


def benchmark_line_item(
    *,
    description: str,
    billed_price: Decimal | None,
    currency: str,
    quantity: Decimal | None = None,
    model_name: str | None = None,
    app: Flask | None = None,
) -> Dict[str, Any]:
    """Derive market pricing by scraping public search results."""

    del model_name  # local models not required for scraping
    app = app or current_app
    normalized_desc = (description or "Unnamed product").strip() or "Unnamed product"
    normalized_currency = (currency or "INR").strip().upper() or "INR"
    billed_str = f"{billed_price}" if billed_price is not None else "unknown"
    quantity_str = f"{quantity}" if quantity is not None else "unknown"

    search_query = _build_search_query(normalized_desc, normalized_currency, billed_price)
    max_results = int(app.config.get("MARKET_PRICE_MAX_ITEMS", 5))
    max_results = max(3, min(max_results, _MAX_SEARCH_RESULTS))
    timeout = float(app.config.get("MARKET_PRICE_TIMEOUT", 10.0))

    documents = search_web(search_query, max_results=max_results, timeout=timeout)
    signals = _collect_price_signals(documents, normalized_currency)
    market_amount, low_amount, high_amount, market_currency = _aggregate_prices(signals, normalized_currency)
    delta_percent = _compute_delta(billed_price, market_amount)
    confidence = _estimate_confidence(signals)
    summary = _summarize_signals(signals, normalized_desc, normalized_currency, billed_str, quantity_str)

    sources_payload = _build_sources_payload(documents, signals, market_currency)
    raw_payload = _prepare_raw_payload(documents, signals)

    if app.config.get("MARKET_PRICE_DEBUG", False):
        app.logger.info(
            "market_price.debug",
            extra={
                "description": normalized_desc,
                "query": search_query,
                "signals": [
                    {"amount": sig.amount, "currency": sig.currency, "source": sig.source}
                    for sig in signals
                ],
                "documents": [
                    {"title": doc.title, "url": doc.url, "provider": doc.provider}
                    for doc in documents
                ],
            },
        )

    return {
        "product_name": normalized_desc,
        "search_query": search_query,
        "market_price": market_amount,
        "market_currency": market_currency,
        "price_low": low_amount,
        "price_high": high_amount,
        "delta_percent": delta_percent,
        "summary": summary,
        "confidence": confidence,
        "sources": sources_payload,
        "raw_response": raw_payload,
    }


def _build_search_query(description: str, currency: str, billed_price: Decimal | None) -> str:
    fragments = [description]
    if billed_price is not None:
        fragments.append(f"price {billed_price} {currency}")
    else:
        fragments.append(f"price {currency}")
    fragments.append("latest market rate")
    return " ".join(fragments)


def _collect_price_signals(documents: Iterable[SearchDocument], default_currency: str) -> List[PriceSignal]:
    signals: List[PriceSignal] = []
    for document in documents:
        context_candidates = [document.snippet, document.text]
        seen_amounts: set[Decimal] = set()
        for context in context_candidates:
            if not context:
                continue
            for match in _NUMBER_PATTERN.finditer(context):
                raw_amount = match.group(0)
                amount = _to_decimal(raw_amount)
                if amount is None or amount == 0:
                    continue
                if amount in seen_amounts:
                    continue
                currency = _detect_currency(context, default_currency)
                signals.append(
                    PriceSignal(
                        amount=amount,
                        currency=currency,
                        source=document.url,
                        context=context[max(0, match.start() - 60) : match.end() + 60],
                    )
                )
                seen_amounts.add(amount)
        if len(signals) >= 40:
            break
    return signals


def _aggregate_prices(
    signals: List[PriceSignal],
    invoice_currency: str,
) -> tuple[Decimal | None, Decimal | None, Decimal | None, str]:
    if not signals:
        return None, None, None, invoice_currency
    currency_counts = Counter(sig.currency for sig in signals if sig.currency)
    if currency_counts:
        top_currency = currency_counts.most_common(1)[0][0].upper()
    else:
        top_currency = invoice_currency
    filtered = [sig.amount for sig in signals if sig.currency.upper() == top_currency]
    if not filtered:
        filtered = [sig.amount for sig in signals]
    filtered.sort()
    median_index = len(filtered) // 2
    market_amount = filtered[median_index]
    low = filtered[0]
    high = filtered[-1]
    return market_amount, low, high, top_currency


def _estimate_confidence(signals: List[PriceSignal]) -> float:
    if not signals:
        return 0.0
    coverage = min(1.0, len(signals) / 6)
    diversity = len({sig.source for sig in signals})
    diversity_score = min(1.0, diversity / 4)
    confidence = 0.4 + 0.6 * ((coverage + diversity_score) / 2)
    return round(confidence, 4)


def _summarize_signals(
    signals: List[PriceSignal],
    description: str,
    currency: str,
    billed_str: str,
    quantity_str: str,
) -> str:
    if not signals:
        return (
            f"No reliable price references were located online for '{description}'. "
            f"Invoice price {billed_str} {currency} (quantity {quantity_str})."
        )
    top_sources = list({sig.source for sig in signals})[:3]
    hints = ", ".join(top_sources)
    return (
        f"Found {len(signals)} grounded price points for '{description}' across {len(top_sources)} sources: {hints}. "
        f"Invoice price {billed_str} {currency} (quantity {quantity_str})."
    )


def _build_sources_payload(
    documents: Iterable[SearchDocument],
    signals: List[PriceSignal],
    currency: str,
) -> List[Dict[str, Any]]:
    signals_by_source: Dict[str, List[PriceSignal]] = {}
    for signal in signals:
        signals_by_source.setdefault(signal.source, []).append(signal)
    payload: List[Dict[str, Any]] = []
    for document in documents:
        source_signals = signals_by_source.get(document.url)
        if not source_signals:
            continue
        amount = source_signals[0].amount
        payload.append(
            {
                "title": document.title,
                "url": document.url,
                "price": amount,
                "currency": source_signals[0].currency or currency,
                "snippet": document.snippet,
            }
        )
    return payload


def _prepare_raw_payload(
    documents: Iterable[SearchDocument],
    signals: List[PriceSignal],
) -> Dict[str, Any]:
    doc_payload = []
    for document in documents:
        doc_payload.append(
            {
                "title": document.title,
                "url": document.url,
                "provider": document.provider,
                "status": document.status,
                "snippet": document.snippet,
            }
        )
    signal_payload = [
        {
            "amount": signal.amount,
            "currency": signal.currency,
            "source": signal.source,
            "context": signal.context,
        }
        for signal in signals
    ]
    return {"documents": doc_payload, "signals": signal_payload}


def _detect_currency(text: str, fallback: str) -> str:
    match = _CURRENCY_PATTERN.search(text)
    if not match:
        return fallback
    token = match.group(1)
    token_upper = token.upper()
    if token == "₹":
        return "INR"
    if token == "$":
        return fallback if fallback in {"USD", "CAD", "AUD"} else "USD"
    if token == "€":
        return "EUR"
    if token == "£":
        return "GBP"
    if len(token_upper) == 3 and token_upper.isalpha():
        return token_upper
    return fallback


def _to_decimal(value: str) -> Decimal | None:
    cleaned = value.strip().replace(",", "")
    cleaned = cleaned.replace("₹", "").replace("$", "").replace("€", "").replace("£", "")
    try:
        return Decimal(cleaned)
    except (InvalidOperation, ValueError):
        return None


def _compute_delta(billed: Decimal | None, market: Decimal | None) -> Optional[float]:
    if billed is None or market is None:
        return None
    if market == 0:
        return None
    delta = (billed - market) / market * Decimal("100")
    return float(round(delta, 4))


__all__ = ["benchmark_line_item"]

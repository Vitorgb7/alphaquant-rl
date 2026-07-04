from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv
from finrl.meta.preprocessor.preprocessors import FeatureEngineer
from finrl.meta.preprocessor.yahoodownloader import YahooDownloader


pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)


@dataclass(frozen=True)
class env_hypers_params:
    start_date: str = "1990-01-01"
    end_date: str = "2026-05-05"
    ticker_list: list[str] = field(default_factory=lambda: [
        "RY.TO", "TD.TO", "SHOP.TO", "BMO.TO", "ENB.TO", "CM.TO",
        "BNS.TO", "AEM.TO", "CNQ.TO", "SU.TO", "XIU.TO", "XGD.TO",
    ])
    indicators: list[str] = field(default_factory=lambda: [
        "macd", "rsi_14", "volume_30_sma", "volume_100_sma", "dx_30",
        "close_30_sma", "close_100_sma", "boll_ub", "boll_lb", "atr_14",
    ])
    hmax: int = 10_000
    init_amount: int = 10_000
    state_dim: int | None = None
    reward_scale: float = 1e-2
    use_vix: bool = True
    cache_dir: str | None = ".cache/finrl"


hypers = env_hypers_params()


def validate_hypers(hypers_cfg: env_hypers_params) -> None:
    if not hypers_cfg.ticker_list:
        raise ValueError("ticker_list cannot be empty")
    if hypers_cfg.start_date >= hypers_cfg.end_date:
        raise ValueError("start_date must be earlier than end_date")


def resolve_state_dim(hypers_cfg: env_hypers_params) -> int:
    if hypers_cfg.state_dim is not None:
        return hypers_cfg.state_dim
    stock_dim = len(hypers_cfg.ticker_list)
    return 1 + (2 * stock_dim) + (stock_dim * len(hypers_cfg.indicators))


def make_cache_key(hypers_cfg: env_hypers_params) -> str:
    payload = "|".join([
        hypers_cfg.start_date,
        hypers_cfg.end_date,
        ",".join(hypers_cfg.ticker_list),
        ",".join(hypers_cfg.indicators),
        str(hypers_cfg.use_vix),
    ])
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def get_cache_path(hypers_cfg: env_hypers_params) -> Path | None:
    if not hypers_cfg.cache_dir:
        return None
    return Path(hypers_cfg.cache_dir) / f"raw_{make_cache_key(hypers_cfg)}.csv"


def process_data(hypers_cfg: env_hypers_params = hypers):
    validate_hypers(hypers_cfg)

    cache_path = get_cache_path(hypers_cfg)
    if cache_path and cache_path.exists():
        x = pd.read_csv(cache_path)
        x["date"] = pd.to_datetime(x["date"])
    else:
        x = YahooDownloader(hypers_cfg.start_date, hypers_cfg.end_date, hypers_cfg.ticker_list)
        x = x.fetch_data()
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            x.to_csv(cache_path, index=False)

    fe = FeatureEngineer(True, hypers_cfg.indicators, use_vix=hypers_cfg.use_vix)
    info = fe.preprocess_data(x)
    info.fillna(0, inplace=True)
    info = info.sort_values(["date", "tic"])
    info = info.reset_index(drop=True)
    info.index = info.date.factorize()[0]

    total_row = len(info)
    train_len = int(total_row * 0.8)
    train_data = info.iloc[:train_len]
    test_data = info.iloc[train_len:]
    assert len(train_data) + len(test_data) == len(info)
    return train_data, test_data


def build_train_env(hypers_cfg: env_hypers_params = hypers):
    train_data, _ = process_data(hypers_cfg)
    stock_dim = len(hypers_cfg.ticker_list)

    return StockTradingEnv(
        df=train_data,
        hmax=hypers_cfg.hmax,
        initial_amount=hypers_cfg.init_amount,
        state_space=resolve_state_dim(hypers_cfg),
        action_space=stock_dim,
        reward_scaling=hypers_cfg.reward_scale,
        num_stock_shares=[0] * stock_dim,
        buy_cost_pct=[0.001] * stock_dim,
        sell_cost_pct=[0.001] * stock_dim,
        stock_dim=stock_dim,
        tech_indicator_list=hypers_cfg.indicators,
    )


def build_smoke_hypers():
    return env_hypers_params(
        start_date="2025-01-01",
        end_date="2025-01-31",
        ticker_list=["XIU.TO"],
        use_vix=False,
        cache_dir=".cache/finrl",
    )


def run_smoke_test(hypers_cfg: env_hypers_params | None = None):
    env = build_train_env(hypers_cfg or build_smoke_hypers())
    state, _ = env.reset()
    print(f"state_len={len(state)}")
    print(f"action_space={env.action_space}")
    print(f"observation_space={env.observation_space}")
    return env

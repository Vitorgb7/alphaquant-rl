from finrl.meta.preprocessor.yahoodownloader import YahooDownloader
from finrl.meta.preprocessor.preprocessors import FeatureEngineer
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv

import argparse
import sys
from dataclasses import dataclass, field

import pandas as pd
pd.set_option("display.max_columns",None)
pd.set_option("display.width",None)


@dataclass(frozen=True)
class env_hypers_params:
    start_date: str = "1990-01-01"
    end_date: str = "2026-05-05"
    
    ticker_list: list[str] = field(default_factory=lambda: [
        # XIU + TSX heavy components (marketcap > 10B) + Gold
        "RY.TO", "TD.TO", "SHOP.TO", "BMO.TO", "ENB.TO", "CM.TO",
        "BNS.TO", "AEM.TO", "CNQ.TO", "SU.TO", "XIU.TO", "XGD.TO",
    ])
    indicators: list[str] = field(default_factory=lambda: [
        "macd", "rsi_14", "volume_30_sma", "volume_100_sma", "dx_30",
        "close_30_sma", "close_100_sma", "boll_ub", "boll_lb", "atr_14",
    ])

    hmax: int = 10_000
    init_amount: int = 10_000  # initial amount
    state_dim: int | None = None
    reward_scale: float = 1e-2
    use_vix: bool = True
    

hypers = env_hypers_params()


def resolve_state_dim(hypers_cfg: env_hypers_params) -> int:
    if hypers_cfg.state_dim is not None:
        return hypers_cfg.state_dim
    stock_dim = len(hypers_cfg.ticker_list)
    return 1 + (2 * stock_dim) + (stock_dim * len(hypers_cfg.indicators))

def process_data(hypers_cfg: env_hypers_params = hypers):
    x = YahooDownloader(hypers_cfg.start_date, hypers_cfg.end_date, hypers_cfg.ticker_list)
    x = x.fetch_data()
    fe = FeatureEngineer(True, hypers_cfg.indicators, use_vix=hypers_cfg.use_vix)
    info = fe.preprocess_data(x)
    info.fillna(0,inplace=True)
    #-
    info = info.sort_values(["date", "tic"])
    info = info.reset_index(drop=True)
    info.index = info.date.factorize()[0]
    # -
    total_row = len(info)
    train_len = int(total_row * 0.8)  # train/test ratio = 80/20
    train_data = info.iloc[:train_len]
    test_data = info.iloc[train_len:]
    assert len(train_data) + len(test_data) == len(info)
    return train_data,test_data

def build_train_env(hypers_cfg: env_hypers_params = hypers):
    train_data,_ = process_data(hypers_cfg)
    stock_dim = len(hypers_cfg.ticker_list)

    x = StockTradingEnv(
        df = train_data,
        hmax = hypers_cfg.hmax,
        initial_amount = hypers_cfg.init_amount,
        state_space = resolve_state_dim(hypers_cfg),
        action_space = stock_dim,
        reward_scaling = hypers_cfg.reward_scale,
        num_stock_shares = [0]*stock_dim,
        buy_cost_pct = [0.001]*stock_dim,
        sell_cost_pct = [0.001]*stock_dim,
        stock_dim = stock_dim,
        tech_indicator_list = hypers_cfg.indicators,
    ) 
    return x


def build_smoke_hypers():
    return env_hypers_params(
        start_date="2025-01-01",
        end_date="2025-01-31",
        ticker_list=["XIU.TO"],
        use_vix=False,
    )


def run_smoke_test():
    env = build_train_env(build_smoke_hypers())
    state, _ = env.reset()
    print(f"state_len={len(state)}")
    print(f"action_space={env.action_space}")
    print(f"observation_space={env.observation_space}")
    return env
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Build a smaller environment for a quick test")
    args = parser.parse_args()

    if args.smoke:
        run_smoke_test()
    else:
        env = build_train_env()
        state, _ = env.reset()
        print(len(state))
        print(env.action_space)
    

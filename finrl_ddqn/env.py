import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finrl_ddqn.pipeline import build_smoke_hypers, build_train_env, env_hypers_params, hypers, run_smoke_test
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Build a smaller environment for a quick test")
    parser.add_argument("--start-date", default=None, help="Override the default start date")
    parser.add_argument("--end-date", default=None, help="Override the default end date")
    parser.add_argument("--tickers", default=None, help="Comma-separated ticker list")
    parser.add_argument("--no-vix", action="store_true", help="Disable VIX feature engineering")
    parser.add_argument("--no-cache", action="store_true", help="Disable local raw data cache")
    args = parser.parse_args()

    cli_hypers = hypers
    if args.smoke:
        cli_hypers = build_smoke_hypers()
    else:
        if args.start_date or args.end_date or args.tickers or args.no_vix or args.no_cache:
            cli_hypers = env_hypers_params(
                start_date=args.start_date or hypers.start_date,
                end_date=args.end_date or hypers.end_date,
                ticker_list=([ticker.strip() for ticker in args.tickers.split(",")] if args.tickers else hypers.ticker_list),
                indicators=hypers.indicators,
                hmax=hypers.hmax,
                init_amount=hypers.init_amount,
                state_dim=hypers.state_dim,
                reward_scale=hypers.reward_scale,
                use_vix=not args.no_vix,
                cache_dir=None if args.no_cache else hypers.cache_dir,
            )

    if args.smoke:
        run_smoke_test(cli_hypers)
    else:
        env = build_train_env(cli_hypers)
        state, _ = env.reset()
        print(len(state))
        print(env.action_space)
    

"""Download the public files (sha256-pinned) and write the extracts the pipeline reads."""
import hashlib, os, urllib.request, yaml, duckdb

RAW = "data/raw/"


def fetch(cfg):
    os.makedirs(RAW, exist_ok=True)
    for f, s in cfg["sources"].items():
        p = RAW + f
        if not os.path.exists(p):
            urllib.request.urlretrieve(s["url"], p)
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        print(f, h[:12], "OK" if h == s["sha256"] else "MISMATCH (mirror updated; results may differ)")


def extract(cfg):
    c = duckdb.connect(); syms = f"'{cfg['credit']}','{cfg['equity']}'"
    c.sql(f"""copy (select symbol, cast(report_date as date) d, cast(close as double) close from '{RAW}stock_prices.parquet'
              where symbol in ({syms}) and close > 0) to 'data/px.parquet'""")
    c.sql(f"""copy (select symbol, cast(report_date as date) d, cast(amount as double) amount from '{RAW}stock_dividend_events.parquet'
              where symbol in ({syms})) to 'data/divs.parquet'""")
    c.sql(f"""copy (select cast(report_date as date) d, cast(bc_3month as double) y3m, cast(bc_5year as double) y5
              from '{RAW}daily_treasury_yield.parquet') to 'data/tsy.parquet'""")


if __name__ == "__main__":
    cfg = yaml.safe_load(open("configs/default.yaml")); fetch(cfg); extract(cfg)

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / 'data' / 'raw'
PROCESSED_DIR = ROOT / 'data' / 'processed'
TABLE_DIR = ROOT / 'report' / 'tables'


# currency -> (Yahoo ticker, invert?).  Inverted tickers are quoted as USD.xxx
# (units of xxx per 1 USD) and are turned into xxx.USD with 1 / price.
CURRENCIES = {
    'AUD': ('AUDUSD=X', False),
    'NZD': ('NZDUSD=X', False),
    'EUR': ('EURUSD=X', False),
    'GBP': ('GBPUSD=X', False),
    'NOK': ('USDNOK=X', True),
    'SEK': ('USDSEK=X', True),
    'CAD': ('USDCAD=X', True),
}

# Direct crosses, used only as a consistency check of the USD legs.
CROSSES = {
    'AUDNZD': 'AUDNZD=X',
    'EURGBP': 'EURGBP=X',
    'NOKSEK': 'NOKSEK=X',
    'AUDCAD': 'AUDCAD=X',
}

# pair name -> (base, quote); the pair name is also the direct-cross name.
PAIRS = {
    'AUDNZD': ('AUD', 'NZD'),
    'EURGBP': ('EUR', 'GBP'),
    'NOKSEK': ('NOK', 'SEK'),
    'AUDCAD': ('AUD', 'CAD'),
}

START = '2003-01-01'     # Yahoo's FX history starts around here



def fetch_yahoo(ticker, name, start=START, end=None):
    """Download daily closes from Yahoo Finance and save data/raw/fx_{name}.csv."""
    import yfinance as yf

    data = yf.download(ticker, start=start, end=end, auto_adjust=True,
                       progress=False, timeout=20)
    if isinstance(data.columns, pd.MultiIndex):          # ('Close', 'AUDUSD=X') -> 'Close'
        data.columns = data.columns.get_level_values(0)
    if data.empty:
        raise RuntimeError(f'Yahoo returned no data for {ticker}')

    out = data[['Close']].rename(columns={'Close': 'close'})
    out.index.name = 'date'
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(RAW_DIR / f'fx_{name}.csv')
    print(f'{ticker:10s} -> fx_{name}.csv  '
          f'({out.index.min().date()} to {out.index.max().date()}, {len(out)} rows)')
    return out


def download_all(start=START, end=None):
    for ccy, (ticker, _) in CURRENCIES.items():
        fetch_yahoo(ticker, ccy, start, end)
    for name, ticker in CROSSES.items():
        fetch_yahoo(ticker, name, start, end)



def _read_close(name):
    s = pd.read_csv(RAW_DIR / f'fx_{name}.csv', index_col='date', parse_dates=True)['close']
    return s.astype(float).sort_index()


def usd_leg(ccy):
    """Raw series of one currency, in USD per 1 unit of the currency (raw, not cleaned)."""
    _, invert = CURRENCIES[ccy]
    s = _read_close(ccy)
    s = s.where(s > 0)                   # non-positive quotes are errors -> NaN
    return (1.0 / s if invert else s).rename(ccy)


def trim_continuous(df, max_gap=60):
    """
    Keep only the data after the last hole longer than `max_gap` calendar days.
    (Yahoo's NOK/SEK history has a 214-day hole in 2003; the price after the hole
    would otherwise look like a one-day jump.) Returns (df, number of rows dropped).
    """
    gap = df.index.to_series().diff().dt.days
    holes = gap[gap > max_gap]
    if holes.empty:
        return df, 0
    cut = holes.index[-1]
    return df.loc[cut:], int((df.index < cut).sum())


def find_bad_ticks(s, other, thr=0.04, rev=0.3, idio=0.5):
    """
    Boolean Series, True on days with a bad tick in `s`. Three conditions:
      1. one-day spike: the log return into the day exceeds `thr` and the return out of it
         exceeds 0.75 * `thr`, with opposite signs;
      2. it reverses: the net move over the two days is below `rev` times the smaller jump
         (real shocks such as crashes or Brexit persist and are not flagged);
      3. idiosyncratic: the other leg of the pair moved by less than `idio` times as much
         that day. A garbage quote hits one leg only; a real USD-wide move hits both.
    """
    r_in = np.log(s).diff()                 # return into day t
    r_out = r_in.shift(-1)                  # return out of day t
    r_other = np.log(other).diff()
    return ((r_in.abs() > thr) & (r_out.abs() > 0.75 * thr)
            & (np.sign(r_in) != np.sign(r_out))
            & ((r_in + r_out).abs() < rev * np.minimum(r_in.abs(), r_out.abs()))
            & (r_other.abs() < idio * r_in.abs()))


def clean_pair(df, max_gap=60, thr=0.04):
    """
    Cleaning of an aligned pair (columns base, quote): trim to the continuous part,
    then drop the days on which either leg has a bad tick (dropping the whole day keeps
    both legs aligned). Returns (clean df, info dict).
    """
    df, trimmed = trim_continuous(df, max_gap)
    a, b = df.columns
    bad = pd.DataFrame({a: find_bad_ticks(df[a], df[b], thr),
                        b: find_bad_ticks(df[b], df[a], thr)})
    info = {'trimmed_rows': trimmed,
            **{f'bad_ticks_{role}': int(bad[c].sum())
               for role, c in zip(('base', 'quote'), df.columns)},
            'bad_dates': [d.date() for d in df.index[bad.any(axis=1)]]}
    return df.loc[~bad.any(axis=1)], info


def pair_prices(pair, clean=True):
    """USD legs of a pair on the days where both have a price: columns = [base, quote]."""
    base, quote = PAIRS[pair]
    df = pd.concat([usd_leg(base), usd_leg(quote)], axis=1).dropna()
    return clean_pair(df)[0] if clean else df


def build_processed():
    """Save data/processed/fx_{pair}.csv (cleaned) for every pair."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for pair in PAIRS:
        raw = pair_prices(pair, clean=False)
        df, info = clean_pair(raw)
        df.to_csv(PROCESSED_DIR / f'fx_{pair}.csv')
        print(f'fx_{pair}.csv: {len(df)} days ({df.index.min().date()} to {df.index.max().date()})'
              f'  | trimmed {info["trimmed_rows"]} rows before a data hole, '
              f'removed {len(info["bad_dates"])} bad-tick days: {info["bad_dates"]}')


def load_fx_pair(pair):
    """Processed USD legs of one pair (columns base, quote), as built by build_processed()."""
    return pd.read_csv(PROCESSED_DIR / f'fx_{pair}.csv', index_col='date', parse_dates=True)


def train_test_split_date(index, train_frac=0.7):
    """First date of the test period for a chronological train/test split."""
    return index[int(len(index) * train_frac)]



def check_pair(pair, jump=0.05, cross_tol=0.003, gap_days=5):
    """
    Data-quality checks of one pair. Returns a dict (one row of the report).

    jump       : |daily log return| above this is flagged as a suspicious jump
    cross_tol  : tolerance for |log(base_usd / quote_usd) - log(direct cross)|
    gap_days   : calendar-day gap between consecutive prices flagged as a hole
    """
    base, quote = PAIRS[pair]
    legs_raw = pd.concat([usd_leg(base), usd_leg(quote)], axis=1)
    legs = legs_raw.dropna()
    logret = np.log(legs).diff().dropna()

    out = {
        'pair': pair,
        'first': legs.index.min().date(), 'last': legs.index.max().date(),
        'n_days': len(legs),
        'dropped_rows (NaN/non-positive)': len(legs_raw) - len(legs),
        'duplicate_dates': int(legs.index.duplicated().sum()),
        'gaps > %dd' % gap_days: int((legs.index.to_series().diff().dt.days > gap_days).sum()),
    }
    for role, c in (('base', base), ('quote', quote)):
        out[f'{role} max |ret|'] = logret[c].abs().max()
        out[f'{role} jumps > {jump:.0%}'] = int((logret[c].abs() > jump).sum())
        out[f'{role} zero-return share'] = float((logret[c] == 0).mean())   # stale quotes

    # what the cleaning step removes, and the jumps that remain afterwards
    clean, info = clean_pair(legs)
    out['trimmed rows (data hole)'] = info['trimmed_rows']
    out['bad ticks removed (base/quote)'] = f"{info['bad_ticks_base']}/{info['bad_ticks_quote']}"
    out['n_days (clean)'] = len(clean)
    rc = np.log(clean).diff().abs()
    out[f'jumps > {jump:.0%} after cleaning'] = int((rc > jump).sum().sum())

    # consistency with the direct cross quoted by Yahoo (on the cleaned legs)
    try:
        cross = _read_close(pair).reindex(clean.index)
        diff = (np.log(clean[base] / clean[quote]) - np.log(cross)).dropna()
        out['cross diff median'] = diff.median()
        out['cross diff max |.|'] = diff.abs().max()
        out[f'days with cross diff > {cross_tol:.1%}'] = int((diff.abs() > cross_tol).sum())
    except FileNotFoundError:
        out['cross diff median'] = np.nan
    return out


def validation_report():
    report = pd.DataFrame([check_pair(p) for p in PAIRS]).set_index('pair')
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(TABLE_DIR / 'fx_data_checks.csv', float_format='%.5f')
    return report


if __name__ == '__main__':
    import sys
    if '--download' in sys.argv:
        download_all()
    build_processed()
    pd.set_option('display.width', 200, 'display.max_columns', 50)
    print('\n', validation_report().T.to_string())
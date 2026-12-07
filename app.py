import httpx
import pandas as pd
import pyarrow.compute as pc
import streamlit as st
from edgar import Company, set_identity

NUM_PERIODS = 8           # number of this fund's most recent reported periods to load
YEAR_TOLERANCE_DAYS = 45  # how far a period end can drift from one year earlier
SEC_TICKER_URL = "https://www.sec.gov/files/company_tickers_mf.json"


def get_identity():
    # SEC requires a User-Agent with a contact email. Set SEC_USER_AGENT in the app secrets.
    identity = st.secrets.get("SEC_USER_AGENT")
    if not identity:
        st.error("Add SEC_USER_AGENT (e.g. 'Your Name you@example.com') to the app secrets.")
        st.stop()
    return identity


def resolve_fund(ticker, headers):
    """Map a mutual fund or ETF ticker to its SEC CIK and series ID."""
    rows = httpx.get(SEC_TICKER_URL, headers=headers, timeout=30).json()["data"]
    matches = [row for row in rows if row[3].upper() == ticker.upper()]
    if not matches:
        raise ValueError(f"{ticker} is not a mutual fund or ETF ticker in the SEC list")
    cik, series_id, _class_id, _symbol = matches[0]
    return cik, series_id


def series_report(filings, series_id, report_date, warnings):
    """Return the NPORT-P report for this series at a period end, or None."""
    rows = pc.indices_nonzero(pc.equal(filings.data["reportDate"], report_date)).to_pylist()
    for i in rows:
        filing = filings.get_filing_at(i)
        try:
            fund = filing.obj()
        except Exception as err:
            warnings.append(f"Skipped unreadable filing {filing.accession_no} ({report_date}): {err}")
            continue
        if fund.general_info.series_id == series_id:
            return fund
    return None


def prior_year_period(report_date, periods):
    """Return the loaded period end nearest one year before report_date, if within tolerance."""
    target = pd.Timestamp(report_date) - pd.DateOffset(years=1)
    best = None
    for other in periods:
        gap = abs((pd.Timestamp(other) - target).days)
        if gap <= YEAR_TOLERANCE_DAYS and (best is None or gap < best[0]):
            best = (gap, other)
    return best[1] if best else None


def holdings_frame(df):
    """Return a holdings table with values in $mm and weights in percent."""
    out = df[["name", "asset_category", "ticker", "value_usd", "pct_value"]].copy()
    out["value_usd"] = pd.to_numeric(out["value_usd"])
    out["pct_value"] = pd.to_numeric(out["pct_value"])
    out["Value ($mm)"] = (out["value_usd"] / 1e6).round(1)
    out["Weight %"] = out["pct_value"].round(2)
    return out


@st.cache_data(show_spinner=False, ttl="1d")
def load_fund(ticker, identity):
    """Return (summary, holdings, flows, fund_name, warnings) for a ticker. Flows is None with one period."""
    set_identity(identity)
    headers = {"User-Agent": identity}

    cik, series_id = resolve_fund(ticker, headers)
    filings = Company(cik).get_filings(form="NPORT-P")

    # Dates come from the whole trust, so walk back until this series has NUM_PERIODS reports.
    warnings = []
    all_dates = sorted({d for d in filings.data["reportDate"].to_pylist() if d}, reverse=True)
    funds = {}
    for report_date in all_dates:
        if len(funds) >= NUM_PERIODS:
            break
        fund = series_report(filings, series_id, report_date, warnings)
        if fund is not None:
            funds[report_date] = fund

    if not funds:
        raise ValueError(f"No NPORT-P filings found for {ticker}")

    ordered = sorted(funds)  # oldest to newest
    summary_rows = []
    for i in range(len(ordered) - 1, -1, -1):
        report_date = ordered[i]
        net = float(funds[report_date].fund_info.net_assets)
        prior_period = ordered[i - 1] if i > 0 else None
        prior_net = float(funds[prior_period].fund_info.net_assets) if prior_period else None
        yoy_period = prior_year_period(report_date, funds)
        yoy_net = float(funds[yoy_period].fund_info.net_assets) if yoy_period else None
        summary_rows.append({
            "Period End": report_date,
            "Fund": funds[report_date].name.split(" - ")[-1].title(),
            "Holdings": len(funds[report_date].investments),
            "Net Assets ($B)": round(net / 1e9, 2),
            "Chg vs Prior Period %": None if prior_net is None else round((net / prior_net - 1) * 100, 2),
            "Chg vs 1 Yr Prior %": None if yoy_net is None else round((net / yoy_net - 1) * 100, 2),
        })

    latest = funds[ordered[-1]]
    fund_name = latest.name.split(" - ")[-1].title()
    top = holdings_frame(latest.investment_data())

    flows = None
    if len(ordered) > 1:
        top_second = holdings_frame(funds[ordered[-2]].investment_data())
        merged = top.merge(top_second, on="name", how="outer", suffixes=("_latest", "_second"))
        merged["Flow ($mm)"] = merged["Value ($mm)_latest"].fillna(0) - merged["Value ($mm)_second"].fillna(0)
        flows = merged[["name", "Flow ($mm)"]].sort_values("Flow ($mm)", ascending=False).reset_index(drop=True)
        flows = flows.rename(columns={"name": "Investment"})
        flows["Flow ($mm)"] = flows["Flow ($mm)"].map("{:,.1f}".format)

    top_display = top[["name", "Value ($mm)", "Weight %"]].sort_values("Weight %", ascending=False).reset_index(drop=True)
    top_display = top_display.rename(columns={"name": "Investment"})
    top_display["Value ($mm)"] = top_display["Value ($mm)"].map("{:,.1f}".format)
    top_display["Weight %"] = top_display["Weight %"].map("{:.2f}%".format)

    summary_display = pd.DataFrame(summary_rows)
    summary_display["Net Assets ($B)"] = summary_display["Net Assets ($B)"].map("{:,.2f}".format)
    for col in ["Chg vs Prior Period %", "Chg vs 1 Yr Prior %"]:
        summary_display[col] = summary_display[col].map(lambda x: "{:.2f}%".format(x) if pd.notnull(x) else "")

    return summary_display, top_display, flows, fund_name, warnings


st.set_page_config(page_title="Fund Holdings", layout="wide")
st.title("Fund Holdings from SEC NPORT-P")

ticker = st.text_input("ETF or mutual fund ticker", value="VOO").strip()
run = st.button("Load holdings")

if run and ticker:
    identity = get_identity()
    with st.spinner(f"Loading the last {NUM_PERIODS} reports for {ticker.upper()} from SEC EDGAR. This can take several minutes."):
        try:
            summary_df, top_display, flows, fund_name, warnings = load_fund(ticker, identity)
        except ValueError as err:
            st.error(str(err))
            st.stop()

    st.subheader(f"{ticker.upper()} - {fund_name}")
    st.dataframe(summary_df, hide_index=True)

    st.subheader("Top holdings (latest period)")
    st.dataframe(top_display, hide_index=True)

    if flows is not None:
        st.subheader("Period-over-period flows ($mm)")
        st.dataframe(flows, hide_index=True)

    for message in warnings:
        st.warning(message)

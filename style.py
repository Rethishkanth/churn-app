import streamlit as st

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@600;700&family=IBM+Plex+Sans:wght@400;500&display=swap');
.stApp {background-image: linear-gradient(#ffffff08 1px, transparent 1px),
        linear-gradient(90deg, #ffffff08 1px, transparent 1px); background-size: 34px 34px;}
.stApp p, .stApp label {font-family: 'IBM Plex Sans', sans-serif;}
h1, h2, h3, [data-testid="stMetricValue"] {font-family: 'Chakra Petch', sans-serif !important;}
.hero {display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem;
       border-bottom: 2px solid #FFB020; padding-bottom: 1rem; margin-bottom: 1rem;}
.hero h1 {margin: 0; padding: 0; font-size: 2.8rem;}
.hero p {margin: .4rem 0 0; color: #8FB3C9;}
.bars {display: flex; gap: 6px; align-items: flex-end;}
.bars i {width: 11px; background: #35D0BA; border-radius: 2px;}
.bars i:last-child {background: #24405a;}
[data-testid="stMetric"] {background: #0F2133; border: 1px solid #1E3A54;
       border-left: 4px solid #FFB020; border-radius: 6px; padding: 1rem;}
.stDownloadButton button {background: #FFB020; color: #08131F; border: 0;}
</style>"""


def header():
    bars = ''.join(f'<i style="height:{h}px"></i>' for h in (14, 26, 38, 50, 62))
    st.markdown(CSS + '<div class="hero"><div><h1>Signal Watch</h1>'
                '<p>Spot the customers you are about to lose.</p></div>'
                f'<div class="bars">{bars}</div></div>', unsafe_allow_html=True)

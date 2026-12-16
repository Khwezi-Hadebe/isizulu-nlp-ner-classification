"""Design tokens for the demo app. Every colour in the UI comes from this file.

Palette: cream (60%, backgrounds), navy (30%, text, header, cards), orange (10%, calls to
action and highlights). Run `python -m app.theme` to print the matching Streamlit theme flags;
the Makefile passes them to `streamlit run`, so the widget colours follow these tokens too.
"""

from __future__ import annotations

CREAM = "#FBF6EC"
CREAM_DEEP = "#F2E8D5"
NAVY = "#14213D"
NAVY_SOFT = "#2E3D5C"
NAVY_MUTED = "#5B6478"
ORANGE = "#F26B1D"
ORANGE_SOFT = "#F7A26B"
WHITE = "#FFFFFF"

FONT_HEADING = "Space Grotesk"
FONT_BODY = "Inter"

# Entity highlight colours (background, text). Navy and orange plus their tints, so the four
# types stay distinct while keeping to the palette; text contrast is at least 4.5:1.
ENTITY_COLOURS: dict[str, tuple[str, str]] = {
    "PER": (ORANGE, NAVY),
    "ORG": (NAVY, CREAM),
    "LOC": (NAVY_SOFT, CREAM),
    "DATE": (ORANGE_SOFT, NAVY),
}

# Order of colours for charts comparing the two models.
CHART_COLOURS = {"afroxlmr": ORANGE, "xlmr": NAVY}


def streamlit_flags() -> list[str]:
    return [
        "--theme.base=light",
        f"--theme.primaryColor={ORANGE}",
        f"--theme.backgroundColor={CREAM}",
        f"--theme.secondaryBackgroundColor={CREAM_DEEP}",
        f"--theme.textColor={NAVY}",
    ]


def global_css() -> str:
    """Fonts, glass cards, gradient header and small transitions."""
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label {{ font-family: '{FONT_BODY}', sans-serif; }}
h1, h2, h3, h4 {{ font-family: '{FONT_HEADING}', sans-serif; color: {NAVY}; letter-spacing: -0.01em; }}
.block-container {{ padding-top: 2rem; max-width: 1180px; }}
.hero {{
  background: linear-gradient(135deg, {NAVY} 0%, {NAVY_SOFT} 70%, {ORANGE} 160%);
  border-radius: 24px; padding: 2rem 2.25rem; color: {CREAM};
  box-shadow: 0 18px 40px -18px rgba(20, 33, 61, 0.55);
}}
.hero h1 {{ color: {CREAM}; margin: 0 0 .35rem 0; font-size: 2.1rem; }}
.hero p {{ color: {CREAM_DEEP}; margin: 0; max-width: 62ch; line-height: 1.55; }}
.pill {{
  display: inline-block; padding: .22rem .7rem; border-radius: 999px; font-size: .78rem;
  background: rgba(242, 107, 29, 0.18); color: {ORANGE_SOFT}; border: 1px solid rgba(242,107,29,.45);
  margin-bottom: .8rem; font-weight: 500;
}}
.glass {{
  background: rgba(255, 255, 255, 0.62); backdrop-filter: blur(10px);
  border: 1px solid rgba(20, 33, 61, 0.08); border-radius: 18px; padding: 1.1rem 1.25rem;
  box-shadow: 0 8px 24px -16px rgba(20, 33, 61, 0.35);
  transition: transform .18s ease, box-shadow .18s ease;
}}
.glass:hover {{ transform: translateY(-2px); box-shadow: 0 14px 30px -16px rgba(242, 107, 29, 0.45); }}
.metric-label {{ color: {NAVY_MUTED}; font-size: .82rem; text-transform: uppercase; letter-spacing: .06em; }}
.metric-value {{ font-family: '{FONT_HEADING}', sans-serif; font-size: 2rem; color: {NAVY}; line-height: 1.2; }}
.metric-caption {{ color: {NAVY_MUTED}; font-size: .85rem; }}
.metric-accent {{ color: {ORANGE}; }}
.tagged {{ font-size: 1.15rem; line-height: 2.4; color: {NAVY}; }}
.ent {{ border-radius: 10px; padding: .18rem .5rem; margin: 0 .1rem; white-space: nowrap; }}
.ent .prefix {{ opacity: .7; font-style: italic; }}
.ent .tag {{ font-size: .68rem; font-weight: 600; margin-left: .35rem; opacity: .9; letter-spacing: .04em; }}
.empty {{ border: 1px dashed {NAVY_MUTED}; border-radius: 18px; padding: 1.4rem; color: {NAVY_SOFT}; background: rgba(255,255,255,.45); }}
.empty code {{ color: {ORANGE}; background: transparent; }}
.stButton > button {{ border-radius: 12px; font-weight: 600; transition: transform .15s ease; }}
.stButton > button:hover {{ transform: translateY(-1px); }}
.stTabs [data-baseweb="tab"] {{ font-family: '{FONT_HEADING}', sans-serif; }}
</style>
"""


if __name__ == "__main__":
    print(" ".join(streamlit_flags()))

import re
from pathlib import Path

from app import theme
from app.components import empty_state, highlight_entities, metric_card
from isizulu_nlp.predict import Entity


def test_highlight_shows_prefix_separately_and_keeps_other_words() -> None:
    words = ["Bazodlala", "neMamelodi", "Sundowns", "."]
    html = highlight_entities(words, [Entity("neMamelodi Sundowns", "ORG", 1, 2, "ne")])
    assert html.startswith('<div class="tagged">Bazodlala <span class="ent"')
    assert '<span class="prefix">ne</span>Mamelodi Sundowns' in html
    assert html.endswith("</span> .</div>")


def test_highlight_escapes_user_text() -> None:
    html = highlight_entities(["<script>"], [])
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_cards_and_empty_state_escape_text() -> None:
    assert "&lt;b&gt;" in metric_card("<b>", "1")
    assert "<code>make train</code>" in empty_state("Nothing yet.", "make train")


def test_every_ui_hex_colour_comes_from_the_theme_file() -> None:
    tokens = {v.upper() for k, v in vars(theme).items() if k.isupper() and isinstance(v, str)}
    app_dir = Path(theme.__file__).parent
    for path in app_dir.glob("*.py"):
        if path.name == "theme.py":
            continue
        found = {c.upper() for c in re.findall(r"#[0-9A-Fa-f]{6}\b", path.read_text())}
        assert found <= tokens, f"{path.name} hard-codes {found - tokens}"


def test_ui_copy_has_no_em_dashes() -> None:
    app_dir = Path(theme.__file__).parent
    for path in app_dir.glob("*.py"):
        assert "—" not in path.read_text(), path.name

"""isiZulu NER and topic demo. Start with `make app`.

Three tabs: try the trained adapters on your own sentence, compare the two models, and browse
the errors. The results tabs read the committed `reports/results.json`, so they work even
before anything is trained locally; the first tab needs adapters in `outputs/`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `streamlit run` does not put the project root on the path
    sys.path.insert(0, str(ROOT))

from app import theme  # noqa: E402
from app.components import empty_state, highlight_entities, metric_card  # noqa: E402
from isizulu_nlp.config import MODELS, Paths, Task  # noqa: E402
from isizulu_nlp.predict import (  # noqa: E402
    NerTagger,
    TopicClassifier,
    adapter_dir,
    entities_from_tags,
)

MODEL_NAMES = {"afroxlmr": "AfroXLMR-base", "xlmr": "XLM-R base"}
EXAMPLES = [
    "UMongameli uCyril Ramaphosa uvakashele eThekwini ngoLwesibili.",
    "Abadlali bakaKaizer Chiefs bazodlala neMamelodi Sundowns ngoMgqibelo.",
    "INyuvesi yaKwaZulu-Natal ivule isikhungo esisha eMgungundlovu.",
    "UNomvula Dlamini uzalwe ngo-1994 eSoweto.",
]


def display_name(model_key: str) -> str:
    return MODEL_NAMES.get(model_key, model_key)


ERROR_LABELS = {
    "type": "Wrong type",
    "boundary": "Wrong boundaries",
    "both": "Wrong type and boundaries",
    "missed": "Missed",
    "spurious": "Spurious",
}


# ---------- data and model loading ----------


@st.cache_data
def load_results(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_resource(show_spinner=False)
def load_tagger(directory: Path) -> NerTagger:
    return NerTagger(directory)


@st.cache_resource(show_spinner=False)
def load_classifier(directory: Path) -> TopicClassifier:
    return TopicClassifier(directory)


def available_models(paths: Paths) -> list[str]:
    return [
        key
        for key in MODELS
        if (adapter_dir(paths, Task.NER, key) / "adapter_config.json").exists()
    ]


# ---------- tabs ----------


def render_try_it(paths: Paths) -> None:
    models = available_models(paths)
    if not models:
        st.markdown(
            empty_state("No trained NER adapter found in outputs/ yet.", "make train"),
            unsafe_allow_html=True,
        )
        return

    left, right = st.columns([3, 2], gap="large")
    with left:
        example = st.selectbox("Start from an example", EXAMPLES)
        text = st.text_area("isiZulu text", value=example, height=110)
        model_key = st.radio("Model", models, format_func=display_name, horizontal=True)
        run = st.button("Analyse", type="primary")
    with right:
        st.markdown(
            '<div class="glass"><div class="metric-label">How to read the output</div>'
            '<p class="metric-caption">Each entity is coloured by type. If the name carries '
            "an attached isiZulu prefix (u-, e-, ne-, ka- ...), the prefix is shown in "
            "italics so you can see where the name itself begins.</p></div>",
            unsafe_allow_html=True,
        )

    if not run:
        return
    if not text.strip():
        st.warning("Type or paste an isiZulu sentence first.")
        return
    with st.spinner("Loading the adapter and tagging..."):
        tagger = load_tagger(adapter_dir(paths, Task.NER, model_key))
        words, tags = tagger.tag(text)
        entities = entities_from_tags(words, tags)

    st.markdown("#### Entities")
    st.markdown(highlight_entities(words, entities), unsafe_allow_html=True)
    if entities:
        st.dataframe(
            pd.DataFrame(
                {
                    "Entity": [e.text for e in entities],
                    "Type": [e.label for e in entities],
                    "Attached prefix": [e.prefix or "" for e in entities],
                }
            ),
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("No entities found in this text.")

    topic_dir = adapter_dir(paths, Task.TOPIC, model_key)
    if (topic_dir / "adapter_config.json").exists():
        prediction = load_classifier(topic_dir).classify(text)
        st.markdown("#### Topic")
        chart_data = pd.DataFrame(
            {
                "topic": list(prediction.probabilities),
                "probability": list(prediction.probabilities.values()),
            }
        )
        st.altair_chart(topic_chart(chart_data, prediction.label), width="stretch")


def topic_chart(data: pd.DataFrame, best: str) -> alt.Chart:
    chart: alt.Chart = (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=6, height=18)
        .encode(
            x=alt.X(
                "probability:Q",
                axis=alt.Axis(format="%", title=None),
                scale=alt.Scale(domain=[0, 1]),
            ),
            y=alt.Y("topic:N", sort="-x", title=None),
            color=alt.condition(
                alt.datum.topic == best, alt.value(theme.ORANGE), alt.value(theme.NAVY_SOFT)
            ),
            tooltip=["topic", alt.Tooltip("probability:Q", format=".1%")],
        )
        .properties(height=230)
        .configure_view(strokeWidth=0)
        .configure(background="transparent")
    )
    return chart


def render_results(results: dict[str, Any]) -> None:
    ner, topic = results.get("ner", {}), results.get("topic", {})
    if not ner and not topic:
        st.markdown(
            empty_state("No results recorded yet.", "make train report"), unsafe_allow_html=True
        )
        return

    columns = st.columns(4, gap="medium")
    cards = []
    for key in MODELS:
        if key in ner:
            cards.append(
                (f"NER F1, {display_name(key)}", ner[key]["test"]["f1"], key == "afroxlmr")
            )
    for key in MODELS:
        if key in topic:
            cards.append(
                (
                    f"Topic accuracy, {display_name(key)}",
                    topic[key]["test"]["accuracy"],
                    key == "afroxlmr",
                )
            )
    for column, (label, value, accent) in zip(columns, cards, strict=False):
        column.markdown(
            metric_card(label, f"{100 * value:.1f}", "test set", accent), unsafe_allow_html=True
        )

    if ner:
        st.markdown("#### NER F1 by entity type")
        rows = [
            {"model": display_name(key), "key": key, "type": label, "f1": scores["f1"]}
            for key, run in ner.items()
            for label, scores in run["test"]["per_type"].items()
        ]
        st.altair_chart(grouped_bar(pd.DataFrame(rows), "type", "f1"), width="stretch")

        st.markdown("#### Recall on names with an attached prefix (uSibisi, eThekwini)")
        st.caption(
            "Compared within each entity type, because most dates are bare and most places "
            "are prefixed. Bare-name recall for the same type is in the tooltip."
        )
        rows = [
            {
                "model": display_name(key),
                "key": key,
                "type": label,
                "recall": scores["prefixed"],
                "bare recall": scores["bare"],
            }
            for key, run in ner.items()
            for label, scores in run["errors"].get("recall_by_type", {}).items()
        ]
        if rows:
            st.altair_chart(
                grouped_bar(pd.DataFrame(rows), "type", "recall", extra_tooltip="bare recall"),
                width="stretch",
            )


def grouped_bar(
    data: pd.DataFrame, category: str, value: str, extra_tooltip: str | None = None
) -> alt.Chart:
    keys = list(dict.fromkeys(data["key"]))
    chart: alt.Chart = (
        alt.Chart(data)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X(f"{category}:N", title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="model:N",
            y=alt.Y(
                f"{value}:Q", axis=alt.Axis(format="%", title=None), scale=alt.Scale(domain=[0, 1])
            ),
            color=alt.Color(
                "model:N",
                scale=alt.Scale(
                    domain=[display_name(k) for k in keys],
                    range=[theme.CHART_COLOURS.get(k, theme.NAVY_MUTED) for k in keys],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["model", category, alt.Tooltip(f"{value}:Q", format=".1%")]
            + ([alt.Tooltip(f"{extra_tooltip}:Q", format=".1%")] if extra_tooltip else []),
        )
        .properties(height=280)
        .configure_view(strokeWidth=0)
        .configure(background="transparent")
    )
    return chart


def render_errors(results: dict[str, Any]) -> None:
    ner = results.get("ner", {})
    if not ner:
        st.markdown(
            empty_state("No NER error analysis recorded yet.", "make train-ner report"),
            unsafe_allow_html=True,
        )
        return
    left, right = st.columns(2)
    model_key = str(left.selectbox("Model", list(ner), format_func=display_name))
    error_type = str(
        right.selectbox("Error category", list(ERROR_LABELS), format_func=ERROR_LABELS.__getitem__)
    )
    errors = ner[model_key]["errors"]

    counts = errors["counts"]
    cols = st.columns(len(ERROR_LABELS))
    for column, (key, label) in zip(cols, ERROR_LABELS.items(), strict=True):
        column.markdown(
            metric_card(label, str(counts[key]), accent=key == error_type), unsafe_allow_html=True
        )

    examples = errors["examples"][error_type]
    st.markdown(f"#### Examples: {ERROR_LABELS[error_type].lower()}")
    if not examples:
        st.info("No examples in this category.")
    else:
        st.dataframe(
            pd.DataFrame(examples)
            .rename(
                columns={
                    "gold": "Gold entity",
                    "gold_label": "Gold type",
                    "predicted": "Predicted",
                    "predicted_label": "Predicted type",
                    "prefixed": "Attached prefix",
                    "sentence": "Sentence",
                }
            )
            .drop(columns=["type"]),
            hide_index=True,
            width="stretch",
        )
    if errors["type_confusions"]:
        st.markdown("#### Most common type confusions")
        st.dataframe(pd.DataFrame(errors["type_confusions"]), hide_index=True)


# ---------- page ----------


def main() -> None:
    st.set_page_config(page_title="isiZulu NER and topics", page_icon="🔶", layout="wide")
    st.markdown(theme.global_css(), unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><span class="pill">AfroXLMR + LoRA vs XLM-R</span>'
        "<h1>isiZulu named entities and topics</h1>"
        "<p>Fine-tuned on MasakhaNER 2.0 and SIB-200. About half of isiZulu names carry an "
        "attached prefix, like uSibisi or eThekwini. This demo shows how well each model "
        "copes with that.</p></div>",
        unsafe_allow_html=True,
    )
    st.write("")
    paths = Paths()
    results = load_results(paths.reports_dir / "results.json") or {}
    try_tab, results_tab, errors_tab = st.tabs(["Try it", "Results", "Errors"])
    with try_tab:
        render_try_it(paths)
    with results_tab:
        render_results(results)
    with errors_tab:
        render_errors(results)


main()

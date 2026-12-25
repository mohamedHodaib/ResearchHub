
import streamlit as st
import pandas as pd
import altair as alt

from src.search_engine import SearchEngine
from src.semantic_search import SemanticSearchEngine


# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="ResearchHub",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# Custom Styling
# ==========================================

st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0;
    }

    .subtitle, .section-description {
        color: #9CA3AF;
    }

    .subtitle {
        font-size: 1.05rem;
        margin-top: 5px;
        margin-bottom: 25px;
    }

    .section-description {
        margin-bottom: 18px;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        padding: 18px;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.15);
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# Load Dataset and Search Engines
# ==========================================

@st.cache_resource
def load_search_engines():

    df = pd.read_csv(
        "data/processed/research_papers.csv"
    )

    tfidf_engine = SearchEngine(df)
    semantic_engine = SemanticSearchEngine(df)

    return df, tfidf_engine, semantic_engine


def load_evaluation_results():

    tfidf_results = pd.read_csv(
        "data/processed/tfidf_evaluation.csv"
    )

    semantic_results = pd.read_csv(
        "data/processed/semantic_evaluation.csv"
    )

    return tfidf_results, semantic_results


# ==========================================
# Initialize Application
# ==========================================

with st.spinner("Initializing ResearchHub..."):

    df, tfidf_engine, semantic_engine = load_search_engines()

    tfidf_eval, semantic_eval = load_evaluation_results()


# ==========================================
# Dataset Statistics
# ==========================================

total_documents = len(df)

arabic_documents = len(
    df[df["language"] == "Arabic"]
)

english_documents = len(
    df[df["language"] == "English"]
)

total_pairs = df["pair_id"].nunique()


# ==========================================
# Sidebar Navigation
# ==========================================

st.sidebar.title("📚 ResearchHub")

st.sidebar.caption(
    "Bilingual Academic Search Engine"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Search Papers",
        "Evaluation"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### About")

st.sidebar.caption(
    "ResearchHub is an academic information retrieval "
    "system supporting Arabic and English academic abstracts."
)

st.sidebar.markdown("**Retrieval Models**")

st.sidebar.caption(
    "• TF-IDF\n\n"
    "• Semantic Search"
)

st.sidebar.divider()

st.sidebar.caption(
    f"Total Documents: {total_documents:,}"
)


# ==========================================
# Overview Page
# ==========================================

if page == "Overview":

    st.markdown(
        '<p class="main-title">📚 ResearchHub</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">'
        'Bilingual Academic Search Engine'
        '</p>',
        unsafe_allow_html=True
    )

    st.write(
        "An academic search platform that retrieves "
        "relevant research abstracts in Arabic and English "
        "using traditional and semantic information retrieval."
    )

    st.divider()

    st.header("📊 Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Documents", f"{total_documents:,}")

    with col2:
        st.metric("Arabic Documents", f"{arabic_documents:,}")

    with col3:
        st.metric("English Documents", f"{english_documents:,}")

    with col4:
        st.metric("Translation Pairs", f"{total_pairs:,}")

    st.divider()

    st.header("🌍 Language Distribution")

    language_data = pd.DataFrame({
        "Language": ["Arabic", "English"],
        "Documents": [
            arabic_documents,
            english_documents
        ]
    })

    col1, col2 = st.columns([2, 1])

    with col1:

        language_chart = (
            alt.Chart(language_data)
            .mark_arc(innerRadius=75)
            .encode(
                theta=alt.Theta(
                    "Documents:Q",
                    title="Documents"
                ),
                color=alt.Color(
                    "Language:N",
                    title="Language"
                ),
                tooltip=[
                    "Language",
                    "Documents"
                ]
            )
            .properties(height=320)
        )

        st.altair_chart(
            language_chart,
            use_container_width=True
        )

    with col2:

        st.subheader("Dataset Statistics")

        st.metric(
            "Arabic Share",
            f"{arabic_documents / total_documents:.1%}"
        )

        st.metric(
            "English Share",
            f"{english_documents / total_documents:.1%}"
        )

        st.caption(
            "The dataset contains paired Arabic "
            "and English academic abstracts."
        )

    st.divider()

    st.header("⚙️ Retrieval Models")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.subheader("TF-IDF")

            st.write(
                "Traditional keyword-based retrieval using "
                "Term Frequency-Inverse Document Frequency "
                "and Cosine Similarity."
            )

    with col2:

        with st.container(border=True):

            st.subheader("Semantic Search")

            st.write(
                "Multilingual transformer-based retrieval "
                "using Sentence Transformers and "
                "Cosine Similarity."
            )


# ==========================================
# Search Papers Page
# ==========================================

elif page == "Search Papers":

    st.title("🔍 Search Academic Papers")

    st.markdown(
        '<p class="section-description">'
        'Find relevant academic abstracts using '
        'keyword-based or semantic retrieval.'
        '</p>',
        unsafe_allow_html=True
    )

    with st.container(border=True):

        col1, col2 = st.columns(2)

        with col1:

            language = st.selectbox(
                "Search Language",
                ["English", "Arabic"]
            )

        with col2:

            search_type = st.selectbox(
                "Retrieval Model",
                ["TF-IDF", "Semantic Search"]
            )

        query = st.text_input(
            "Search Query",
            placeholder=(
                "Example: Machine Learning"
                if language == "English"
                else "مثال: التعلم الآلي"
            )
        )

        top_k = st.slider(
            "Number of Results",
            min_value=1,
            max_value=20,
            value=5
        )

        search_clicked = st.button(
            "🔍 Search Papers",
            type="primary",
            use_container_width=True
        )

    # Execute search and save results in session state
    if search_clicked:

        if not query.strip():

            st.warning("Please enter a search query.")

            st.session_state.pop("search_results", None)

        else:

            engine = (
                tfidf_engine
                if search_type == "TF-IDF"
                else semantic_engine
            )

            with st.spinner("Searching academic papers..."):

                results = engine.search(
                    query=query,
                    language=language,
                    top_k=top_k
                )

            st.session_state["search_results"] = results
            st.session_state["search_method"] = search_type
            st.session_state["search_query"] = query
            st.session_state["search_language"] = language

    # Display saved search results
    if "search_results" in st.session_state:

        results = st.session_state["search_results"]
        method = st.session_state["search_method"]

        st.divider()

        st.header("Search Results")

        if results.empty:

            st.info(
                "No relevant documents found. "
                "Try different keywords."
            )

        else:

            document_label = "document" if len(results) == 1 else "documents"

            st.success(
                f"{len(results)} {document_label} retrieved using {method}."
            )

            for rank, (_, row) in enumerate(
                results.iterrows(),
                start=1
            ):

                with st.container(border=True):

                    col1, col2, col3 = st.columns([1, 2, 1])

                    with col1:

                        st.caption("RANK")
                        st.subheader(f"#{rank}")

                    with col2:

                        st.caption("DOCUMENT ID")
                        st.write(f"**{row['doc_id']}**")

                    with col3:

                        st.caption("SIMILARITY SCORE")

                        st.metric(
                            label="",
                            value=f"{row['similarity_score']:.4f}"
                        )

                    st.divider()

                    st.markdown("**Academic Abstract**")

                    st.write(row["text"])


# ==========================================
# Evaluation Page
# ==========================================

elif page == "Evaluation":

    st.title("📊 Search Engine Evaluation")

    st.markdown(
        '<p class="section-description">'
        'Evaluate and compare the performance of '
        'TF-IDF and Semantic Search.'
        '</p>',
        unsafe_allow_html=True
    )

    evaluation_method = st.selectbox(
        "Select Evaluation Method",
        ["TF-IDF", "Semantic Search"]
    )

    evaluation_df = (
        tfidf_eval
        if evaluation_method == "TF-IDF"
        else semantic_eval
    )

    st.subheader(f"{evaluation_method} Results")

    display_df = evaluation_df[
        [
            "query",
            "language",
            "retrieved_count",
            "judged_retrieved_count",
            "relevant_count",
            "relevant_retrieved_count",
            "precision",
            "recall",
            "f1_score"
        ]
    ].copy()

    display_df = display_df.rename(columns={
        "query": "Query",
        "language": "Language",
        "retrieved_count": "Retrieved",
        "judged_retrieved_count": "Judged Retrieved",
        "relevant_count": "Relevant",
        "relevant_retrieved_count": "Relevant Retrieved",
        "precision": "Judged Precision",
        "recall": "Recall",
        "f1_score": "F1-Score"
    })

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Judged Precision": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Recall": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "F1-Score": st.column_config.NumberColumn(
                format="%.2f"
            )
        }
    )

    st.caption(
        "Note: Precision is calculated over retrieved documents "
        "with available relevance judgments (Judged Precision). "
        "Recall is based on the known relevant documents."
    )

    st.divider()

    # ======================================
    # Search Engine Comparison
    # ======================================

    st.header("📈 Search Engine Comparison")

    comparison_query = st.selectbox(
        "Select Query to Compare",
        [
            "Artificial Intelligence - English",
            "Machine Learning - English",
            "التعلم الآلي - Arabic",
            "الذكاء الاصطناعي - Arabic"
        ]
    )

    selected_query, selected_language = (
        comparison_query.rsplit(" - ", 1)
    )

    tfidf_row = tfidf_eval[
        (tfidf_eval["query"] == selected_query) &
        (tfidf_eval["language"] == selected_language)
    ]

    semantic_row = semantic_eval[
        (semantic_eval["query"] == selected_query) &
        (semantic_eval["language"] == selected_language)
    ]

    if not tfidf_row.empty and not semantic_row.empty:

        metrics = [
            "precision",
            "recall",
            "f1_score"
        ]

        comparison_df = pd.DataFrame(
            [
                tfidf_row.iloc[0][metrics].to_dict(),
                semantic_row.iloc[0][metrics].to_dict()
            ],
            index=[
                "TF-IDF",
                "Semantic Search"
            ]
        )

        chart_df = (
            comparison_df
            .reset_index(names="Search Method")
            .melt(
                id_vars="Search Method",
                var_name="Metric",
                value_name="Score"
            )
        )

        chart_df["Metric"] = chart_df["Metric"].replace({
            "precision": "Judged Precision",
            "recall": "Recall",
            "f1_score": "F1-Score"
        })

        # Remove undefined metrics before plotting
        chart_df = chart_df.dropna(subset=["Score"])

        if chart_df.empty:

            st.info(
                "No defined evaluation metrics are available "
                "for this query."
            )

        else:

            chart = (
                alt.Chart(chart_df)
                .mark_bar()
                .encode(
                    x=alt.X(
                        "Metric:N",
                        title="Evaluation Metric",
                        axis=alt.Axis(labelAngle=0),
                        sort=["Judged Precision", "Recall", "F1-Score"]
                    ),
                    xOffset=alt.XOffset(
                        "Search Method:N"
                    ),
                    y=alt.Y(
                        "Score:Q",
                        title="Score",
                        scale=alt.Scale(domain=[0, 1])
                    ),
                    color=alt.Color(
                        "Search Method:N",
                        title="Search Method"
                    ),
                    tooltip=[
                        "Search Method",
                        "Metric",
                        alt.Tooltip(
                            "Score:Q",
                            format=".4f"
                        )
                    ]
                )
                .properties(height=400)
            )

            st.altair_chart(
                chart,
                use_container_width=True
            )

        st.caption(
            "Undefined metrics are excluded from the chart. "
            "Results depend on the available relevance judgments."
        )

    else:

        st.warning(
            "Evaluation data is not available for this query."
        )


# ==========================================
# Footer
# ==========================================

st.divider()

st.caption(
    "ResearchHub | Bilingual Academic Search Engine | "
    "Arabic & English Information Retrieval"
)

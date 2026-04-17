"""
Streamlit UI for Group Discussion Analyzer
===========================================

WHY STREAMLIT?
    - Pure Python — no HTML/CSS/JS needed
    - Built-in widgets (file upload, sliders, progress bars, tabs)
    - st.session_state persists results across reruns (Streamlit reruns the
      entire script on every user interaction, so we cache results there)
    - Works well with long-running ML tasks via st.spinner and progress callbacks

HOW STREAMLIT WORKS (important to understand):
    Every time the user clicks a button or changes an input, Streamlit RERUNS
    the entire app.py from top to bottom. This is unlike React/Vue where only
    components update. To avoid re-running the analysis on every interaction,
    we store results in st.session_state which persists across reruns.

RUN THIS WITH:
    streamlit run app.py
"""

import os
import tempfile
import traceback

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from analyzer import GDAnalyzer

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# Must be the first Streamlit call in the script
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="GD Evaluator",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — Configuration
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Configuration")
    st.caption("These settings are not stored anywhere and reset on page refresh.")

    hf_token = st.text_input(
        "HuggingFace Token",
        type="password",
        value=os.environ.get("HF_TOKEN", ""),
        help="Required for pyannote diarization. Get one at huggingface.co/settings/tokens"
    )

    num_speakers = st.number_input(
        "Number of speakers",
        min_value=1, max_value=10, value=2,
        help="How many participants are in the audio. Diarization works best when this is accurate."
    )

    topic = st.text_input(
        "Discussion topic",
        value="General Discussion",
        help="Used to score topic relevance via semantic similarity."
    )

    st.divider()
    st.markdown("""
    **Model stack:**
    - Diarization: `pyannote/speaker-diarization-3.1`
    - ASR: `faster-whisper base`
    - Text emotion: `j-hartmann/emotion-english-distilroberta-base`
    - Relevance: `all-MiniLM-L6-v2`
    - Audio emotion: librosa acoustic features
    """)

# ─────────────────────────────────────────────────────────────────────────────
# MAIN PAGE
# ─────────────────────────────────────────────────────────────────────────────

st.title("🎙️ Group Discussion Evaluator")
st.caption(
    "Upload an audio recording of a group discussion. "
    "The system identifies who spoke, what they said, how they felt, and scores each participant."
)

uploaded_file = st.file_uploader(
    "Upload audio file",
    type=["mp3", "wav", "m4a", "ogg", "flac", "webm"],
    help="Supports most common audio formats. Longer files take more time."
)

run_button = st.button("▶ Analyze", type="primary", disabled=uploaded_file is None)

# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS
# st.session_state stores results so they survive Streamlit reruns
# (e.g., when user clicks a tab, Streamlit reruns but we don't re-analyze)
# ─────────────────────────────────────────────────────────────────────────────

if run_button and uploaded_file:
    # Set token in environment so analyzer.py can read it
    os.environ["HF_TOKEN"] = hf_token

    # Save uploaded file to a temp path (Streamlit gives us a BytesIO object,
    # but pyannote and librosa need a real file path on disk)
    suffix = "." + uploaded_file.name.rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(uploaded_file.read())
        audio_path = f.name

    # UI progress elements
    progress_bar = st.progress(0.0, text="Starting...")
    status_text = st.empty()

    def update_progress(message: str, fraction: float):
        """
        Callback passed into GDAnalyzer.
        Called by the analyzer at each major step to update the UI.
        fraction is 0.0–1.0.
        """
        progress_bar.progress(fraction, text=message)
        status_text.text(message)

    try:
        # Load models once and cache them across Streamlit reruns.
        # @st.cache_resource persists the object for the lifetime of the server —
        # models (pyannote, Whisper, transformers) are each 200-500MB and take
        # 30-60s to load. Without caching, they reload on every Analyze click.
        @st.cache_resource
        def get_analyzer():
            return GDAnalyzer()

        analyzer = get_analyzer()
        analyzer.progress = update_progress  # Swap in the current progress callback
        results = analyzer.run(audio_path, num_speakers, topic)
        report = analyzer.generate_report(results, topic)

        # Store in session state so tabs can access results without re-running
        st.session_state['results'] = results
        st.session_state['report'] = report
        st.session_state['topic'] = topic

        status_text.success("Analysis complete!")
        progress_bar.progress(1.0, text="Done")

    except Exception as e:
        st.error(f"Analysis failed: {e}")
        st.code(traceback.format_exc())
        st.stop()
    finally:
        # Always clean up the temp file
        if os.path.exists(audio_path):
            os.unlink(audio_path)

# ─────────────────────────────────────────────────────────────────────────────
# RESULTS DISPLAY
# Only shown if results exist in session state
# ─────────────────────────────────────────────────────────────────────────────

if 'results' in st.session_state:
    results = st.session_state['results']
    report = st.session_state['report']
    saved_topic = st.session_state.get('topic', 'General Discussion')

    sorted_results = sorted(results.items(), key=lambda x: x[1]['final_score'], reverse=True)

    tab_summary, tab_detail, tab_emotions, tab_report = st.tabs([
        "📊 Summary", "👤 Per-Speaker", "💬 Emotions", "📄 Full Report"
    ])

    # ── Tab 1: Summary ───────────────────────────────────────────────────────
    with tab_summary:
        st.subheader("Speaker Rankings")

        # Metric cards — one per speaker
        cols = st.columns(len(results))
        for i, (sid, d) in enumerate(sorted_results):
            with cols[i]:
                rank_label = ["🥇", "🥈", "🥉"][i] if i < 3 else f"#{i+1}"
                st.metric(
                    label=f"{rank_label} {sid}",
                    value=f"{d['final_score']:.1f}/100",
                    delta=f"{d['total_speaking_time']:.0f}s · {d['word_count']} words"
                )

        st.divider()

        # Radar chart — shows all 4 score dimensions per speaker
        # WHY RADAR? It makes it easy to see which dimensions a speaker excels or struggles in
        st.subheader("Score Breakdown (Radar)")
        categories = ['Content Quality', 'Participation', 'Communication', 'Emotional IQ']

        fig_radar = go.Figure()
        colors = px.colors.qualitative.Set2
        for i, (sid, d) in enumerate(sorted_results):
            fig_radar.add_trace(go.Scatterpolar(
                r=[d['content_score'], d['participation_score'],
                   d['communication_score'], d['emotion_score']],
                theta=categories,
                fill='toself',
                name=sid,
                line_color=colors[i % len(colors)]
            ))

        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=True,
            height=450
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # Bar chart — final scores side by side
        st.subheader("Final Scores")
        score_df = pd.DataFrame([
            {'Speaker': sid, 'Final Score': d['final_score']}
            for sid, d in sorted_results
        ])
        fig_bar = px.bar(
            score_df, x='Speaker', y='Final Score',
            color='Speaker', range_y=[0, 100],
            text='Final Score', color_discrete_sequence=colors
        )
        fig_bar.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Tab 2: Per-Speaker Detail ─────────────────────────────────────────────
    with tab_detail:
        for sid, d in sorted_results:
            with st.expander(f"**{sid}** — {d['final_score']:.1f}/100", expanded=True):

                # Score breakdown metrics
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Content (35%)",       f"{d['content_score']:.0f}")
                c2.metric("Participation (25%)", f"{d['participation_score']:.0f}")
                c3.metric("Communication (25%)", f"{d['communication_score']:.0f}")
                c4.metric("Emotional IQ (15%)",  f"{d['emotion_score']:.0f}")

                st.write("")

                # Stats row
                s1, s2, s3 = st.columns(3)
                s1.info(f"**Speaking time:** {d['total_speaking_time']:.0f}s")
                s2.info(f"**Word count:** {d['word_count']}")
                s3.info(f"**Topic relevance:** {d['topic_relevance']:.1%}")

                # Feedback notes
                st.write("**Feedback:**")
                for note in d['explanations']:
                    if "Excellent" in note or "Good" in note:
                        st.success(f"✅ {note}")
                    elif any(w in note for w in ["Low", "High", "Poor", "Needs"]):
                        st.warning(f"⚠️ {note}")
                    else:
                        st.info(f"ℹ️ {note}")

                # Full transcript
                with st.expander("Show transcript"):
                    st.text_area(
                        label="",
                        value=d['all_text'],
                        height=150,
                        key=f"transcript_{sid}",
                        disabled=True
                    )

                # Segment-level emotion table
                with st.expander("Show segment-level analysis"):
                    seg_data = []
                    for s in d['segments']:
                        seg_data.append({
                            'Time': f"{s['start_time']:.1f}s–{s['end_time']:.1f}s",
                            'Text': s['transcript'][:80] + ('...' if len(s['transcript']) > 80 else ''),
                            'Audio emotion': s['audio_emotion'],
                            'Text emotion':  s['text_emotion'],
                            'Combined':      s['combined_emotion'],
                            'Confidence':    f"{s['combined_confidence']:.2f}"
                        })
                    st.dataframe(pd.DataFrame(seg_data), use_container_width=True)

    # ── Tab 3: Emotions ───────────────────────────────────────────────────────
    with tab_emotions:
        st.subheader("Emotion Distribution per Speaker")

        # Stacked bar chart comparing all speakers' emotion distributions
        all_emotions = set()
        for _, d in results.items():
            all_emotions |= set(d['emotion_distribution'].keys())
        all_emotions = sorted(all_emotions)

        emotion_matrix = pd.DataFrame({
            sid: [d['emotion_distribution'].get(e, 0) for e in all_emotions]
            for sid, d in sorted_results
        }, index=all_emotions)

        fig_stacked = px.bar(
            emotion_matrix.T.reset_index().rename(columns={'index': 'Speaker'}),
            x='Speaker',
            y=all_emotions,
            title="Emotion Distribution (stacked)",
            barmode='stack',
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        st.plotly_chart(fig_stacked, use_container_width=True)

        # Per-speaker pie charts
        st.subheader("Individual Emotion Profiles")
        pie_cols = st.columns(min(len(results), 3))
        for i, (sid, d) in enumerate(sorted_results):
            with pie_cols[i % 3]:
                emo_df = pd.DataFrame(
                    list(d['emotion_distribution'].items()),
                    columns=['Emotion', 'Proportion']
                ).sort_values('Proportion', ascending=False)

                fig_pie = px.pie(
                    emo_df, names='Emotion', values='Proportion',
                    title=sid,
                    color_discrete_sequence=px.colors.qualitative.Pastel
                )
                fig_pie.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig_pie, use_container_width=True)

        # Emotion confidence comparison
        st.subheader("Detection Confidence")
        conf_data = []
        for sid, d in sorted_results:
            conf_data.append({
                'Speaker': sid,
                'Audio': d['avg_audio_confidence'],
                'Text': d['avg_text_confidence'],
                'Combined': d['avg_combined_confidence']
            })
        conf_df = pd.DataFrame(conf_data)
        fig_conf = px.bar(
            conf_df.melt(id_vars='Speaker', var_name='Modality', value_name='Confidence'),
            x='Speaker', y='Confidence', color='Modality',
            barmode='group', range_y=[0, 1],
            title="Emotion Detection Confidence by Modality",
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        st.plotly_chart(fig_conf, use_container_width=True)

    # ── Tab 4: Full Report ────────────────────────────────────────────────────
    with tab_report:
        st.subheader("Full Analysis Report")
        st.text_area(
            label="",
            value=report,
            height=600,
            disabled=True
        )
        st.download_button(
            label="⬇️ Download Report (.txt)",
            data=report,
            file_name=f"gd_analysis_{saved_topic.replace(' ', '_')}.txt",
            mime="text/plain"
        )

else:
    # Placeholder state before any analysis
    st.info("Upload an audio file and click **Analyze** to get started.")
    st.markdown("""
    **What this tool does:**
    1. Identifies who spoke and when (speaker diarization)
    2. Transcribes what each person said (Whisper ASR)
    3. Detects emotional tone from voice + words (librosa + transformer)
    4. Scores each speaker on content, participation, communication, and emotional intelligence
    """)

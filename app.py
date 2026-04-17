"""
Streamlit UI for Group Discussion Analyzer v2
==============================================

NEW IN v2:
    - Fact-check toggle in sidebar
    - Summary tab: WPM, interruptions, filler count, vocab richness as metrics
    - Per-Speaker tab: grammar score, coherence, filler breakdown, fact check results
    - Emotions tab: sentiment trajectory line chart (valence over time per speaker)
    - New "🔤 Linguistics" tab: WPM comparison, filler words, grammar, vocab richness charts

HOW STREAMLIT WORKS (important for understanding the code):
    Every button click or widget change causes Streamlit to RERUN the entire
    script from top to bottom. To avoid re-running analysis on every tab click,
    we store results in st.session_state (persists across reruns).
    Models are cached with @st.cache_resource (persists for the server lifetime).
"""

import os
import tempfile
import traceback

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

from analyzer import GDAnalyzer, EMOTION_VALENCE

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="GD Evaluator v2",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Configuration")

    # Read token from Streamlit secrets (cloud deployment) or env var (local).
    # On Streamlit Community Cloud, set HF_TOKEN in App Settings → Secrets.
    _default_token = st.secrets.get("HF_TOKEN", os.environ.get("HF_TOKEN", ""))
    hf_token = st.text_input(
        "HuggingFace Token",
        type="password",
        value=_default_token,
        help="Required for pyannote diarization. Get one at huggingface.co/settings/tokens"
    )

    num_speakers = st.number_input(
        "Number of speakers", min_value=1, max_value=10, value=2
    )

    topic = st.text_input(
        "Discussion topic", value="General Discussion",
        help="Used for topic relevance and fact checking."
    )

    # Fact checking is optional because Wikipedia API calls add ~10-30s per speaker.
    # Disabled by default so users can opt in deliberately.
    fact_check = st.checkbox(
        "Enable fact checking (Wikipedia, slower)",
        value=False,
        help="Searches Wikipedia for key claims in each speaker's transcript. Adds ~10-30s."
    )

    st.divider()
    st.markdown("""
    **Model stack (v2):**
    - Diarization: `pyannote/speaker-diarization-3.1`
    - ASR: `faster-whisper base (int8)`
    - Text emotion: `j-hartmann/emotion-english-distilroberta-base`
    - Embeddings: `all-MiniLM-L6-v2`
    - Audio emotion: librosa acoustic features
    - Grammar: `language_tool_python` (LanguageTool)
    - Fact check: Wikipedia API
    """)

# ─────────────────────────────────────────────────────────────────────────────
# MAIN PAGE
# ─────────────────────────────────────────────────────────────────────────────

st.title("🎙️ Group Discussion Evaluator v2")
st.caption(
    "Upload a group discussion recording. "
    "The system scores each speaker on Content, Participation, Communication, and Emotional IQ — "
    "now with fluency, grammar, vocabulary richness, interruption detection, and sentiment trajectory."
)

uploaded_file = st.file_uploader(
    "Upload audio file",
    type=["mp3", "wav", "m4a", "ogg", "flac", "webm"],
)

run_button = st.button("▶ Analyze", type="primary", disabled=uploaded_file is None)

# ─────────────────────────────────────────────────────────────────────────────
# ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

if run_button and uploaded_file:
    os.environ["HF_TOKEN"] = hf_token

    suffix = "." + uploaded_file.name.rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(uploaded_file.read())
        audio_path = f.name

    progress_bar = st.progress(0.0, text="Starting...")
    status_text  = st.empty()

    def update_progress(message: str, fraction: float):
        progress_bar.progress(min(fraction, 1.0), text=message)
        status_text.text(message)

    try:
        # @st.cache_resource caches the GDAnalyzer instance for the server lifetime.
        # Models (pyannote, Whisper, transformers) take 30-60s to load.
        # Without caching they'd reload on every Analyze click.
        @st.cache_resource
        def get_analyzer():
            return GDAnalyzer()

        analyzer = get_analyzer()
        analyzer.progress = update_progress

        results = analyzer.run(audio_path, num_speakers, topic, fact_check=fact_check)
        report  = analyzer.generate_report(results, topic)

        st.session_state['results'] = results
        st.session_state['report']  = report
        st.session_state['topic']   = topic

        status_text.success("Analysis complete!")
        progress_bar.progress(1.0, text="Done")

    except Exception as e:
        st.error(f"Analysis failed: {e}")
        st.code(traceback.format_exc())
        st.stop()
    finally:
        if os.path.exists(audio_path):
            os.unlink(audio_path)

# ─────────────────────────────────────────────────────────────────────────────
# RESULTS
# ─────────────────────────────────────────────────────────────────────────────

if 'results' in st.session_state:
    results      = st.session_state['results']
    report       = st.session_state['report']
    saved_topic  = st.session_state.get('topic', 'General Discussion')
    sorted_results = sorted(results.items(), key=lambda x: x[1]['final_score'], reverse=True)
    colors = px.colors.qualitative.Set2

    # Five tabs — Linguistics is new in v2
    tab_summary, tab_detail, tab_emotions, tab_linguistics, tab_report = st.tabs([
        "📊 Summary", "👤 Per-Speaker", "💬 Emotions", "🔤 Linguistics", "📄 Report"
    ])

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 1: SUMMARY
    # Shows final scores + radar chart + key new metrics at a glance
    # ─────────────────────────────────────────────────────────────────────────
    with tab_summary:
        st.subheader("Speaker Rankings")

        # One metric card per speaker
        cols = st.columns(len(results))
        for i, (sid, d) in enumerate(sorted_results):
            medal = ["🥇","🥈","🥉"][i] if i < 3 else f"#{i+1}"
            with cols[i]:
                st.metric(f"{medal} {sid}", f"{d['final_score']:.1f}/100")
                st.caption(
                    f"{d['total_speaking_time']:.0f}s · "
                    f"{d['word_count']} words · "
                    f"{d['wpm']:.0f} WPM"
                )

        st.divider()
        col_left, col_right = st.columns(2)

        with col_left:
            # Radar chart: all 4 scoring dimensions per speaker
            # Good for spotting which dimension a speaker excels or struggles in
            st.subheader("Score Breakdown (Radar)")
            categories = ['Content', 'Participation', 'Communication', 'Emotional IQ']
            fig_radar = go.Figure()
            for i, (sid, d) in enumerate(sorted_results):
                fig_radar.add_trace(go.Scatterpolar(
                    r=[d['content_score'], d['participation_score'],
                       d['communication_score'], d['emotion_score']],
                    theta=categories, fill='toself', name=sid,
                    line_color=colors[i % len(colors)]
                ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                height=380
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        with col_right:
            # Final score bar chart
            st.subheader("Final Scores")
            score_df = pd.DataFrame([
                {'Speaker': sid, 'Score': d['final_score']}
                for sid, d in sorted_results
            ])
            fig_bar = px.bar(
                score_df, x='Speaker', y='Score', color='Speaker',
                range_y=[0, 100], text='Score',
                color_discrete_sequence=colors
            )
            fig_bar.update_traces(texttemplate='%{text:.1f}', textposition='outside')
            fig_bar.update_layout(height=380, showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)

        st.divider()

        # v2 NEW: Quick-view table of all new signals
        # Lets evaluators scan all speakers' linguistic metrics in one place
        st.subheader("Linguistic Metrics Summary")
        summary_rows = []
        for sid, d in sorted_results:
            summary_rows.append({
                'Speaker':         sid,
                'WPM':             f"{d['wpm']:.0f}",
                'Filler Words':    f"{d['filler_count']} ({d['filler_ratio']:.1%})",
                'Vocab Richness':  f"{d['vocab_richness']:.2f}",
                'Coherence':       f"{d['coherence_score']:.0f}/100",
                'Grammar':         f"{d['grammar_score']:.0f}/100 ({d['grammar_errors_per_100']:.1f} err/100w)",
                'Interruptions':   str(d['interruption_count']),
                'Fluency':         f"{d['fluency_score']:.0f}/100",
            })
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 2: PER-SPEAKER
    # Detailed breakdown per speaker with all v2 signals
    # ─────────────────────────────────────────────────────────────────────────
    with tab_detail:
        for sid, d in sorted_results:
            with st.expander(f"**{sid}** — {d['final_score']:.1f}/100", expanded=True):

                # Dimension scores
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Content (30%)",       f"{d['content_score']:.0f}")
                c2.metric("Participation (20%)", f"{d['participation_score']:.0f}")
                c3.metric("Communication (35%)", f"{d['communication_score']:.0f}")
                c4.metric("Emotional IQ (15%)",  f"{d['emotion_score']:.0f}")

                st.write("")

                # Stats row 1: basic counts
                s1, s2, s3, s4 = st.columns(4)
                s1.info(f"⏱ **Speaking time**\n\n{d['total_speaking_time']:.0f}s")
                s2.info(f"📝 **Word count**\n\n{d['word_count']}")
                s3.info(f"🚀 **WPM**\n\n{d['wpm']:.0f}")
                s4.info(f"🔁 **Interruptions**\n\n{d['interruption_count']}")

                # Stats row 2: v2 new metrics
                n1, n2, n3, n4 = st.columns(4)
                n1.metric("Vocabulary Richness (TTR)", f"{d['vocab_richness']:.2f}",
                          help="Unique words / total words. >0.6 = rich vocabulary.")
                n2.metric("Fluency Score", f"{d['fluency_score']:.0f}/100",
                          help="Combines WPM (ideal 120-150) and filler ratio.")
                n3.metric("Grammar Score", f"{d['grammar_score']:.0f}/100",
                          help=f"{d['grammar_errors_per_100']:.1f} errors per 100 words")
                n4.metric("Sentence Coherence", f"{d['coherence_score']:.0f}/100",
                          help="Semantic similarity between consecutive sentences.")

                # Topic relevance progress bar
                st.write(f"**Topic Relevance:** {d['topic_relevance']:.1%}")
                st.progress(min(d['topic_relevance'], 1.0))

                st.write("")

                # Feedback notes with colour coding
                st.write("**Feedback:**")
                for note in d['explanations']:
                    if any(w in note for w in ["Excellent", "Good"]):
                        st.success(f"✅ {note}")
                    elif any(w in note for w in ["Low", "High", "slow", "fast", "issues", "Off", "Interrupted", "Under", "Over"]):
                        st.warning(f"⚠️ {note}")
                    else:
                        st.info(f"ℹ️ {note}")

                # Filler word breakdown
                # Shows exactly how many fillers were found and what ratio they represent
                with st.expander(f"🗣 Filler Words — {d['filler_count']} found ({d['filler_ratio']:.1%})"):
                    if d['filler_count'] > 0:
                        import re as _re
                        from analyzer import FILLER_PATTERNS
                        text_lower = d['all_text'].lower()
                        filler_breakdown = {}
                        for pattern in FILLER_PATTERNS:
                            label = pattern.replace(r'\b', '').replace('+', '+').replace('\\', '')
                            cnt = len(_re.findall(pattern, text_lower))
                            if cnt > 0:
                                filler_breakdown[label] = cnt
                        if filler_breakdown:
                            fb_df = pd.DataFrame(
                                list(filler_breakdown.items()),
                                columns=['Filler', 'Count']
                            ).sort_values('Count', ascending=False)
                            fig_fill = px.bar(
                                fb_df, x='Filler', y='Count',
                                color='Count', color_continuous_scale='Reds',
                                title="Filler Word Breakdown"
                            )
                            st.plotly_chart(fig_fill, use_container_width=True)
                    else:
                        st.success("No significant filler words detected!")

                # Fact check results (shown only if fact checking was enabled)
                if d['fact_results']:
                    with st.expander("🔍 Fact Check Results (Wikipedia)"):
                        st.caption(
                            "⚠️ This checks if the *topic* of a claim appears in Wikipedia — "
                            "not whether the claim itself is accurate."
                        )
                        for item in d['fact_results']:
                            icon = "✅" if item['found_in_wiki'] else ("❓" if item['found_in_wiki'] is None else "❌")
                            st.write(f"{icon} **Claim:** {item['claim']}")
                            if item['wiki_articles']:
                                st.caption(f"   Found in: {', '.join(item['wiki_articles'])}")

                # Full transcript
                with st.expander("📄 Show full transcript"):
                    st.text_area("", d['all_text'], height=150,
                                 key=f"transcript_{sid}", disabled=True)

                # Segment-level table
                with st.expander("🔬 Segment-level analysis"):
                    seg_rows = [{
                        'Time':           f"{s['start_time']:.1f}s–{s['end_time']:.1f}s",
                        'Text':           s['transcript'][:70] + ('…' if len(s['transcript']) > 70 else ''),
                        'Audio emotion':  s['audio_emotion'],
                        'Text emotion':   s['text_emotion'],
                        'Combined':       s['combined_emotion'],
                        'Valence':        f"{s['valence']:+.1f}",
                        'Confidence':     f"{s['combined_confidence']:.2f}",
                    } for s in d['segments']]
                    st.dataframe(pd.DataFrame(seg_rows), use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 3: EMOTIONS
    # Emotion distribution + v2 sentiment trajectory line chart
    # ─────────────────────────────────────────────────────────────────────────
    with tab_emotions:

        # v2 NEW: Sentiment trajectory — valence over time per speaker
        # Shows HOW a speaker's emotional state changed during the discussion.
        # Valence scale: -2 (angry) to +2 (joyful). 0 = neutral.
        st.subheader("Sentiment Trajectory (Valence over Time)")
        st.caption(
            "Valence is a numeric encoding of emotion: "
            "joy=+2, surprise=+0.5, neutral=0, disgust=-1, sadness/fear=-1.5, anger=-2. "
            "Tracks how each speaker's emotional state evolved over the discussion."
        )

        fig_traj = go.Figure()
        for i, (sid, d) in enumerate(sorted_results):
            traj = d['sentiment_trajectory']
            if traj:
                times    = [t['time'] for t in traj]
                valences = [t['valence'] for t in traj]
                emotions_list = [t['emotion'] for t in traj]

                # Smooth the line slightly for readability (rolling mean of 3)
                smoothed = pd.Series(valences).rolling(window=3, min_periods=1, center=True).mean().tolist()

                fig_traj.add_trace(go.Scatter(
                    x=times, y=smoothed,
                    mode='lines+markers',
                    name=sid,
                    line=dict(color=colors[i % len(colors)], width=2),
                    marker=dict(size=6),
                    hovertemplate=(
                        f"<b>{sid}</b><br>"
                        "Time: %{x:.1f}s<br>"
                        "Valence: %{y:.2f}<br>"
                        "<extra></extra>"
                    )
                ))

        # Add reference lines for emotion zones
        fig_traj.add_hline(y=0, line_dash="dot", line_color="gray", annotation_text="Neutral")
        fig_traj.add_hline(y=1, line_dash="dot", line_color="green", opacity=0.3, annotation_text="Positive")
        fig_traj.add_hline(y=-1, line_dash="dot", line_color="red", opacity=0.3, annotation_text="Negative")

        fig_traj.update_layout(
            xaxis_title="Time (seconds)",
            yaxis_title="Emotional Valence",
            yaxis=dict(range=[-2.5, 2.5]),
            height=400,
            legend_title="Speaker"
        )
        st.plotly_chart(fig_traj, use_container_width=True)

        st.divider()

        # Existing: emotion distribution stacked bar
        st.subheader("Emotion Distribution (All Speakers)")
        all_emotions = sorted(set(
            e for _, d in results.items() for e in d['emotion_distribution']
        ))
        matrix_data = {
            sid: [d['emotion_distribution'].get(e, 0) for e in all_emotions]
            for sid, d in sorted_results
        }
        matrix_df = pd.DataFrame(matrix_data, index=all_emotions)

        fig_stacked = px.bar(
            matrix_df.T.reset_index().rename(columns={'index': 'Speaker'}),
            x='Speaker', y=all_emotions, barmode='stack',
            title="Emotion Mix per Speaker",
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        st.plotly_chart(fig_stacked, use_container_width=True)

        # Per-speaker pie charts
        st.subheader("Individual Emotion Profiles")
        pie_cols = st.columns(min(len(results), 3))
        for i, (sid, d) in enumerate(sorted_results):
            emo_df = pd.DataFrame(
                list(d['emotion_distribution'].items()),
                columns=['Emotion', 'Proportion']
            ).sort_values('Proportion', ascending=False)
            fig_pie = px.pie(
                emo_df, names='Emotion', values='Proportion', title=sid,
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig_pie.update_traces(textposition='inside', textinfo='percent+label')
            with pie_cols[i % 3]:
                st.plotly_chart(fig_pie, use_container_width=True)

        # Detection confidence comparison
        st.subheader("Emotion Detection Confidence")
        conf_rows = [
            {'Speaker': sid, 'Audio': d['avg_audio_confidence'],
             'Text': d['avg_text_confidence'], 'Combined': d['avg_combined_confidence']}
            for sid, d in sorted_results
        ]
        conf_df = pd.DataFrame(conf_rows).melt(
            id_vars='Speaker', var_name='Modality', value_name='Confidence'
        )
        fig_conf = px.bar(
            conf_df, x='Speaker', y='Confidence', color='Modality',
            barmode='group', range_y=[0, 1],
            title="Confidence by Modality (Audio vs Text vs Combined)",
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        st.plotly_chart(fig_conf, use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 4: LINGUISTICS (new in v2)
    # Detailed comparison charts for all 7 new linguistic signals
    # ─────────────────────────────────────────────────────────────────────────
    with tab_linguistics:
        st.subheader("🔤 Linguistic Analysis (v2 Features)")

        col_a, col_b = st.columns(2)

        # WPM gauge chart per speaker
        # Reference bands: green = ideal (120-150), yellow = acceptable, red = poor
        with col_a:
            st.write("**Speaking Pace (Words per Minute)**")
            st.caption("Ideal range: 120–150 WPM (natural conversational speed)")
            wpm_data = [{'Speaker': sid, 'WPM': d['wpm']} for sid, d in sorted_results]
            wpm_df = pd.DataFrame(wpm_data)

            fig_wpm = go.Figure()
            # Add colour-coded reference zones
            fig_wpm.add_hrect(y0=120, y1=150, fillcolor="green", opacity=0.1,
                              annotation_text="Ideal zone")
            fig_wpm.add_hrect(y0=100, y1=120, fillcolor="yellow", opacity=0.1)
            fig_wpm.add_hrect(y0=150, y1=180, fillcolor="yellow", opacity=0.1)
            for i, row in wpm_df.iterrows():
                fig_wpm.add_trace(go.Bar(
                    x=[row['Speaker']], y=[row['WPM']],
                    name=row['Speaker'],
                    marker_color=colors[i % len(colors)],
                    text=[f"{row['WPM']:.0f}"], textposition='outside'
                ))
            fig_wpm.update_layout(showlegend=False, height=350,
                                   yaxis_title="WPM", yaxis=dict(range=[0, 220]))
            st.plotly_chart(fig_wpm, use_container_width=True)

        # Fluency score (WPM + fillers combined)
        with col_b:
            st.write("**Fluency Score (WPM + Filler Ratio)**")
            st.caption("Combines speaking pace and filler word frequency into one score.")
            fluency_data = [
                {'Speaker': sid, 'Fluency': d['fluency_score'],
                 'WPM component': min(100, d['fluency_score']),
                 'Filler penalty': 100 - d['filler_ratio'] * 500}
                for sid, d in sorted_results
            ]
            fig_fluency = px.bar(
                pd.DataFrame(fluency_data), x='Speaker', y='Fluency',
                color='Speaker', range_y=[0, 100],
                text='Fluency', color_discrete_sequence=colors
            )
            fig_fluency.update_traces(texttemplate='%{text:.0f}', textposition='outside')
            fig_fluency.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig_fluency, use_container_width=True)

        col_c, col_d = st.columns(2)

        # Filler words — grouped bar showing count per speaker
        with col_c:
            st.write("**Filler Words Count**")
            st.caption("Lower is better. High filler usage signals disfluency or nervousness.")
            import re as _re
            from analyzer import FILLER_PATTERNS

            # Build per-speaker, per-filler counts for a grouped bar chart
            filler_rows = []
            for sid, d in sorted_results:
                text_lower = d['all_text'].lower()
                for pattern in FILLER_PATTERNS:
                    label = pattern.replace(r'\b','').replace('+','').replace('\\','')
                    cnt = len(_re.findall(pattern, text_lower))
                    if cnt > 0:
                        filler_rows.append({'Speaker': sid, 'Filler': label, 'Count': cnt})

            if filler_rows:
                fig_fillers = px.bar(
                    pd.DataFrame(filler_rows), x='Filler', y='Count', color='Speaker',
                    barmode='group', title="Filler Words by Type",
                    color_discrete_sequence=colors
                )
                st.plotly_chart(fig_fillers, use_container_width=True)
            else:
                st.success("No significant filler words detected across any speaker!")

        # Vocabulary richness (TTR)
        with col_d:
            st.write("**Vocabulary Richness (Type-Token Ratio)**")
            st.caption("Unique words / Total words. Higher = more diverse vocabulary. >0.6 = excellent.")
            vocab_data = [
                {'Speaker': sid, 'TTR': d['vocab_richness']}
                for sid, d in sorted_results
            ]
            fig_vocab = px.bar(
                pd.DataFrame(vocab_data), x='Speaker', y='TTR',
                color='Speaker', range_y=[0, 1],
                text='TTR', color_discrete_sequence=colors
            )
            fig_vocab.update_traces(texttemplate='%{text:.2f}', textposition='outside')
            # Add reference line at 0.6 (good vocabulary threshold)
            fig_vocab.add_hline(y=0.6, line_dash="dot", line_color="green",
                                 annotation_text="Good threshold (0.6)")
            fig_vocab.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig_vocab, use_container_width=True)

        col_e, col_f = st.columns(2)

        # Grammar score comparison
        with col_e:
            st.write("**Grammar Score**")
            st.caption("Based on LanguageTool error count. Fewer errors = higher score.")

            grammar_data = []
            for sid, d in sorted_results:
                grammar_data.append({
                    'Speaker':         sid,
                    'Score (0-100)':   d['grammar_score'],
                    'Errors/100 words': d['grammar_errors_per_100']
                })
            gram_df = pd.DataFrame(grammar_data)

            fig_gram = go.Figure()
            for i, row in gram_df.iterrows():
                fig_gram.add_trace(go.Bar(
                    x=[row['Speaker']],
                    y=[row['Score (0-100)']],
                    name=row['Speaker'],
                    marker_color=colors[i % len(colors)],
                    text=[f"{row['Score (0-100)']:.0f} ({row['Errors/100 words']:.1f} err)"],
                    textposition='outside'
                ))
            fig_gram.update_layout(
                showlegend=False, height=350,
                yaxis_title="Grammar Score", yaxis=dict(range=[0, 110])
            )
            st.plotly_chart(fig_gram, use_container_width=True)

        # Sentence coherence + interruptions side by side
        with col_f:
            st.write("**Sentence Coherence + Interruptions**")
            st.caption(
                "Coherence = how logically connected sentences are (higher = better). "
                "Interruptions = how many times they cut off other speakers (lower = better)."
            )
            coh_data = [
                {'Speaker': sid, 'Coherence': d['coherence_score'],
                 'Interruptions (×10)': d['interruption_count'] * 10}
                for sid, d in sorted_results
            ]
            fig_coh = px.bar(
                pd.DataFrame(coh_data).melt(id_vars='Speaker'),
                x='Speaker', y='value', color='variable',
                barmode='group',
                labels={'value': 'Score', 'variable': 'Metric'},
                color_discrete_map={
                    'Coherence': colors[0],
                    'Interruptions (×10)': colors[1]
                },
                height=350
            )
            st.plotly_chart(fig_coh, use_container_width=True)

        # Fact check summary (only if enabled)
        if fact_check:
            st.divider()
            st.subheader("🔍 Fact Check Results")
            st.caption(
                "Checks if the *topic* of key claims appears in Wikipedia. "
                "This is topic verification, not claim verification."
            )
            any_results = any(d['fact_results'] for _, d in sorted_results)
            if any_results:
                for sid, d in sorted_results:
                    if d['fact_results']:
                        st.write(f"**{sid}**")
                        for item in d['fact_results']:
                            icon = "✅" if item['found_in_wiki'] else (
                                "❓" if item['found_in_wiki'] is None else "❌"
                            )
                            status = "Found in Wikipedia" if item['found_in_wiki'] else "Not found"
                            with st.container():
                                st.write(f"{icon} {status}: *{item['claim'][:100]}*")
                                if item['wiki_articles']:
                                    st.caption(f"Articles: {', '.join(item['wiki_articles'])}")
            else:
                st.info("No factual claims were extracted from the transcripts.")

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 5: FULL REPORT
    # ─────────────────────────────────────────────────────────────────────────
    with tab_report:
        st.subheader("Full Analysis Report")
        st.text_area("", report, height=600, disabled=True)
        st.download_button(
            "⬇️ Download Report (.txt)",
            data=report,
            file_name=f"gd_analysis_{saved_topic.replace(' ', '_')}.txt",
            mime="text/plain"
        )

else:
    st.info("Upload an audio file and click **▶ Analyze** to get started.")
    st.markdown("""
    **What's new in v2:**
    - 🗣 **Fluency score** — Words per minute + filler word detection
    - 📖 **Vocabulary richness** — Type-Token Ratio measures word diversity
    - 🔗 **Sentence coherence** — Are arguments logically connected?
    - ✍️ **Grammar scoring** — LanguageTool errors per 100 words
    - ⚡ **Interruption detection** — Who interrupted whom and how often
    - 📈 **Sentiment trajectory** — How emotion changed over time (line chart)
    - 🔍 **Fact checking** — Wikipedia verification of key claims (optional)
    """)

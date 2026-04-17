"""
Group Discussion Analyzer — Core Pipeline v2
=============================================

WHAT'S NEW IN v2 vs v1:
    1. Interruption detection   — overlapping diarization segments → penalty in Communication
    2. Vocabulary richness      — Type-Token Ratio (unique/total words) → added to Content
    3. Filler word detection    — regex counts um/uh/like/you know etc. → penalty in Communication
    4. Fluency score            — combines WPM (ideal 120-150) + filler ratio → in Communication
    5. Sentence coherence       — cosine similarity between consecutive sentences → in Content
    6. Grammar scoring          — language_tool_python error count per 100 words → in Communication
    7. Speaking pace (WPM)      — words per minute, displayed in UI and used in Fluency
    8. Sentiment trajectory     — per-segment emotion stored with timestamps → line chart in UI
    9. Fact checking            — Wikipedia search for key claims in transcript → displayed in UI

UPDATED SCORING WEIGHTS:
    Content Quality   30%  (was 35%) — volume + relevance + vocabulary richness + coherence
    Participation     20%  (was 25%) — speaking time balance
    Communication     35%  (was 25%) — fluency + grammar + segment clarity + interruption penalty
    Emotional IQ      15%  (unchanged)

PIPELINE FLOW (unchanged):
    Audio → Diarization (WHO) + Transcription (WHAT) → Alignment → Emotion Fusion → Scoring → Report
"""

import os
import re
import torch
import warnings
import numpy as np
import traceback
from datetime import datetime
from collections import Counter, defaultdict

import librosa
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline
from transformers import pipeline as hf_pipeline
from sentence_transformers import SentenceTransformer, util

warnings.filterwarnings('ignore')

# ── PyTorch 2.6+ compatibility patch ─────────────────────────────────────────
# lightning_fabric (used by pyannote) explicitly passes weights_only=True to
# torch.load. pyannote 3.x checkpoints embed custom Python classes, which
# weights_only=True rejects. We force weights_only=False since pyannote/HF
# models are trusted. This patch runs before any model loads.
_orig_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _orig_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

HF_TOKEN = os.environ.get("HF_TOKEN", "")

# Emotion → valence mapping for sentiment trajectory charts.
# Maps discrete emotion labels to a -2 to +2 scale (negative → positive).
EMOTION_VALENCE = {
    'joy': 2.0, 'surprise': 0.5, 'neutral': 0.0,
    'disgust': -1.0, 'sadness': -1.5, 'fear': -1.5, 'anger': -2.0
}

# Filler words to detect in transcripts.
# These are words/phrases that add no meaning and signal disfluency.
FILLER_PATTERNS = [
    r'\bum+\b', r'\buh+\b', r'\blike\b', r'\byou know\b',
    r'\bbasically\b', r'\bliterally\b', r'\bkind of\b',
    r'\bsort of\b', r'\bi mean\b', r'\bright\b', r'\bokay so\b',
]


# ─────────────────────────────────────────────────────────────────────────────
# AUDIO EMOTION DETECTOR (unchanged from v1)
# ─────────────────────────────────────────────────────────────────────────────

class AudioEmotionDetector:
    """
    Classifies emotion from raw audio using hand-crafted acoustic features.
    See v1 comments for full explanation of each feature.

    Features: MFCC, Spectral Centroid, ZCR, RMS Energy, Tempo.
    Rule-based thresholds map feature values to 7 emotion classes.
    """

    def __init__(self):
        self.emotion_labels = ['neutral', 'joy', 'sadness', 'anger', 'fear', 'surprise', 'disgust']

    def _neutral_result(self):
        return 'neutral', 0.5, {
            'neutral': 0.7, 'joy': 0.05, 'sadness': 0.05, 'anger': 0.05,
            'fear': 0.05, 'surprise': 0.05, 'disgust': 0.05
        }

    def _extract_features(self, audio_file: str, start_time: float, duration: float):
        y, sr = librosa.load(audio_file, offset=start_time, duration=duration, sr=16000)
        if len(y) < sr * 0.5:
            return self._neutral_result()

        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)
        zcr = librosa.feature.zero_crossing_rate(y)
        rms = librosa.feature.rms(y=y)
        try:
            tempo = librosa.beat.tempo(y=y, sr=sr)[0] if len(y) > sr else 120.0
        except Exception:
            tempo = 120.0

        energy = float(np.mean(rms))
        pitch_mean = float(np.mean(spectral_centroids))
        pitch_var = float(np.std(spectral_centroids))
        zcr_mean = float(np.mean(zcr))
        energy_norm = min(1.0, energy * 10)
        pitch_var_norm = min(1.0, pitch_var / 1000)

        scores = {'neutral': 0.3, 'joy': 0.0, 'sadness': 0.0,
                  'anger': 0.0, 'fear': 0.0, 'surprise': 0.0, 'disgust': 0.0}

        if energy > 0.05 and pitch_mean > 1200 and tempo > 100:
            scores['joy'] = min(0.9, energy_norm*0.3 + (pitch_mean/2000)*0.4 + (tempo/200)*0.3)
        if energy < 0.06 and pitch_mean < 800 and tempo < 100:
            scores['sadness'] = min(0.8, (1-energy_norm)*0.4 + (1-pitch_mean/1000)*0.3 + (1-tempo/200)*0.3)
        if energy > 0.08 and pitch_var > 400 and tempo > 110:
            scores['anger'] = min(0.9, energy_norm*0.4 + pitch_var_norm*0.3 + (tempo/200)*0.3)
        if energy > 0.06 and pitch_var > 600 and zcr_mean > 0.1:
            scores['fear'] = min(0.8, energy_norm*0.3 + pitch_var_norm*0.4 + zcr_mean*0.3)
        if energy > 0.07 and pitch_var > 500:
            scores['surprise'] = min(0.75, energy_norm*0.4 + pitch_var_norm*0.4 + (tempo/200)*0.2)
        if 0.06 < energy < 0.07 and 900 < pitch_mean < 1200:
            scores['disgust'] = min(0.7, (1-energy_norm)*0.3 + (pitch_mean/1500)*0.4 + zcr_mean*0.3)

        dominant = max(scores, key=scores.get)
        confidence = scores[dominant]
        if confidence < 0.4:
            dominant, confidence = 'neutral', 0.6
            scores['neutral'] = 0.6

        total = sum(scores.values())
        return dominant, confidence, {k: v/total for k, v in scores.items()}

    def predict(self, audio_file: str, start_time: float, duration: float):
        try:
            return self._extract_features(audio_file, start_time, duration)
        except Exception:
            return self._neutral_result()


# ─────────────────────────────────────────────────────────────────────────────
# TEXT EMOTION DETECTOR (unchanged from v1, predict_batch already added)
# ─────────────────────────────────────────────────────────────────────────────

class TextEmotionDetector:
    """
    Classifies emotion from text using j-hartmann/emotion-english-distilroberta-base.
    predict_batch() processes all segments in one forward pass for speed.
    Falls back to keyword matching if the model fails to load.
    """

    def __init__(self):
        self.emotion_labels = ['sadness', 'joy', 'anger', 'fear', 'surprise', 'disgust', 'neutral']
        self.classifier = None
        self._load_model()

    def _load_model(self):
        try:
            print("Loading text emotion model...")
            self.classifier = hf_pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                device=0 if torch.cuda.is_available() else -1,
                token=HF_TOKEN
            )
            print("Text emotion model loaded.")
        except Exception as e:
            print(f"Text emotion model failed: {e}. Using keyword fallback.")

    def _keyword_fallback(self, text: str):
        text_lower = text.lower()
        keywords = {
            'joy':      ['happy', 'joy', 'great', 'amazing', 'wonderful', 'excellent', 'excited'],
            'sadness':  ['sad', 'unhappy', 'depressed', 'terrible', 'awful', 'cry', 'disappointed'],
            'anger':    ['angry', 'mad', 'furious', 'annoyed', 'frustrated', 'rage', 'hate'],
            'fear':     ['afraid', 'scared', 'worried', 'anxious', 'nervous', 'terrified'],
            'surprise': ['surprised', 'shocked', 'amazed', 'astonished', 'wow', 'unbelievable'],
            'disgust':  ['disgusting', 'revolting', 'gross', 'horrible', 'nasty'],
        }
        scores = {e: sum(text_lower.count(kw) for kw in kws) for e, kws in keywords.items()}
        scores['neutral'] = 1
        dominant = max(scores, key=scores.get)
        confidence = 0.6 if dominant == 'neutral' else min(0.85, scores[dominant]*0.2+0.5)
        total = sum(scores.values())
        return dominant, confidence, {e: s/total for e, s in scores.items()}

    def _parse_results(self, results: list):
        mapping = {'sadness': 'sadness', 'joy': 'joy', 'love': 'joy',
                   'anger': 'anger', 'fear': 'fear', 'surprise': 'surprise',
                   'disgust': 'disgust', 'neutral': 'neutral'}
        best = max(results, key=lambda x: x['score'])
        emotion = mapping.get(best['label'].lower(), 'neutral')
        confidence = min(best['score'], 0.9)
        probs = {}
        for r in results:
            mapped = mapping.get(r['label'].lower(), 'neutral')
            probs[mapped] = probs.get(mapped, 0) + r['score']
        for e in self.emotion_labels:
            probs.setdefault(e, 0.01)
        total = sum(probs.values())
        return emotion, confidence, {k: v/total for k, v in probs.items()}

    def predict(self, text: str):
        if not text or not text.strip():
            return 'neutral', 0.7, {'neutral': 1.0}
        if self.classifier is None:
            return self._keyword_fallback(text)
        try:
            results = self.classifier(text[:512], return_all_scores=True)[0]
            return self._parse_results(results)
        except Exception:
            return self._keyword_fallback(text)

    def predict_batch(self, texts: list):
        """
        Batch inference: 5-10x faster than looping predict().
        The transformer processes all texts in one forward pass (batch_size=16).
        Falls back to per-text prediction if batching fails.
        """
        if not texts:
            return []
        if self.classifier is None:
            return [self._keyword_fallback(t) for t in texts]
        try:
            batch = self.classifier(texts, return_all_scores=True, batch_size=16)
            return [self._parse_results(r) for r in batch]
        except Exception:
            return [self.predict(t) for t in texts]


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ANALYZER PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

class GDAnalyzer:
    """
    Orchestrates the full v2 analysis pipeline.

    NEW IN v2:
    - _load_grammar_tool()     : lazy-loads language_tool_python server
    - _vocabulary_richness()   : Type-Token Ratio
    - _count_fillers()         : regex filler word detection
    - _speaking_pace()         : words per minute
    - _fluency_score()         : WPM + filler ratio → 0-100
    - _sentence_coherence()    : consecutive sentence similarity → 0-100
    - _grammar_score()         : LanguageTool errors per 100 words → 0-100
    - _detect_interruptions()  : diarization overlap detection
    - _fact_check()            : Wikipedia claim verification
    - evaluate_speakers()      : updated with all new signals and new weights
    """

    def __init__(self, progress_callback=None):
        self.audio_emotion = AudioEmotionDetector()
        self.text_emotion = TextEmotionDetector()

        # Lazy-loaded models (loaded on first use to avoid startup cost)
        self.sentence_model = None
        self.diarization_pipeline = None
        self.asr_model = None
        self._grammar_tool = None       # language_tool_python server
        self._grammar_tool_loaded = False  # Flag to avoid retrying failed loads

        self.progress = progress_callback or (lambda msg, pct: print(f"[{pct:.0%}] {msg}"))

    # ── Model Loaders ─────────────────────────────────────────────────────────

    def _load_sentence_model(self):
        """
        all-MiniLM-L6-v2: 22M-param sentence transformer.
        Encodes sentences into 384-dim vectors for semantic similarity.
        Used for: topic relevance scoring + sentence coherence.
        Loading once and reusing is key — it takes ~3s to load.
        """
        if self.sentence_model is None:
            print("Loading sentence transformer (all-MiniLM-L6-v2)...")
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')

    def _load_diarization(self):
        if self.diarization_pipeline is None:
            self.progress("Loading diarization model (pyannote 3.1)...", 0.1)
            token = os.environ.get("HF_TOKEN", HF_TOKEN)
            if not token:
                raise ValueError("HF_TOKEN not set. Run: export HF_TOKEN=hf_...")
            self.diarization_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=token
            )
            if self.diarization_pipeline is None:
                raise RuntimeError(
                    "Pipeline.from_pretrained returned None. "
                    "Accept model terms at hf.co/pyannote/speaker-diarization-3.1"
                )
            self.diarization_pipeline.to(
                torch.device("cuda" if torch.cuda.is_available() else "cpu")
            )
            self.progress("Diarization model loaded.", 0.15)

    def _load_asr(self):
        if self.asr_model is None:
            self.progress("Loading faster-whisper (base, int8)...", 0.15)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "int8" if device == "cpu" else "float16"
            self.asr_model = WhisperModel("base", device=device, compute_type=compute_type)
            self.progress("Whisper model loaded.", 0.2)

    def _load_grammar_tool(self):
        """
        language_tool_python wraps LanguageTool — a Java-based grammar checker.
        On first call it downloads a ~200MB Java server to your home directory.
        Subsequent calls reuse the cached server (fast).

        WHY JAVA-BASED?
            LanguageTool is the most accurate open-source grammar checker.
            It uses context-aware rules, not just pattern matching.

        Returns the tool instance or None if unavailable (graceful fallback).
        """
        if self._grammar_tool_loaded:
            return self._grammar_tool
        self._grammar_tool_loaded = True
        try:
            import language_tool_python
            print("Loading LanguageTool grammar checker (downloads ~200MB on first use)...")
            self._grammar_tool = language_tool_python.LanguageTool('en-US')
            print("Grammar tool ready.")
        except Exception as e:
            print(f"Grammar tool unavailable: {e}. Grammar score will be neutral (75).")
            self._grammar_tool = None
        return self._grammar_tool

    # ── Audio Conversion ──────────────────────────────────────────────────────

    def _to_wav(self, audio_path: str) -> str:
        """
        Convert any audio format to 16kHz mono WAV.
        soundfile (used by torchaudio) only handles uncompressed formats.
        MP3/M4A/OGG uploads crash with 'Unspecified internal error' without this.
        """
        if audio_path.lower().endswith('.wav'):
            return audio_path
        from pydub import AudioSegment
        self.progress("Converting audio to WAV...", 0.22)
        audio = AudioSegment.from_file(audio_path)
        audio = audio.set_frame_rate(16000).set_channels(1)
        wav_path = audio_path.rsplit('.', 1)[0] + '_converted.wav'
        audio.export(wav_path, format='wav')
        return wav_path

    # ── Steps 1 & 2: Diarization + Transcription ─────────────────────────────

    def diarize_and_transcribe(self, audio_path: str):
        self._load_diarization()
        self._load_asr()
        wav_path = self._to_wav(audio_path)

        self.progress("Running speaker diarization...", 0.25)
        diarization = self.diarization_pipeline(wav_path)

        self.progress("Transcribing audio (faster-whisper)...", 0.4)
        segments_gen, _ = self.asr_model.transcribe(
            wav_path, word_timestamps=True, language="en"
        )
        transcription_segments = [
            {"start": s.start, "end": s.end, "text": s.text.strip()}
            for s in segments_gen
        ]

        self.progress("Diarization and transcription complete.", 0.5)
        return diarization, transcription_segments, wav_path

    # ── Step 3: Alignment ─────────────────────────────────────────────────────

    def align_segments(self, diarization, transcription_segments: list):
        """
        Merge WHO-spoke-WHEN (diarization) with WHAT-was-said (transcription).
        For each diarization turn, collect transcription segments overlapping by >0.5s.
        """
        diar_turns = sorted(
            diarization.itertracks(yield_label=True),
            key=lambda x: x[0].start
        )
        combined = []
        for turn, _, speaker in diar_turns:
            start, end = turn.start, turn.end
            if end - start < 1.0:
                continue
            text_parts = [
                seg['text'] for seg in transcription_segments
                if min(seg['end'], end) - max(seg['start'], start) > 0.5
            ]
            combined.append({
                "start":    round(start, 2),
                "end":      round(end, 2),
                "duration": round(end - start, 2),
                "speaker":  speaker,
                "text":     " ".join(text_parts).strip() or "[No speech detected]"
            })
        return combined

    # ── Step 4: Emotion Analysis ──────────────────────────────────────────────

    def analyze_emotions(self, segments: list, audio_path: str):
        """
        Fuse audio emotion (librosa) and text emotion (transformer) per segment.
        Audio weight 0.6, text weight 0.4.
        Batch text emotion per speaker for speed.

        SENTIMENT TRAJECTORY (v2):
            Each result dict now includes 'valence' — a numeric emotion score
            from EMOTION_VALENCE map (-2 angry to +2 joyful). This enables
            the per-speaker time-series chart in the UI.
        """
        speaker_data = defaultdict(list)
        for seg in segments:
            speaker_data[seg['speaker']].append(seg)

        results = {}
        n_speakers = len(speaker_data)

        for i, (speaker_id, segs) in enumerate(speaker_data.items()):
            self.progress(f"Analyzing emotions: {speaker_id}...", 0.6 + 0.2*i/max(n_speakers, 1))

            # Batch text emotion for this speaker's segments
            speech_segs = [s for s in segs if s['text'] and s['text'] != "[No speech detected]"]
            texts = [s['text'][:512] for s in speech_segs]
            text_batch = self.text_emotion.predict_batch(texts) if texts else []
            text_map = {s['start']: r for s, r in zip(speech_segs, text_batch)}

            speaker_results = []
            for seg in segs:
                text = seg['text']
                has_speech = text and text != "[No speech detected]"

                if has_speech:
                    a_emotion, a_conf, a_probs = self.audio_emotion.predict(
                        audio_path, seg['start'], seg['duration']
                    )
                    t_emotion, t_conf, t_probs = text_map.get(
                        seg['start'], self.text_emotion.predict(text)
                    )
                    all_emotions = set(a_probs) | set(t_probs)
                    combined_probs = {
                        e: a_probs.get(e, 0)*0.6 + t_probs.get(e, 0)*0.4
                        for e in all_emotions
                    }
                    combined_emotion = max(combined_probs, key=combined_probs.get)
                    combined_conf = a_conf*0.6 + t_conf*0.4
                else:
                    a_emotion = t_emotion = combined_emotion = 'neutral'
                    a_conf = t_conf = combined_conf = 0.5
                    combined_probs = {'neutral': 1.0}

                speaker_results.append({
                    'start_time':            seg['start'],
                    'end_time':              seg['end'],
                    'transcript':            text,
                    'audio_emotion':         a_emotion,
                    'audio_confidence':      a_conf,
                    'text_emotion':          t_emotion,
                    'text_confidence':       t_conf,
                    'combined_emotion':      combined_emotion,
                    'combined_confidence':   combined_conf,
                    'emotion_probabilities': combined_probs,
                    # NEW v2: numeric valence for trajectory chart
                    'valence': EMOTION_VALENCE.get(combined_emotion, 0.0),
                })

            results[speaker_id] = speaker_results
        return results

    # ── v2 Linguistic Analysis Methods ────────────────────────────────────────

    def _vocabulary_richness(self, text: str) -> float:
        """
        TYPE-TOKEN RATIO (TTR) = unique_words / total_words.

        WHY TTR?
            A speaker using diverse vocabulary signals better preparation and
            knowledge. Someone who says "important" 20 times has low TTR.
            Someone who says "important", "crucial", "significant", "essential"
            has high TTR.

        Practical range:
            Short texts naturally have high TTR (few repeats possible).
            Long texts trend lower. We normalise with a minimum 10-word threshold.
            Values above 0.6 = rich vocabulary for conversational speech.

        Returns: float 0.0–1.0
        """
        words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
        if len(words) < 10:
            return 0.5  # Not enough data to judge
        return len(set(words)) / len(words)

    def _count_fillers(self, text: str) -> tuple:
        """
        Count filler words/phrases in transcript.

        FILLER WORDS signal:
            - Disfluency (struggling to find words)
            - Nervousness or lack of preparation
            - Low fluency even if content is good

        We use a curated regex list covering the most common English fillers.
        Some words (like "basically", "literally") are context-sensitive —
        they can be genuine or filler. We count all occurrences as potential fillers.

        Returns: (count: int, ratio: float) where ratio = fillers / total_words
        """
        text_lower = text.lower()
        total_words = max(len(text_lower.split()), 1)
        count = sum(len(re.findall(p, text_lower)) for p in FILLER_PATTERNS)
        return count, count / total_words

    def _speaking_pace(self, word_count: int, total_time_seconds: float) -> float:
        """
        Words Per Minute (WPM).

        REFERENCE RANGES:
            < 100 WPM  → too slow, hard to follow
            100–120    → slow but acceptable
            120–150    → ideal conversational pace
            150–180    → fast but clear
            > 180 WPM  → too fast, hard to understand

        Note: total_time_seconds is total speaking time, not wall-clock time.
        Returns: float (WPM)
        """
        if total_time_seconds < 1:
            return 0.0
        return (word_count / total_time_seconds) * 60

    def _fluency_score(self, wpm: float, filler_ratio: float) -> float:
        """
        Combined fluency score (0–100) from WPM and filler ratio.

        FORMULA:
            wpm_score:    bell curve centered at 130 WPM, tapers outside 120-150
            filler_score: linear decay — 0% fillers = 100, 20%+ fillers = 0
            fluency:      wpm_score * 0.5 + filler_score * 0.5

        WHY EQUAL WEIGHTS?
            Both pace and filler usage independently signal fluency.
            A speaker can have perfect pace but many fillers, or vice versa.
        """
        # WPM score
        if 120 <= wpm <= 150:
            wpm_score = 100.0
        elif wpm < 120:
            wpm_score = max(0.0, 100 - (120 - wpm) * 2.0)
        else:
            wpm_score = max(0.0, 100 - (wpm - 150) * 1.5)

        # Filler score: 500x ratio means 20% filler → score of 0
        filler_score = max(0.0, 100 - filler_ratio * 500)

        return wpm_score * 0.5 + filler_score * 0.5

    def _sentence_coherence(self, text: str) -> float:
        """
        Measures how logically connected the speaker's argument is.

        METHOD:
            1. Split text into sentences
            2. Encode each sentence with the sentence transformer
            3. Compute cosine similarity between each consecutive pair
            4. Average similarity = coherence

        WHY CONSECUTIVE SIMILARITY?
            If s1 and s2 are semantically similar, the speaker maintained
            their train of thought. Sudden jumps (low similarity) indicate
            topic drift or incoherent argument structure.

        CALIBRATION:
            cos_sim of 0.5 = moderate coherence → maps to ~60/100
            cos_sim of 0.8 = high coherence → maps to ~96/100
            Multiplied by 120 and clamped to [0,100] to spread the range.

        Returns: float 0–100
        """
        self._load_sentence_model()
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip()) > 10]

        if len(sentences) < 2:
            return 70.0  # Not enough data; neutral score

        embeddings = self.sentence_model.encode(sentences, convert_to_tensor=True)
        similarities = [
            float(util.cos_sim(embeddings[i], embeddings[i+1])[0][0])
            for i in range(len(embeddings) - 1)
        ]
        avg_sim = float(np.mean(similarities))
        return float(min(100.0, max(0.0, avg_sim * 120)))

    def _grammar_score(self, text: str) -> tuple:
        """
        Count grammar errors using LanguageTool (Java-based, downloaded on first use).

        HOW IT WORKS:
            LanguageTool applies hundreds of context-sensitive rules:
            subject-verb agreement, article usage, comma splices, etc.
            It returns a list of Match objects, one per detected error.

        SCORING:
            errors_per_100 = (error_count / word_count) * 100
            score = max(0, 100 - errors_per_100 * 10)
            So 10 errors per 100 words → score of 0.
            0 errors → score of 100.

        FALLBACK:
            If LanguageTool can't load (Java unavailable), returns (0, 75) — a
            neutral score that doesn't unfairly penalise or reward.

        Returns: (errors_per_100_words: float, score: float 0-100)
        """
        tool = self._load_grammar_tool()
        if tool is None or not text.strip():
            return 0.0, 75.0

        try:
            matches = tool.check(text)
            word_count = max(len(text.split()), 1)
            errors_per_100 = (len(matches) / word_count) * 100
            score = max(0.0, 100 - errors_per_100 * 10)
            return round(errors_per_100, 2), round(score, 1)
        except Exception:
            return 0.0, 75.0

    def _detect_interruptions(self, diarization) -> dict:
        """
        Detect how many times each speaker interrupted another.

        DEFINITION OF INTERRUPTION:
            Speaker A starts talking while Speaker B is still talking,
            AND the overlap lasts more than 0.5 seconds.
            The speaker who starts LATER is the interruptor.

        WHY 0.5s THRESHOLD?
            Sub-0.5s overlaps are usually diarization boundary noise,
            not real interruptions. 0.5s is perceptible as an interruption.

        WHY PENALISE INTERRUPTIONS?
            Interrupting others is a key negative in group discussions.
            It signals poor listening skills and lack of respect.

        Returns: dict {speaker_id: interruption_count}
        """
        segments = list(diarization.itertracks(yield_label=True))
        interruptions = defaultdict(int)

        for i, (turn_a, _, speaker_a) in enumerate(segments):
            for j, (turn_b, _, speaker_b) in enumerate(segments):
                if i >= j or speaker_a == speaker_b:
                    continue
                overlap_start = max(turn_a.start, turn_b.start)
                overlap_end = min(turn_a.end, turn_b.end)
                if overlap_end - overlap_start > 0.5:
                    # The speaker who started later initiated the interruption
                    interruptor = speaker_a if turn_a.start > turn_b.start else speaker_b
                    interruptions[interruptor] += 1

        return dict(interruptions)

    def _fact_check(self, text: str, max_claims: int = 3) -> list:
        """
        Verify factual-sounding claims against Wikipedia.

        HOW IT WORKS:
            1. Split text into sentences
            2. Filter for "factual-sounding" sentences:
               - Contains a proper noun (starts with capital) or number
               - Longer than 20 characters (avoids very short fragments)
            3. For each claim, take the first 6 words as a Wikipedia search query
            4. If Wikipedia returns results, the claim is "verifiable"
               (not verified — just that the topic exists in Wikipedia)

        IMPORTANT LIMITATION:
            This is NOT true fact-checking. It only confirms whether the
            topic of a claim appears in Wikipedia. A false claim about a real
            topic will still show as "verifiable". Full fact-checking requires
            claim extraction + entailment models (much more complex).

        RATE LIMITING:
            Wikipedia search is HTTP-based. Limited to max_claims=3 per speaker
            to avoid slow analysis. Set fact_check_enabled=False to skip entirely.

        Returns: list of {claim, found_in_wiki, wiki_articles}
        """
        try:
            import wikipedia
            wikipedia.set_lang("en")

            sentences = re.split(r'[.!?]+', text)
            factual = [
                s.strip() for s in sentences
                if len(s.strip()) > 20 and re.search(r'\b[A-Z][a-z]+|\d+', s.strip())
            ][:max_claims * 2]

            results = []
            for claim in factual[:max_claims]:
                query = ' '.join(claim.split()[:6])
                try:
                    search_results = wikipedia.search(query, results=2)
                    results.append({
                        'claim':          claim[:120],
                        'found_in_wiki':  bool(search_results),
                        'wiki_articles':  search_results[:2] if search_results else []
                    })
                except Exception:
                    results.append({
                        'claim': claim[:120], 'found_in_wiki': None, 'wiki_articles': []
                    })

            return results
        except Exception:
            return []

    # ── Step 5: Topic Relevance ───────────────────────────────────────────────

    def _topic_relevance(self, text: str, topic: str) -> float:
        """
        Cosine similarity between speaker's text and the discussion topic.
        Uses all-MiniLM-L6-v2 sentence embeddings.
        0.0 = unrelated, 1.0 = identical meaning.
        """
        self._load_sentence_model()
        if not text.strip() or not topic.strip():
            return 0.3
        topic_emb = self.sentence_model.encode(topic, convert_to_tensor=True)
        text_emb = self.sentence_model.encode(text[:512], convert_to_tensor=True)
        return float(util.cos_sim(topic_emb, text_emb)[0][0])

    # ── Step 6: Scoring ───────────────────────────────────────────────────────

    def evaluate_speakers(self, speaker_emotions: dict, discussion_topic: str,
                          diarization=None, fact_check: bool = False):
        """
        Score each speaker on 4 dimensions using all v2 signals.

        UPDATED SCORING RUBRIC:
        ┌──────────────────────┬────────┬──────────────────────────────────────────┐
        │ Dimension            │ Weight │ Sub-signals                              │
        ├──────────────────────┼────────┼──────────────────────────────────────────┤
        │ Content Quality      │  30%   │ Word volume (25%)                        │
        │                      │        │ Topic relevance (35%)  [semantic sim]    │
        │                      │        │ Vocabulary richness (20%) [TTR]          │
        │                      │        │ Sentence coherence (20%) [consec. sim]   │
        ├──────────────────────┼────────┼──────────────────────────────────────────┤
        │ Participation        │  20%   │ Speaking time vs. ideal 60-180s          │
        ├──────────────────────┼────────┼──────────────────────────────────────────┤
        │ Communication        │  35%   │ Fluency: WPM + filler ratio (40%)        │
        │                      │        │ Grammar: errors per 100 words (30%)      │
        │                      │        │ Segment clarity: words/segment (15%)     │
        │                      │        │ Interruption penalty (15%)               │
        ├──────────────────────┼────────┼──────────────────────────────────────────┤
        │ Emotional IQ         │  15%   │ Negative emotion ratio (penalty)         │
        │                      │        │ Positive emotion ratio (bonus)           │
        └──────────────────────┴────────┴──────────────────────────────────────────┘
        """
        self.progress("Running linguistic analysis...", 0.85)

        # Detect interruptions from raw diarization (needs the full timeline)
        interruptions = self._detect_interruptions(diarization) if diarization else {}

        results = {}

        for speaker_id, emotions in speaker_emotions.items():
            all_text = " ".join(
                s['transcript'] for s in emotions if s['transcript'] != "[No speech detected]"
            )
            total_time = sum(s['end_time'] - s['start_time'] for s in emotions)
            word_count = len(all_text.split()) if all_text else 0
            total_segs = len(emotions)

            emotion_counts = Counter(s['combined_emotion'] for s in emotions)
            emotion_dist = {e: c/total_segs for e, c in emotion_counts.items()}

            avg_audio_conf = float(np.mean([s['audio_confidence'] for s in emotions]))
            avg_text_conf  = float(np.mean([s['text_confidence'] for s in emotions]))
            avg_comb_conf  = float(np.mean([s['combined_confidence'] for s in emotions]))

            # ── v2 linguistic signals ──────────────────────────────────────
            vocab_richness  = self._vocabulary_richness(all_text)
            filler_count, filler_ratio = self._count_fillers(all_text)
            wpm             = self._speaking_pace(word_count, total_time)
            fluency         = self._fluency_score(wpm, filler_ratio)
            coherence       = self._sentence_coherence(all_text)
            grammar_errors, grammar_score = self._grammar_score(all_text)
            interruption_count = interruptions.get(speaker_id, 0)
            fact_results    = self._fact_check(all_text) if fact_check else []

            # ── Existing signal ────────────────────────────────────────────
            relevance = self._topic_relevance(all_text, discussion_topic)

            # ── DIMENSION 1: Content Quality (30%) ────────────────────────
            # word volume: reward contribution volume up to 1000 words
            volume_score    = min(100.0, word_count / 10)
            relevance_score = relevance * 100
            vocab_score     = vocab_richness * 100
            # All four sub-signals contribute to content
            content_score = (
                volume_score    * 0.25 +
                relevance_score * 0.35 +
                vocab_score     * 0.20 +
                coherence       * 0.20
            )

            # ── DIMENSION 2: Participation (20%) ──────────────────────────
            # Ideal speaking time: 60-180s. Below = too quiet, above = dominating.
            if 60 <= total_time <= 180:
                participation_score = 100.0
            elif 30 <= total_time < 60:
                participation_score = 70.0
            elif total_time > 180:
                participation_score = max(50.0, 100 - (total_time - 180))
            else:
                participation_score = max(20.0, total_time * 2)

            # ── DIMENSION 3: Communication (35%) ──────────────────────────
            # Segment clarity: penalise very short or very long average utterances
            avg_words = word_count / max(1, total_segs)
            if 5 <= avg_words <= 20:
                segment_score = 100.0
            elif avg_words > 20:
                segment_score = max(60.0, 100 - (avg_words - 20) * 2)
            else:
                segment_score = max(40.0, avg_words * 10)

            # Interruption penalty: each interruption costs 15 points (capped at 0)
            interruption_score = max(0.0, 100 - interruption_count * 15)

            communication_score = (
                fluency            * 0.40 +
                grammar_score      * 0.30 +
                segment_score      * 0.15 +
                interruption_score * 0.15
            )

            # ── DIMENSION 4: Emotional Intelligence (15%) ─────────────────
            neg = sum(emotion_dist.get(e, 0) for e in ['anger', 'sadness', 'fear', 'disgust'])
            pos = sum(emotion_dist.get(e, 0) for e in ['joy', 'surprise'])

            if neg < 0.15:
                emotion_score = 100.0
            elif neg < 0.3:
                emotion_score = 80.0 - (neg - 0.15) * 100
            else:
                emotion_score = 65.0 - (neg - 0.3) * 50
            if pos > 0.2:
                emotion_score = min(100.0, emotion_score + 10)

            # ── Final weighted score ───────────────────────────────────────
            final_score = (
                content_score       * 0.30 +
                participation_score * 0.20 +
                communication_score * 0.35 +
                emotion_score       * 0.15
            )

            # ── Explanations ───────────────────────────────────────────────
            explanations = []
            if word_count < 50:
                explanations.append(f"Low contribution ({word_count} words): speak more")
            if relevance < 0.3:
                explanations.append(f"Off-topic ({relevance:.0%} relevance): stay focused on '{discussion_topic}'")
            if vocab_richness < 0.4:
                explanations.append(f"Low vocabulary richness (TTR {vocab_richness:.2f}): use more varied words")
            if coherence < 50:
                explanations.append(f"Low coherence ({coherence:.0f}/100): structure your argument better")
            if total_time < 60:
                explanations.append(f"Under-participation ({total_time:.0f}s): aim for at least 60 seconds")
            elif total_time > 180:
                explanations.append(f"Over-participation ({total_time:.0f}s): allow others to speak")
            if filler_ratio > 0.08:
                explanations.append(f"High filler word usage ({filler_count} fillers, {filler_ratio:.0%} of words)")
            if wpm < 100:
                explanations.append(f"Speaking too slowly ({wpm:.0f} WPM): aim for 120-150 WPM")
            elif wpm > 180:
                explanations.append(f"Speaking too fast ({wpm:.0f} WPM): slow down for clarity")
            if grammar_errors > 5:
                explanations.append(f"Grammar issues ({grammar_errors:.1f} errors per 100 words)")
            if interruption_count > 2:
                explanations.append(f"Interrupted others {interruption_count} times: practise active listening")
            if neg > 0.3:
                explanations.append(f"High negative emotion ({neg:.0%}): maintain professional tone")

            if final_score >= 85:
                explanations.append("Excellent overall performance!")
            elif final_score >= 70:
                explanations.append("Good performance with room for improvement.")
            else:
                explanations.append("Needs significant improvement.")

            # ── Sentiment trajectory (v2) ──────────────────────────────────
            # Store list of (time, valence) tuples for the line chart.
            # Valence is a numeric encoding of emotion (see EMOTION_VALENCE).
            trajectory = [
                {'time': s['start_time'], 'valence': s['valence'], 'emotion': s['combined_emotion']}
                for s in emotions
            ]

            results[speaker_id] = {
                'all_text':               all_text,
                'total_speaking_time':    total_time,
                'word_count':             word_count,
                'topic_relevance':        relevance,

                # v2 linguistic signals
                'vocab_richness':         vocab_richness,
                'filler_count':           filler_count,
                'filler_ratio':           filler_ratio,
                'wpm':                    wpm,
                'fluency_score':          fluency,
                'coherence_score':        coherence,
                'grammar_errors_per_100': grammar_errors,
                'grammar_score':          grammar_score,
                'interruption_count':     interruption_count,
                'fact_results':           fact_results,
                'sentiment_trajectory':   trajectory,

                # Dimension scores
                'content_score':          content_score,
                'participation_score':    participation_score,
                'communication_score':    communication_score,
                'emotion_score':          emotion_score,
                'final_score':            final_score,

                # Emotion summary
                'emotion_distribution':   emotion_dist,
                'avg_audio_confidence':   avg_audio_conf,
                'avg_text_confidence':    avg_text_conf,
                'avg_combined_confidence': avg_comb_conf,

                'explanations':           explanations,
                'segments':               emotions,
            }

        return results

    # ── Step 7: Report ────────────────────────────────────────────────────────

    def generate_report(self, results: dict, topic: str) -> str:
        lines = [
            "GROUP DISCUSSION ANALYSIS REPORT v2",
            "=" * 70,
            f"Topic:    {topic}",
            f"Date:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Speakers: {len(results)}",
            "",
            "RANKINGS",
            "=" * 70,
        ]

        for rank, (sid, d) in enumerate(
            sorted(results.items(), key=lambda x: x[1]['final_score'], reverse=True), 1
        ):
            lines.append(f"\n{rank}. {sid} — {d['final_score']:.1f}/100")
            lines.append(
                f"   Time: {d['total_speaking_time']:.0f}s  |  "
                f"Words: {d['word_count']}  |  "
                f"WPM: {d['wpm']:.0f}  |  "
                f"Topic relevance: {d['topic_relevance']:.1%}"
            )
            lines.append(
                f"   Content: {d['content_score']:.0f}  "
                f"Participation: {d['participation_score']:.0f}  "
                f"Communication: {d['communication_score']:.0f}  "
                f"Emotion IQ: {d['emotion_score']:.0f}"
            )
            lines.append(
                f"   Vocab richness: {d['vocab_richness']:.2f}  |  "
                f"Fillers: {d['filler_count']} ({d['filler_ratio']:.1%})  |  "
                f"Grammar: {d['grammar_errors_per_100']:.1f} err/100w  |  "
                f"Interruptions: {d['interruption_count']}  |  "
                f"Coherence: {d['coherence_score']:.0f}/100"
            )
            lines.append("   Notes:")
            for note in d['explanations']:
                lines.append(f"     • {note}")

        lines += ["", "FULL TRANSCRIPTS", "=" * 70]
        for sid, d in results.items():
            lines.append(f"\n{sid}:\n{d['all_text']}\n")

        return "\n".join(lines)

    # ── Entry Point ───────────────────────────────────────────────────────────

    def run(self, audio_path: str, num_speakers: int, topic: str,
            fact_check: bool = False) -> dict:
        """
        Run the full v2 pipeline.
        fact_check=True enables Wikipedia API calls (slow, optional).
        Returns the evaluation results dict.
        """
        wav_path = None
        try:
            diarization, transcription, wav_path = self.diarize_and_transcribe(audio_path)
            segments  = self.align_segments(diarization, transcription)
            emotions  = self.analyze_emotions(segments, wav_path)
            results   = self.evaluate_speakers(
                emotions, topic,
                diarization=diarization,
                fact_check=fact_check
            )
            self.progress("Analysis complete.", 1.0)
            return results
        except Exception as e:
            print(f"Pipeline error: {e}")
            traceback.print_exc()
            raise
        finally:
            if wav_path and wav_path != audio_path and os.path.exists(wav_path):
                os.unlink(wav_path)


# ─────────────────────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("Group Discussion Analyzer v2")
    print("=" * 50)

    while True:
        audio_file = input("Audio file path: ").strip()
        if os.path.exists(audio_file):
            break
        print("File not found.")

    while True:
        try:
            num_speakers = int(input("Number of speakers: "))
            if num_speakers >= 1:
                break
        except ValueError:
            pass

    topic = input("Discussion topic (optional): ").strip() or "General Discussion"
    fact_check = input("Enable fact checking? (y/n, slow): ").strip().lower() == 'y'

    analyzer = GDAnalyzer()
    results = analyzer.run(audio_file, num_speakers, topic, fact_check=fact_check)
    report = analyzer.generate_report(results, topic)

    output_file = "gd_analysis_v2.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report)

    print(report)
    print(f"\nReport saved to: {output_file}")


if __name__ == "__main__":
    main()

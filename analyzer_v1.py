"""
Group Discussion Analyzer — Core Pipeline
==========================================

OVERALL FLOW:
    Audio file
        │
        ├─► Diarization (pyannote)     → WHO spoke WHEN
        ├─► Transcription (faster-whisper) → WHAT was said
        │
        ├─► Alignment                  → merge the two above into speaker-labeled segments
        │
        ├─► Emotion Detection
        │       ├─ Audio emotion (librosa acoustic features)   60% weight
        │       └─ Text emotion (DistilRoBERTa transformer)    40% weight
        │
        ├─► Scoring (4 dimensions per speaker)
        └─► Report generation

WHY THIS ARCHITECTURE:
    - Diarization and ASR are kept separate and then merged. Running them together
      would require a single model (like WhisperX) which is harder to swap out.
    - Emotion is fused from two modalities because neither alone is sufficient:
      audio captures HOW something is said, text captures WHAT is said.
    - Scoring is rule-based (not ML) so results are explainable and adjustable.
"""

import os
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

# PyTorch 2.6+ changed torch.load to default weights_only=True, which blocks pyannote
# checkpoints that embed custom classes. Patch it back to weights_only=False (pre-2.6
# behaviour) since pyannote/HuggingFace models are trusted sources.
_orig_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False  # Force override — lightning_fabric passes True explicitly
    return _orig_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

# IMPORTANT: Never hardcode tokens in source code.
# Set this in your shell: export HF_TOKEN="hf_..."
HF_TOKEN = os.environ.get("HF_TOKEN", "")


# ─────────────────────────────────────────────────────────────────────────────
# AUDIO EMOTION DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

class AudioEmotionDetector:
    """
    Classifies emotion from raw audio waveform using hand-crafted acoustic features.

    WHY NOT A NEURAL AUDIO CLASSIFIER?
        Rule-based acoustic classification is fast, interpretable, and needs no GPU.
        A neural model (e.g. SpeechBrain wav2vec) would be more accurate but requires
        a GPU and ~1GB extra RAM. We compensate by weighting audio lower (60%) than
        text emotion (40% via a transformer).

    FEATURES EXTRACTED (via librosa):

    1. MFCC (Mel-Frequency Cepstral Coefficients)
       - Captures the "shape" of the vocal tract — how sounds are physically produced.
       - 13 coefficients summarise the spectral envelope per frame.
       - Mean and variance across time tell us both the average vocal quality and
         how much it varies (variation = expressive speech).
       - Used in virtually every voice/emotion system since the 1980s.

    2. Spectral Centroid ("brightness")
       - Weighted average of frequency components.
       - High centroid (>1200 Hz) → bright, energetic voice → joy/excitement.
       - Low centroid (<800 Hz) → dark, heavy voice → sadness.

    3. Spectral Rolloff
       - The frequency below which 85% of energy lies.
       - High rolloff = more high-frequency content = tense/harsh speech.

    4. Zero Crossing Rate (ZCR)
       - How often the signal crosses zero per second.
       - High ZCR → noisy, fricative-heavy speech → fear or tension.

    5. RMS Energy
       - Root-mean-square amplitude = perceptual loudness.
       - High RMS → anger/joy; Low RMS → sadness/calm.

    6. Tempo (BPM)
       - Speaking rate extracted via beat tracking.
       - Fast → excited/angry; Slow → sad/thoughtful.

    EMOTION RULES (simplified thresholds):
        Joy:      high energy + bright pitch + fast tempo
        Sadness:  low energy + dark pitch + slow tempo
        Anger:    very high energy + high pitch variation + fast tempo
        Fear:     moderate-high energy + high pitch variation + high ZCR
        Surprise: high energy burst + sudden pitch changes
        Disgust:  low-moderate energy + mid-range pitch
    """

    def __init__(self):
        self.emotion_labels = ['neutral', 'joy', 'sadness', 'anger', 'fear', 'surprise', 'disgust']

    def _neutral_result(self):
        return 'neutral', 0.5, {
            'neutral': 0.7, 'joy': 0.05, 'sadness': 0.05, 'anger': 0.05,
            'fear': 0.05, 'surprise': 0.05, 'disgust': 0.05
        }

    def _extract_features(self, audio_file: str, start_time: float, duration: float):
        # librosa.load resamples to 16kHz (standard for speech processing)
        # offset and duration let us process only the relevant segment
        y, sr = librosa.load(audio_file, offset=start_time, duration=duration, sr=16000)

        if len(y) < sr * 0.5:  # Ignore segments shorter than 0.5s — not enough signal
            return self._neutral_result()

        # Extract all features
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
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

        # Normalize features to [0, 1] so they're comparable across thresholds
        energy_norm = min(1.0, energy * 10)
        pitch_var_norm = min(1.0, pitch_var / 1000)

        scores = {
            'neutral': 0.3,   # Baseline — always gets some score so silence isn't mis-labeled
            'joy': 0.0, 'sadness': 0.0, 'anger': 0.0,
            'fear': 0.0, 'surprise': 0.0, 'disgust': 0.0
        }

        # Each emotion score is a weighted sum of relevant feature conditions
        if energy > 0.05 and pitch_mean > 1200 and tempo > 100:
            scores['joy'] = min(0.9,
                energy_norm * 0.3 + (pitch_mean / 2000) * 0.4 + (tempo / 200) * 0.3)

        if energy < 0.06 and pitch_mean < 800 and tempo < 100:
            scores['sadness'] = min(0.8,
                (1 - energy_norm) * 0.4 + (1 - pitch_mean / 1000) * 0.3 + (1 - tempo / 200) * 0.3)

        if energy > 0.08 and pitch_var > 400 and tempo > 110:
            scores['anger'] = min(0.9,
                energy_norm * 0.4 + pitch_var_norm * 0.3 + (tempo / 200) * 0.3)

        if energy > 0.06 and pitch_var > 600 and zcr_mean > 0.1:
            scores['fear'] = min(0.8,
                energy_norm * 0.3 + pitch_var_norm * 0.4 + zcr_mean * 0.3)

        if energy > 0.07 and pitch_var > 500:
            scores['surprise'] = min(0.75,
                energy_norm * 0.4 + pitch_var_norm * 0.4 + (tempo / 200) * 0.2)

        if 0.06 < energy < 0.07 and 900 < pitch_mean < 1200:
            scores['disgust'] = min(0.7,
                (1 - energy_norm) * 0.3 + (pitch_mean / 1500) * 0.4 + zcr_mean * 0.3)

        dominant = max(scores, key=scores.get)
        confidence = scores[dominant]

        # If no emotion scored highly enough, fall back to neutral
        if confidence < 0.4:
            dominant, confidence = 'neutral', 0.6
            scores['neutral'] = 0.6

        # Convert raw scores to a probability distribution (they must sum to 1)
        total = sum(scores.values())
        probs = {k: v / total for k, v in scores.items()}

        return dominant, confidence, probs

    def predict(self, audio_file: str, start_time: float, duration: float):
        try:
            return self._extract_features(audio_file, start_time, duration)
        except Exception as e:
            return self._neutral_result()


# ─────────────────────────────────────────────────────────────────────────────
# TEXT EMOTION DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

class TextEmotionDetector:
    """
    Classifies emotion from transcript text using a pretrained transformer.

    MODEL: j-hartmann/emotion-english-distilroberta-base
    - DistilRoBERTa (66M params) fine-tuned on ~540k emotion-labeled sentences
      from 6 datasets (Twitter, news headlines, Reddit, etc.)
    - Output labels: anger, disgust, fear, joy, neutral, sadness, surprise
    - Why this model? It's fast, accurate, and handles conversational text well.

    WHY TRANSFORMERS OVER KEYWORDS?
        Keywords miss context. "I'm not happy" has the keyword "happy" but
        expresses sadness. A transformer reads the full sentence and understands
        negation, sarcasm, and nuance that keywords can't capture.

    FALLBACK:
        If the model fails to load (no internet, token issues), we use keyword
        matching as a last resort. It's less accurate but always available.

    TOKEN LIMIT:
        Transformers have a max input of 512 tokens. We truncate at 512 chars
        (~100-150 words) which covers most GD utterances.
    """

    def __init__(self):
        self.emotion_labels = ['sadness', 'joy', 'anger', 'fear', 'surprise', 'disgust', 'neutral']
        self.classifier = None
        self._load_model()

    def _load_model(self):
        try:
            print("Loading text emotion model (j-hartmann/emotion-english-distilroberta-base)...")
            self.classifier = hf_pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                device=0 if torch.cuda.is_available() else -1,
                token=HF_TOKEN
            )
            print("Text emotion model loaded.")
        except Exception as e:
            print(f"Text emotion model failed to load: {e}. Using keyword fallback.")

    def _keyword_fallback(self, text: str):
        """Simple keyword-based emotion detection when the transformer is unavailable."""
        text_lower = text.lower()
        keywords = {
            'joy':      ['happy', 'joy', 'great', 'amazing', 'wonderful', 'excellent', 'excited', 'thrilled'],
            'sadness':  ['sad', 'unhappy', 'depressed', 'terrible', 'awful', 'cry', 'sorrow', 'disappointed'],
            'anger':    ['angry', 'mad', 'furious', 'annoyed', 'frustrated', 'rage', 'hate'],
            'fear':     ['afraid', 'scared', 'worried', 'anxious', 'nervous', 'terrified', 'panic'],
            'surprise': ['surprised', 'shocked', 'amazed', 'astonished', 'wow', 'unbelievable'],
            'disgust':  ['disgusting', 'revolting', 'gross', 'horrible', 'nasty'],
        }
        scores = {e: sum(text_lower.count(kw) for kw in kws) for e, kws in keywords.items()}
        scores['neutral'] = 1  # Always some neutral baseline

        dominant = max(scores, key=scores.get)
        confidence = 0.6 if dominant == 'neutral' else min(0.85, scores[dominant] * 0.2 + 0.5)
        total = sum(scores.values())
        probs = {e: s / total for e, s in scores.items()}
        return dominant, confidence, probs

    def predict(self, text: str):
        if not text or not text.strip():
            return 'neutral', 0.7, {'neutral': 1.0}

        if self.classifier is None:
            return self._keyword_fallback(text)

        try:
            results = self.classifier(text[:512], return_all_scores=True)[0]

            # Map model labels to our unified set
            # 'love' maps to 'joy' because the model was trained on Twitter where
            # "love" is consistently positive/joy-adjacent
            mapping = {
                'sadness': 'sadness', 'joy': 'joy', 'love': 'joy',
                'anger': 'anger', 'fear': 'fear', 'surprise': 'surprise',
                'disgust': 'disgust', 'neutral': 'neutral'
            }

            best = max(results, key=lambda x: x['score'])
            emotion = mapping.get(best['label'].lower(), 'neutral')
            confidence = min(best['score'], 0.9)  # Cap at 0.9 — never fully certain

            # Aggregate probabilities (some labels merge, e.g. love → joy)
            probs = {}
            for r in results:
                mapped = mapping.get(r['label'].lower(), 'neutral')
                probs[mapped] = probs.get(mapped, 0) + r['score']

            # Ensure all emotion labels exist in the output
            for e in self.emotion_labels:
                probs.setdefault(e, 0.01)

            total = sum(probs.values())
            probs = {k: v / total for k, v in probs.items()}

            return emotion, confidence, probs

        except Exception:
            return self._keyword_fallback(text)

    def predict_batch(self, texts: list):
        """
        Run emotion detection on a list of texts in one batched forward pass.
        5-10x faster than calling predict() in a loop because the transformer
        processes all inputs simultaneously on the same compute graph.
        Falls back to per-text prediction if batching fails.
        """
        if not texts:
            return []

        if self.classifier is None:
            return [self._keyword_fallback(t) for t in texts]

        try:
            mapping = {
                'sadness': 'sadness', 'joy': 'joy', 'love': 'joy',
                'anger': 'anger', 'fear': 'fear', 'surprise': 'surprise',
                'disgust': 'disgust', 'neutral': 'neutral'
            }
            # batch_size=16 processes 16 texts per GPU/CPU pass
            batch_results = self.classifier(texts, return_all_scores=True, batch_size=16)
            output = []
            for results in batch_results:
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
                probs = {k: v / total for k, v in probs.items()}
                output.append((emotion, confidence, probs))
            return output
        except Exception:
            return [self.predict(t) for t in texts]


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ANALYZER PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

class GDAnalyzer:
    """
    Orchestrates the full analysis pipeline.

    STEP 1 — DIARIZATION (pyannote.audio):
        Answers: "Who spoke, and when?"
        Uses a pretrained neural model that embeds audio windows into a
        speaker-identity space, then clusters them. Output: timeline of
        (start, end, speaker_id) where speaker_id = SPEAKER_00, SPEAKER_01, etc.

    STEP 2 — TRANSCRIPTION (faster-whisper):
        Answers: "What was said, and when?"
        faster-whisper is a reimplementation of OpenAI Whisper using CTranslate2.
        It's 4x faster and uses 2x less memory with identical accuracy.
        int8 quantization (used on CPU) further halves memory with ~1% accuracy drop.
        word_timestamps=True gives us per-word start/end times for better alignment.

    STEP 3 — ALIGNMENT:
        Merges diarization (who) with transcription (what).
        Strategy: for each diarization turn, find all transcription segments
        that overlap with it by > 0.5s and concatenate their text.
        Note: diarization and ASR boundaries rarely align perfectly — that's expected.

    STEP 4 — EMOTION FUSION:
        For each aligned segment:
        - Audio emotion: librosa features → rule-based classification
        - Text emotion: DistilRoBERTa → softmax probabilities
        - Fusion: weighted average of the two probability distributions
          (audio 60%, text 40%)

        Why 60/40? Audio prosody (HOW you speak) is a stronger signal of
        emotional state than word choice (WHAT you say), especially in short
        conversational utterances. You can say "I'm fine" angrily — the audio
        tells the truth.

    STEP 5 — SCORING:
        4 dimensions, each 0–100:
        - Content Quality   (35%): word volume + topic relevance (semantic similarity)
        - Participation     (25%): speaking time vs. ideal range (60–180s)
        - Communication     (25%): words/segment ratio + confidence bonus
        - Emotional IQ      (15%): negative emotion ratio penalty, positive bonus

    STEP 6 — REPORT:
        Formatted text + structured dict for the UI.
    """

    def __init__(self, progress_callback=None):
        """
        progress_callback: optional fn(message: str, fraction: float)
        Used by Streamlit UI to update progress bar without coupling
        the analyzer to any specific UI framework.
        """
        self.audio_emotion = AudioEmotionDetector()
        self.text_emotion = TextEmotionDetector()

        # These three models are lazy-loaded on first use to avoid
        # paying startup cost until analysis actually begins
        self.sentence_model = None
        self.diarization_pipeline = None
        self.asr_model = None

        self.progress = progress_callback or (lambda msg, pct: print(f"[{pct:.0%}] {msg}"))

    def _load_sentence_model(self):
        """
        all-MiniLM-L6-v2: a 22M-param sentence transformer from SBERT.
        Encodes sentences into 384-dim vectors where semantic similarity
        correlates with cosine distance. Fast (14ms/sentence on CPU).
        Used only for topic relevance scoring.
        """
        if self.sentence_model is None:
            print("Loading sentence transformer (all-MiniLM-L6-v2)...")
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')

    def _load_diarization(self):
        if self.diarization_pipeline is None:
            self.progress("Loading speaker diarization model (pyannote 3.1)...", 0.1)
            token = os.environ.get("HF_TOKEN", HF_TOKEN)
            if not token:
                raise ValueError("HF_TOKEN is not set. Add it in the sidebar or run: export HF_TOKEN=hf_...")
            self.diarization_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=token
            )
            if self.diarization_pipeline is None:
                raise RuntimeError("Pipeline.from_pretrained returned None — check your HF token and that you accepted the model terms at hf.co/pyannote/speaker-diarization-3.1")
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.diarization_pipeline.to(device)
            self.progress("Diarization model loaded.", 0.15)

    def _load_asr(self):
        if self.asr_model is None:
            self.progress("Loading faster-whisper (base, int8)...", 0.15)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            # int8 on CPU: quantizes weights to 8-bit integers
            # Halves memory usage, ~4% accuracy drop — acceptable for speech tasks
            compute_type = "int8" if device == "cpu" else "float16"
            self.asr_model = WhisperModel("base", device=device, compute_type=compute_type)
            self.progress("Whisper model loaded.", 0.2)

    # ── Step 1 & 2 ──────────────────────────────────────────────────────────

    def _to_wav(self, audio_path: str) -> str:
        """
        Convert any audio format to a 16kHz mono WAV.

        WHY: pyannote uses torchaudio with the soundfile backend, which only
        reads uncompressed formats (WAV, FLAC). MP3/M4A/OGG uploads will crash
        with 'Unspecified internal error'. pydub handles the conversion via ffmpeg.
        The returned WAV path is a temp file that the caller must clean up.
        """
        if audio_path.lower().endswith('.wav'):
            return audio_path  # Already WAV — no conversion needed
        from pydub import AudioSegment
        self.progress("Converting audio to WAV...", 0.22)
        audio = AudioSegment.from_file(audio_path)
        audio = audio.set_frame_rate(16000).set_channels(1)
        wav_path = audio_path.rsplit('.', 1)[0] + '_converted.wav'
        audio.export(wav_path, format='wav')
        return wav_path

    def diarize_and_transcribe(self, audio_path: str):
        self._load_diarization()
        self._load_asr()

        # Convert to WAV if needed (soundfile backend can't decode MP3/M4A/etc.)
        wav_path = self._to_wav(audio_path)

        self.progress("Running speaker diarization...", 0.25)
        diarization = self.diarization_pipeline(wav_path)

        self.progress("Transcribing audio (faster-whisper)...", 0.4)
        # faster-whisper returns a generator — we consume it immediately into a list
        # because generators can only be iterated once
        segments_gen, info = self.asr_model.transcribe(
            wav_path,
            word_timestamps=True,
            language="en"
        )
        transcription_segments = [
            {"start": s.start, "end": s.end, "text": s.text.strip()}
            for s in segments_gen
        ]

        self.progress("Diarization and transcription complete.", 0.5)
        # Return wav_path so downstream emotion analysis uses the converted file
        return diarization, transcription_segments, wav_path

    # ── Step 3 ──────────────────────────────────────────────────────────────

    def align_segments(self, diarization, transcription_segments: list):
        """
        Merge WHO-spoke-WHEN (diarization) with WHAT-was-said (transcription).

        ALIGNMENT STRATEGY:
            For each diarization turn (start, end, speaker):
                Collect all transcription segments that overlap by > 0.5 seconds.
                Join their text into one block.

        WHY 0.5s OVERLAP THRESHOLD?
            Diarization boundaries are imprecise (±0.5s is typical). Using a hard
            boundary would miss speech at the edges. 0.5s is a balance between
            capturing edge cases and avoiding false assignments.

        WHY SKIP SEGMENTS < 1.0s?
            Sub-second diarization turns are usually detection noise (breath,
            background sound) rather than real speech. Including them pollutes
            the emotion and scoring analysis.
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

            text_parts = []
            for seg in transcription_segments:
                overlap_start = max(seg['start'], start)
                overlap_end = min(seg['end'], end)
                if overlap_end - overlap_start > 0.5:
                    text_parts.append(seg['text'])

            combined.append({
                "start":    round(start, 2),
                "end":      round(end, 2),
                "duration": round(end - start, 2),
                "speaker":  speaker,
                "text":     " ".join(text_parts).strip() or "[No speech detected]"
            })

        self.progress(f"Aligned {len(combined)} segments.", 0.55)
        return combined

    # ── Step 4 ──────────────────────────────────────────────────────────────

    def analyze_emotions(self, segments: list, audio_path: str):
        """
        For each segment, run both emotion detectors and fuse their outputs.

        FUSION MATH:
            combined_prob[emotion] = audio_prob[emotion] * 0.6
                                   + text_prob[emotion]  * 0.4

        This is a late-fusion strategy (fuse after each modality has produced
        its own probabilities). Early fusion (combine raw features) would need
        a joint training set which we don't have.

        CONFIDENCE:
            combined_confidence = audio_confidence * 0.6 + text_confidence * 0.4
            Used in scoring as a proxy for "how clear was this utterance?"
        """
        speaker_data = defaultdict(list)
        for seg in segments:
            speaker_data[seg['speaker']].append(seg)

        results = {}
        n_speakers = len(speaker_data)

        for i, (speaker_id, segs) in enumerate(speaker_data.items()):
            self.progress(f"Analyzing emotions: {speaker_id}...", 0.6 + 0.2 * i / max(n_speakers, 1))
            speaker_results = []

            # Batch text emotion: run all segments through the classifier at once.
            # The transformer processes a list of texts in a single forward pass,
            # which is ~5-10x faster than calling predict() in a loop.
            speech_segs = [s for s in segs if s['text'] and s['text'] != "[No speech detected]"]
            texts = [s['text'][:512] for s in speech_segs]
            text_emotion_batch = self.text_emotion.predict_batch(texts) if texts else []
            text_emotion_map = {s['start']: r for s, r in zip(speech_segs, text_emotion_batch)}

            for seg in segs:
                text = seg['text']
                has_speech = text and text != "[No speech detected]"

                if has_speech:
                    a_emotion, a_conf, a_probs = self.audio_emotion.predict(
                        audio_path, seg['start'], seg['duration']
                    )
                    t_emotion, t_conf, t_probs = text_emotion_map.get(
                        seg['start'], self.text_emotion.predict(text)
                    )

                    all_emotions = set(a_probs) | set(t_probs)
                    combined_probs = {
                        e: a_probs.get(e, 0) * 0.6 + t_probs.get(e, 0) * 0.4
                        for e in all_emotions
                    }
                    combined_emotion = max(combined_probs, key=combined_probs.get)
                    combined_conf = a_conf * 0.6 + t_conf * 0.4
                else:
                    a_emotion = t_emotion = combined_emotion = 'neutral'
                    a_conf = t_conf = combined_conf = 0.5
                    combined_probs = {'neutral': 1.0}

                speaker_results.append({
                    'start_time':          seg['start'],
                    'end_time':            seg['end'],
                    'transcript':          text,
                    'audio_emotion':       a_emotion,
                    'audio_confidence':    a_conf,
                    'text_emotion':        t_emotion,
                    'text_confidence':     t_conf,
                    'combined_emotion':    combined_emotion,
                    'combined_confidence': combined_conf,
                    'emotion_probabilities': combined_probs
                })

            results[speaker_id] = speaker_results

        return results

    # ── Step 5 ──────────────────────────────────────────────────────────────

    def _topic_relevance(self, text: str, topic: str) -> float:
        """
        Semantic similarity between speaker's full text and the discussion topic.

        HOW IT WORKS:
            1. Encode both strings into 384-dim vectors using all-MiniLM-L6-v2
            2. Compute cosine similarity: cos(θ) = (A·B) / (|A||B|)
               Result is in [-1, 1] but practically in [0, 1] for similar-language texts
            3. A score of 0.5+ means the text is meaningfully related to the topic

        WHY SENTENCE TRANSFORMERS INSTEAD OF TF-IDF?
            TF-IDF measures word overlap, not meaning.
            "The economy grew rapidly" vs "GDP increased significantly" would score
            near 0 with TF-IDF but ~0.85 with sentence transformers.
        """
        self._load_sentence_model()
        if not text.strip() or not topic.strip():
            return 0.3

        topic_emb = self.sentence_model.encode(topic, convert_to_tensor=True)
        text_emb = self.sentence_model.encode(text[:512], convert_to_tensor=True)
        return float(util.cos_sim(topic_emb, text_emb)[0][0])

    def evaluate_speakers(self, speaker_emotions: dict, discussion_topic: str):
        """
        Score each speaker across 4 dimensions.

        SCORING RUBRIC:
        ┌─────────────────────┬────────┬─────────────────────────────────────────┐
        │ Dimension           │ Weight │ Rationale                               │
        ├─────────────────────┼────────┼─────────────────────────────────────────┤
        │ Content Quality     │  35%   │ Measures both HOW MUCH was contributed  │
        │                     │        │ (word count) and HOW RELEVANT it was    │
        │                     │        │ (semantic similarity to topic)          │
        ├─────────────────────┼────────┼─────────────────────────────────────────┤
        │ Participation       │  25%   │ Optimal: 60–180s. Below = silent,       │
        │                     │        │ above = dominating the discussion       │
        ├─────────────────────┼────────┼─────────────────────────────────────────┤
        │ Communication       │  25%   │ Optimal avg words/segment: 5–20.        │
        │                     │        │ Too few = disjointed, too many = ramble │
        │                     │        │ Bonus for high detection confidence     │
        │                     │        │ (proxy for clear, articulate speech)    │
        ├─────────────────────┼────────┼─────────────────────────────────────────┤
        │ Emotional IQ        │  15%   │ High negative emotion ratio penalises   │
        │                     │        │ unprofessional behaviour. Small bonus   │
        │                     │        │ for constructive positive emotions.     │
        └─────────────────────┴────────┴─────────────────────────────────────────┘
        """
        self.progress("Scoring speakers...", 0.85)
        results = {}

        for speaker_id, emotions in speaker_emotions.items():
            all_text = " ".join(
                s['transcript'] for s in emotions if s['transcript'] != "[No speech detected]"
            )
            total_time = sum(s['end_time'] - s['start_time'] for s in emotions)
            word_count = len(all_text.split()) if all_text else 0
            total_segs = len(emotions)

            emotion_counts = Counter(s['combined_emotion'] for s in emotions)
            emotion_dist = {e: c / total_segs for e, c in emotion_counts.items()}

            avg_audio_conf = float(np.mean([s['audio_confidence'] for s in emotions]))
            avg_text_conf = float(np.mean([s['text_confidence'] for s in emotions]))
            avg_comb_conf = float(np.mean([s['combined_confidence'] for s in emotions]))

            # ── Content Quality (35%) ──────────────────────────────────────
            # word_count/10 rewards volume; relevance*50 rewards on-topic content
            # Max possible: 100 (many words + highly relevant)
            relevance = self._topic_relevance(all_text, discussion_topic)
            content_score = min(100.0, (word_count / 10) + (relevance * 50))

            # ── Participation (25%) ────────────────────────────────────────
            if 60 <= total_time <= 180:
                participation_score = 100.0
            elif 30 <= total_time < 60:
                participation_score = 70.0
            elif total_time > 180:
                participation_score = max(50.0, 100 - (total_time - 180))
            else:
                participation_score = max(20.0, total_time * 2)

            # ── Communication (25%) ────────────────────────────────────────
            avg_words = word_count / max(1, total_segs)
            if 5 <= avg_words <= 20:
                communication_score = 100.0
            elif avg_words > 20:
                communication_score = max(60.0, 100 - (avg_words - 20) * 2)
            else:
                communication_score = max(40.0, avg_words * 10)

            # Confidence bonus: high confidence = clear speech patterns
            # Max +10 points when confidence = 1.0
            communication_score = min(100.0, communication_score + (avg_comb_conf - 0.5) * 20)

            # ── Emotional Intelligence (15%) ───────────────────────────────
            neg = (emotion_dist.get('anger', 0) + emotion_dist.get('sadness', 0)
                   + emotion_dist.get('fear', 0) + emotion_dist.get('disgust', 0))
            pos = emotion_dist.get('joy', 0) + emotion_dist.get('surprise', 0)

            if neg < 0.15:
                emotion_score = 100.0
            elif neg < 0.3:
                emotion_score = 80.0 - (neg - 0.15) * 100
            else:
                emotion_score = 65.0 - (neg - 0.3) * 50

            if pos > 0.2:
                emotion_score = min(100.0, emotion_score + 10)

            # ── Final Score ────────────────────────────────────────────────
            final_score = (content_score * 0.35 + participation_score * 0.25
                           + communication_score * 0.25 + emotion_score * 0.15)

            # ── Explanations ───────────────────────────────────────────────
            explanations = []
            if word_count < 50:
                explanations.append(f"Low word count ({word_count}): contribute more to the discussion")
            if relevance < 0.3:
                explanations.append(f"Low topic relevance ({relevance:.1%}): stay focused on '{discussion_topic}'")
            if total_time < 60:
                explanations.append(f"Low participation ({total_time:.0f}s): aim for at least 60 seconds")
            elif total_time > 180:
                explanations.append(f"Over-participation ({total_time:.0f}s): allow others to speak")
            if avg_words < 5:
                explanations.append(f"Responses too short ({avg_words:.1f} words/segment): elaborate more")
            if neg > 0.3:
                explanations.append(f"High negative emotion ({neg:.0%}): maintain professional composure")

            if final_score >= 85:
                explanations.append("Excellent overall performance!")
            elif final_score >= 70:
                explanations.append("Good performance with room for improvement.")
            else:
                explanations.append("Needs significant improvement.")

            results[speaker_id] = {
                'all_text':              all_text,
                'total_speaking_time':   total_time,
                'word_count':            word_count,
                'topic_relevance':       relevance,
                'emotion_distribution':  emotion_dist,
                'avg_audio_confidence':  avg_audio_conf,
                'avg_text_confidence':   avg_text_conf,
                'avg_combined_confidence': avg_comb_conf,
                'content_score':         content_score,
                'participation_score':   participation_score,
                'communication_score':   communication_score,
                'emotion_score':         emotion_score,
                'final_score':           final_score,
                'explanations':          explanations,
                'segments':              emotions
            }

        return results

    # ── Step 6 ──────────────────────────────────────────────────────────────

    def generate_report(self, results: dict, topic: str) -> str:
        lines = [
            "GROUP DISCUSSION ANALYSIS REPORT",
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
            lines.append(f"   Time: {d['total_speaking_time']:.0f}s  |  "
                         f"Words: {d['word_count']}  |  "
                         f"Topic relevance: {d['topic_relevance']:.1%}")
            lines.append(f"   Content: {d['content_score']:.0f}  "
                         f"Participation: {d['participation_score']:.0f}  "
                         f"Communication: {d['communication_score']:.0f}  "
                         f"Emotion IQ: {d['emotion_score']:.0f}")
            lines.append("   Notes:")
            for note in d['explanations']:
                lines.append(f"     • {note}")

        lines += ["", "FULL TRANSCRIPTS", "=" * 70]
        for sid, d in results.items():
            lines.append(f"\n{sid}:\n{d['all_text']}\n")

        return "\n".join(lines)

    # ── Entry Point ──────────────────────────────────────────────────────────

    def run(self, audio_path: str, num_speakers: int, topic: str) -> dict:
        """Run the full pipeline. Returns the evaluation results dict."""
        wav_path = None
        try:
            diarization, transcription, wav_path = self.diarize_and_transcribe(audio_path)
            segments = self.align_segments(diarization, transcription)
            emotions = self.analyze_emotions(segments, wav_path)
            results = self.evaluate_speakers(emotions, topic)
            self.progress("Analysis complete.", 1.0)
            return results
        except Exception as e:
            print(f"Pipeline error: {e}")
            traceback.print_exc()
            raise
        finally:
            # Clean up converted WAV temp file if it was created
            if wav_path and wav_path != audio_path and os.path.exists(wav_path):
                os.unlink(wav_path)


# ─────────────────────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("Group Discussion Analyzer")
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
        print("Please enter a valid number.")

    topic = input("Discussion topic (optional): ").strip() or "General Discussion"

    analyzer = GDAnalyzer()
    results = analyzer.run(audio_file, num_speakers, topic)
    report = analyzer.generate_report(results, topic)

    output_file = "gd_analysis.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report)

    print(report)
    print(f"\nReport saved to: {output_file}")


if __name__ == "__main__":
    main()

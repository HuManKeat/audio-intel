import os
import re
import json
import time
import asyncio
import logging
import warnings

import torch
import requests
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
PYANNOTE_API_KEY = os.getenv("PYANNOTE_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemma-3-4b-it")
GEMINI_TRANSLATION_MODEL = "gemini-3.1-flash-lite-preview"

PYANNOTE_MEDIA_URL = "https://api.pyannote.ai/v1/media/input"
PYANNOTE_DIARIZE_URL = "https://api.pyannote.ai/v1/diarize"
PYANNOTE_JOBS_URL = "https://api.pyannote.ai/v1/jobs"
PYANNOTE_POLL_INTERVAL_INIT = 3   # first poll after this many seconds
PYANNOTE_POLL_INTERVAL_MAX  = 8   # cap backoff at this

# Gemini retry config
_MAX_RETRIES = 5
_RETRY_BASE_DELAY = 5  # seconds


class AudioPipeline:
    def __init__(self):
        self._gemini_client = None
        self._init_models()

    def _init_models(self):
        if not PYANNOTE_API_KEY:
            logger.warning("PYANNOTE_API_KEY not set — diarization disabled.")

        if GEMINI_API_KEY:
            self._gemini_client = genai.Client(api_key=GEMINI_API_KEY)
            logger.info("Gemini client initialised.")
        else:
            logger.warning("GEMINI_API_KEY not set — intelligence layer disabled.")

    # ------------------------------------------------------------------
    # File upload: local path → pyannoteAI media store → media:// URI
    # ------------------------------------------------------------------

    def _upload_to_pyannote(self, audio_path: str, object_key: str) -> str:
        """
        Upload a local audio file to pyannoteAI temporary storage.

        Steps (per https://docs.pyannote.ai/tutorials/how-to-upload-files):
          1. POST /v1/media/input with {"url": "media://<object_key>"}
             → returns a pre-signed PUT URL
          2. PUT the raw file bytes to that pre-signed URL
          3. Return the media:// URI so it can be passed to /v1/diarize

        The file is automatically deleted from pyannoteAI servers after 48 hours.
        """
        headers = {
            "Authorization": f"Bearer {PYANNOTE_API_KEY}",
            "Content-Type": "application/json",
        }
        media_uri = f"media://{object_key}"

        # 1. Request a pre-signed PUT URL
        logger.info(f"Requesting pre-signed upload URL for {media_uri}...")
        resp = requests.post(
            PYANNOTE_MEDIA_URL,
            headers=headers,
            json={"url": media_uri},
        )
        if resp.status_code not in (200, 201):
            raise RuntimeError(
                f"Failed to get pre-signed URL: {resp.status_code} - {resp.text}"
            )
        presigned_url = resp.json()["url"]

        # 2. PUT the file bytes directly to the pre-signed URL (no auth header needed)
        logger.info(f"Uploading {audio_path} to pyannoteAI storage...")
        with open(audio_path, "rb") as f:
            put_resp = requests.put(
                presigned_url,
                data=f,
                headers={"Content-Type": "application/octet-stream"},
            )
        if put_resp.status_code not in (200, 204):
            raise RuntimeError(
                f"File upload failed: {put_resp.status_code} - {put_resp.text}"
            )

        logger.info("File uploaded successfully.")
        return media_uri

    # ------------------------------------------------------------------
    # Transcription — Gemini audio-native (per-segment language ID)
    # ------------------------------------------------------------------

    def _transcribe_with_gemini(self, audio_path: str) -> dict | None:
        """
        Use Gemini's native audio understanding to transcribe and identify the
        language/dialect of every individual segment in a single pass.

        Returns the 
        """
        if self._gemini_client is None:
            return None

        logger.info("Transcribing with Gemini (per-segment language detection)...")
        try:
            with open(audio_path, "rb") as f:
                audio_bytes = f.read()

            ext = os.path.splitext(audio_path)[1].lower().lstrip(".")
            mime_map = {"mp3": "audio/mpeg", "wav": "audio/wav", "m4a": "audio/mp4",
                        "flac": "audio/flac", "ogg": "audio/ogg", "webm": "audio/webm"}
            mime_type = mime_map.get(ext, "audio/mpeg")

            prompt = """You are an expert multilingual transcriptionist. Listen carefully to this audio.

For each distinct utterance or sentence, provide:
- "start": approximate start time in seconds (float)
- "end": approximate end time in seconds (float)
- "text": exact transcription in the original language/script
- "text_en": English translation (copy "text" verbatim if already English)
- "language": the specific language or dialect spoken (be precise — e.g. "Mandarin", "Cantonese", "Hokkien", "Malay", "Tamil", "Singlish", "British English", "American English", "Arabic", "Hindi", "Japanese", etc.)
- "language_confidence": your confidence from 0.0 to 1.0

Return a JSON object with exactly these keys:
{
  "segments": [
    {"start": 0.0, "end": 2.5, "text": "...", "text_en": "...", "language": "...", "language_confidence": 0.95}
  ],
  "languages_summary": "<comma-separated list of all languages detected with segment counts, e.g. 'Mandarin (4), English (3), Hokkien (2)'>"
}

Return ONLY the JSON object, no markdown, no explanation."""

            response = self._gemini_client.models.generate_content(
                model=GEMINI_TRANSLATION_MODEL,
                contents=[
                    types.Part(inline_data=types.Blob(mime_type=mime_type, data=audio_bytes)),
                    types.Part(text=prompt),
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )

            data = json.loads(response.text)
            segments = data.get("segments", [])

            # Normalise fields
            for seg in segments:
                seg["start"] = round(float(seg.get("start", 0)), 2)
                seg["end"] = round(float(seg.get("end", 0)), 2)
                seg["text"] = str(seg.get("text", "")).strip()
                seg["text_en"] = str(seg.get("text_en", seg.get("text", ""))).strip()
                seg["language"] = str(seg.get("language", "unknown"))
                seg["language_confidence"] = float(seg.get("language_confidence", 1.0))

            # Build language summary
            lang_counts: dict[str, int] = {}
            for seg in segments:
                lang_counts[seg["language"]] = lang_counts.get(seg["language"], 0) + 1
            sorted_langs = sorted(lang_counts.items(), key=lambda x: x[1], reverse=True)
            detected_langs = [lang for lang, _ in sorted_langs]
            languages_summary = data.get(
                "languages_summary",
                ", ".join(f"{lang} ({c})" for lang, c in sorted_langs),
            )

            full_text = " ".join(s["text"] for s in segments if s["text"])
            full_text_en = " ".join(s["text_en"] for s in segments if s.get("text_en"))

            logger.info(f"Gemini transcription complete: {len(segments)} segments, languages: {languages_summary}")
            return {
                "languages": detected_langs,
                "languages_summary": languages_summary,
                "language": ", ".join(detected_langs),
                "full_text": full_text,
                "full_text_en": full_text_en,
                "segments": segments,
                "source": "gemini",
            }

        except Exception as e:
            logger.warning(f"Gemini transcription failed, {e}")
            return None

    def _transcribe(self, audio_path: str) -> dict:
        result = self._transcribe_with_gemini(audio_path)
        logger.info(f"Transcription complete via {result.get('source', 'unknown')}.")
        return result

    # ------------------------------------------------------------------
    # Diarization (pyannoteAI REST API)
    # ------------------------------------------------------------------

    def _diarize(self, media_uri: str) -> list[dict]:
        """
        Submit a diarization job to pyannoteAI and poll until complete.
        media_uri should be a media:// URI returned by _upload_to_pyannote.
        """
        if not PYANNOTE_API_KEY:
            return []

        headers = {
            "Authorization": f"Bearer {PYANNOTE_API_KEY}",
            "Content-Type": "application/json",
        }

        # Submit the diarization job
        logger.info(f"Submitting diarization job for {media_uri}...")
        response = requests.post(
            PYANNOTE_DIARIZE_URL,
            headers=headers,
            json={"url": media_uri},
        )
        if response.status_code != 200:
            logger.warning(f"Diarization request failed: {response.status_code} - {response.text}")
            return []

        job_id = response.json().get("jobId")
        if not job_id:
            logger.warning("Diarization response missing jobId.")
            return []

        logger.info(f"Diarization job created: {job_id}")

        # Poll with gentle backoff: 3s, 5s, 8s, 8s, …
        poll_interval = PYANNOTE_POLL_INTERVAL_INIT
        while True:
            time.sleep(poll_interval)
            poll_interval = min(poll_interval + 2, PYANNOTE_POLL_INTERVAL_MAX)
            poll = requests.get(f"{PYANNOTE_JOBS_URL}/{job_id}", headers=headers)
            if poll.status_code != 200:
                logger.warning(f"Polling error: {poll.status_code} - {poll.text}")
                return []

            data = poll.json()
            status = data.get("status")
            logger.info(f"Diarization job status: {status}")

            if status == "succeeded":
                break
            elif status in ("failed", "canceled"):
                logger.warning(f"Diarization job {status}.")
                return []
            # pending / created / running — keep polling

        output = data.get("output", {})
        turns = [
            {
                "start": round(seg["start"], 2),
                "end": round(seg["end"], 2),
                "speaker": seg["speaker"],
            }
            for seg in output.get("diarization", [])
        ]
        logger.info(
            f"Diarization complete: {len(turns)} turns, "
            f"{len({t['speaker'] for t in turns})} speakers."
        )
        return turns

    # ------------------------------------------------------------------
    # Merge transcript + diarization
    # ------------------------------------------------------------------

    def _merge(self, transcript_segments: list[dict], diarization_turns: list[dict]) -> list[dict]:
        if not diarization_turns:
            for seg in transcript_segments:
                seg["speaker_raw"] = "SPEAKER_00"
        else:
            # ── Step 1: Speaker assignment using original Gemini timestamps ──
            # Gemini's timestamps are drifted but relatively ordered, so overlap-based
            # speaker assignment still works correctly at this stage.
            for seg in transcript_segments:
                best_speaker = "UNKNOWN"
                best_overlap = 0.0
                for turn in diarization_turns:
                    overlap = min(seg["end"], turn["end"]) - max(seg["start"], turn["start"])
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_speaker = turn["speaker"]
                # Fallback: if no overlap found, assign by nearest turn start
                if best_speaker == "UNKNOWN":
                    nearest = min(diarization_turns, key=lambda t: abs(t["start"] - seg["start"]))
                    best_speaker = nearest["speaker"]
                seg["speaker_raw"] = best_speaker

            # ── Step 2: Timestamp correction using positional mapping ──
            # Sort turns by start; map segment i to turn i (clamped).
            # This corrects Gemini's silence-skipping drift without affecting speaker labels.
            sorted_turns = sorted(diarization_turns, key=lambda t: t["start"])
            n_turns = len(sorted_turns)
            for i, seg in enumerate(transcript_segments):
                turn = sorted_turns[min(i, n_turns - 1)]
                seg["start"] = turn["start"]
                seg["end"]   = turn["end"]

        # Build friendly label map: SPEAKER_00 → "Speaker 1", sorted by first appearance
        seen = []
        for seg in transcript_segments:
            if seg["speaker_raw"] not in seen:
                seen.append(seg["speaker_raw"])
        label_map = {raw: f"Speaker {i + 1}" for i, raw in enumerate(seen)}

        merged = []
        for seg in transcript_segments:
            raw = seg.pop("speaker_raw")
            lang = seg.get("language", "")
            is_english = (
                not lang
                or lang.lower() == "unknown"
                or "english" in lang.lower()
                or lang.lower().startswith("en")
            )
            show_translation = (
                not is_english
                and bool(seg.get("text_en"))
                and seg.get("text_en") != seg.get("text")
            )
            merged.append({
                **seg,
                "speaker": label_map.get(raw, raw),
                "show_translation": show_translation,
            })
        return merged, label_map

    # ------------------------------------------------------------------
    # Gemini intelligence layer
    # ------------------------------------------------------------------

    def _analyse(self, full_text: str, merged_segments: list[dict]) -> dict:
        if self._gemini_client is None:
            return {"error": "Gemini API key not configured"}

        speaker_transcript = "\n".join(
            f"[{s['speaker']} {s['start']}s-{s['end']}s]: {s['text']}"
            for s in merged_segments
        )
        # Use friendly speaker labels in prompt so Gemini echoes them back
        prompt = f"""You are an expert meeting and interview analyst. Analyse the following transcript carefully.
                TRANSCRIPT:
                {speaker_transcript}

                Provide a JSON response with exactly these keys:
                {{
                "summary": "<2-4 sentence executive summary of what was discussed>",
                "key_topics": ["<topic1>", "<topic2>", ...],
                "action_items": ["<action item 1>", ...],
                "sentiment_overall": "<positive | neutral | negative>",
                "sentiment_by_speaker": {{
                    "<SPEAKER_ID>": "<positive | neutral | negative>"
                }},
                "sentiment_timeline": [
                    {{"time": "<start_time>s", "sentiment": "<positive|neutral|negative>", "note": "<brief reason>"}}
                ],
                "notable_quotes": [
                    {{
                        "speaker": "<SPEAKER_ID who said this — must match a key in sentiment_by_speaker>",
                        "text": "<verbatim quote in the original language — strong claim, key argument, moment of tension, or character-revealing. No filler.>",
                        "text_en": "<English translation — copy text verbatim if already English>",
                        "significance": "<one sentence: why this quote matters analytically>"
                    }}
                ],
                "language_notes": "<any observations about accent, dialect, code-switching (e.g. Singlish, Mandarin mix)>",
                "speaker_profiles": {{
                    "<SPEAKER_ID>": {{
                        "description": "<2-3 sentence profile: inferred role, personality, communication style. Omit speakers with fewer than 2 meaningful utterances.>",
                        "key_points": ["<main point or argument they made>", "<another key point>"],
                        "languages": ["<language or dialect they spoke>"]
                    }}
                }}
                }}
                Only include speakers who contribute meaningfully. Omit speakers with only 1 utterance or only filler words.

                Return ONLY the JSON object, no markdown, no explanation.
                """
        last_error = None
        for attempt in range(_MAX_RETRIES):
            try:
                response = self._gemini_client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                    ),
                )
                logger.info(f"Gemini raw response: {response.text[:500]}")
                # Strip markdown fences that some models wrap around JSON
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", response.text.strip(), flags=re.MULTILINE)
                return json.loads(cleaned)

            except json.JSONDecodeError as e:
                logger.error(f"Gemini JSON parse error: {e}")
                return {"raw_response": response.text, "parse_error": str(e)}

            except Exception as e:
                last_error = e
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    match = re.search(r"retryDelay.*?(\d+)s", error_str)
                    wait = min(int(match.group(1)) + 2 if match else _RETRY_BASE_DELAY * (2 ** attempt), 30)
                    logger.warning(f"Gemini rate limited (attempt {attempt + 1}/{_MAX_RETRIES}). Waiting {wait}s...")
                    time.sleep(wait)
                else:
                    logger.error(f"Gemini error: {e}")
                    return {"error": error_str}

        logger.error(f"Gemini failed after {_MAX_RETRIES} retries: {last_error}")
        return {"error": f"Rate limit exceeded after {_MAX_RETRIES} retries. Try again in a minute."}

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    async def run(self, audio_path: str, job_id: str, stage_cb=None) -> dict:
        """
        audio_path: local path to audio
        job_id:     used as the pyannoteAI media object key
        stage_cb:   optional callable(str) to report progress stages
        """
        def cb(msg: str):
            if stage_cb:
                stage_cb(msg)
            logger.info(f"Stage: {msg}")

        loop = asyncio.get_event_loop()

        # Upload to pyannote and run Gemini transcription at the same time —
        # they have no dependency on each other so this saves the full upload time.
        cb("Uploading and transcribing simultaneously…")
        upload_task     = loop.run_in_executor(None, self._upload_to_pyannote, audio_path, job_id)
        transcribe_task = loop.run_in_executor(None, self._transcribe, audio_path)
        media_uri, transcription = await asyncio.gather(upload_task, transcribe_task)

        # Diarization can only start once the upload is done
        cb("Diarizing speakers…")
        diarization_turns = await loop.run_in_executor(None, self._diarize, media_uri)

        cb("Merging transcript with speakers…")
        merged, label_map = self._merge(transcription["segments"], diarization_turns)
        cb("Running intelligence analysis…")
        intelligence = await loop.run_in_executor(
            None, self._analyse, transcription["full_text"], merged
        )

        # Remap raw SPEAKER_XX keys to friendly labels in all per-speaker dicts
        if isinstance(intelligence, dict):
            if "sentiment_by_speaker" in intelligence:
                intelligence["sentiment_by_speaker"] = {
                    label_map.get(k, k): v
                    for k, v in intelligence["sentiment_by_speaker"].items()
                }
            if "speaker_profiles" in intelligence:
                intelligence["speaker_profiles"] = {
                    label_map.get(k, k): v
                    for k, v in intelligence["speaker_profiles"].items()
                }

        return {
            "transcription": {
                "language": transcription["language"],
                "full_text": transcription["full_text"],
                "languages_summary": transcription.get("languages_summary", ""),
                "source": transcription.get("source", "unknown"),
            },
            "diarization": {
                "num_speakers": len({s["speaker"] for s in merged}),
                "turns": diarization_turns,
            },
            "speakers": list(label_map.values()),
            "merged_transcript": merged,
            "intelligence": intelligence,
        }

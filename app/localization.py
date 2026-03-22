# Prompts and localization for AudioPipeline

GEMINI_TRANSCRIBE_PROMPT = '''You are an expert multilingual transcriptionist. Listen carefully to this audio.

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

Return ONLY the JSON object, no markdown, no explanation.'''

GEMINI_ANALYZE_PROMPT = '''You are an expert meeting and interview analyst. Analyse the following transcript carefully.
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
                    "<a verbatim quote that reveals something significant — a strong claim, a key argument, a moment of tension, a decision, or something that captures the speaker's character or intent. Avoid filler, pleasantries, or generic statements.>",
                    "<another quote that would be genuinely useful to a researcher or analyst reviewing this conversation>"
                ],
                "language_notes": "<any observations about accent, dialect, code-switching (e.g. Singlish, Mandarin mix)>",
                "speaker_profiles": {{
                    "<SPEAKER_ID>": {{
                        "description": "<2-3 sentence profile: inferred role, personality, communication style based on what they said>",
                        "key_points": ["<main point or argument they made>", "<another key point>"],
                        "languages": ["<language or dialect they spoke>"]
                    }}
                }}
                }}

                Return ONLY the JSON object, no markdown, no explanation.'''

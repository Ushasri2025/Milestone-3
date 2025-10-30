from fastapi import FastAPI, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
import uuid
import os, sys
from typing import Dict, List, Any

# Ensure backend directory is on path so local module imports work when run as script
sys.path.append(os.path.dirname(__file__))

# Note: import heavy ML/dependency modules lazily inside run_pipeline
# so the API module can be imported even if optional deps (numpy, pyannote, transformers)
# are not installed on the host machine.

app = FastAPI()

# Allow frontend (Streamlit) to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store processing jobs
jobs: Dict[str, Dict] = {}

@app.post("/process_audio/")
async def process_audio(request: Request, background_tasks: BackgroundTasks = BackgroundTasks):
    job_id = str(uuid.uuid4())
    save_path = f"temp_{job_id}.wav"

    # Try to read raw body. Note: if the client sends multipart/form-data
    # a proper parser (python-multipart) is required to extract the file cleanly.
    # This fallback reads the raw request body so importing this module
    # does not require python-multipart to be installed.
    body = await request.body()
    with open(save_path, "wb") as buffer:
        buffer.write(body)

    jobs[job_id] = {"status": "queued"}

    background_tasks.add_task(run_pipeline, job_id, save_path)
    return {"job_id": job_id}

def run_pipeline(job_id, file_path):
    try:
        # Lazy import local modules to avoid import-time dependency failures
        try:
            import stt as stt_mod
        except Exception:
            stt_mod = None

        try:
            import diarization as diar_mod
        except Exception:
            diar_mod = None

        try:
            import sync as sync_mod
        except Exception:
            sync_mod = None

        try:
            import summarizer as summarizer_mod
        except Exception:
            summarizer_mod = None

        jobs[job_id]["status"] = "transcribing"
        # transcribe: prefer word-level outputs if available
        if stt_mod is not None:
            try:
                transcript = stt_mod.whisperx_word_stt(file_path)
            except Exception:
                try:
                    segs = stt_mod.whisper_segment_stt(file_path)
                    transcript = stt_mod.naive_expand_segments_to_words(segs)
                except Exception:
                    transcript = stt_mod.mock_stt(file_path)
        else:
            transcript = []

        jobs[job_id]["status"] = "diarizing"
        if diar_mod is not None:
            try:
                ann = diar_mod.diarize_wav(file_path)
                diarized = diar_mod.diarization_to_segments(ann)
            except Exception:
                diarized = []
        else:
            diarized = []

        jobs[job_id]["status"] = "merging"
        # merge transcript words with diarization segments -> turns
        if sync_mod is not None:
            annotated = sync_mod.assign_speaker_to_words(diarized, transcript)
            turns = sync_mod.words_to_diarized_transcript(annotated)
        else:
            turns = []

        jobs[job_id]["status"] = "summarizing"
        if summarizer_mod is not None:
            try:
                summary = summarizer_mod.preserve_speaker_format_and_summarize(turns)
            except Exception:
                summary = ""
        else:
            summary = ""

        jobs[job_id]["status"] = "done"
        jobs[job_id]["result"] = {
            "transcript": transcript,
            "diarized": turns,
            "summary": summary
        }

        os.remove(file_path)
    except Exception as e:
        jobs[job_id]["status"] = f"error: {e}"

@app.get("/status/{job_id}")
def get_status(job_id: str):
    return {"status": jobs.get(job_id, {}).get("status", "not_found")}

@app.get("/result/{job_id}")
def get_result(job_id: str):
    return jobs.get(job_id, {}).get("result", {})

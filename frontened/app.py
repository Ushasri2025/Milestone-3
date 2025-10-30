import streamlit as st
import requests
import time

st.set_page_config(page_title="Speech Processing App", layout="wide")

st.title("🎙️ Speech-to-Text + Diarization + Summarization Demo")

uploaded_file = st.file_uploader("Upload Audio", type=["wav", "mp3", "m4a"])

if uploaded_file:
    st.audio(uploaded_file)
    if st.button("Process Audio"):
        with st.spinner("Uploading and starting backend processing..."):
            # Step 1: Send file to backend
            res = requests.post(
                "http://127.0.0.1:8000/process_audio/",
                data=uploaded_file.getvalue()
            )

            if not res.ok:
                st.error("❌ Failed to send file to backend.")
            else:
                job_id = res.json().get("job_id")
                if not job_id:
                    st.error("Backend did not return a job ID.")
                else:
                    st.success(f"✅ Job started: {job_id}")

                    # Step 2: Poll backend for status
                    status_placeholder = st.empty()
                    while True:
                        status_res = requests.get(f"http://127.0.0.1:8000/status/{job_id}")
                        status = status_res.json().get("status", "unknown")
                        status_placeholder.info(f"🕒 Current status: {status}")

                        if status == "done":
                            break
                        elif "error" in str(status).lower():
                            st.error(f"Backend error: {status}")
                            break
                        time.sleep(2)

                    # Step 3: Fetch final result
                    result_res = requests.get(f"http://127.0.0.1:8000/result/{job_id}")
                    result = result_res.json()

                    st.subheader("🗣️ Diarized Transcript")
                    st.write(result.get("diarized", []))

                    st.subheader("🧠 Summary")
                    st.write(result.get("summary", ""))

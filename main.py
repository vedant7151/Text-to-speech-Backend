from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import whisper
import tempfile
import shutil
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Whisper model once
model = whisper.load_model("small")  # you can use small / medium later

@app.get("/ping")
def ping():
    return {"message": "backend reachable"}

@app.post("/transcribe")
async def transcribe_audio(audio: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".m4a") as tmp:
        shutil.copyfileobj(audio.file, tmp)
        tmp_path = tmp.name

    try:
        result = model.transcribe(
            tmp_path,
            language="en"   # Indian English works perfectly
        )
        print(f"Transcribed: {result['text']}")
        return {"text": result["text"]}
    finally:
        # Clean up temp file
        if tmp_path:
            try:
                os.remove(tmp_path)
            except Exception as e:
                print(f"Failed to clean up temp file: {e}")
    
    
# if __name__ == "__main__":
#     print("Server Started")
#     import uvicorn
#     uvicorn.run(
#         "main:app",
#         host="0.0.0.0",
#         port=8000,
#         reload=True
#     )
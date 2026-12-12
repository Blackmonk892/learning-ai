
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from dotenv import load_dotenv
import os

# Load the existing .env from the parent learning-ai folder
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(env_path)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_methods=["GET"],
    allow_headers=["*"],
)

# Reuse Groq through the OpenAI SDK
client = AsyncOpenAI(
    api_key=os.environ["API_KEY"],
    base_url="https://api.groq.com/openai/v1"
)


async def generate():

    stream = await client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": "Explain transformers in simple terms."
            }
        ],
        stream=True
    )

    try:
        async for chunk in stream:

            token = chunk.choices[0].delta.content

            if token:
                event = json.dumps({"token": token})

                # Send one SSE event to the browser
                yield f"data: {event}\n\n"

        # Tell the browser that generation has completed
        yield "event: done\ndata: {}\n\n"

    finally:
        await stream.close()


@app.get("/stream")
async def stream_response():

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )

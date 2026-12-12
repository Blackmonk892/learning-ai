
import asyncio
import os
import time
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv("../.env")

client = AsyncOpenAI(
    api_key=os.environ["API_KEY"],
    base_url="https://api.groq.com/openai/v1"
)


async def main():

    start_time = time.perf_counter()
    first_chunk_time = None
    last_chunk_time = None

    chunk_count = 0
    full_response = ""

    print("Sending request to Groq...\n")

    # EXPERIMENT 1: Change stream=True to stream=False
    # and observe the difference.
    stream = await client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": "Explain electricity in simple terms."
            }
        ],
        stream=True
    )

    try:

        async for chunk in stream:

            # Incremental content from the current chunk
            content = chunk.choices[0].delta.content

            if content:

                now = time.perf_counter()

                if first_chunk_time is None:
                    first_chunk_time = now

                last_chunk_time = now
                chunk_count += 1
                full_response += content

                elapsed = now - start_time

                # EXPERIMENT 2: Observe individual chunk arrival times
                print(
                    f"\n[{elapsed:.3f}s] "
                    f"Chunk {chunk_count}: {content!r}"
                )

                # EXPERIMENT 3: Observe immediate terminal output
                print(content, end="", flush=True)

        end_time = time.perf_counter()

        print("\n\n========== STREAM METRICS ==========")

        if first_chunk_time is not None:

            ttft = first_chunk_time - start_time

            generation_time = last_chunk_time - first_chunk_time

            total_time = end_time - start_time

            approximate_speed = (
                chunk_count / generation_time
                if generation_time > 0 else 0
            )

            print(f"TTFT: {ttft:.3f} seconds")
            print(f"Total chunks: {chunk_count}")
            print(f"Generation time: {generation_time:.3f} seconds")
            print(f"Total request time: {total_time:.3f} seconds")
            print(f"Approximate speed: {approximate_speed:.2f} chunks/second")

        print("\nComplete response:")
        print(full_response)

    finally:
        await stream.close()


if __name__ == "__main__":

    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("\n\nCtrl+C detected. Request interrupted.")

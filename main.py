# app.py
import os
import mimetypes
from fastapi import FastAPI
from fastapi.responses import Response
from google import genai
from google.genai import types
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()  # this loads .env into os.environ
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

app = FastAPI()


@app.get("/")
def health_check():
    return {"status": "ok"}


# Request model
class PromptRequest(BaseModel):
    prompt: str | None = None


@app.post("/generate")
def generate_image(request: PromptRequest):
    prompt = (
        request.prompt
        or """
    A small group of friends enjoying a wine tasting together at a rustic table.
    They are smiling, swirling glasses of red and white wine, and chatting in a relaxed, elegant setting.
    A cheese and charcuterie board sits in the middle, with soft warm lighting creating a cozy lifestyle vibe.
    The background shows a vineyard view through large windows, evoking a calm and inviting atmosphere.
    The mood is sophisticated yet casual, highlighting the joy of tasting wine in good company.
    """
    )

    model = "gemini-2.5-flash-image-preview"
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]

    generate_content_config = types.GenerateContentConfig(
        response_modalities=["IMAGE", "TEXT"]
    )

    for chunk in client.models.generate_content_stream(
        model=model,
        contents=contents,
        config=generate_content_config,
    ):
        if (
            chunk.candidates
            and chunk.candidates[0].content
            and chunk.candidates[0].content.parts
            and chunk.candidates[0].content.parts[0].inline_data
        ):
            inline_data = chunk.candidates[0].content.parts[0].inline_data
            data_buffer = inline_data.data
            mime_type = inline_data.mime_type or "image/png"

            # return directly as binary response
            return Response(content=data_buffer, media_type=mime_type)

    return {"error": "Image generation failed"}


def main():
    print("Hello from wine-tasting-api!")


if __name__ == "__main__":
    main()

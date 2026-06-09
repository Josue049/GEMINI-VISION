import io
import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from PIL import Image

app = FastAPI()

# Configuración de CORS para que tu backend de Java (o el frontend) pueda conectarse sin bloqueos
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inicializa el cliente leyendo la clave desde las variables de entorno del sistema
api_key = os.environ.get("GEMINI_API_KEY")

client = genai.Client(api_key=api_key)


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    # Validar que el archivo subido sea estrictamente una imagen
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400, detail="El archivo enviado debe ser una imagen."
        )

    try:
        # Leer los bytes del archivo enviado por Java y cargarlos en memoria con PIL
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))

        # Consumir el modelo tal y como lo tenías en tu script original
        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=["Describe lo que ves en esta imagen", image],
        )

        # Retornar la respuesta en formato JSON directo
        return {"text": response.text}

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error al procesar con Gemini: {str(e)}"
        )
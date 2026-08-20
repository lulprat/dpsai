from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import requests
import os

app = FastAPI(title="DPSH AI Server")

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

# Your Render AI API
RENDER_API_URL = "https://dpshai.onrender.com/api"

# Folder containing index.html
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------
# CORS
# ---------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Fine for testing/local development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# SERVE FRONTEND
# ---------------------------------------------------------

@app.get("/")
async def home():
    index_path = os.path.join(BASE_DIR, "index.html")

    if not os.path.exists(index_path):
        raise HTTPException(
            status_code=404,
            detail="index.html was not found"
        )

    return FileResponse(index_path)


# ---------------------------------------------------------
# AI API PROXY
# ---------------------------------------------------------

@app.post("/api")
async def api(request: Request):

    try:
        # Get JSON sent by index.html
        data = await request.json()

        print("Request received from frontend:")
        print(data)

        # Send request to your Render AI server
        response = requests.post(
            RENDER_API_URL,
            json=data,
            timeout=120
        )

        # Raise error if Render server returned an error
        response.raise_for_status()

        # Try to return JSON
        try:
            result = response.json()
            return JSONResponse(content=result)

        except ValueError:
            # If Render returned plain text
            return JSONResponse(
                content={
                    "response": response.text
                }
            )

    except requests.exceptions.Timeout:
        raise HTTPException(
            status_code=504,
            detail="The Render AI server took too long to respond."
        )

    except requests.exceptions.RequestException as e:
        print("Render API error:", str(e))

        raise HTTPException(
            status_code=502,
            detail=f"Could not connect to Render AI server: {str(e)}"
        )

    except Exception as e:
        print("Server error:", str(e))

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ---------------------------------------------------------
# HEALTH CHECK
# ---------------------------------------------------------

@app.get("/health")
async def health():
    return {
        "status": "online",
        "message": "DPSH AI server is running"
    }


# ---------------------------------------------------------
# START SERVER
# ---------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )

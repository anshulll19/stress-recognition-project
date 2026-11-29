"""
main.py
=======

Primary FastAPI application entry point for StressSense AI.
Assembles physiological, video, and multimodal fusion routers.
Leaves backend/physiology_api.py completely unmodified to prevent circular imports.
"""

from backend.physiology_api import app
from backend.fusion_api import router as fusion_router

# Mount the multimodal fusion router
app.include_router(fusion_router)

if __name__ == "__main__":
    import os
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run("backend.main:app", host=host, port=port, reload=True)

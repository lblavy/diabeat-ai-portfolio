from __future__ import annotations

import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

# import du module contenant tout le code backend: inference, explainability, api. 
# app est l'API FastAPI
from diabeat_ui.api import app

__all__ = ["app"]


if __name__ == "__main__":
    import uvicorn

    # Lance un serveur web exposant notre API
    uvicorn.run(app, host="127.0.0.1", port=8000)

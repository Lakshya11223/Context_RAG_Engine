# Python server. It starts once and keeps running, so the models stay loaded.

import traceback
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

import process_pdf

app = FastAPI()
UPLOADS = Path(__file__).parent / "data" / "uploads"


class RunRequest(BaseModel):
    filename: str
    args: list[str]  # for example ["ask", "my question", "para"]


@app.post("/run")
def run(request: RunRequest):
    # .name removes folders, so only files inside data/uploads can be read
    pdf = UPLOADS / Path(request.filename).name
    try:
        return process_pdf.run([str(pdf), *request.args])
    except Exception as error:
        traceback.print_exc()  # show the details in this terminal
        return {"success": False, "error": str(error)}
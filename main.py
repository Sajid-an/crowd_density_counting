from fastapi import FastAPI
from endpoints import router

app = FastAPI(title="Crowd Density Estimator")
app.include_router(router)

@app.get("/")
def root():
    return {"status": "ok", "docs": "/docs"}
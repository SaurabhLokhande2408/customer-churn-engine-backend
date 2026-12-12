
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.routers import ensemble, training
from backend.app.routers import logs
from backend.app.routers import training, ensemble, logs, metrics, session

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Backend API for Customer Churn Prediction",
    version="1.0.0"
)

# CORS configuration
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000"
]

extra_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]
for origin in extra_origins:
    if origin not in origins:
        origins.append(origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "message": "Customer Churn API is running!"
    }


app.include_router(training.router)
app.include_router(ensemble.router)
app.include_router(logs.router)
app.include_router(metrics.router)
app.include_router(session.router)
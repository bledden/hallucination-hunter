#!/usr/bin/env python3
"""Entry point: Run the Hallucination Hunter API server."""

import sys
sys.path.insert(0, "src")

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "hallucination_hunter.api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )

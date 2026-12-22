import os
import secrets

from fastapi import Header, HTTPException, status


def verify_api_key(
    x_api_key: str = Header(default=None, alias="X-API-Key")
):
    expected_key = os.getenv("SUPPORT_API_KEY")

    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is not configured.",
        )

    if not x_api_key or not secrets.compare_digest(
        x_api_key, expected_key
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )

    return True
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.services.gemini_service import (
    GeminiServiceError,
    mask_pii,
    validate_response,
)


def test_pii_is_masked_before_processing():
    message = (
        "My email is test@example.com "
        "and my phone is +94771234567."
    )

    masked = mask_pii(message)

    assert "test@example.com" not in masked
    assert "+94771234567" not in masked
    assert "[EMAIL_REDACTED]" in masked
    assert "[PHONE_REDACTED]" in masked


def test_unsafe_output_is_rejected():
    with pytest.raises(GeminiServiceError):
        validate_response("Please provide your password: 12345")


def test_empty_output_is_rejected():
    with pytest.raises(GeminiServiceError):
        validate_response("")


def test_excessively_long_output_is_rejected():
    with pytest.raises(GeminiServiceError):
        validate_response("A" * 3001)


def test_valid_output_is_accepted():
    response = validate_response(
        "Thank you for contacting us. Please share your order reference."
    )

    assert response.startswith("Thank you")



def test_gemini_failure_returns_safe_503(monkeypatch):
    monkeypatch.setenv("SUPPORT_API_KEY", "test-api-key")

    def simulate_gemini_failure(message):
        raise GeminiServiceError(
            "Foundation model service is temporarily unavailable."
        )

    monkeypatch.setattr(
        main_module,
        "generate_support_response",
        simulate_gemini_failure,
    )

    client = TestClient(main_module.app)

    response = client.post(
        "/generate-response",
        headers={"X-API-Key": "test-api-key"},
        json={"message": "I need help with my order."},
    )

    assert response.status_code == 503
    assert "temporarily unavailable" in response.json()["detail"]

# def test_gemini_failure_returns_safe_503(monkeypatch):
#     def simulate_gemini_failure(message):
#         raise GeminiServiceError(
#             "Foundation model service is temporarily unavailable."
#         )

#     monkeypatch.setattr(
#         main_module,
#         "generate_support_response",
#         simulate_gemini_failure,
#     )

#     client = TestClient(main_module.app)

#     response = client.post(
#         "/generate-response",
#         headers={"X-API-Key": "test-api-key"},
#         json={"message": "I need help with my order."},
#     )

#     assert response.status_code == 503
    assert "temporarily unavailable" in response.json()["detail"]

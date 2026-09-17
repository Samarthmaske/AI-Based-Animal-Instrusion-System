from unittest.mock import MagicMock, patch

import pytest

from src.alerts import AlertManager


@patch("src.alerts.Client")
def test_send_alert_high_risk(mock_client_class):
    mock_client = MagicMock()
    mock_calls = mock_client.calls
    mock_calls.create.return_value.sid = "CA1234567890"
    mock_client_class.return_value = mock_client

    with patch("src.alerts.TWILIO_ACCOUNT_SID", "sid"):
        with patch("src.alerts.TWILIO_AUTH_TOKEN", "token"):
            with patch("src.alerts.TWILIO_FROM_NUMBER", "+1234567890"):
                with patch("src.alerts.TWILIO_TO_NUMBER", "+10987654321"):
                    alert_manager = AlertManager()
                    result = alert_manager.send_alert(
                        risk_level="HIGH",
                        animal_name="elephant",
                        distance_km=1.5,
                        camera_id="camera_1",
                    )

    mock_calls.create.assert_called_once()
    twiml_arg = mock_calls.create.call_args.kwargs.get("twiml")
    assert "elephant" in twiml_arg
    assert "1.50 kilometers" in twiml_arg
    assert result["status"] == "processed"
    assert any("CA1234567890" in status for status in result.get("twilio_statuses", []))


@patch("src.alerts.Client")
def test_send_alert_low_risk(mock_client_class):
    mock_client = MagicMock()
    mock_client_class.return_value = mock_client

    with patch("src.alerts.TWILIO_ACCOUNT_SID", "sid"):
        with patch("src.alerts.TWILIO_AUTH_TOKEN", "token"):
            with patch("src.alerts.TWILIO_FROM_NUMBER", "+1234567890"):
                with patch("src.alerts.TWILIO_TO_NUMBER", "+10987654321"):
                    alert_manager = AlertManager()
                    result = alert_manager.send_alert(
                        risk_level="LOW",
                        animal_name="elephant",
                        distance_km=1.5,
                        camera_id="camera_1",
                    )

    mock_client.calls.create.assert_not_called()
    assert result["status"] == "logged"
    assert "elephant" in result["message"]

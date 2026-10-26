try:
    from twilio.rest import Client
    from twilio.twiml.voice_response import VoiceResponse
except Exception:
    Client = None

    class VoiceResponse:
        """Minimal fallback for building a spoken message when Twilio is not installed.

        Tests only need a string representation containing the spoken text, so
        this lightweight implementation is sufficient for unit tests.
        """

        def __init__(self):
            self._parts = []

        def say(self, text, **_kwargs):
            self._parts.append(text)

        def __str__(self):
            return " ".join(self._parts)

try:
    from twilio.base.exceptions import TwilioRestException
except ImportError:
    TwilioRestException = Exception

from config import (
    TWILIO_ACCOUNT_SID,
    TWILIO_AUTH_TOKEN,
    TWILIO_FROM_NUMBER,
    TWILIO_TO_NUMBER,
    FAST2SMS_API_KEY,
    SMTP_SERVER,
    SMTP_PORT,
    SENDER_EMAIL,
    SENDER_PASSWORD,
    RECEIVER_EMAIL,
    FIREBASE_CRED_PATH,
    CAMERA_LOCATIONS,
    RISK_DISTANCE_THRESHOLD_KM,
    RISK_DISTANCE_THRESHOLD_BY_ANIMAL,
)
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import os
import re
import requests
import threading

try:
    import firebase_admin
    from firebase_admin import credentials, messaging, firestore
    from geopy.distance import geodesic
except ImportError:
    firebase_admin = None


class AlertManager:
    """Manages alert notifications for animal intrusion detections."""

    def __init__(self):
        self.client = None
        if all([TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN]):
            try:
                self.client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
            except Exception:
                self.client = None

        # Initialize Firebase
        self.db = None
        if firebase_admin and FIREBASE_CRED_PATH and os.path.exists(FIREBASE_CRED_PATH):
            try:
                if not firebase_admin._apps:
                    cred = credentials.Certificate(FIREBASE_CRED_PATH)
                    firebase_admin.initialize_app(cred)
                self.db = firestore.client()
                print("Firebase initialized successfully.")
            except Exception as e:
                print(f"Firebase initialization failed: {e}")

    def _sync_twilio_config(self):
        try:
            import config
            global TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER, TWILIO_TO_NUMBER, FAST2SMS_API_KEY
            if hasattr(config, "TWILIO_ACCOUNT_SID"):
                TWILIO_ACCOUNT_SID = config.TWILIO_ACCOUNT_SID
                TWILIO_AUTH_TOKEN = config.TWILIO_AUTH_TOKEN
                TWILIO_FROM_NUMBER = config.TWILIO_FROM_NUMBER
                TWILIO_TO_NUMBER = config.TWILIO_TO_NUMBER
            if hasattr(config, "FAST2SMS_API_KEY"):
                FAST2SMS_API_KEY = config.FAST2SMS_API_KEY
            if all([TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN]):
                if self.client is None or getattr(self.client, "username", None) != TWILIO_ACCOUNT_SID:
                    if Client is not None:
                        self.client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        except Exception:
            pass

    def _has_twilio_credentials(self) -> bool:
        self._sync_twilio_config()
        return all([TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER, TWILIO_TO_NUMBER])

    def _build_twiml(self, animal_name: str, camera_id: str, distance_km: float) -> str:
        response = VoiceResponse()
        message_text = (
            f"Warning! A high-risk animal, {animal_name}, has been detected {distance_km:.2f} kilometers away near camera {camera_id}. "
            "Please stay inside and stay safe."
        )
        response.say(message_text, voice="alice", language="en-US")
        return str(response)

    def send_alert(self, risk_level: str, animal_name: str, distance_km: float, camera_id: str, users: list = None, detect_only_dangerous: bool = False, confidence: float = None) -> dict:
        """Send an alert based on the evaluated risk level.

        LOW risk returns a dashboard notification message.
        HIGH risk triggers a Twilio voice call and email to all registered users.
        """
        self._sync_twilio_config()
        if users is None:
            users = []
            
        risk_level = risk_level.upper() if risk_level else "LOW"
        alert_message = (
            f"[{risk_level}] Animal detected: {animal_name} near {camera_id}."
        )

        if risk_level == "LOW":
            return {
                "status": "logged",
                "message": alert_message,
            }

        twilio_statuses = []
        email_statuses = []
        fcm_statuses = []

        # Find camera coordinates
        camera_coords = None
        for cam in CAMERA_LOCATIONS:
            if cam["id"] == camera_id:
                camera_coords = (cam["latitude"], cam["longitude"])
                break

        # Proximity Alerts via Firebase (App)
        if self.db and camera_coords:
            try:
                users_ref = self.db.collection("users")
                docs = users_ref.stream()
                for doc in docs:
                    user_data = doc.to_dict()
                    user_lat = user_data.get("latitude")
                    user_lon = user_data.get("longitude")
                    fcm_token = user_data.get("fcmToken")

                    # For testing purposes, we assume a distance of 0.0 if location is unknown
                    dist = 0.0
                    if user_lat and user_lon:
                        user_coords = (user_lat, user_lon)
                        dist = geodesic(camera_coords, user_coords).km
                        
                    dist_str = f"{dist:.2f} km" if dist >= 1 else f"{dist * 1000:.0f} meters"
                        
                    # Real-time Firestore notification for in-app listener
                    conf_str = f" ({int(confidence * 100)}% Conf)" if confidence is not None else ""
                    animal_text = f"dangerous animal {animal_name}" if detect_only_dangerous else f"animal {animal_name}"
                    try:
                        self.db.collection("users").document(doc.id).collection("notifications").add({
                            "title": f"⚠️ {animal_name.capitalize()}{conf_str} Detected Nearby!",
                            "body": f"A {animal_text} was detected near {camera_id}{conf_str}. Please be careful.",
                            "timestamp": firestore.SERVER_TIMESTAMP,
                            "read": False,
                            "risk_level": risk_level
                        })
                        print(f"Firestore notification added for {user_data.get('email', doc.id)}")
                    except Exception as e:
                        print(f"Failed to add firestore notification: {e}")

                    # Push Notification
                    if fcm_token:
                        try:
                            message = messaging.Message(
                                notification=messaging.Notification(
                                    title=f"⚠️ {animal_name.capitalize()}{conf_str} Detected Nearby!",
                                    body=f"A {animal_text} was detected near {camera_id}{conf_str}. Please be careful.",
                                ),
                                token=fcm_token,
                            )
                            messaging.send(message)
                            fcm_statuses.append(f"{user_data.get('email', 'User')}: sent")
                        except Exception as e:
                            print(f"Failed to send FCM: {e}")
            except Exception as e:
                print(f"Failed to send proximity push notifications: {e}")

        # Open a single SMTP connection for all emails in this batch
        smtp_server = None
        if SMTP_SERVER and SMTP_PORT and SENDER_EMAIL and SENDER_PASSWORD and SENDER_EMAIL != "your_email@gmail.com":
            try:
                smtp_server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
                smtp_server.starttls()
                password = SENDER_PASSWORD.replace(" ", "")
                smtp_server.login(SENDER_EMAIL, password)
            except Exception as e:
                print(f"Failed to connect to SMTP: {e}")
                smtp_server = None

        for user in users:
            phone = user.get("phone")
            email = user.get("email")

            # Phone Alert (Fast2SMS & Twilio)
            if phone:
                sms_sent = False
                digits = re.sub(r"\D", "", phone)
                clean_phone = digits[-10:] if len(digits) >= 10 else digits

                # 1. Fast2SMS for Indian phone numbers (Real custom warning SMS)
                if FAST2SMS_API_KEY and FAST2SMS_API_KEY != "YOUR_FAST2SMS_API_KEY_HERE" and len(clean_phone) == 10:
                    try:
                        url = "https://www.fast2sms.com/dev/bulkV2"
                        animal_text = f"dangerous animal {animal_name}" if detect_only_dangerous else f"animal {animal_name}"
                        message = f"URGENT: High-risk {animal_text} detected {distance_km:.1f}km away near {camera_id}! Stay safe."
                        payload = {
                            "message": message,
                            "language": "english",
                            "route": "q",
                            "numbers": clean_phone,
                        }
                        headers = {
                            "authorization": FAST2SMS_API_KEY
                        }
                        response = requests.post(url, data=payload, headers=headers)
                        result = response.json()
                        if result.get("return") is True:
                            twilio_statuses.append(f"{user.get('username', 'user')}: Fast2SMS sent")
                            sms_sent = True
                        else:
                            print(f"Fast2SMS error for {phone}: {result}")
                            if result.get("status_code") == 999:
                                twilio_statuses.append(f"{user.get('username', 'user')}: Fast2SMS needs ₹100 recharge")
                            else:
                                twilio_statuses.append(f"{user.get('username', 'user')}: Fast2SMS error")
                    except Exception as exc:
                        print(f"Fast2SMS exception for {phone}: {exc}")
                        twilio_statuses.append(f"{user.get('username', 'user')}: Fast2SMS error")

                # 2. Twilio (Voice Call & Fallback SMS)
                if self._has_twilio_credentials() and self.client:
                    try:
                        twiml = self._build_twiml(animal_name, camera_id, distance_km)
                        call = self.client.calls.create(
                            twiml=twiml,
                            from_=TWILIO_FROM_NUMBER,
                            to=phone,
                        )
                        twilio_statuses.append(f"{user.get('username', 'user')}: sent ({call.sid})")
                    except Exception as exc:
                        print(f"Twilio call error for {phone}: {exc}")

                    if not sms_sent:
                        try:
                            animal_text = f"dangerous animal {animal_name}" if detect_only_dangerous else f"animal {animal_name}"
                            sms_body = f"URGENT: High-risk {animal_text} detected {distance_km:.1f}km away near {camera_id}! Stay safe."
                            try:
                                msg = self.client.messages.create(
                                    body=sms_body,
                                    from_=TWILIO_FROM_NUMBER,
                                    to=phone,
                                )
                                twilio_statuses.append(f"{user.get('username', 'user')}: Twilio SMS sent ({msg.sid})")
                                sms_sent = True
                            except Exception as sms_err:
                                if "predefined SMS templates" in str(sms_err) or "trial" in str(sms_err).lower():
                                    msg = self.client.messages.create(
                                        body="sms_appointment_reminders",
                                        from_=TWILIO_FROM_NUMBER,
                                        to=phone,
                                    )
                                    twilio_statuses.append(f"{user.get('username', 'user')}: Twilio trial template sent")
                                    sms_sent = True
                                else:
                                    raise sms_err
                        except Exception as exc:
                            print(f"Twilio SMS error for {phone}: {exc}")

                if not sms_sent and not self._has_twilio_credentials() and (not FAST2SMS_API_KEY or FAST2SMS_API_KEY == "YOUR_FAST2SMS_API_KEY_HERE"):
                    twilio_statuses.append(f"{user.get('username', 'user')}: disabled")
            
            # Email Alert
            if email:
                if smtp_server:
                    email_status = self._send_email(smtp_server, animal_name, camera_id, distance_km, email, detect_only_dangerous)
                else:
                    email_status = "disabled (connection failed)"
                email_statuses.append(f"{user.get('username', 'user')}: {email_status}")

        # If no database users, fallback to config recipient
        if not users:
            if TWILIO_TO_NUMBER:
                sms_sent = False
                digits = re.sub(r"\D", "", TWILIO_TO_NUMBER)
                clean_phone = digits[-10:] if len(digits) >= 10 else digits

                # 1. Fast2SMS for Indian phone numbers (Real custom warning SMS)
                if FAST2SMS_API_KEY and FAST2SMS_API_KEY != "YOUR_FAST2SMS_API_KEY_HERE" and len(clean_phone) == 10:
                    try:
                        url = "https://www.fast2sms.com/dev/bulkV2"
                        animal_text = f"dangerous animal {animal_name}" if detect_only_dangerous else f"animal {animal_name}"
                        message = f"URGENT: High-risk {animal_text} detected {distance_km:.1f}km away near {camera_id}! Stay safe."
                        payload = {
                            "message": message,
                            "language": "english",
                            "route": "q",
                            "numbers": clean_phone,
                        }
                        headers = {
                            "authorization": FAST2SMS_API_KEY
                        }
                        response = requests.post(url, data=payload, headers=headers)
                        result = response.json()
                        if result.get("return") is True:
                            twilio_statuses.append("fallback: Fast2SMS sent")
                            sms_sent = True
                        else:
                            print(f"Fast2SMS error for fallback: {result}")
                            if result.get("status_code") == 999:
                                twilio_statuses.append("fallback: Fast2SMS needs ₹100 recharge")
                            else:
                                twilio_statuses.append("fallback: Fast2SMS error")
                    except Exception as exc:
                        print(f"Fast2SMS exception for fallback: {exc}")
                        twilio_statuses.append("fallback: Fast2SMS error")

                # 2. Twilio (Voice Call & Fallback SMS)
                if self._has_twilio_credentials() and self.client:
                    try:
                        twiml = self._build_twiml(animal_name, camera_id, distance_km)
                        call = self.client.calls.create(
                            twiml=twiml,
                            from_=TWILIO_FROM_NUMBER,
                            to=TWILIO_TO_NUMBER,
                        )
                        twilio_statuses.append(f"fallback: sent ({call.sid})")
                    except Exception as exc:
                        print(f"Twilio call error for fallback: {exc}")

                    if not sms_sent:
                        try:
                            animal_text = f"dangerous animal {animal_name}" if detect_only_dangerous else f"animal {animal_name}"
                            sms_body = f"URGENT: High-risk {animal_text} detected {distance_km:.1f}km away near {camera_id}! Stay safe."
                            try:
                                msg = self.client.messages.create(
                                    body=sms_body,
                                    from_=TWILIO_FROM_NUMBER,
                                    to=TWILIO_TO_NUMBER,
                                )
                                twilio_statuses.append(f"fallback: Twilio SMS sent ({msg.sid})")
                                sms_sent = True
                            except Exception as sms_err:
                                if "predefined SMS templates" in str(sms_err) or "trial" in str(sms_err).lower():
                                    msg = self.client.messages.create(
                                        body="sms_appointment_reminders",
                                        from_=TWILIO_FROM_NUMBER,
                                        to=TWILIO_TO_NUMBER,
                                    )
                                    twilio_statuses.append("fallback: Twilio trial template sent")
                                    sms_sent = True
                                else:
                                    raise sms_err
                        except Exception as exc:
                            print(f"Twilio SMS error for fallback: {exc}")

                if not sms_sent and not self._has_twilio_credentials() and (not FAST2SMS_API_KEY or FAST2SMS_API_KEY == "YOUR_FAST2SMS_API_KEY_HERE"):
                    twilio_statuses.append("fallback: disabled")
            
            if RECEIVER_EMAIL:
                if isinstance(RECEIVER_EMAIL, list):
                    emails = RECEIVER_EMAIL
                else:
                    emails = [e.strip() for e in RECEIVER_EMAIL.split(',') if e.strip()]
                for email_address in emails:
                    if smtp_server:
                        email_status = self._send_email(smtp_server, animal_name, camera_id, distance_km, email_address, detect_only_dangerous)
                    else:
                        email_status = "disabled (connection failed)"
                    email_statuses.append(f"fallback: {email_status}")

        if smtp_server:
            try:
                smtp_server.quit()
            except Exception:
                pass

        return {
            "status": "processed",
            "twilio_statuses": twilio_statuses,
            "phone_statuses": twilio_statuses,
            "email_statuses": email_statuses,
            "fcm_statuses": fcm_statuses,
            "message": alert_message,
        }

    def send_alert_async(
        self,
        risk_level: str,
        animal_name: str,
        distance_km: float,
        camera_id: str,
        users: list = None,
        detect_only_dangerous: bool = False,
        confidence: float = 0.0,
        on_complete=None,
    ):
        """Asynchronously dispatches send_alert in a background daemon thread so video streaming never blocks."""
        def _worker():
            try:
                alert_users = users
                if alert_users is None:
                    try:
                        from src.database import get_all_users
                        local_users = get_all_users()
                        fb_users = self.get_firebase_users()
                        existing_emails = {u.get("email") for u in local_users if u.get("email")}
                        alert_users = local_users.copy()
                        for fb_u in fb_users:
                            if fb_u.get("email") not in existing_emails and fb_u.get("email") != "Unknown":
                                alert_users.append({
                                    "username": fb_u.get("email").split("@")[0],
                                    "email": fb_u.get("email"),
                                    "phone": fb_u.get("phone") if fb_u.get("phone") != "Not Provided" else None,
                                })
                    except Exception as db_err:
                        print(f"Async alert user resolution error: {db_err}")
                        alert_users = []

                res = self.send_alert(
                    risk_level=risk_level,
                    animal_name=animal_name,
                    distance_km=distance_km,
                    camera_id=camera_id,
                    users=alert_users,
                    detect_only_dangerous=detect_only_dangerous,
                    confidence=confidence,
                )
                if on_complete:
                    on_complete(res)
            except Exception as e:
                print(f"Async alert exception: {e}")

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return t

    def _send_email(self, server, animal_name: str, camera_id: str, distance_km: float, to_email: str, detect_only_dangerous: bool = False) -> str:
        """Sends an email alert using an existing SMTP connection."""
        if not to_email:
            return "disabled (no email)"

        animal_text = f"dangerous animal {animal_name}" if detect_only_dangerous else f"animal {animal_name}"
        subject = f"URGENT: High-Risk Animal Detected! ({animal_name})"
        body = (
            f"Warning! A {animal_text} has been detected near camera {camera_id}.\n\n"
            "Please stay inside and stay safe."
        )

        msg = MIMEMultipart()
        msg['From'] = SENDER_EMAIL
        msg['To'] = to_email
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))

        try:
            text = msg.as_string()
            server.sendmail(SENDER_EMAIL, to_email, text)
            return "sent"
        except Exception as e:
            print(f"Failed to send email to {to_email}: {e}")
            return "error"

    def get_firebase_users(self):
        """Fetch all mobile app users from Firestore."""
        if not self.db:
            return []
        users = []
        try:
            docs = self.db.collection("users").stream()
            for doc in docs:
                data = doc.to_dict()
                users.append({
                    "id": doc.id,
                    "email": data.get("email", "Unknown"),
                    "phone": data.get("phone", "Not Provided"),
                    "latitude": data.get("latitude"),
                    "longitude": data.get("longitude"),
                    "has_fcm": bool(data.get("fcmToken")),
                    "last_updated": str(data.get("lastUpdated", "Unknown"))
                })
        except Exception as e:
            print(f"Failed to fetch firebase users: {e}")
        return users

    def update_firebase_user(self, doc_id: str, phone: str = None, email: str = None) -> bool:
        """Update a mobile app user's document in Firestore."""
        if not self.db or not doc_id:
            return False
        try:
            update_data = {}
            if phone is not None:
                update_data["phone"] = phone
            if email is not None:
                update_data["email"] = email
            if update_data:
                self.db.collection("users").document(doc_id).update(update_data)
                return True
        except Exception as e:
            print(f"Failed to update Firebase user {doc_id}: {e}")
        return False

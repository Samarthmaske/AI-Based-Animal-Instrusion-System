import smtplib
from email.mime.text import MIMEText
import time
from config import SMTP_SERVER, SMTP_PORT, SENDER_EMAIL, SENDER_PASSWORD

users = ["samarthmaske8@gmail.com", "samarthmaske1234@gmail.com", "v.gurav@example.com"]

print("Starting to send multiple emails...")
for email in users:
    try:
        msg = MIMEText(f"This is a test email to {email}")
        msg['Subject'] = 'Test Multiple Emails'
        msg['From'] = SENDER_EMAIL
        msg['To'] = email
        
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        password = SENDER_PASSWORD.replace(" ", "")
        server.login(SENDER_EMAIL, password)
        server.sendmail(SENDER_EMAIL, email, msg.as_string())
        server.quit()
        print(f"Successfully sent to {email}")
        time.sleep(1)
    except Exception as e:
        print(f"Failed to send to {email}: {e}")

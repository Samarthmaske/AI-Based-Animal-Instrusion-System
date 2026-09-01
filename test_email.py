import smtplib
from email.mime.text import MIMEText

try:
    from config import SMTP_SERVER, SMTP_PORT, SENDER_EMAIL, SENDER_PASSWORD
    print(f"Server: {SMTP_SERVER}:{SMTP_PORT}")
    print(f"Sender: {SENDER_EMAIL}")
    
    # Remove spaces from the password if it's an app password
    password = SENDER_PASSWORD.replace(" ", "")

    msg = MIMEText("This is a test email")
    msg['Subject'] = 'Test'
    msg['From'] = SENDER_EMAIL
    msg['To'] = SENDER_EMAIL  # Send to self

    server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
    server.starttls()
    server.login(SENDER_EMAIL, password)
    server.sendmail(SENDER_EMAIL, SENDER_EMAIL, msg.as_string())
    server.quit()
    print("Email sent successfully!")
except Exception as e:
    print(f"Error: {e}")

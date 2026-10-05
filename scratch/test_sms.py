import requests

FAST2SMS_API_KEY = "fBidXFeE2DrZdHO8LDMK40r2asm7aQAYShXKa9EC4PnE2Bdjm4jz1Cfsk4Jj"
url = "https://www.fast2sms.com/dev/bulkV2"
message = "Notice: A animal cat was detected 5.0km away near camera_1."
payload = {
    "message": message,
    "language": "english",
    "route": "q",
    "numbers": "7276123098",
}
headers = {
    "authorization": FAST2SMS_API_KEY
}

print("Sending request...")
response = requests.post(url, data=payload, headers=headers)
print(f"Status Code: {response.status_code}")
print(f"Response: {response.text}")

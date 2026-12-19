import os
import requests
from dotenv import load_dotenv

load_dotenv()

FAST2SMS_API_KEY = os.getenv("FAST2SMS_API_KEY")


def send_sms(to_number, message_text):

    url = "https://www.fast2sms.com/dev/bulkV2"

    headers = {
        "authorization": FAST2SMS_API_KEY,
        "Content-Type": "application/json"
    }

    data = {
        "route": "q",
        "message": message_text,
        "numbers": to_number
    }

    response = requests.post(
        url,
        headers=headers,
        json=data
    )

    print("STATUS:", response.status_code)
    print("FAST2SMS RESPONSE:", response.text)

    if response.status_code != 200:
        return {
            "success": False,
            "status_code": response.status_code,
            "response": response.text
        }

    return response.json()
def sms(to_number, message_text):
    return send_sms(to_number, message_text)
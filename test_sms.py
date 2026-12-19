from backend.alerts import send_sms

result = send_sms(
    "9080351443",
    "OIL-SIF Sentinel test alert. SMS connection successful."
)

print(result)
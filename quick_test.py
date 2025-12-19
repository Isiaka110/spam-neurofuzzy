import requests

# The URL of your running Flask app
url = "http://127.0.0.1:5000/predict"

# The data you want to check
payload = {"text": "URGENT: You have won a prize! Click here now."}

# Sending the POST request
try:
    response = requests.post(url, json=payload)
    print("Status Code:", response.status_code)
    print("Response JSON:", response.json())
except Exception as e:
    print("An error occurred:", e)
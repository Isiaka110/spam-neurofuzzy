import requests
import json

def test_spam_system():
    url = "http://127.0.0.1:5000/predict"
    
    # Diverse test cases to trigger different Fuzzy categories
    test_messages = [
        {"text": "Hey, are we still meeting for lunch at 2pm?"}, # Likely HAM
        {"text": "WINNER! You have won a £1000 cash prize. Call 09012345678 to claim now!"}, # Likely SPAM
        {"text": "Your account security code is 4421. Do not share this with anyone."}, # Likely UNCERTAIN/HAM
        {"text": "URGENT: Final notice for your unpaid bill. Click here to avoid disconnection."}, # Likely SPAM/UNCERTAIN
        {"text": "Free entry into our weekly competition! Text WIN to 80085."} # Likely SPAM
    ]

    print(f"{'MESSAGE':<50} | {'LABEL':<12} | {'CONFIDENCE'}")
    print("-" * 80)

    for msg in test_messages:
        try:
            response = requests.post(url, json=msg)
            if response.status_code == 200:
                result = response.json()['data']
                print(f"{result['text'][:47] + '...':<50} | {result['label']:<12} | {result['confidence']}")
            else:
                print(f"Error: Received status code {response.status_code}")
        except Exception as e:
            print(f"Connection failed: {e}")

if __name__ == "__main__":
    test_spam_system()
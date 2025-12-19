import pandas as pd
import requests
import zipfile
import io
import os

def download_and_prepare_data():
    """
    Downloads the UCI SMS Spam Collection dataset and saves it as a CSV.
    This handles the raw data acquisition phase.
    """
    url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    print("Downloading dataset...")
    
    try:
        response = requests.get(url)
        # FIX: Changed status_status to status_code
        if response.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                # The main file inside is 'SMSSpamCollection' (tab-separated)
                with z.open('SMSSpamCollection') as f:
                    df = pd.read_csv(f, sep='\t', names=['label', 'text'])
            
            # Ensure the data directory exists
            os.makedirs('data', exist_ok=True)
            
            # Save to the data folder as CSV
            output_path = os.path.join('data', 'raw_spam_dataset.csv')
            df.to_csv(output_path, index=False)
            print(f"Dataset saved to {output_path}")
            return df
        else:
            print(f"Failed to download dataset. Status code: {response.status_code}")
            return None
    except Exception as e:
        print(f"An error occurred: {e}")
        return None

if __name__ == "__main__":
    download_and_prepare_data()
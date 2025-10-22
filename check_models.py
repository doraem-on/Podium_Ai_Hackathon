import google.generativeai as genai
import os
from dotenv import load_dotenv

def list_my_models():
    """
    Lists all generative models available to the API key
    that support the 'generateContent' method.
    """
    try:
        # Load the .env file to get the API key
        load_dotenv()
        
        GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')
        
        if not GOOGLE_API_KEY:
            print("Error: GOOGLE_API_KEY not found in .env file.")
            print("Please make sure your .env file is in the same directory.")
            return

        genai.configure(api_key=GOOGLE_API_KEY)

        print("Finding available models for your API key...")
        print("=" * 40)

        count = 0
        # List all models
        for m in genai.list_models():
            # Check if 'generateContent' (the method we use) is supported
            if 'generateContent' in m.supported_generation_methods:
                count += 1
                print(f"✅ Model Name: {m.name}")
                print(f"   Display Name: {m.display_name}")
                print(f"   Supported Methods: {m.supported_generation_methods}")
                print("-" * 40)
        
        if count == 0:
            print("No models found that support 'generateContent'.")
            print("Please check your API key and project settings in Google AI Studio.")
        else:
            print(f"Found {count} usable models.")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    list_my_models()
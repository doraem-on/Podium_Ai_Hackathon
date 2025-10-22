import os
from groq import Groq
from dotenv import load_dotenv
import base64
import io

# Load environment variables (your API keys)
load_dotenv()

try:
    # --- CONFIGURE GROQ ---
    GROQ_API_KEY = os.getenv('GROQ_API_KEY')
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not found. Please check your .env file.")
    
    # Initialize the Groq client
    client = Groq(api_key=GROQ_API_KEY)
    
    # Using Groq's current recommended Llama 4 vision model
    model = "meta-llama/llama-4-scout-17b-16e-instruct" 
    
    print(f"[AI_CLASSIFIER] Groq client initialized successfully with {model}.")

except Exception as e:
    print(f"[AI_CLASSIFIER] Error initializing Groq client: {e}")
    client = None
    model = None

def _convert_bytes_to_base64(image_bytes):
    """Helper function to convert image bytes to a Base64 string."""
    return base64.b64encode(image_bytes).decode('utf-8')

def _get_system_prompt_for_mode(mode):
    """Selects the correct system prompt based on the analysis mode."""
    if mode == "competitor":
        print("[AI_CLASSIFIER] Using COMPETITOR S.C.A.N. prompt.")
        return (
            "You are a rival F1 team's chief aerodynamicist, highly skilled in identifying subtle design changes. "
            "You will be given two images: 'Image 1 (Baseline)' is the competitor's car from the *last* race. "
            "'Image 2 (Current)' is their car from *this* race. "
            "A new aerodynamic part or a modification to an existing part is GUARANTEED to exist in Image 2. "
            "Your ONLY job is to find and describe this new or modified part. Be extremely concise and use technical F1 terminology. "
            "Examples: 'New vertical slot on front wing endplate.', 'Modified sidepod inlet geometry.', 'Additional Gurney flap on rear wing element.'"
        )
    else: # Default is "damage" or "scrutineering"
        print("[AI_CLASSIFIER] Using SCRUTINEERING (Damage) prompt.")
        return (
            "You are a high-precision F1 visual analysis engine for race scrutineers. "
            "You will be given two images: 'Image 1 (Baseline)' is a perfect component. 'Image 2 (Current)' is the component after use. "
            "A physical defect (damage, scuff, crack, wear) is GUARANTEED to exist in Image 2. "
            "Your ONLY job is to find and describe this one defect. Be concise and precise. "
            "Examples: 'A red crack has appeared.', 'Tire blistering on surface.', 'Scuff marks on the floor edge.', 'Minor paint chip.'"
        )

def classify_change(baseline_crop_bytes, current_crop_bytes, mode="damage"):
    """
    Uses Groq's Llama 4 vision model to classify the difference between two image crops.
    """
    if client is None or model is None:
        return "AI model not initialized. Check API key and configuration."

    try:
        base64_baseline = _convert_bytes_to_base64(baseline_crop_bytes)
        base64_current = _convert_bytes_to_base64(current_crop_bytes)

        system_prompt = _get_system_prompt_for_mode(mode)
        
        user_prompt_content = [
            {"type": "text", "text": "Image 1 (Baseline):"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_baseline}"}},
            {"type": "text", "text": "Image 2 (Current):"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_current}"}},
            {"type": "text", "text": "**A difference exists. State what it is.**"}
        ]

        print(f"[AI_CLASSIFIER] Sending request to Groq API with model: {model} (Mode: {mode})...")
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt_content}
            ],
            max_tokens=100 
        )
        
        classification = response.choices[0].message.content.strip()
        print(f"[AI_CLASSIFIER] Groq response: {classification}")
        
        return classification

    except Exception as e:
        print(f"[AI_CLASSIFIER] Error during Groq API call: {e}")
        # Improve error handling for specific Groq issues
        if "insufficient_quota" in str(e):
            return "AI Error: Insufficient Groq quota. Please check your Groq billing."
        elif "model_decommissioned" in str(e) or "invalid_request_error" in str(e):
            return "AI Error: Groq model issue. Check model name or Groq API status."
        return f"AI Error: {str(e)}"
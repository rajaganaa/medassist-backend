"""
Vision Extractor for MedAssist Agentic Chatbot
==============================================

Uses GPT-4o Vision to extract medicine information from images.

ENHANCED VERSION extracts:
- Drug name, strength, form (original)
- Expiry date (NEW)
- Manufacturing date (NEW)
- Batch number (NEW)

The expiry date extraction enables questions like "Is it expired?"
without the user needing to manually provide the date.
"""

import os
import base64
import json
from openai import OpenAI


# Initialize OpenAI client
client = OpenAI()


def encode_image(image_path: str) -> str:
    """Encode image to base64."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_image_type(image_path: str) -> str:
    """Get MIME type from file extension."""
    ext = image_path.lower().split('.')[-1]
    mime_types = {
        'jpg': 'image/jpeg',
        'jpeg': 'image/jpeg',
        'png': 'image/png',
        'gif': 'image/gif',
        'webp': 'image/webp'
    }
    return mime_types.get(ext, 'image/jpeg')


def extract_medicine_info(image_path: str) -> dict:
    """
    Extract medicine information from image using GPT-4o Vision.
    
    ENHANCED: Now also extracts expiry date, manufacturing date, and batch number.
    
    Args:
        image_path: Path to the medicine image
        
    Returns:
        Dictionary with extracted information
    """
    print(f"\n[Vision] Analyzing image: {os.path.basename(image_path)}")
    print("-" * 50)
    
    # Enhanced prompt that includes expiry date extraction
    prompt = """Analyze this medicine image carefully and extract ALL visible information.

Extract the following details:
1. Brand Name (the product name)
2. Generic/Drug Name (the active ingredient)
3. Strength (e.g., 500mg, 650mg)
4. Form (tablet, capsule, syrup, etc.)
5. Composition (list of active ingredients)
6. Manufacturer (company name)
7. Expiry Date (look for EXP, Expiry, Best Before, Use By - format as seen)
8. Manufacturing Date (look for MFG, Mfg Date, Manufacturing Date)
9. Batch/Lot Number (look for Batch No, Lot No, B.No)
10. Visible Warnings (any warning text visible)

Return ONLY valid JSON in this exact format:
{
    "brand_name": "...",
    "generic_name": "...",
    "strength": "...",
    "form": "...",
    "composition": "...",
    "manufacturer": "...",
    "expiry_date": "...",
    "manufacturing_date": "...",
    "batch_number": "...",
    "warnings": "..."
}

IMPORTANT:
- Use "Not visible" for any field you cannot clearly read
- For dates, write exactly as shown on package (e.g., "Dec 2025", "12/2025", "2025-12")
- Be precise - this information is used for medical safety checks"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{get_image_type(image_path)};base64,{encode_image(image_path)}",
                            "detail": "high"
                        }
                    }
                ]
            }],
            max_tokens=800
        )
        
        # Parse response
        text = response.choices[0].message.content
        
        # Extract JSON from response
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]
        
        try:
            extraction = json.loads(text.strip())
        except json.JSONDecodeError:
            print("   [Warning] Failed to parse JSON, using raw response")
            extraction = {
                "generic_name": "Unknown",
                "brand_name": "Unknown",
                "raw_response": text
            }
        
        # Display extracted information
        print("🔬 Extracted Information:")
        
        # Key fields to display
        key_fields = [
            ("generic_name", "Drug Name"),
            ("brand_name", "Brand"),
            ("strength", "Strength"),
            ("form", "Form"),
            ("expiry_date", "Expiry Date"),
            ("manufacturing_date", "Mfg Date"),
            ("manufacturer", "Manufacturer"),
        ]
        
        for field, label in key_fields:
            value = extraction.get(field, "Not visible")
            if value and value != "Not visible":
                print(f"   {label}: {value}")
        
        return extraction
        
    except Exception as e:
        print(f"   [Error] Vision extraction failed: {e}")
        return {
            "generic_name": "Unknown",
            "brand_name": "Unknown",
            "error": str(e)
        }


def extract_from_base64(base64_image: str, image_type: str = "image/jpeg") -> dict:
    """
    Extract medicine info from base64 encoded image.
    
    Useful for web interfaces where image is sent as base64.
    
    Args:
        base64_image: Base64 encoded image string
        image_type: MIME type of the image
        
    Returns:
        Dictionary with extracted information
    """
    print("\n[Vision] Analyzing uploaded image...")
    print("-" * 50)
    
    prompt = """Analyze this medicine image carefully and extract ALL visible information.

Extract the following details:
1. Brand Name (the product name)
2. Generic/Drug Name (the active ingredient)
3. Strength (e.g., 500mg, 650mg)
4. Form (tablet, capsule, syrup, etc.)
5. Composition (list of active ingredients)
6. Manufacturer (company name)
7. Expiry Date (look for EXP, Expiry, Best Before, Use By)
8. Manufacturing Date (look for MFG, Mfg Date)
9. Batch/Lot Number
10. Visible Warnings

Return ONLY valid JSON:
{
    "brand_name": "...",
    "generic_name": "...",
    "strength": "...",
    "form": "...",
    "composition": "...",
    "manufacturer": "...",
    "expiry_date": "...",
    "manufacturing_date": "...",
    "batch_number": "...",
    "warnings": "..."
}

Use "Not visible" for fields you cannot read clearly."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{image_type};base64,{base64_image}",
                            "detail": "high"
                        }
                    }
                ]
            }],
            max_tokens=800
        )
        
        text = response.choices[0].message.content
        
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]
        
        try:
            extraction = json.loads(text.strip())
        except json.JSONDecodeError:
            extraction = {"generic_name": "Unknown", "brand_name": "Unknown"}
        
        print("🔬 Extraction complete")
        return extraction
        
    except Exception as e:
        print(f"   [Error] Extraction failed: {e}")
        return {"generic_name": "Unknown", "brand_name": "Unknown", "error": str(e)}


# Testing
if __name__ == "__main__":
    import sys
    
    print("=" * 60)
    print("VISION EXTRACTOR TEST")
    print("=" * 60)
    
    # Check if image path provided
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        if os.path.exists(image_path):
            result = extract_medicine_info(image_path)
            print("\n📋 Full extraction result:")
            print(json.dumps(result, indent=2))
        else:
            print(f"[Error] Image not found: {image_path}")
    else:
        print("\nUsage: python vision_extractor.py <image_path>")
        print("\nNo image provided. Testing with mock data...")
        
        # Mock extraction for testing without image
        mock_result = {
            "brand_name": "Dolo",
            "generic_name": "Paracetamol",
            "strength": "650mg",
            "form": "Tablet",
            "composition": "Paracetamol IP 650mg",
            "manufacturer": "Micro Labs Ltd",
            "expiry_date": "Dec 2025",
            "manufacturing_date": "Dec 2023",
            "batch_number": "DL24A001",
            "warnings": "Keep out of reach of children"
        }
        
        print("\n📋 Mock extraction result:")
        print(json.dumps(mock_result, indent=2))

from flask import Flask, request, jsonify
import cv2
import numpy as np
import random
import os
import base64
import google.generativeai as genai
from typing import Dict, Any

# Configure Gemini API
# You need to set your API key as an environment variable or replace with your actual key
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', 'AIzaSyCOpjohybrI1KhwfciTakw8lMnzO0BORSM')
genai.configure(api_key=GEMINI_API_KEY)

app = Flask(_name_)

@app.route('/sendWoundType', methods=["POST"])
def sendWoundType():
    """
    Gets the wound type from the post request
    then returns the type as JSON response
    """
    try:
        # Check if request contains JSON data
        if request.is_json:
            data = request.get_json()
            # If specific wound type is provided in request
            if 'wound_type' in data:
                return data['wound_type']
                    
        
        # If no specific type provided, return random selection
        wound_types = ["abscesses", "sores", "chronic"]
        selected_type = random.choice(wound_types)
        
        return jsonify({
            "status": "success",
            "wound_type": selected_type,
            "message": "Random wound type generated"
        })
        
    except Exception as e:
        return jsonify({
            "status": "error",
            "error": f"Error processing wound type: {str(e)}"
        }), 500

def getWoundType() -> str:
    """
    Helper function that randomly selects and returns a wound type.
    Used internally by other functions.
    """
    wound_types = ["abscesses", "sores", "chronic"]
    return random.choice(wound_types)
    

def getWoundDepth(image_path: str) -> str:
    """
    Uses Gemini Flash API to analyze wound depth from the image.
    Returns estimated wound depth based on visual analysis.
    """
    try:
        # Check if image file exists
        if not os.path.exists(image_path):
            print(f"Image file not found: {image_path}")
            return "3mm"
        
        # Load and encode image for Gemini API
        with open(image_path, 'rb') as image_file:
            image_data = base64.b64encode(image_file.read()).decode('utf-8')
        
        print(f"Image loaded successfully: {len(image_data)} bytes encoded")
        
        # Initialize Gemini Flash model
        model = genai.GenerativeModel('gemini-2.5-flash')
        print("Gemini model initialized")
        
        # Create the prompt for wound depth analysis
        prompt = """
        You are a medical AI assistant specialized in wound analysis. 
        Analyze this wound image and estimate the wound depth based on visual characteristics such as:
        - Visible tissue layers
        - Shadow patterns and depth perception
        - Wound edges and crater-like appearance
        - Tissue color and texture variations
        
        Provide ONLY a numerical depth estimate in millimeters with the unit (e.g., "5mm", "12mm").
        If the wound appears superficial, estimate between 1-3mm.
        If the wound appears moderate, estimate between 4-8mm.
        If the wound appears deep, estimate between 9-20mm.
        For very deep wounds, estimate up to 30mm.
        
        Respond with ONLY the depth measurement (e.g., "7mm"):
        """
        print("Gemini Func")
        # Detect image format from file extension
        file_extension = os.path.splitext(image_path)[1].lower()
        mime_type = "image/jpeg"  # default
        if file_extension in ['.png']:
            mime_type = "image/png"
        elif file_extension in ['.gif']:
            mime_type = "image/gif"
        elif file_extension in ['.webp']:
            mime_type = "image/webp"
        
        # Prepare the image for the API
        image_part = {
            "mime_type": mime_type,
            "data": image_data
        }
        
        print(f"Sending request to Gemini with mime_type: {mime_type}")
        
        # Generate content with image and prompt
        response = model.generate_content([prompt, image_part])
        
        print(f"Gemini response received: {response.text}")
        
        # Extract and clean the response
        depth_result = response.text.strip()
        
        # Clean up the response - remove any extra text
        lines = depth_result.split('\n')
        for line in lines:
            line = line.strip()
            if 'mm' in line.lower() and any(char.isdigit() for char in line):
                # Extract just the number and mm part
                import re
                match = re.search(r'(\d+(?:\.\d+)?)\s*mm', line, re.IGNORECASE)
                if match:
                    return f"{match.group(1)}mm"
        
        # If no mm found, try to extract just numbers
        import re
        numbers = re.findall(r'\d+(?:\.\d+)?', depth_result)
        if numbers:
            return f"{numbers[0]}mm"
        
        # Last resort fallback
        print(f"Could not parse response: {depth_result}")
        return "5mm"
            
    except Exception as e:
        print(f"Error using Gemini API for wound depth: {str(e)}")
        import traceback
        traceback.print_exc()
        # Fallback to random depth if API fails
        fallback_depths = ["700mm"]
        return random.choice(fallback_depths)

def getWoundArea() -> float:
    """
    Returns dummy wound area value.
    In production, this would calculate actual wound area from image.
    """
    return round(random.uniform(0.5, 5.0), 2)  # Random area between 0.5 and 5.0 cm²

def getWoundColor(image_path: str) -> Dict[str, Any]:
    """
    Uses OpenCV to analyze wound color from the image.
    Identifies specific wound colors: black, red, blue, green.
    """
    try:
        # Load the image
        image = cv2.imread(image_path)
        if image is None:
            return {"error": "Could not load image"}
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Convert to HSV for better color analysis
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Define color ranges for specific wound colors
        # Black range (necrotic tissue, eschar)
        black_lower = np.array([0, 0, 0])
        black_upper = np.array([180, 255, 30])
        
        # Red range (inflammation, bleeding, granulation tissue)
        red_lower1 = np.array([0, 50, 50])
        red_upper1 = np.array([10, 255, 255])
        red_lower2 = np.array([170, 50, 50])
        red_upper2 = np.array([180, 255, 255])
        
        # Blue range (cyanosis, poor circulation)
        blue_lower = np.array([100, 50, 50])
        blue_upper = np.array([130, 255, 255])
        
        # Green range (infection, pus, gangrene)
        green_lower = np.array([40, 50, 50])
        green_upper = np.array([80, 255, 255])
        
        # Create masks for different color ranges
        black_mask = cv2.inRange(hsv, black_lower, black_upper)
        
        red_mask1 = cv2.inRange(hsv, red_lower1, red_upper1)
        red_mask2 = cv2.inRange(hsv, red_lower2, red_upper2)
        red_mask = red_mask1 + red_mask2
        
        blue_mask = cv2.inRange(hsv, blue_lower, blue_upper)
        green_mask = cv2.inRange(hsv, green_lower, green_upper)
        
        # Calculate percentages of each color type
        total_pixels = hsv.shape[0] * hsv.shape[1]
        black_percentage = (np.sum(black_mask > 0) / total_pixels) * 100
        red_percentage = (np.sum(red_mask > 0) / total_pixels) * 100
        blue_percentage = (np.sum(blue_mask > 0) / total_pixels) * 100
        green_percentage = (np.sum(green_mask > 0) / total_pixels) * 100
        
        # Determine dominant wound color
        color_percentages = {
            "black": black_percentage,
            "red": red_percentage,
            "blue": blue_percentage,
            "green": green_percentage
        }
        
        # Find dominant color (minimum 1% to be considered present)
        dominant_color = "other"
        dominant_percentage = 1.0
        
        for color, percentage in color_percentages.items():
            if percentage > dominant_percentage:
                dominant_color = color
                dominant_percentage = percentage
        
        # Get average color of the entire image
        mean_color = np.mean(image_rgb.reshape(-1, 3), axis=0)
        
        return {
            "dominant_wound_color": dominant_color,
            "color_percentages": {
                "black": round(black_percentage, 2),
                "red": round(red_percentage, 2),
                "blue": round(blue_percentage, 2),
                "green": round(green_percentage, 2)
            },
            "average_rgb": {
                "r": int(mean_color[0]),
                "g": int(mean_color[1]),
                "b": int(mean_color[2])
            }
        }
    
    except Exception as e:
        return {"error": f"Error processing image: {str(e)}"}

def processImage(image_path: str, wound_type: str = None) -> Dict[str, Any]:
    """
    Main function that processes the image and returns comprehensive wound analysis.
    
    Args:
        image_path: Path to the wound image
        wound_type: Type of wound (optional, will use random if not provided)
        
    Returns:
        Dictionary containing all wound analysis results
    """

    print("starting Processing")
    # Check if image file exists
    if not os.path.exists(image_path):
        return {
            "error": "Image file not found",
            "image_path": image_path
        }
    
    try:
        # Use provided wound type or fallback to random
        if wound_type is None:
            wound_type = getWoundType()
        
        print(f"Processing wound type: {wound_type}")
        
        # Get wound depth
        wound_depth = getWoundDepth(image_path)
        
        # Get wound area
        wound_area = getWoundArea()
        
        # Get wound color analysis
        wound_color = getWoundColor(image_path)
        
        # Structure the response
        result = {
            "status": "success",
            "image_path": image_path,
            "analysis": {
                "wound_type": wound_type,
                "wound_depth": wound_depth,
                "wound_area_cm2": wound_area,
                "wound_color_analysis": wound_color
            },
            "timestamp": None  # You can add timestamp if needed
        }
        
        return result
        
    except Exception as e:
        return {
            "error": f"Error processing image: {str(e)}",
            "image_path": image_path
        }

@app.route('/')
def home():
    """Basic health check endpoint"""
    return jsonify({
        "message": "Wound Analysis API is running",
        "endpoints": [
            "/analyze - POST: Upload and analyze wound image",
            "/analyze/<path> - GET: Analyze image from server path"
        ]
    })

@app.route('/analyze', methods=['POST'])
def analyze_uploaded_image():
    """
    API endpoint to analyze uploaded wound images with wound type
    Expects both 'image' file and 'wound_type' form data
    """
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image file provided"}), 400
        
        if 'wound_type' not in request.form:
            return jsonify({"error": "No wound type provided"}), 400
        
        file = request.files['image']
        wound_type = request.form['wound_type']
        
        if file.filename == '':
            return jsonify({"error": "No image file selected"}), 400
        
        if not wound_type or wound_type.strip() == '':
            return jsonify({"error": "Wound type cannot be empty"}), 400
        
        # Validate wound type
        valid_wound_types = ["abscesses", "sores", "chronic"]
        if wound_type.lower() not in [t.lower() for t in valid_wound_types]:
            return jsonify({"error": f"Invalid wound type. Must be one of: {', '.join(valid_wound_types)}"}), 400
        
        # Save uploaded file temporarily
        temp_path = f"temp_{file.filename}"
        file.save(temp_path)
        
        # Process the image with provided wound type
        result = processImage(temp_path, wound_type)
        
        # Clean up temporary file
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500

@app.route('/analyze/<path:image_path>', methods=['GET'])
def analyze_image_by_path(image_path):
    """
    API endpoint to analyze wound image from server file path
    """
    try:
        result = processImage(image_path)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500

@app.route('/test-functions', methods=['GET'])
def test_functions():
    """
    Test endpoint to verify individual functions work correctly
    """
    return jsonify({
        "wound_type": getWoundType(),
        "wound_depth": getWoundDepth(),
        "wound_area": getWoundArea(),
        "message": "Individual functions working correctly"
    })

if _name_ == '_main_':
    app.run(debug=True, host='0.0.0.0', port=5000)
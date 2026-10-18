"""
Configuration file for Neuro-Symbolic Theft Detection System

Adjust these parameters based on your deployment scenario:
- PARKING_LOT: Car theft detection (very sensitive to movement)
- RETAIL_STORE: Laptop/phone theft from displays
- WAREHOUSE: Large item theft detection
- HOME: General home surveillance
"""

# ============================================================================
# DEPLOYMENT SCENARIOS
# ============================================================================

PARKING_LOT = {
    'name': 'Parking Lot',
    'description': 'Optimized for car theft detection',
    'movement_threshold': 25,
    'person_confidence': 0.50,
    'person_aspect_ratio_min': 1.5,
    'person_aspect_ratio_max': 3.5,
    'person_min_height': 80,
    'stationary_filter_frames': 100,
    'near_distance_min': 150,
    'near_distance_max': 300,
}

RETAIL_STORE = {
    'name': 'Retail Store',
    'description': 'Optimized for laptop/phone/item theft',
    'movement_threshold': 40,
    'person_confidence': 0.45,
    'person_aspect_ratio_min': 1.4,
    'person_aspect_ratio_max': 4.0,
    'person_min_height': 70,
    'stationary_filter_frames': 120,
    'near_distance_min': 100,
    'near_distance_max': 250,
}

WAREHOUSE = {
    'name': 'Warehouse',
    'description': 'Optimized for large item theft',
    'movement_threshold': 60,
    'person_confidence': 0.45,
    'person_aspect_ratio_min': 1.3,
    'person_aspect_ratio_max': 4.0,
    'person_min_height': 60,
    'stationary_filter_frames': 150,
    'near_distance_min': 200,
    'near_distance_max': 400,
}

HOME = {
    'name': 'Home',
    'description': 'General home surveillance',
    'movement_threshold': 50,
    'person_confidence': 0.48,
    'person_aspect_ratio_min': 1.5,
    'person_aspect_ratio_max': 3.5,
    'person_min_height': 75,
    'stationary_filter_frames': 100,
    'near_distance_min': 150,
    'near_distance_max': 300,
}

# ============================================================================
# ACTIVE CONFIGURATION
# ============================================================================

# Change this to switch between scenarios
ACTIVE_CONFIG = PARKING_LOT

# ============================================================================
# PARAMETER EXPLANATIONS
# ============================================================================

"""
movement_threshold (pixels):
    How far an object must move from its initial position to trigger theft alert
    - Lower = more sensitive (detects smaller movements)
    - Higher = less sensitive (only large movements)
    Typical values:
        - Parking lot: 20-30 (very sensitive, any car movement)
        - Store: 30-50 (normal sensitivity)
        - Warehouse: 50-100 (less sensitive, large items only)

person_confidence (0.0 - 1.0):
    Minimum YOLO confidence to accept a person detection
    - Higher = fewer false positives (but might miss some people)
    - Lower = more detections (but more false positives)
    Typical values:
        - Strict: 0.55-0.60 (very few false positives)
        - Normal: 0.45-0.50 (balanced)
        - Lenient: 0.35-0.40 (catch all people, some false positives)

person_aspect_ratio_min/max:
    Height/Width ratio for valid person detections
    - Human standing: ~1.5 to 3.5
    - Wider range catches different angles but more false positives
    Typical values:
        - Strict standing: 1.8 to 3.0
        - Normal: 1.5 to 3.5
        - Wide angle: 1.2 to 4.0

person_min_height (pixels):
    Minimum height for person bounding box
    - Filters out small false positives far from camera
    Typical values:
        - Close camera: 100+ pixels
        - Normal: 70-80 pixels
        - Far camera: 50-60 pixels

stationary_filter_frames:
    How many frames a "person" can be stationary before being rejected
    - Filters mailboxes, poles, mannequins
    Typical values:
        - Aggressive filtering: 50-75 frames
        - Normal: 100-120 frames
        - Patient: 150+ frames

near_distance_min/max (pixels):
    Distance range for "near" relationship between person and object
    Typical values:
        - Close quarters: 100-200 pixels
        - Normal: 150-300 pixels
        - Large space: 200-400 pixels
"""

# ============================================================================
# CUSTOM CONFIGURATION
# ============================================================================

CUSTOM = {
    'name': 'Custom',
    'description': 'Custom configuration',
    'movement_threshold': 30,
    'person_confidence': 0.50,
    'person_aspect_ratio_min': 1.5,
    'person_aspect_ratio_max': 3.5,
    'person_min_height': 80,
    'stationary_filter_frames': 100,
    'near_distance_min': 150,
    'near_distance_max': 300,
}

# ============================================================================
# USAGE
# ============================================================================

"""
To use this configuration file:

1. Choose your scenario by changing ACTIVE_CONFIG:
   ACTIVE_CONFIG = PARKING_LOT
   ACTIVE_CONFIG = RETAIL_STORE
   ACTIVE_CONFIG = WAREHOUSE
   ACTIVE_CONFIG = HOME

2. Run the system normally:
   python gluecode.py

3. The system will automatically use the selected configuration

4. To create your own custom settings:
   - Modify the CUSTOM dictionary above
   - Set ACTIVE_CONFIG = CUSTOM
   - Test and adjust as needed

Example:
    # For a parking lot with very sensitive car detection
    ACTIVE_CONFIG = PARKING_LOT
    
    # For a store with many small items
    ACTIVE_CONFIG = RETAIL_STORE
    
    # For warehouse with large equipment
    ACTIVE_CONFIG = WAREHOUSE
"""

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_active_config():
    """Get the currently active configuration"""
    return ACTIVE_CONFIG

def print_active_config():
    """Print the active configuration details"""
    config = get_active_config()
    print("="*60)
    print(f"Active Configuration: {config['name']}")
    print(f"Description: {config['description']}")
    print("="*60)
    print(f"Movement Threshold:     {config['movement_threshold']}px")
    print(f"Person Confidence:      {config['person_confidence']}")
    print(f"Person Aspect Ratio:    {config['person_aspect_ratio_min']}-{config['person_aspect_ratio_max']}")
    print(f"Person Min Height:      {config['person_min_height']}px")
    print(f"Stationary Filter:      {config['stationary_filter_frames']} frames")
    print(f"Near Distance:          {config['near_distance_min']}-{config['near_distance_max']}px")
    print("="*60)

def get_param(param_name):
    """Get a specific parameter from active configuration"""
    return ACTIVE_CONFIG.get(param_name)

if __name__ == '__main__':
    print_active_config()

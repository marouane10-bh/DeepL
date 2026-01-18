from __future__ import annotations

import io
import sys
from pathlib import Path
from collections import Counter

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import cv2
import numpy as np
import streamlit as st

from src.yolo.infer import infer_image
from src.yolo.utils import draw_boxes


st.set_page_config(page_title="Project4 YOLOv3 Demo", layout="wide")

st.title("🐕 YOLOv3 Object Detection Demo")
st.markdown("Upload an image to see real-time object detection with bounding boxes and labels.")

# Sidebar for configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    weights_path = st.text_input("Weights path", "weights/yolov3_coco.h5")
    config_path = st.text_input("Config path", "configs/coco.yaml")
    
    st.markdown("---")
    st.header("🎯 Detection Parameters")
    st.info("Using config defaults for detection thresholds.")
    
    
    st.markdown("---")
    st.markdown("### 📝 Quick Test")
    if st.button("Use Test Image"):
        test_image = "outputs/Golden-Retriever-1024x683.jpg"
        if Path(test_image).exists():
            st.session_state.test_image = test_image
            st.success("Test image loaded!")

# File uploader
uploaded = st.file_uploader("📤 Upload an image", type=["jpg", "jpeg", "png", "bmp"])

# Check if test image should be used
image_path = None
if "test_image" in st.session_state and Path(st.session_state.test_image).exists():
    image_path = st.session_state.test_image
    st.info(f"Using test image: {image_path}")
    if st.button("Clear test image"):
        del st.session_state.test_image
        st.rerun()

if uploaded is not None:
    # Create a safe filename to avoid encoding issues with special characters
    import re
    from datetime import datetime
    
    # Get file extension
    original_name = uploaded.name
    file_ext = Path(original_name).suffix.lower() or '.jpg'
    
    # Create a safe filename with timestamp to avoid conflicts
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = f"uploaded_{timestamp}{file_ext}"
    
    temp_path = Path("outputs") / safe_name
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Read and write the file
    try:
        file_bytes = uploaded.read()
        if len(file_bytes) == 0:
            st.error("❌ Uploaded file is empty. Please try again with a valid image.")
            image_path = None
        else:
            temp_path.write_bytes(file_bytes)
            image_path = str(temp_path)
            st.success(f"✅ Image uploaded successfully ({len(file_bytes)} bytes)")
    except Exception as e:
        st.error(f"❌ Error saving uploaded file: {str(e)}")
        image_path = None

if image_path:
    if not Path(image_path).exists():
        st.error(f"❌ Image file not found: {image_path}")
        st.info("Please check the file path or upload a new image.")
    else:
        with st.spinner("🔍 Running detection..."):
            try:
                # Verify image can be loaded before processing
                test_image = cv2.imread(image_path)
                if test_image is None:
                    st.error(f"❌ Could not load image from {image_path}. The file may be corrupted or in an unsupported format.")
                    st.info("Supported formats: JPG, JPEG, PNG, BMP")
                else:
                    v_boxes, v_labels, v_scores = infer_image(
                        image_path,
                        weights_path=weights_path,
                        config_path=config_path,
                    )
                    
                    # Load original image
                    image = cv2.imread(image_path)
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    # Draw boxes with better visualization
                    out = draw_boxes(image.copy(), v_boxes, v_labels, v_scores)
                    
                    # Display results in columns
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        st.subheader("📸 Image with Detections")
                        st.image(out, caption=f"Found {len(v_boxes)} objects")
                    
                    with col2:
                        st.subheader("📊 Detection Results")
                        
                        if len(v_boxes) > 0:
                            st.metric("Total Objects", len(v_boxes))
                            
                            # Statistics
                            label_counts = Counter(v_labels)
                            st.markdown("### Object Counts")
                            for label, count in label_counts.most_common():
                                st.write(f"**{label}**: {count}")
                            
                            # Detailed list
                            st.markdown("### Detections")
                            for i, (box, label, _score) in enumerate(zip(v_boxes, v_labels, v_scores), 1):
                                with st.expander(f"{i}. {label}"):
                                    st.write(f"**Position**: ({int(box.xmin)}, {int(box.ymin)}) → ({int(box.xmax)}, {int(box.ymax)})")
                                    st.write(f"**Size**: {int(box.xmax - box.xmin)} × {int(box.ymax - box.ymin)} pixels")
                        else:
                            st.warning("No objects detected. Try another image.")
                    
                    # Show original image for comparison
                    if st.checkbox("Show original image"):
                        st.image(image, caption="Original Image")
                        
            except ValueError as e:
                st.error(f"❌ {str(e)}")
                st.info("💡 Tips: Make sure the image file is not corrupted and is in a supported format (JPG, PNG, BMP).")
            except Exception as e:
                st.error(f"❌ Error during detection: {str(e)}")
                with st.expander("🔍 Technical Details"):
                    st.exception(e)
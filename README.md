# PneumoVision AI

PneumoVision AI is a web-based application designed to classify chest radiographs (X-rays) into four distinct categories using a ResNet18 convolutional neural network. 

## Classification Categories
1. **No Disease**: No pathological findings detected in the lung fields.
2. **Bacterial Pneumonia**: Bacterial pulmonary infiltrates detected.
3. **Viral Pneumonia**: Viral pneumonia pattern detected.
4. **Non-X-Ray Image**: Image does not appear to be a chest radiograph.

## Features
- **Instant Classification**: Upload an image and get predictions instantly.
- **Grad-CAM Heatmaps**: Visualizes the regions of the image that contributed most to the model's decision, aiding in interpretability.
- **Modern UI**: Clean and intuitive interface designed for ease of use.

## Architecture
- **Backend**: Flask (Python) server handling model inference and API endpoints.
- **Frontend**: Vanilla HTML/CSS/JavaScript with a responsive design.
- **Model**: PyTorch ResNet18 trained for 4-class classification.

## Getting Started

### Prerequisites
Make sure you have [uv](https://github.com/astral-sh/uv) installed to manage Python dependencies and run the server effortlessly.

### Running the Server
You can start the backend server by double-clicking the `start_server.bat` file. 
Alternatively, run the following command in your terminal:
```bat
uv run --python 3.11 --with flask --with flask-cors --with torch --with torchvision --with pillow --with numpy --with opencv-python python server.py
```

### Accessing the UI
Once the server is running, simply open `index.html` in your favorite web browser.

## Important Note
**For Educational Use Only**. This tool is a thesis research tool and should not be used for actual medical diagnosis. Always consult a qualified healthcare professional for medical advice.

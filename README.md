# Microclimate Detector

Fall-2026-Semester-Project

Microclimate Detector is an AI-powered Streamlit application that estimates local outdoor weather conditions from a sky photo. Users upload a JPG or PNG image, and the application predicts temperature, humidity, wind-speed range, and sunlight level.

The project uses a ResNet18-based neural network with separate outputs for numerical weather values and sunlight categories. The application loads a trained checkpoint from `models/best.pt`, analyzes the uploaded image, and displays an estimated microclimate report. The repository also contains scripts for downloading SkyFinder camera data, preparing labeled datasets, training the model, evaluating it, and running command-line prediction.

## Project Features

- Upload outdoor JPG/PNG sky photos through a Streamlit web interface
- Estimate temperature in degrees Celsius
- Estimate humidity percentage
- Estimate a wind-speed range in km/h
- Classify sunlight level as Night, Low, Medium, or High
- Run prediction from the command line
- Download and prepare SkyFinder weather/camera data
- Train and evaluate the ResNet18-based model
- Compare model performance against baseline metrics

## Group Details

- **Group Leader:** Muhammad Ahmad — F23BARIN1E02073
- **Member 2:** Muhammad Shahzad — F23BARIN1E02027
- **Member 3:** Muhammad Ahmad — F23BARIN1E02052
- **Member 4:** Rahim Shahid — F23BARIN1E02100

## Project Structure

- `app.py` — Streamlit web application
- `model.py` — neural-network architecture, checkpoint loading, image processing, and prediction
- `predict.py` — command-line prediction
- `train.py` — model training and evaluation
- `prepare_data.py` — cleaning, labeling, and splitting dataset records
- `download_data.py` — downloading SkyFinder weather records and camera images
- `dataset_layout.py` — camera-to-data-split mapping
- `models/best.pt` — trained model checkpoint
- `data/` — project data and example images
- `reports/metrics.json` — evaluation metrics

## Requirements

- Python 3.10 or newer
- PyTorch and torchvision
- Streamlit
- pandas
- numpy
- Pillow

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Web Application

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit, upload an outdoor sky photo, and view the estimated weather conditions.

## Run Command-Line Prediction

```bash
python predict.py photo.jpg
```

## Data and Training

The training workflow uses SkyFinder camera data:

```bash
python download_data.py <camera_id> [<camera_id> ...]
python prepare_data.py
python train.py --epochs 10 --batch-size 32
```

The model checkpoint must be available at `models/best.pt` for the web application and command-line prediction.

## Important Note

The output is an AI estimate derived from a photo, not a physical measurement. It should not be used for safety-critical decisions.

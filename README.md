# Privacy-Preserving Face Blurring and Anonymization Tool

An OpenCV-based command-line tool that detects frontal faces
using Haar Cascade and applies Gaussian blur, pixelation,
or solid fill to anonymize detected faces in video frames.

## Features

- Frontal face detection using OpenCV Haar Cascade
- Gaussian blur anonymization
- Pixelation anonymization
- Solid fill anonymization
- Video processing
- Webcam input support
- JSON benchmark reports
- Configurable detection and anonymization settings

## Setup

Install the required dependencies:

    pip install -r requirements.txt

The project requires OpenCV 4.x for Haar Cascade compatibility.

## Run the application

Example using Gaussian blur:

    python main.py --input input.mp4 --output results/out.mp4 --config config.yaml --method gaussian

Example using pixelation:

    python main.py --input input.mp4 --output results/out.mp4 --config config.yaml --method pixelate

Example using a webcam:

    python main.py --input 0 --output webcam_out.mp4 --max-frames 300

Generate a benchmark report:

    python main.py --input input.mp4 --output results/out.mp4 --report results/benchmark.json

## Configuration

Detection and anonymization parameters are documented
in config.yaml.

Command-line arguments can override configuration settings.

## Reproducing the experiments

Open the Google Colab notebook and execute the cells
in order.

The project uses the CelebA dataset:

zuozhaorui/celeba

Benchmark tables, CSV files, JSON reports, and figures
are saved in the results directory.

## Limitations

The Haar Cascade detector may miss profile faces,
small or distant faces, partially occluded faces,
and faces under difficult lighting conditions.

False-positive detections may also occur.

A missed face remains visible in the output.

Fixed-pixel blur and pixelation may provide weaker
anonymization for larger faces.

The system does not guarantee zero unmasked faces,
irreversible anonymization, or GDPR compliance.

All output videos should be manually reviewed.

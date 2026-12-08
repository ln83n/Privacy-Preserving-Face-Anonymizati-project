# Privacy-Preserving Face Blurring and Anonymization Tool

An OpenCV-based command-line tool that detects frontal faces using Haar Cascade and applies Gaussian blur, pixelation, or solid fill to anonymize detected faces in video frames.

## Features

- Frontal face detection using OpenCV Haar Cascade
- Gaussian blur anonymization
- Pixelation anonymization
- Solid fill anonymization
- Video processing
- Webcam input support
- JSON benchmark reports
- Configurable detection and anonymization settings

## Project Structure

```text
Privacy-Preserving-Face-Anonymization/
├── main.py
├── config.yaml
├── requirements.txt
├── README.md
├── Face_Anonymization_Colab_Notebook_Final.ipynb
└── results/
    ├── benchmarks/
    │   ├── crowd_audit.csv
    │   ├── failure_log.csv
    │   ├── filter_strength.csv
    │   ├── image_benchmark.csv
    │   ├── parameter_experiment.csv
    │   ├── project_run_summary.json
    │   ├── resolution_benchmark.csv
    │   └── video_stats.json
    └── figures/
        ├── fig2_celeba_samples.png
        ├── fig3_detection.png
        ├── fig4_filters.png
        ├── fig5_time_split.png
        ├── fig7_detection_examples.png
        ├── fig8_fps_by_resolution.png
        └── fig9_filter_vs_face_size.png
```

## Setup

Install the required dependencies:

```bash
pip install -r requirements.txt
```

The project requires OpenCV 4.x for Haar Cascade compatibility.

## Run the Application

Example using Gaussian blur:

```bash
python main.py --input input.mp4 --output results/out.mp4 --config config.yaml --method gaussian
```

Example using pixelation:

```bash
python main.py --input input.mp4 --output results/out.mp4 --config config.yaml --method pixelate
```

Example using a webcam:

```bash
python main.py --input 0 --output webcam_out.mp4 --max-frames 300
```

Generate a benchmark report:

```bash
python main.py --input input.mp4 --output results/out.mp4 --report results/benchmark.json
```

## Configuration

Detection and anonymization parameters are documented in `config.yaml`.

Command-line arguments can override configuration settings.

## Reproducing the Experiments

Open the Google Colab notebook and execute the cells in order.

**Notebook:** [Face Anonymization Colab Notebook](https://colab.research.google.com/drive/1rBPC_lHrBXCJ-GDsvq5zLaF6KgEvuIIn#scrollTo=7f068426)

The project uses the CelebA dataset:

[`zuozhaorui/celeba`](https://www.kaggle.com/datasets/zuozhaorui/celeba)

## Project Results

The project includes benchmark data, evaluation reports, and visual results.

### Benchmark Results

- [Crowd Audit](results/benchmarks/crowd_audit.csv)
- [Failure Log](results/benchmarks/failure_log.csv)
- [Filter Strength](results/benchmarks/filter_strength.csv)
- [Image Benchmark](results/benchmarks/image_benchmark.csv)
- [Parameter Experiment](results/benchmarks/parameter_experiment.csv)
- [Project Run Summary](results/benchmarks/project_run_summary.json)
- [Resolution Benchmark](results/benchmarks/resolution_benchmark.csv)
- [Video Statistics](results/benchmarks/video_stats.json)

### Visual Results

**CelebA Samples**

![CelebA Samples](results/figures/fig2_celeba_samples.png)

**Face Detection**

![Face Detection](results/figures/fig3_detection.png)

**Anonymization Filters**

![Anonymization Filters](results/figures/fig4_filters.png)

**Processing Time Breakdown**

![Processing Time Breakdown](results/figures/fig5_time_split.png)

**Detection Examples**

![Detection Examples](results/figures/fig7_detection_examples.png)

**FPS by Resolution**

![FPS by Resolution](results/figures/fig8_fps_by_resolution.png)

**Filter Strength vs. Face Size**

![Filter Strength vs Face Size](results/figures/fig9_filter_vs_face_size.png)

## Limitations

The Haar Cascade detector may miss profile faces, small or distant faces, partially occluded faces, and faces under difficult lighting conditions.

False-positive detections may also occur.

A missed face remains visible in the output.

Fixed-pixel blur and pixelation may provide weaker anonymization for larger faces.

The system does not guarantee zero unmasked faces, irreversible anonymization, or GDPR compliance.

All output videos should be manually reviewed.

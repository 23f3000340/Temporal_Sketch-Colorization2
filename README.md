# 🎨 Temporal Sketch Colorization

An AI-powered sketch colorization system that transforms black and white line drawings into vibrant colored images using deep learning. Built with PyTorch and featuring an interactive Streamlit dashboard for real-time testing.

## ✨ Features

- **🤖 Deep Learning Model**: CNN encoder-decoder architecture for sketch-to-color translation
- **🖥️ Interactive Dashboard**: Streamlit web interface for real-time colorization testing
- **📊 Dataset Management**: Organized train/validation/test splits with proper data handling
- **🎯 Live Colorization**: Upload your own sketches and see instant colorization results
- **📈 Performance Monitoring**: Track model training progress and metrics
- **💾 Model Persistence**: Save and load trained models with checkpoint support
- **🔧 Extensible Architecture**: Easy to modify and improve the underlying model

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- PyTorch with MPS support (for Apple Silicon) or CUDA (for NVIDIA GPUs)
- Required packages listed in `requirements.txt`

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/temporal-sketch-colorization.git
cd temporal-sketch-colorization
```

2. **Set up virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set up the dataset**
```bash
python setup_anime_dataset.py
```

## 🎯 Usage

### Training the Model

Train the colorization model on your dataset:

```bash
python train_clean.py
```

For improved results with data augmentation:

```bash
python train_improved.py
```

### Launch Interactive Dashboard

Start the Streamlit web interface:

```bash
streamlit run streamlit_dashboard.py
```

Then open your browser to `http://localhost:8501` to:
- 📊 View test dataset results
- 🎨 Upload and colorize new sketches
- 📈 Browse results gallery
- 🔧 Check model information

### Generate Test Results

Create colorized versions of test sketches:

```bash
python generate_test_results.py
```

## 📁 Project Structure

```
temporal-sketch-colorization/
├── 📋 README.md                    # Project documentation
├── 📦 requirements.txt             # Python dependencies
├── ⚙️ config.yaml                 # Configuration settings
│
├── 🤖 Models & Training
│   ├── train_clean.py              # Main training script
│   ├── train_improved.py           # Enhanced training with augmentation
│   ├── anime_dataset.py            # Dataset class and utilities
│   └── models/                     # Saved model checkpoints
│
├── 🖥️ Dashboard & Interface
│   ├── streamlit_dashboard.py      # Interactive web interface
│   ├── generate_test_results.py    # Test result generation
│   └── create_additional_sketches.py # Generate sample sketches
│
├── 📊 Data & Results
│   ├── dataset/                    # Training and test data
│   │   ├── train/                  # Training sketches and colors
│   │   ├── val/                    # Validation data
│   │   ├── test/                   # Test sketches and results
│   │   └── additional_sketches/    # Extra test samples
│   └── results/                    # Training plots and outputs
│
└── 🔧 Utilities
    ├── setup_anime_dataset.py      # Dataset preparation
    ├── debug_models.py             # Model debugging tools
    ├── cleanup_project.py          # Project maintenance
    └── scripts/                    # Additional utilities
```

## 🧠 Model Architecture

The system uses a **CNN Encoder-Decoder** architecture:

### Standard Model (`AnimeColorizer`)
- **Encoder**: 4 convolutional layers with batch normalization
- **Decoder**: 4 transpose convolutional layers
- **Input**: 256x256 RGB sketches
- **Output**: 256x256 RGB colored images

### Improved Model (`ImprovedAnimeColorizer`)
- **U-Net style** architecture with skip connections
- **Enhanced feature preservation** through concatenation
- **Better gradient flow** for improved training
- **Data augmentation** pipeline for robust learning

## 📊 Dataset

The project includes:
- **Training Set**: 20 sketch-color pairs (expandable with augmentation)
- **Validation Set**: 5 pairs for model evaluation
- **Test Set**: 5 pairs for final testing
- **Additional Sketches**: 5 extra samples for extended testing

### Data Format
- **Sketches**: Black and white line drawings (256x256 PNG)
- **Colors**: Corresponding colored versions
- **Organized structure** for easy expansion

## 🎨 Dashboard Features

The Streamlit interface provides four main tabs:

### 📊 Test Dataset
- View all test sketches and their colorized results
- Compare model performance across different inputs
- Download colorized images

### 🎨 Live Colorization
- Upload custom sketches for real-time colorization
- Instant preview of results
- Support for various image formats

### 📈 Results Gallery
- Browse through generated colorizations
- Compare different model versions
- Track improvement over time

### 🔧 Model Info
- View model architecture details
- Check training statistics
- Monitor system performance

## 📈 Results

Current model performance:
- **Training Loss**: 0.0216 (final)
- **Architecture**: Encoder-Decoder CNN
- **Dataset Size**: 20 training samples (with augmentation)
- **Status**: Proof of concept (functional but needs improvement)

### Sample Results
The dashboard shows colorization attempts, though current quality is limited by:
- Small dataset size
- Simple architecture
- Limited training data diversity

## 🚀 Future Improvements

### Immediate Enhancements
- [ ] **Larger Dataset**: Expand to 1000+ sketch-color pairs
- [ ] **Advanced Architecture**: Implement attention mechanisms
- [ ] **Transfer Learning**: Use pre-trained features
- [ ] **Loss Functions**: Add perceptual and GAN losses

### Advanced Features
- [ ] **Style Transfer**: Multiple colorization styles
- [ ] **Interactive Editing**: Manual color guidance
- [ ] **Batch Processing**: Handle multiple images
- [ ] **API Endpoint**: REST API for integration

## 🤝 Contributing

Contributions are welcome! Please feel free to:

1. **Fork the repository**
2. **Create a feature branch** (`git checkout -b feature/amazing-feature`)
3. **Commit your changes** (`git commit -m 'Add amazing feature'`)
4. **Push to the branch** (`git push origin feature/amazing-feature`)
5. **Open a Pull Request**

## 📝 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- **PyTorch Team** for the excellent deep learning framework
- **Streamlit** for the intuitive dashboard framework
- **Open Source Community** for inspiration and tools

---

⭐ **Star this repository if you found it helpful!**

*Built with ❤️ using PyTorch and Streamlit*# Temporal_Sketch-Colorization
# Temporal_Sketch-Colorization2
# Temporal_Sketch-Colorization2

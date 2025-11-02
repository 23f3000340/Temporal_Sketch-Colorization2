"""
Streamlit Dashboard for Anime Sketch Colorization
Interactive visualization and testing of the trained model
"""

import streamlit as st
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import glob
import io

# Import our model
from train_clean import AnimeColorizer, AnimeDataset

class ColorizationDashboard:
    def __init__(self):
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model"""
        try:
            self.model = AnimeColorizer().to(self.device)
            
            # Try to load the best model
            model_paths = [
                "models/advanced_colorizer_best.pth",
                "models/anime_colorizer_best.pth"
            ]
            
            for model_path in model_paths:
                if Path(model_path).exists():
                    self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                    st.success(f"✅ Loaded model: {model_path}")
                    break
            else:
                st.error("❌ No trained model found!")
                return False
            
            self.model.eval()
            return True
            
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return False
    
    def colorize_image(self, image):
        """Colorize a single image"""
        if self.model is None:
            return None
        
        try:
            # Preprocess image
            if isinstance(image, Image.Image):
                image = image.convert('RGB')
                image = image.resize((256, 256))
                img_array = np.array(image, dtype=np.float32) / 255.0
                img_tensor = torch.tensor(img_array).permute(2, 0, 1).unsqueeze(0).to(self.device)
            else:
                img_tensor = image.to(self.device)
            
            # Generate colorized version
            with torch.no_grad():
                output = self.model(img_tensor)
                
            # Convert back to PIL Image
            output_np = output.squeeze().permute(1, 2, 0).cpu().numpy()
            output_np = np.clip(output_np * 255, 0, 255).astype(np.uint8)
            
            return Image.fromarray(output_np)
            
        except Exception as e:
            st.error(f"Error colorizing image: {e}")
            return None

def main():
    st.set_page_config(
        page_title="🎨 Anime Sketch Colorization Dashboard",
        page_icon="🎨",
        layout="wide"
    )
    
    st.title("🎨 Anime Sketch Colorization Dashboard")
    st.markdown("Interactive visualization of the trained sketch colorization model")
    
    # Initialize dashboard
    dashboard = ColorizationDashboard()
    
    # Sidebar
    st.sidebar.header("🎯 Model Information")
    
    if dashboard.model is not None:
        st.sidebar.success("✅ Model Loaded Successfully")
        st.sidebar.info(f"Device: {dashboard.device}")
        
        # Model stats
        total_params = sum(p.numel() for p in dashboard.model.parameters())
        st.sidebar.metric("Model Parameters", f"{total_params:,}")
    else:
        st.sidebar.error("❌ Model Not Loaded")
        st.stop()
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Test Dataset", "🎨 Live Colorization", "📈 Results Gallery", "🔧 Model Info"])
    
    with tab1:
        st.header("📊 Test Dataset Analysis")
        
        # Load test dataset
        try:
            test_dataset = AnimeDataset("dataset", "test")
            st.success(f"✅ Loaded {len(test_dataset)} test samples")
            
            # Show test samples with colorization
            st.subheader("Test Sketches → Colorized Results")
            
            cols = st.columns(3)
            
            for i in range(min(len(test_dataset), 6)):  # Show up to 6 samples
                with cols[i % 3]:
                    # Get sample
                    sample = test_dataset[i]
                    sketch_tensor = sample[0] if isinstance(sample[1], str) else sample[0]
                    filename = sample[1] if isinstance(sample[1], str) else f"sample_{i}"
                    
                    # Convert tensor to PIL for display
                    sketch_np = sketch_tensor.permute(1, 2, 0).numpy()
                    sketch_np = (sketch_np * 255).astype(np.uint8)
                    sketch_img = Image.fromarray(sketch_np)
                    
                    # Colorize
                    colorized = dashboard.colorize_image(sketch_tensor.unsqueeze(0))
                    
                    st.markdown(f"**{filename}**")
                    st.image(sketch_img, caption="Input Sketch", use_container_width=True)
                    
                    if colorized:
                        st.image(colorized, caption="Colorized Output", use_column_width=True)
                        
                        # Add download button
                        buf = io.BytesIO()
                        colorized.save(buf, format="PNG")
                        st.download_button(
                            label="💾 Download",
                            data=buf.getvalue(),
                            file_name=f"colorized_{filename}.png",
                            mime="image/png"
                        )
                    else:
                        st.error("Failed to colorize")
        
        except Exception as e:
            st.error(f"Error loading test dataset: {e}")
    
    with tab2:
        st.header("🎨 Live Colorization")
        st.markdown("Upload your own sketch and see it colorized in real-time!")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose a sketch image...",
            type=["png", "jpg", "jpeg"],
            help="Upload a sketch image to colorize"
        )
        
        if uploaded_file is not None:
            # Load and display original
            image = Image.open(uploaded_file)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📝 Input Sketch")
                st.image(image, caption="Original Image", use_column_width=True)
            
            with col2:
                st.subheader("🎨 Colorized Result")
                
                # Colorize button
                if st.button("🎨 Colorize!", type="primary"):
                    with st.spinner("Colorizing..."):
                        colorized = dashboard.colorize_image(image)
                        
                        if colorized:
                            st.image(colorized, caption="Colorized Output", use_column_width=True)
                            
                            # Download button
                            buf = io.BytesIO()
                            colorized.save(buf, format="PNG")
                            st.download_button(
                                label="💾 Download Colorized Image",
                                data=buf.getvalue(),
                                file_name="colorized_sketch.png",
                                mime="image/png"
                            )
                        else:
                            st.error("Failed to colorize image")
    
    with tab3:
        st.header("📈 Results Gallery")
        st.markdown("Browse through saved results and comparisons")
        
        # Load results from test_output directory
        results_dir = Path("results/test_output")
        if results_dir.exists():
            input_files = sorted(list(results_dir.glob("*_input.png")))
            
            if input_files:
                st.success(f"Found {len(input_files)} result pairs")
                
                # Create columns for gallery
                cols = st.columns(2)
                
                for i, input_file in enumerate(input_files):
                    output_file = input_file.with_name(input_file.name.replace("_input", "_output"))
                    
                    if output_file.exists():
                        with cols[i % 2]:
                            st.markdown(f"**Result {i+1}**")
                            
                            # Load images
                            input_img = Image.open(input_file)
                            output_img = Image.open(output_file)
                            
                            # Create side-by-side comparison
                            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
                            
                            ax1.imshow(input_img)
                            ax1.set_title("Input Sketch")
                            ax1.axis('off')
                            
                            ax2.imshow(output_img)
                            ax2.set_title("Colorized Output")
                            ax2.axis('off')
                            
                            plt.tight_layout()
                            st.pyplot(fig)
                            plt.close()
            else:
                st.info("No results found. Run the model first!")
        else:
            st.warning("Results directory not found")
    
    with tab4:
        st.header("🔧 Model Information")
        
        # Model architecture
        st.subheader("🏗️ Model Architecture")
        if dashboard.model:
            # Count parameters by layer
            st.code(str(dashboard.model))
            
            # Parameter breakdown
            st.subheader("📊 Parameter Breakdown")
            for name, module in dashboard.model.named_children():
                params = sum(p.numel() for p in module.parameters())
                st.metric(f"{name.capitalize()}", f"{params:,} parameters")
        
        # Training info
        st.subheader("📈 Training Information")
        st.info("""
        **Training Details:**
        - Dataset: 20 anime images + 5 validation
        - Architecture: CNN Encoder-Decoder
        - Loss Function: MSE Loss
        - Optimizer: Adam
        - Device: Apple M2 (MPS)
        - Final Loss: 0.0216
        """)
        
        # File paths
        st.subheader("📁 File Locations")
        st.code("""
        Models: models/anime_colorizer_best.pth
        Dataset: dataset/train/, dataset/test/
        Results: results/test_output/
        """)

if __name__ == "__main__":
    main()
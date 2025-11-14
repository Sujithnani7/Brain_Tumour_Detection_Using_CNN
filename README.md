# 🧠 Brain Tumor Detection using CNN

A deep-learning-based Brain Tumor Detection system built using **Convolutional Neural Networks (CNN)**.  
This project classifies MRI brain images into **tumor** and **non-tumor** categories using image preprocessing, data augmentation, and a custom CNN architecture.  
It provides high accuracy and can assist in early identification of brain tumors.

---

## 📌 Features

### 🏥 Brain MRI Classification
- Classifies MRI images as **Tumor** or **No Tumor**
- Uses supervised deep learning on labeled MRI datasets

### 🧠 CNN Model
- Custom-built Convolutional Neural Network  
- Trained on image dataset with augmentation  
- Achieves high accuracy and low validation loss  
- Uses ReLU, Softmax, MaxPooling, and Dropout layers

### 🖼 Image Preprocessing
- Resizing and normalization  
- Grayscale or RGB conversion  
- Data augmentation (rotation, zoom, flip)

### 📊 Performance Metrics
- Accuracy Curve  
- Loss Curve  
- Confusion Matrix  

### 📁 Dataset Handling
- Structured dataset for training, validation, and testing  
- Works with Kaggle Brain MRI Tumor Dataset or custom datasets

---

## 🛠️ Tech Stack

| Component | Technology |
|----------|------------|
| Language | Python |
| Deep Learning | TensorFlow / Keras |
| Preprocessing | NumPy, OpenCV |
| Visualization | Matplotlib, Seaborn |
| Dataset | Kaggle Brain MRI Tumor Dataset |

---

## 📂 Project Structure

Brain-Tumor-Detection/
│── dataset/
│ ├── yes/ # MRI images with tumor
│ ├── no/ # MRI images without tumor
│
│── model/
│ ├── brain_tumor_model.h5
│
│── notebooks/
│ ├── training.ipynb
│ ├── evaluation.ipynb
│
│── src/
│ ├── preprocess.py
│ ├── train_model.py
│ ├── predict.py
│
│── README.md

yaml
Copy code

---

## 🚀 How It Works

1. **Load MRI images**  
2. **Preprocess** images (resize, normalize, augment)  
3. **Train CNN model** using Keras  
4. **Evaluate model** using accuracy and loss metrics  
5. **Predict** whether a new MRI image contains a tumor  

---

## 🧠 Model Architecture (Simplified)

- Conv2D → ReLU  
- MaxPooling2D  
- Conv2D → ReLU  
- MaxPooling2D  
- Flatten  
- Dense → ReLU  
- Dropout  
- Dense → Softmax  

---

## 📊 Results

- High accuracy on training and testing datasets  
- Stable learning curves (loss decreases consistently)  
- Confusion matrix showing correct classification rate  

---

## 🧪 How to Run

1. Install dependencies:
pip install tensorflow numpy opencv-python matplotlib

markdown
Copy code

2. Add dataset to the `/dataset/` folder.

3. Train the model:
python train_model.py

arduino
Copy code

4. Test with a new MRI image:
python predict.py --image brain.jpg

yaml
Copy code

5. View results in terminal or generated plots.

---

## ✨ Future Enhancements

- Add multi-class tumor type detection  
- Build a web app using Flask/Streamlit  
- Integrate Grad-CAM to visualize tumor regions  
- Convert model to TensorFlow Lite for mobile deployment  

---

## 👨‍💻 Developer

**Sujith**  
AI & Software Developer  
Passionate about deep learning and medical imaging applications.

---

## 📜 License

Open-source project for academic and learning purposes.

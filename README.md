# 📂 Multi-Project Workspace & Documentation

Welcome to the central repository containing scripts, machine learning models, code audits, and content creation workflows.

---

## 📑 Table of Contents
1. [🎬 Project 1: Economics through Kantara Stories](#-project-1-economics-through-kantara-stories)
2. [🔢 Project 2: MNIST Digit Classification](#-project-2-mnist-digit-classification)
3. [🧠 Project 3: Neural Network XOR Solver Audit](#-project-3-neural-network-xor-solver-audit)
4. [📰 Project 4: India Top News Summary & Automation](#-project-4-india-top-news-summary--automation)

---

## 🎬 Project 1: Economics through Kantara Stories

### 📌 Overview
A cultural storytelling framework that breaks down core microeconomic and macroeconomic concepts using the plot, themes, and conflicts of the blockbuster Kannada film **Kantara**. Designed for a 7-minute video script aimed at a regional audience.

### 📜 Key Economic Concepts
* **Property Rights:** Clear ownership, land patta/survey disputes, and market efficiency.
* **Resource Scarcity:** Finite natural resources (forest land, firewood, water) vs. unlimited human wants.
* **Supply & Demand:** Market equilibrium, artificial supply restrictions, and price/tension spikes.
* **Trust & Institutions:** Informal, traditional agreements vs. formalized state regulations.

### ⏱️ Video Breakdown
* **Chapter 1 (0:00 – 1:00):** *"ಕಾಡು ಯಾರದ್ದು?"* (Whose Forest Is It?) — *Property Rights*
* **Chapter 2 (1:00 – 2:30):** *"ಕಾಡು ಒಂದೇ, ಬೇಕಾದವರು ಹಲವರು"* (One Forest, Many Claimants) — *Scarcity & Supply/Demand*
* **Chapter 3–End:** *Institutional Conflicts & Economics of Trust*

> **⚠️ Copyright Notice:** Do not use original *Kantara* footage or audio to avoid copyright strikes. Use stock forest footage, custom narration, motion graphics, and archival photos.

---

## 🔢 Project 2: MNIST Digit Classification

### 📌 Overview
A feedforward neural network built in Python using TensorFlow/Keras to classify $28 \times 28$ grayscale handwritten digits from the classic MNIST dataset (~97–98% test accuracy).

### 🚀 Architecture
* **Input Layer:** `Flatten` ($28 \times 28 \to 784$ vector)
* **Hidden Layer 1:** `Dense(128, activation='relu')` + `Dropout(0.2)`
* **Hidden Layer 2:** `Dense(64, activation='relu')` + `Dropout(0.2)`
* **Output Layer:** `Dense(10, activation='softmax')`
* **Optimizer & Loss:** `Adam` with `sparse_categorical_crossentropy`

### 💻 Implementation
```python
import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.models import Sequential

# Load & normalize
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

# Build model
model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(128, activation="relu"),
    Dropout(0.2),
    Dense(64, activation="relu"),
    Dropout(0.2),
    Dense(10, activation="softmax")
])

# Compile & train
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(x_train, y_train, epochs=5, validation_split=0.1)
model.evaluate(x_test, y_test)

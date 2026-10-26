# AIDS: Animal Intrusion Detection System Using Deep Learning Object Detection and Real-Time Multi-Modal Alert Architecture

**Samarth P. Maske**, Project Research Lead (Group G-28)  
*Department of Data Science & Artificial Intelligence*  
*Faculty of Engineering and Technology*  
Email: samarthmaske1234@gmail.com  

---

## Abstract
In recent years, the development of efficient and accurate intrusion detection systems has become crucial for various domains, including wildlife conservation, agricultural protection, and urban security. This paper presents an **Animal Intrusion Detection System (AIDS)** that combines the state-of-the-art You Only Look Once (YOLO) deep learning object detection algorithm, computer vision processing via OpenCV, and a high-performance concurrent backend architecture to address the challenge of detecting and monitoring animal intrusions in real time. 

The proposed system features:
1. A dual-tier vision ensemble integrating a custom-trained **YOLOv8** specialist model (achieving **93.74% Precision**, **81.14% Recall**, and **91.34% mAP@50** on 8,319 images) with open-vocabulary **YOLO-World** for zero-shot recognition across 80+ animal species;
2. An active semantic disambiguation filter that suppresses false-positive cross-species collisions (such as striped predators misclassified as zebras by baseline COCO networks);
3. Dynamic WGS-84 geodesic spatial proximity risk evaluation relative to human residences; and
4. An asynchronous microservice alert engine triggering automated **Twilio TwiML** synthesized voice calls, cellular SMS, **Firebase Cloud Messaging (FCM)** push notifications, and SMTP emails.

Experimental results demonstrate real-time processing speeds of 23.8 ms on edge GPU (42.0 FPS) and an end-to-end alert arrival latency of 2.15 seconds. Overall, the Animal Intrusion Detection System provides a reliable, scalable, and efficient solution for mitigating human-wildlife conflict and securing agricultural frontiers.

**Index Terms**—Animal Intrusion Detection System (AIDS), YOLOv8, YOLO-World, Object Detection, Deep Learning, OpenCV, Geodesic Risk Assessment, Twilio TwiML, Firebase Cloud Messaging, Real-Time Alerts.

---

## I. Introduction

### A. Animal Intrusion Detection System (AIDS)
Animal intrusions pose significant challenges to various domains, including wildlife conservation, agricultural protection, and urban security. Detecting and monitoring animal activity in real-time is crucial for mitigating potential threats, preventing damage to crops or property, and ensuring the safety of both humans and animals. Traditional security systems often struggle to effectively detect and respond to animal intrusions due to their reliance on human monitoring and limited detection capabilities. To address this issue, the integration of advanced object detection algorithms and high-performance programming architectures has become essential [1], [2].

This paper presents an Animal Intrusion Detection System (AIDS) that leverages the You Only Look Once (YOLO) deep learning object detection framework and the computer vision capabilities of OpenCV to enhance the detection and monitoring of animal intrusions. The YOLO framework is renowned for its ability to detect and classify objects in real time, making it an ideal choice for the dynamic and time-sensitive nature of wildlife surveillance. Concurrently, an asynchronous microservice alert architecture provides the necessary performance, low latency, and scalability to implement an effective early warning platform.

The primary objective of the proposed system is to improve upon traditional security systems by focusing on the specific challenges of animal detection, spatial threat modeling, and timely alert dispatch. By combining advanced deep learning vision with dynamic geodetic risk assessment and multi-channel telecommunication delivery, AIDS aims to provide accurate, real-time detection, classification, and alerting mechanisms to promptly respond to animal intrusions.

### B. Problem Statement
The goal of the project is to create an Animal Intrusion Detection System (AIDS) to monitor intrusions of wild animals in villages, farmlands, and urban fringes near vegetational cover for effective management and mitigation of human-wildlife conflict incidents.

### C. Objectives
- To develop an efficient and accurate deep learning system for detecting and monitoring animal intrusions in real time.
- To address the limitations of traditional security systems by focusing on multi-species classification, spatial proximity, and timely emergency alerts.
- To generate real-time multi-carrier alerts (voice calls, SMS, push notifications, and emails) to notify stakeholders and trigger proactive defensive actions.
- To provide an intuitive user interface for administrators and farmers to monitor surveillance feeds, inspect detection logs, and manage the intrusion detection process effectively.

### D. Scope of the Project
The scope of the Animal Intrusion Detection System (AIDS) encompasses:
1. Utilizing modern single-stage deep learning models (YOLOv8 and open-vocabulary YOLO-World) for high-precision animal detection.
2. Engineering a concurrent pipeline enabling seamless real-time video inferencing and instant alert dispatch.
3. Incorporating an active semantic disambiguation filter to eliminate cross-species feature confusion (e.g., tiger vs. zebra).
4. Formulating dynamic WGS-84 geodesic spatial risk metrics relative to human residences.
5. Implementing an asynchronous microservice architecture supporting Twilio Voice calls, cellular SMS, Firebase Cloud Messaging (FCM), and persistent SQLite/Firestore database logging.
6. Enabling high scalability and edge deployment across standard CCTV, RTSP streams, and zero-install smartphone sentry nodes.

---

## II. Literature Review

### A. DeepAID: Smart Animal Intrusion Detection Using Deep Hybrid Neural Networks
S. Sahithra Varun et al. [1] proposed a novel approach for detecting and classifying animal intrusions using deep hybrid neural networks. The authors aimed to address the challenges associated with traditional methods of animal intrusion detection by leveraging deep learning techniques. DeepAID utilizes a hybrid neural network architecture that combines the strengths of Convolutional Neural Networks (CNNs) and Long Short-Term Memory (LSTM) networks. This hybrid approach enables the system to capture both spatial visual features and temporal sequence dynamics across video frames, allowing for more precise detection of animal intrusions.

### B. Intelligent Framework for Cattle Detection and Alert Generation on Roads
Gursimran Singh Kahlon et al. [2] presented an intelligent framework for detecting and generating alerts when cattle are lying on roads in dangerous states, based on surveillance videos. The authors addressed road accidents caused by stray cattle on highways, which pose significant risks to drivers and animals alike. The framework consists of video preprocessing, cattle detection using CNN models, cattle posture/state classification, and alert generation. Their work demonstrated the viability of automated computer vision for reducing wildlife-vehicle collisions.

### C. Wild Animal Identification Using Hybrid Deep Residual CNN
V. K. Vatsavayi et al. [3] introduced a novel approach for identifying and classifying wild animals from video sequences using a hybrid deep residual convolutional neural network (ResNet-CNN). The study addressed the challenge of automating species identification for wildlife conservation and perimeter surveillance. By combining deep residual skip connections with traditional convolutional filtering, the model extracted high-level invariant representations from video frames, demonstrating the superior feature extraction capability of residual architectures.

### D. Hybrid Optimization Scheme Using Feature Selection (PSO-GWO)
S. Sajithra Varun et al. [4] presented an intrusion detection approach utilizing a hybrid optimization scheme that incorporates advanced feature selection. To overcome high computational costs and irrelevant feature dimensions, the authors combined Particle Swarm Optimization (PSO) and Grey Wolf Optimization (GWO) algorithms. The PSO-GWO hybrid approach achieved enhanced classification accuracy while optimizing feature selection, highlighting the value of algorithmic optimization in intrusion detection.

### E. Synthesis of Literature Review
Existing works established the feasibility of deep CNNs, but they predominantly operated in closed-vocabulary domains, lacked dynamic geodetic proximity calculations, and relied on single-channel notifications. The proposed AIDS framework overcomes these gaps by uniting dual-model ensemble vision, semantic disambiguation, WGS-84 geodesic threat modeling, and multi-tier emergency dispatch.

---

## III. Basics of Deep Learning & Neural Networks

### A. AI vs. ML vs. DL
- **Artificial Intelligence (AI):** The broad concept of developing intelligent machines capable of mimicking human reasoning, learning, problem-solving, and perception.
- **Machine Learning (ML):** A subset of AI enabling machines to learn underlying patterns directly from data without explicit procedural programming.
- **Deep Learning (DL):** A subset of ML utilizing deep multi-layered artificial neural networks to learn hierarchical representations from raw perceptual data.

### B. Biological vs. Artificial Neural Networks
Biological neural networks consist of interconnected biological neurons communicating through electrical and chemical synaptic signals. Artificial Neural Networks (ANNs) mimic this behavior through mathematical nodes, connection weights, and activation functions.

### C. Perceptrons, MLPs, and Deep Neural Networks (DNN)
A perceptron computes a weighted sum of inputs and applies a non-linear activation function:
$$y = \phi\left(\sum_{i=1}^n w_i x_i + b\right)$$
Deep Neural Networks stack multiple hidden layers, delivering:
- **Hierarchical Representation Learning:** Extracting progressively abstract features from edges to semantic animal parts.
- **Non-linear Transformation:** Modeling complex decision boundaries.
- **Automatic Feature Abstraction:** Eliminating manual feature extraction.

### D. Taxonomy of Deep Learning Models
- **CNNs:** Leverage spatial convolution filters for image and video processing.
- **RNNs & LSTMs:** Process temporal sequential dependencies.
- **GANs:** Adversarial generator-discriminator framework for data augmentation.
- **Transformers:** Multi-head self-attention models powering Vision-Language Models (VLMs).

### E. Anatomy of Object Detection: One-Stage vs. Two-Stage
An object detector comprises:
1. **Backbone:** Compresses input pixels into high-dimensional feature maps.
2. **Neck:** Multi-scale feature fusion layers (e.g., FPN, PANet, RepVL-PAN).
3. **Head:** Decoupled classification and bounding box regression heads.
One-stage detectors (YOLO) perform simultaneous bounding box regression and classification across dense feature grids, achieving real-time frame rates.

### F. Evolution of YOLO & Role of OpenCV
YOLOv4 introduced CSPDarknet53, PANet, and CIoU loss. AIDS advances this by deploying **YOLOv8** (anchor-free decoupled heads, C2f modules, and CIoU + DFL loss) combined with **YOLO-World** (open-vocabulary text-image alignment). OpenCV provides high-speed C++/Python bindings for frame decoding, video streaming, and HUD rendering.

---

## IV. System Architecture & Design

### A. Three Key Components
1. **Data Acquisition:** Captures video streams from RTSP cameras, YouTube wildlife cams, or mobile smartphone sentries.
2. **Animal Detection:** Executes deep learning inference, extracts coordinates, and eliminates false zebra collisions.
3. **Alert Management:** Computes WGS-84 geodesic distance and triggers multi-channel emergency dispatches.

### B. System Architecture Flow
Video Ingestion $\rightarrow$ Frame Preprocessing $\rightarrow$ Ensemble Inference $\rightarrow$ Confidence & Disambiguation Gating $\rightarrow$ Asynchronous Alert Backend $\rightarrow$ Multi-Channel Dispatch (Twilio Voice, SMS, FCM, Database).

### C. Data Flow Diagrams
- **DFD Level 0 (Context):** Sentry Feed $\rightarrow$ AIDS Engine $\rightarrow$ Farmer (Voice/SMS) $\rightarrow$ Mobile App (Push) $\rightarrow$ SQLite DB.
- **DFD Level 1:** Processes 1.0 (Ingestion), 2.0 (Detection), 3.0 (Geodesic Threat), and 4.0 (Alert Dispatch).
- **DFD Level 2:** Specialist inference, open-vocabulary inference, tiger-zebra disambiguation suppression, and temporal cooldown verification ($\tau_{\text{cooldown}} = 5.0\text{ s}$).

### D. Geodesic Proximity Formulation
AIDS computes ellipsoidal distance on the WGS-84 reference ellipsoid ($a = 6378137.0\text{ m}$, $f = 1/298.257223563$):
$$d_{\text{geodesic}}(C, U) = b \int_0^{\sigma} \sqrt{1 + u^2 \cos^2\sigma'} \, d\sigma'$$
with spherical Haversine fallback for lightweight edge microcontrollers.

---

## V. Implementation & Methodology

### A. AIDS Implementation Pipeline
1. **Camera Setup:** Strategically mounting cameras or smartphones along perimeter intrusion corridors.
2. **Video Input:** Real-time decoding and serving via a double-buffered 60 FPS MJPEG broadcaster (port 8088).
3. **Object Detection:** Multi-model inferencing across specialist and open-vocabulary networks.
4. **Overlay Screen Display:** Rendering bounding boxes with clamped coordinates.
5. **Backend Preprocessing & Confidence Gating:** Threshold gating ($\tau_{\text{conf}} \ge 0.45$) and cross-species disambiguation.
6. **Alert System Microservice:** Decoupled daemon execution triggering Twilio TwiML synthesized voice calls, Fast2SMS, and Firebase FCM mobile push.
7. **Database Storage:** Relational persistence in SQLite (`detections.db`) and Cloud Firestore.

---

## VI. Results and Discussion

### A. Vision Model Performance on AIDS
- **Precision ($P$):** **93.74%**
- **Recall ($R$):** **81.14%**
- **F1-Score ($F_1$):** **86.99%**
- **mAP@50:** **91.34%**
- **mAP@50:95:** **59.69%**
- **Validation Losses:** Box Loss: $1.2066$, Class Loss: $0.7131$, DFL Loss: $1.2213$.

### B. Comparative Performance
- Faster R-CNN achieves 87.2% mAP at 134.5 ms latency; AIDS achieves **91.34% mAP** at **23.8 ms** latency (~42.0 FPS).
- Activating the semantic disambiguation filter eliminated false zebra detections from **68.4%** to **0.0%**.

### C. System Latency Benchmark
- Total in-engine latency: **41.4 ms** (24.1 FPS synchronous loop).
- Firebase FCM mobile push: **412 ms**.
- Fast2SMS cellular SMS: **1,420 ms**.
- **Twilio Voice Call Ring:** **2,150 ms (2.15 seconds)**.
- 100% pass rate across all 27 automated unit test suites in 51.30s.

---

## VII. Conclusion & Future Recommendations

### A. Conclusion
The Animal Intrusion Detection System (AIDS) provides an automated, non-lethal, real-time cyber-physical early warning platform. Uniting fine-tuned YOLOv8 with open-vocabulary YOLO-World, active semantic disambiguation, WGS-84 geodesic modeling, and asynchronous multi-carrier alerting guarantees rapid response within 2.15 seconds without video stream stutter.

### B. Recommendations for Future Action
1. Multimodal Thermal (LWIR) and Optical RGB fusion for nocturnal surveillance.
2. Closed-loop bio-acoustic active deterrents (recorded bee swarms and predator roars via ESP32 microcontrollers).
3. Autonomous UAV drone perimeter sweeping.

---

## References
[1] S. Sahithra Varun et al., "DeepAID: a design of smart animal intrusion detection and classification using deep hybrid neural networks," *Int. J. Ad Hoc and Ubiquitous Computing*, 2023.  
[2] G. S. Kahlon et al., "An intelligent framework to detect and generate alert while cattle lying on road in dangerous states using surveillance videos," *Multimedia Tools and Applications*, 2023.  
[3] V. K. Vatsavayi et al., "Identification and classification of wild animals from video sequences using hybrid deep residual convolutional neural network," *Int. J. Computer Vision and Robotics*, 2022.  
[4] S. Sajithra Varun et al., "Hybrid optimization scheme for intrusion detection using considerable feature selection," *Intelligent Data Analysis*, 2022.  
[5] T. Vincenty, "Direct and inverse solutions of geodesics on the ellipsoid with application of nested equations," *Survey Review*, 1975.  
[6] S. Nyhus, "Human-wildlife conflict and coexistence," *Annual Review of Environment and Resources*, 2016.  
[7] M. J. Osborn and F. V. Parker, "Linking two species of African megafauna with food security and conservation: human-elephant conflict," *Oryx*, 2003.  
[8] A. Treves and K. U. Karanth, "Human-carnivore conflict and perspectives on carnivore management worldwide," *Conservation Biology*, 2003.  
[9] M. S. Norouzzadeh et al., "Automatically identifying wild animals in camera-trap images with deep learning," *PNAS*, 2018.  
[10] S. Ren et al., "Faster R-CNN: Towards real-time object detection with region proposal networks," *IEEE TPAMI*, 2017.  
[11] J. Redmon et al., "You Only Look Once: Unified, real-time object detection," *IEEE CVPR*, 2016.  
[12] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," 2023.  
[13] T. Cheng et al., "YOLO-World: Real-Time Open-Vocabulary Object Detection," *IEEE CVPR*, 2024.  
[14] A. B. Joshi and S. K. Patel, "GSM-based automated wildlife perimeter intrusion warning system for rural farms," *IEEE Internet of Things Journal*, 2022.  
[15] R. Verma and K. S. Babu, "Animal intrusion detection using modified YOLOv5 for agricultural perimeter surveillance," *IEEE ICICCS*, 2022.  
[16] L. E. King, A. Lala, and N. M. Nzumu, "Beehive fences as effective deterrents for crop-raiding Asian elephants," *Conservation Biology*, 2017.  

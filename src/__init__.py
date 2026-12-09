"""SAR Land-Cover Classification & Chatbot — source package.

Modules:
    config          - environment/config constants (incl. secure GROQ_API_KEY loading)
    preprocessing   - image loading, resize, ResNet50 preprocess_input
    model           - ResNet50 transfer-learning architecture, load/predict
    gradcam         - Grad-CAM explainability (tf.GradientTape)
    groq_client     - low-level Groq SDK wrapper (auth, errors, retries-free)
    chatbot         - grounding/guardrail prompt construction on top of groq_client
"""

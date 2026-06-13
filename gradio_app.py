import gradio as gr
import numpy as np
import cv2
from skin_analyzer import extract_face_region, analyze_skin, classify_skin_type, get_recommendation

def analyze_image(image):
    if image is None:
        return "Please capture or upload a photo.", "", "", ""

    # Convert RGB (gradio) → BGR (OpenCV)
    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    face, bbox = extract_face_region(img_bgr)
    if face is None:
        return "❌ No face detected. Please look directly at the camera in good lighting.", "", "", ""

    metrics = analyze_skin(face)
    skin_type, concerns = classify_skin_type(metrics)
    routine = get_recommendation(skin_type)

    # --- Result header ---
    concern_str = " · ".join(concerns) if concerns else "No major concerns detected"
    header = f"""## Your Skin Type: {skin_type}

{routine['description']}

**Detected concerns:** {concern_str}
"""

    # --- Morning routine ---
    morning = "## ☀️ Morning Routine\n\n"
    for i, (step, detail) in enumerate(routine['morning'], 1):
        morning += f"**{i}. {step}**\n{detail}\n\n"

    # --- Evening routine ---
    evening = "## 🌙 Evening Routine\n\n"
    for i, (step, detail) in enumerate(routine['evening'], 1):
        evening += f"**{i}. {step}**\n{detail}\n\n"

    # --- Tips ---
    tips = "## ✦ Pro Tips\n\n"
    for tip in routine['tips']:
        tips += f"- {tip}\n"

    return header, morning, evening, tips


with gr.Blocks(
    title="SkinScan — AI Skin Analysis",
    theme=gr.themes.Soft(
        primary_hue="purple",
        secondary_hue="pink",
        font=gr.themes.GoogleFont("DM Sans"),
    ),
    css="""
    .gradio-container { max-width: 820px !important; }
    h1 { text-align: center; }
    """
) as demo:
    gr.Markdown("# SkinScan\nAI-powered skin type analysis · Point your camera and click Capture")

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                sources=["webcam", "upload"],
                type="numpy",
                label="Your Face",
                height=320,
                mirror_webcam=True,
            )
            analyze_btn = gr.Button("Analyse My Skin", variant="primary", size="lg")

        with gr.Column(scale=1):
            result_header  = gr.Markdown(label="Result")

    with gr.Row():
        morning_col = gr.Markdown(label="Morning")
        evening_col = gr.Markdown(label="Evening")

    tips_col = gr.Markdown(label="Tips")

    analyze_btn.click(
        fn=analyze_image,
        inputs=[image_input],
        outputs=[result_header, morning_col, evening_col, tips_col],
    )

    gr.Markdown("---\n*Built with OpenCV · Flask · Gradio*")

if __name__ == "__main__":
    demo.launch()

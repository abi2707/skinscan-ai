import gradio as gr
import numpy as np
import cv2
from skin_analyzer import extract_face_region, analyze_skin, classify_skin_type, get_recommendation

def analyze_image(image):
    if image is None:
        return "Please capture or upload a photo.", "", "", ""

    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    face, _ = extract_face_region(img_bgr)

    if face is None:
        return "No face detected. Please look directly at the camera in good lighting.", "", "", ""

    metrics = analyze_skin(face)
    skin_type, concerns = classify_skin_type(metrics)
    routine = get_recommendation(skin_type)

    concern_str = " · ".join(concerns) if concerns else "No major concerns detected"

    header = f"## Your Skin Type: **{skin_type}**\n\n{routine['description']}\n\n**Concerns:** {concern_str}"

    morning = "### ☀️ Morning Routine\n\n"
    for i, (step, detail) in enumerate(routine['morning'], 1):
        morning += f"**{i}. {step}**  \n{detail}\n\n"

    evening = "### 🌙 Evening Routine\n\n"
    for i, (step, detail) in enumerate(routine['evening'], 1):
        evening += f"**{i}. {step}**  \n{detail}\n\n"

    tips = "### ✦ Pro Tips\n\n" + "\n".join(f"- {t}" for t in routine['tips'])

    return header, morning, evening, tips


with gr.Blocks(title="SkinScan — AI Skin Analysis") as demo:
    gr.Markdown("# 🧴 SkinScan\nAI-powered skin type analysis — point your camera and click **Analyse**")

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(
                sources=["webcam", "upload"],
                type="numpy",
                label="Your Face",
                mirror_webcam=True,
            )
            analyze_btn = gr.Button("Analyse My Skin", variant="primary")

        with gr.Column():
            result_header = gr.Markdown()

    with gr.Row():
        morning_col = gr.Markdown()
        evening_col = gr.Markdown()

    tips_col = gr.Markdown()

    analyze_btn.click(
        fn=analyze_image,
        inputs=[image_input],
        outputs=[result_header, morning_col, evening_col, tips_col],
    )

    gr.Markdown("---\n*Built with OpenCV + Gradio*")

if __name__ == "__main__":
    demo.launch()

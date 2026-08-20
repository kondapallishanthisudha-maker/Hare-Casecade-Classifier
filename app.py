import cv2
import gradio as gr


def pencil_sketch(frame):
    if frame is None:
        return None

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    # Invert grayscale image
    inverted = cv2.bitwise_not(gray)

    # Apply Gaussian blur
    blur = cv2.GaussianBlur(inverted, (21, 21), 0)

    # Invert blurred image
    inverted_blur = cv2.bitwise_not(blur)

    # Create pencil sketch
    sketch = cv2.divide(
        gray,
        inverted_blur,
        scale=256.0
    )

    return sketch


with gr.Blocks() as demo:

    gr.Markdown("# 🎨 Real-Time Pencil Sketch")

    gr.Markdown(
        "Allow camera access and see the live pencil sketch."
    )

    with gr.Row():

        camera = gr.Image(
            sources="webcam",
            type="numpy",
            streaming=True,
            label="Camera"
        )

        output = gr.Image(
            label="Pencil Sketch"
        )

    camera.stream(
        pencil_sketch,
        inputs=camera,
        outputs=output,
        time_limit=15,
        stream_every=0.1
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860
    )

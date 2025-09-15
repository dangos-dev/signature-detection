import gradio as gr
from PIL import Image
from detector import SignatureDetector
from constants import MODEL_PATH
import os
import sys

# Comprueba si el modelo existe. Si no, muestra un error y sale.
if not os.path.exists(MODEL_PATH):
    print(f"Error: No se encontró el modelo en la ruta esperada: {MODEL_PATH}")
    print("Asegúrate de que la carpeta 'model' exista y contenga 'model.onnx'.")
    sys.exit(1)

# Carga el detector de firmas desde el archivo local
print("Cargando detector de firmas desde el archivo local...")
detector = SignatureDetector(MODEL_PATH)
print("Detector cargado.")


def detect_signature(image: Image.Image, confidence_threshold: float) -> Image.Image:
    if image is None:
        return None
    output_image = detector.detect(image, conf_thres=confidence_threshold, iou_thres=0.5)
    return output_image


# Carga dinámica de ejemplos
examples_dir = "assets/images"
example_list = []
if os.path.exists(examples_dir):
    valid_extensions = (".jpg", ".jpeg", ".png")
    example_list = [
        [os.path.join(examples_dir, f)]
        for f in sorted(os.listdir(examples_dir))
        if f.lower().endswith(valid_extensions)
    ]

# Construcción de la Interfaz con Gradio Blocks
with gr.Blocks(title="Detector de Firmas") as iface:
    gr.Markdown("# Detector de Firmas")

    with gr.Row():
        with gr.Column(scale=1, min_width=300):
            input_image = gr.Image(type="pil", label="Subir Documento")
            confidence_slider = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                value=0.25,
                step=0.05,
                label="Umbral de Confianza",
                info="Solo se mostrarán las detecciones con una confianza superior a este valor."
            )
            detect_button = gr.Button("Detectar Firma", variant="primary")

        with gr.Column(scale=1, min_width=300):
            output_image = gr.Image(type="pil", label="Resultado")

    detect_button.click(
        fn=detect_signature,
        inputs=[input_image, confidence_slider],
        outputs=output_image
    )

    if example_list:
        gr.Examples(
            examples=example_list,
            inputs=input_image,
            outputs=output_image,
            fn=lambda img: detect_signature(img, 0.25),
            label="Ejemplos de Documentos"
        )

# Lanzar la Aplicación
if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=int(os.environ.get('PORT', 7860)))


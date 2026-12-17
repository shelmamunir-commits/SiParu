import base64
import mimetypes
import os
import tempfile
import time
import uuid
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from models_ml import SiParuPredictor

app = Flask(__name__)

TEMP_DIR = tempfile.gettempdir()
UPLOAD_FOLDER = os.path.join(TEMP_DIR, "siparu_uploads")
RESULT_FOLDER = os.path.join(TEMP_DIR, "siparu_results")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

predictor = SiParuPredictor()


def file_to_data_url(filepath, fallback_mime="image/png"):
    mime_type, _ = mimetypes.guess_type(filepath)
    if not mime_type:
        mime_type = fallback_mime
    with open(filepath, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error_msg = None
    selected_model = "svm_scratch"

    if request.method == "POST":
        selected_model = request.form.get("model_choice", "svm_scratch")
        file = request.files.get("xray_file")

        if not file or file.filename == "":
            error_msg = "Silakan pilih file citra Chest X-Ray (PNG/JPG) terlebih dahulu."
        else:
            in_path = None
            out_path = None
            try:
                os.makedirs(UPLOAD_FOLDER, exist_ok=True)
                os.makedirs(RESULT_FOLDER, exist_ok=True)

                t0 = time.perf_counter()
                uid = uuid.uuid4().hex[:8]
                clean_name = secure_filename(file.filename) or "input_cxr.png"
                fname = f"{uid}_{clean_name}"
                in_path = os.path.join(UPLOAD_FOLDER, fname)
                out_path = os.path.join(RESULT_FOLDER, f"overlay_{fname}")

                file.save(in_path)
                res = predictor.predict(
                    in_path,
                    model_choice=selected_model,
                    save_vis_path=out_path,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

                orig_url = file_to_data_url(in_path, file.mimetype or "image/png")
                overlay_url = (
                    file_to_data_url(out_path, "image/png")
                    if os.path.exists(out_path)
                    else orig_url
                )

                result = {
                    **res,
                    "elapsed_ms": elapsed_ms,
                    "orig_url": orig_url,
                    "overlay_url": overlay_url,
                    "filename": file.filename,
                }
            except Exception as e:
                error_msg = f"Gagal memproses citra: {str(e)}"
            finally:
                for p in (in_path, out_path):
                    if p and os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass

    return render_template(
        "index.html",
        result=result,
        error_msg=error_msg,
        selected_model=selected_model,
    )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)

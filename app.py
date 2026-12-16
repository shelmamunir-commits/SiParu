import os
import time
import uuid
from flask import Flask, render_template, request, url_for
from werkzeug.utils import secure_filename
from models_ml import SiParuPredictor

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "static", "results")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

predictor = SiParuPredictor()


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
            try:
                os.makedirs(UPLOAD_FOLDER, exist_ok=True)
                os.makedirs(RESULT_FOLDER, exist_ok=True)

                t0 = time.perf_counter()
                uid = uuid.uuid4().hex[:8]
                clean_name = secure_filename(file.filename) or "input_cxr.png"
                fname = f"{uid}_{clean_name}"
                in_path = os.path.join(UPLOAD_FOLDER, fname)
                out_fname = f"overlay_{fname}"
                out_path = os.path.join(RESULT_FOLDER, out_fname)

                file.save(in_path)
                res = predictor.predict(in_path, model_choice=selected_model, save_vis_path=out_path)
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

                result = {
                    **res,
                    "elapsed_ms": elapsed_ms,
                    "orig_url": url_for("static", filename=f"uploads/{fname}"),
                    "overlay_url": url_for("static", filename=f"results/{out_fname}"),
                    "filename": file.filename,
                }
            except Exception as e:
                error_msg = f"Gagal memproses citra: {str(e)}"

    return render_template(
        "index.html",
        result=result,
        error_msg=error_msg,
        selected_model=selected_model,
    )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)

import os
from threading import Lock

from flask import Flask, jsonify, render_template, request


def analyze_text(text, classes=3):
    from src.pipeline.run_pipeline import run

    return run(text, sentiment_classes=classes)


def create_app():
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=32 * 1024, MAX_TEXT_LENGTH=2000)
    inference_lock = Lock()

    @app.get("/")
    def index():
        return render_template("index.html", max_length=app.config["MAX_TEXT_LENGTH"])

    @app.post("/api/analyze")
    def analyze():
        payload = request.get_json(silent=True)
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str) or not text.strip():
            return jsonify(error="Masukkan kalimat yang ingin dianalisis."), 400
        text = text.strip()
        if len(text) > app.config["MAX_TEXT_LENGTH"]:
            return jsonify(error="Teks terlalu panjang. Gunakan maksimal 2.000 karakter."), 400
        classes = payload.get("classes", 3) if isinstance(payload, dict) else 3
        if classes not in (2, 3):
            return jsonify(error="Jumlah kelas sentimen harus 2 atau 3."), 400
        try:
            with inference_lock:
                result = analyze_text(text, classes)
            return jsonify(result)
        except (FileNotFoundError, OSError):
            app.logger.exception("Berkas model tidak dapat dimuat")
            return jsonify(error="Model belum siap. Periksa kelengkapan bobot, tokenizer, "
                                 "dan konfigurasi di folder models atau lokasi model yang diatur."), 503
        except Exception:
            app.logger.exception("Analisis GADO gagal")
            return jsonify(error="Analisis gagal. Coba lagi dengan kalimat yang lebih pendek. "
                                 "Jika tetap gagal, periksa log di terminal."), 500

    @app.errorhandler(413)
    def too_large(error):
        return jsonify(error="Permintaan terlalu besar. Gunakan maksimal 2.000 karakter."), 413

    return app


if __name__ == "__main__":
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    create_app().run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)

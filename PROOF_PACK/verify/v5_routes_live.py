#!/usr/bin/env python3
"""
v5_routes_live.py -- exercise every Flask route against the real model.

Unlike the other verifiers, this one needs the project: it imports app.py,
loads the trained model and posts real images to each endpoint. It proves the
modules actually run, not merely that a report file says they did.

    cd "<project>/sar-review1"
    source venv/bin/activate
    python "<proof pack>/verify/v5_routes_live.py"
"""
import io, json, os, sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
PROJECT = os.environ.get("SARVISION_ROOT", os.getcwd())
sys.path.insert(0, PROJECT)


def tiny_png(size=(224, 224), colour=(60, 60, 90)):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, format="PNG")
    buf.seek(0)
    return buf


def main():
    try:
        import app as A
    except Exception as exc:
        print("Could not import app.py. Run this from inside the project with its")
        print("virtualenv active, or set SARVISION_ROOT. Error:", exc)
        return 2

    c = A.app.test_client()
    print("model file in use :", os.path.basename(str(A._MODEL_PATH_USED)))
    print("model is trained  :", A._IS_TRAINED)
    print()

    def post(url, files):
        return c.post(url, data=files, content_type="multipart/form-data")

    checks = []
    checks.append(("GET  /", c.get("/").status_code, 200))
    checks.append(("POST /classify", post("/classify", {"image": (tiny_png(), "a.png")}).status_code, 200))
    checks.append(("POST /match", post("/match", {"image_a": (tiny_png(), "a.png"),
                                                  "image_b": (tiny_png(), "b.png")}).status_code, 200))
    checks.append(("POST /inspect", post("/inspect", {"image": (tiny_png(), "a.png")}).status_code, 200))
    checks.append(("GET  /contributions/stats", c.get("/contributions/stats").status_code, 200))
    checks.append(("GET  /contributions/gallery", c.get("/contributions/gallery").status_code, 200))
    checks.append(("POST /disaster_compare", post("/disaster_compare",
                   {"before": (tiny_png(), "b.png"), "after": (tiny_png(), "a.png")}).status_code, 200))
    checks.append(("POST /disaster_compare (size mismatch refused)",
                   post("/disaster_compare", {"before": (tiny_png((224, 224)), "b.png"),
                                              "after": (tiny_png((100, 100)), "a.png")}).status_code, 400))
    checks.append(("POST /flood_photo (single photo)",
                   post("/flood_photo", {"after": (tiny_png((400, 300), (120, 90, 70)), "a.png")}).status_code, 200))
    checks.append(("POST /flood_photo (no image refused)",
                   post("/flood_photo", {}).status_code, 400))

    ok = True
    for name, got, want in checks:
        good = got == want
        ok &= good
        print(f"  {name:48s} {got}  expected {want}  {'ok' if good else 'MISMATCH'}")

    print()
    print("RESULT:", "PASS - every route responded as expected" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

import streamlit as st
import google.generativeai as genai
from PIL import Image, ImageDraw
from fpdf import FPDF
import tempfile, requests, base64

# ===== HIDDEN KEYS FROM STREAMLIT SECRETS =====
ROBOFLOW_API_KEY = st.secrets["ROBOFLOW_API_KEY"]
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
MODEL_ID = "cloth-defect-detection/1"
# =============================================

genai.configure(api_key=GEMINI_API_KEY)
gemini = genai.GenerativeModel("gemini-2.0-flash")

st.title("FabricEye AI")
st.write("Upload fabric photo. AI will check quality.")

with open("standards.txt") as f:
    standards = f.read()

uploaded = st.file_uploader("Upload Fabric Photo", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded Fabric", use_container_width=True)

    if st.button("Check Fabric"):
        with st.spinner("AI Checking..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                image.save(tmp.name)
                tmp_path = tmp.name

            with open(tmp_path, "rb") as img_file:
                img_b64 = base64.b64encode(img_file.read()).decode("utf-8")

            response = requests.post(
                f"https://serverless.roboflow.com/{MODEL_ID}",
                params={"api_key": ROBOFLOW_API_KEY},
                data=img_b64,
                headers={"Content-Type": "application/x-www-form-urlencoded"}
            )
            result = response.json()

            preds = result.get("predictions", [])
            draw = ImageDraw.Draw(image)
            defects = []

            for p in preds:
                x, y, w, h = p["x"], p["y"], p["width"], p["height"]
                draw.rectangle([x-w/2, y-h/2, x+w/2, y+h/2], outline="red", width=4)
                draw.text((x-w/2, y-h/2-15), f'{p["class"]} {round(p["confidence"]*100)}%', fill="red")
                defects.append(p["class"])

            st.image(image, caption="Result", use_container_width=True)

            defect_text = "No Defect" if not defects else ", ".join(defects)

            prompt = f"""
            Defect found: {defect_text}
            Factory Standards: {standards}
            Give answer in this format:
            Result: PASS or REJECT or REPAIR
            Severity: Low/Medium/Critical
            Probable Cause:
            Immediate Action for worker:
            """
            answer = gemini.generate_content(prompt).text

            st.subheader("AI Report")
            st.write(answer)

            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", size=14)
            pdf.cell(0, 10, "FabricEye QC Report", ln=True)
            pdf.set_font("Arial", size=11)
            pdf.multi_cell(0, 8, f"Defect: {defect_text}\n\n{answer}")
            pdf.output("report.pdf")

            with open("report.pdf", "rb") as f:
                st.download_button("Download QC Report PDF", f, file_name="FabricEye_Report.pdf")

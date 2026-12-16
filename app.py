
from flask import Flask, render_template, request
from PIL import Image
from werkzeug.utils import secure_filename
from ai_edge_litert.interpreter import Interpreter
import numpy as np
import os
import uuid
from html import escape
from io import BytesIO

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
MODEL_PATH = "models/waste_classifier_int8.tflite"
CLASS_PATH = "models/class_names.txt"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load TensorFlow Lite model
interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

with open(CLASS_PATH, "r", encoding="utf-8") as f:
    class_names = [line.strip() for line in f.readlines()]


# ==============================
# ENGLISH RECYCLING GUIDE
# ==============================

recycling_guide = {
    "plastic": {
        "bin": "Plastic Recycling Bin",
        "clean": "Empty the bottle or container. Rinse it to remove food or liquid residue. Follow local rules for caps and labels.",
        "steps": [
            "Empty the plastic container completely.",
            "Rinse and clean the container.",
            "Separate it according to local plastic recycling rules.",
            "Allow it to dry.",
            "Put accepted recyclable plastic in the collection bin."
        ],
        "reuse": "Clean plastic containers can be reused for storage or organizing household items.",
        "benefit": "Recycling suitable plastic reduces the need for new plastic and helps reduce plastic waste."
    },

    "cardboard": {
        "bin": "Paper and Cardboard Recycling Bin",
        "clean": "Remove plastic tape, food residue and other non-paper materials. Keep cardboard dry.",
        "steps": [
            "Remove tape and plastic packaging.",
            "Flatten the cardboard boxes.",
            "Keep cardboard clean and dry.",
            "Separate wet or greasy cardboard.",
            "Send accepted cardboard to a recycling center."
        ],
        "reuse": "Cardboard can be reused for storage boxes, crafts and packaging.",
        "benefit": "Recycling cardboard reduces demand for fresh paper materials."
    },

    "paper": {
        "bin": "Paper Recycling Bin",
        "clean": "Separate clean, dry paper from wet, oily or heavily contaminated paper.",
        "steps": [
            "Collect used paper separately.",
            "Remove plastic covers and other non-paper materials.",
            "Keep paper clean and dry.",
            "Separate paper that cannot be recycled locally.",
            "Send recyclable paper for recycling."
        ],
        "reuse": "One-sided paper can be reused for rough notes, drawing and writing.",
        "benefit": "Paper recycling helps conserve trees, water and energy."
    },

    "metal": {
        "bin": "Metal Recycling Bin",
        "clean": "Empty metal cans and containers. Rinse away food residue when safe.",
        "steps": [
            "Empty the metal container.",
            "Rinse it if needed.",
            "Keep different materials separated.",
            "Store sharp or cut metal edges safely.",
            "Send accepted metal items to a metal recycling center."
        ],
        "reuse": "Suitable metal containers can be reused for storage after cleaning.",
        "benefit": "Metal recycling saves raw materials and can reduce energy use."
    },

    "glass": {
        "bin": "Glass Recycling Collection",
        "clean": "Empty and rinse glass bottles and jars. Keep broken glass separate and handle it carefully.",
        "steps": [
            "Empty the glass bottle or jar.",
            "Rinse away remaining liquid.",
            "Separate glass according to local collection rules.",
            "Do not mix broken glass with ordinary recyclables.",
            "Send accepted glass to a glass recycling center."
        ],
        "reuse": "Intact glass jars and bottles can be reused for storage after cleaning.",
        "benefit": "Recycling suitable glass reduces the need for new raw materials."
    },

    "organic": {
        "bin": "Organic Waste / Compost Bin",
        "clean": "Remove plastic packaging, stickers and other non-organic materials. Keep organic waste separate.",
        "steps": [
            "Collect fruit and vegetable peels separately.",
            "Remove plastic, metal and other non-organic materials.",
            "Put suitable food scraps and garden waste in a compost bin.",
            "Maintain proper moisture and airflow in the compost.",
            "Use finished compost for plants and gardening."
        ],
        "reuse": "Suitable fruit and vegetable scraps can be composted to make natural fertilizer for plants.",
        "benefit": "Composting organic waste reduces the amount of waste sent to landfills and produces useful soil compost."
    },

    "trash": {
        "bin": "General Waste Bin",
        "clean": "Check whether recyclable materials are mixed with the waste. Separate them wherever possible.",
        "steps": [
            "Inspect the waste carefully.",
            "Remove recyclable plastic, paper, metal or glass.",
            "Do not mix hazardous waste with ordinary household waste.",
            "Follow local waste collection guidelines.",
            "Dispose of remaining non-recyclable waste appropriately."
        ],
        "reuse": "Check whether any safe, usable part can be reused before disposal.",
        "benefit": "Proper waste separation prevents recyclable materials from being unnecessarily discarded."
    }
}


# ==============================
# HINDI RECYCLING GUIDE
# ==============================

recycling_guide_hi = {
    "plastic": {
        "bin": "प्लास्टिक रीसाइक्लिंग डस्टबिन",
        "clean": "बोतल या डिब्बे को खाली करें और पानी से साफ करें। ढक्कन और लेबल के लिए स्थानीय नियमों का पालन करें।",
        "steps": [
            "प्लास्टिक के डिब्बे को पूरी तरह खाली करें।",
            "डिब्बे को पानी से अच्छी तरह साफ करें।",
            "स्थानीय नियमों के अनुसार प्लास्टिक अलग करें।",
            "प्लास्टिक को सूखने दें।",
            "रीसाइक्लिंग योग्य प्लास्टिक को सही डस्टबिन में डालें।"
        ],
        "reuse": "साफ प्लास्टिक के डिब्बों का इस्तेमाल सामान रखने के लिए दोबारा कर सकते हैं।",
        "benefit": "प्लास्टिक रीसाइक्लिंग से नया प्लास्टिक बनाने की जरूरत कम होती है।"
    },

    "cardboard": {
        "bin": "पेपर और कार्डबोर्ड रीसाइक्लिंग डस्टबिन",
        "clean": "कार्डबोर्ड से प्लास्टिक टेप और खाने के अवशेष हटाएँ। इसे सूखा रखें।",
        "steps": [
            "कार्डबोर्ड से टेप और प्लास्टिक हटाएँ।",
            "कार्डबोर्ड के डिब्बों को समतल कर दें।",
            "इसे साफ और सूखा रखें।",
            "गीले या तेल लगे कार्डबोर्ड को अलग रखें।",
            "रीसाइक्लिंग योग्य कार्डबोर्ड को रीसाइक्लिंग सेंटर भेजें।"
        ],
        "reuse": "कार्डबोर्ड का इस्तेमाल सामान रखने के डिब्बे और पैकिंग में कर सकते हैं।",
        "benefit": "कार्डबोर्ड रीसाइक्लिंग से नए कागज की मांग कम होती है।"
    },

    "paper": {
        "bin": "पेपर रीसाइक्लिंग डस्टबिन",
        "clean": "साफ और सूखे कागज को गीले, तेल लगे या बहुत गंदे कागज से अलग रखें।",
        "steps": [
            "इस्तेमाल किए हुए कागज को अलग इकट्ठा करें।",
            "प्लास्टिक कवर और अन्य सामग्री हटाएँ।",
            "कागज को साफ और सूखा रखें।",
            "रीसाइक्लिंग के योग्य न होने वाले कागज को अलग करें।",
            "रीसाइक्लिंग योग्य कागज को रीसाइक्लिंग के लिए भेजें।"
        ],
        "reuse": "एक तरफ से खाली कागज का इस्तेमाल नोट्स और ड्राइंग के लिए करें।",
        "benefit": "कागज रीसाइक्लिंग से पेड़ों, पानी और ऊर्जा की बचत होती है।"
    },

    "metal": {
        "bin": "मेटल रीसाइक्लिंग डस्टबिन",
        "clean": "धातु के डिब्बों को खाली करें। सुरक्षित होने पर पानी से साफ करें।",
        "steps": [
            "धातु के डिब्बे को खाली करें।",
            "जरूरत पड़ने पर उसे पानी से साफ करें।",
            "अलग-अलग सामग्री को अलग रखें।",
            "नुकीले धातु के किनारों को सुरक्षित रखें।",
            "रीसाइक्लिंग योग्य धातु को रीसाइक्लिंग सेंटर भेजें।"
        ],
        "reuse": "साफ और सुरक्षित धातु के डिब्बों का इस्तेमाल सामान रखने के लिए कर सकते हैं।",
        "benefit": "धातु रीसाइक्लिंग से प्राकृतिक संसाधनों और ऊर्जा की बचत हो सकती है।"
    },

    "glass": {
        "bin": "ग्लास रीसाइक्लिंग कलेक्शन",
        "clean": "कांच की बोतल और जार खाली करके धो लें। टूटे हुए कांच को अलग रखें।",
        "steps": [
            "कांच की बोतल या जार खाली करें।",
            "बचा हुआ तरल पानी से साफ करें।",
            "स्थानीय नियमों के अनुसार कांच अलग रखें।",
            "टूटे हुए कांच को सामान्य कचरे में न मिलाएँ।",
            "रीसाइक्लिंग योग्य कांच को रीसाइक्लिंग सेंटर भेजें।"
        ],
        "reuse": "साबुत कांच के जार और बोतलों को साफ करके दोबारा इस्तेमाल कर सकते हैं।",
        "benefit": "कांच रीसाइक्लिंग से नए प्राकृतिक कच्चे माल की जरूरत कम होती है।"
    },

    "organic": {
        "bin": "गीले कचरे का डस्टबिन / कम्पोस्ट बिन",
        "clean": "जैविक कचरे से प्लास्टिक पैकिंग, स्टिकर और दूसरी गैर-जैविक चीजें हटा दें।",
        "steps": [
            "फल और सब्जियों के छिलकों को अलग इकट्ठा करें।",
            "प्लास्टिक, धातु और दूसरी गैर-जैविक चीजें हटा दें।",
            "उपयुक्त खाने के बचे हुए हिस्से और बगीचे के कचरे को कम्पोस्ट बिन में डालें।",
            "कम्पोस्ट में नमी और हवा का सही संतुलन बनाए रखें।",
            "तैयार कम्पोस्ट का इस्तेमाल पौधों और बागवानी में करें।"
        ],
        "reuse": "फल और सब्जियों के उपयुक्त छिलकों से प्राकृतिक खाद बनाई जा सकती है।",
        "benefit": "जैविक कचरे से कम्पोस्ट बनाने पर लैंडफिल में जाने वाला कचरा कम होता है और पौधों के लिए उपयोगी खाद मिलती है।"
    },

    "trash": {
        "bin": "सामान्य कचरा डस्टबिन",
        "clean": "जाँच करें कि कचरे में कोई रीसाइक्लिंग योग्य सामग्री तो नहीं मिली है। जहाँ संभव हो, उसे अलग करें।",
        "steps": [
            "कचरे की सावधानी से जाँच करें।",
            "प्लास्टिक, कागज, धातु और कांच अलग करें।",
            "खतरनाक कचरे को सामान्य कचरे में न मिलाएँ।",
            "स्थानीय कचरा प्रबंधन नियमों का पालन करें।",
            "बचे हुए कचरे का उचित निपटान करें।"
        ],
        "reuse": "फेंकने से पहले देखें कि क्या किसी सुरक्षित चीज का दोबारा इस्तेमाल हो सकता है।",
        "benefit": "कचरे को सही तरीके से अलग करने से रीसाइक्लिंग योग्य चीजें बेकार फेंकने से बचती हैं।"
    }
}


# ==============================
# HOME PAGE
# ==============================

@app.route("/")
def home():
    return render_template("index.html")


# ==============================
# WASTE PREDICTION
# ==============================

@app.route("/predict", methods=["POST"])
def predict():

    language = request.form.get("language", "en")

    if language not in ("en", "hi"):
        language = "en"

    if "waste_image" not in request.files:
        return "No image uploaded"

    file = request.files["waste_image"]

    if file.filename == "":
        return "Please select an image"


    # Read and validate uploaded image
    try:
        uploaded_bytes = file.read()

        original_img = Image.open(BytesIO(uploaded_bytes))
        original_img.verify()


        img = Image.open(BytesIO(uploaded_bytes)).convert("RGB").resize((224, 224))

    except Exception as e:
        print("Image processing error:", e)
        return "Invalid image! Please upload a valid image."

    filename = secure_filename(file.filename)

    if not filename:
        return "Invalid filename!"

    unique_filename = str(uuid.uuid4()) + "_" + filename

    file_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        unique_filename
    )

    # Save the original uploaded image
    with open(file_path, "wb") as f:
        f.write(uploaded_bytes)

        # Prepare image for TFLite model
    image_array = np.asarray(img, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    # Convert input to quantized uint8
    input_scale, input_zero_point = input_details[0]["quantization"]

    if input_scale > 0:
        image_array = np.round(
            image_array / input_scale + input_zero_point
        )

    input_dtype = input_details[0]["dtype"]

    if np.issubdtype(input_dtype, np.integer):
        limits = np.iinfo(input_dtype)
        image_array = np.clip(
            image_array, limits.min, limits.max
        ).astype(input_dtype)
    else:
        image_array = image_array.astype(input_dtype)

    interpreter.set_tensor(
        input_details[0]["index"], image_array
    )
    interpreter.invoke()

    raw_predictions = interpreter.get_tensor(
        output_details[0]["index"]
    )

    # Dequantize output scores
    output_scale, output_zero_point = output_details[0]["quantization"]

    if output_scale > 0:
        predictions = (
            raw_predictions.astype(np.float32) - output_zero_point
        ) * output_scale
    else:
        predictions = raw_predictions.astype(np.float32)
    

    # Print all class confidence scores in terminal
    for name, score in zip(class_names, predictions[0]):
        print(f"{name}: {score * 100:.2f}%")

    predicted_index = int(np.argmax(predictions[0]))
    predicted_class = class_names[predicted_index].lower()
    confidence = float(predictions[0][predicted_index]) * 100

    # ==============================
    # HINDI RESULT
    # ==============================

    if language == "hi":

        guide = recycling_guide_hi.get(
            predicted_class,
            recycling_guide_hi["trash"]
        )

        page_text = {
            "title": "कचरे की पहचान का परिणाम",
            "detected": "पहचाना गया कचरा",
            "confidence": "AI का विश्वास स्तर",
            "segregation": "कचरे को अलग करने का तरीका",
            "separate": "इसे डालें:",
            "prepare": "कचरे को कैसे तैयार करें",
            "steps": "रीसाइक्लिंग के चरण",
            "reuse": "दोबारा इस्तेमाल के तरीके",
            "benefits": "पर्यावरण के लाभ",
            "upload": "दूसरी तस्वीर अपलोड करें",

            "waste_names": {
                "plastic": "प्लास्टिक",
                "paper": "कागज",
                "cardboard": "गत्ता",
                "metal": "धातु",
                "glass": "कांच",
                "organic": "जैविक कचरा",
                "trash": "सामान्य कचरा"
            }
        }

    # ==============================
    # ENGLISH RESULT
    # ==============================

    else:

        guide = recycling_guide.get(
            predicted_class,
            recycling_guide["trash"]
        )

        page_text = {
            "title": "Waste Detection Result",
            "detected": "Detected Waste",
            "confidence": "AI Confidence",
            "segregation": "Waste Segregation Guidance",
            "separate": "Separate into:",
            "prepare": "How to Prepare the Waste",
            "steps": "Step-by-Step Recycling Guide",
            "reuse": "Reuse Ideas",
            "benefits": "Environmental Benefits",
            "upload": "Upload Another Image",

            "waste_names": {
                "plastic": "Plastic",
                "paper": "Paper",
                "cardboard": "Cardboard",
                "metal": "Metal",
                "glass": "Glass",
                "organic": "Organic Waste",
                "trash": "General Trash"
            }
        }

    waste_name = page_text["waste_names"].get(
        predicted_class,
        predicted_class.title()
    )

    image_url = "/" + file_path.replace("\\", "/")

    steps_html = "".join(
        f"<li>{escape(step)}</li>"
        for step in guide["steps"]
    )

    # ==============================
    # RESULT HTML
    # ==============================

    return f"""
    <!DOCTYPE html>
    <html lang="{'hi' if language == 'hi' else 'en'}">

    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">

        <title>EcoVision AI - {page_text["title"]}</title>

        <link rel="stylesheet" href="/static/style.css">

        <style>
            .result-card {{
                background: white;
                padding: 22px;
                margin: 20px 0;
                border-radius: 15px;
                box-shadow: 0 3px 12px rgba(0,0,0,0.08);
                text-align: left;
            }}

            .result-card h3 {{
                color: #16834a;
                margin-top: 0;
            }}

            .result-card li {{
                margin: 10px 0;
                line-height: 1.6;
            }}

            .waste-photo {{
                width: 100%;
                max-width: 420px;
                max-height: 350px;
                object-fit: contain;
                border-radius: 15px;
                margin: 15px auto;
                display: block;
            }}

            .result-button {{
                display: inline-block;
                background: #16834a;
                color: white;
                padding: 12px 22px;
                border-radius: 8px;
                text-decoration: none;
                margin: 15px 0;
            }}
        </style>
    </head>

    <body>

        <div class="container">

            <h1>🌱 EcoVision AI</h1>

            <h2>{page_text["title"]}</h2>

            <div class="result-card">

                <h3>♻️ {page_text["detected"]}</h3>

                <h2>{escape(waste_name)}</h2>

                <p>
                    {page_text["confidence"]}: {confidence:.2f}%
                </p>

                <img
                    class="waste-photo"
                    src="{escape(image_url, quote=True)}"
                    alt="Uploaded Waste Image"
                >

            </div>

            <div class="result-card">

                <h3>🗑️ {page_text["segregation"]}</h3>

                <p>
                    <strong>{page_text["separate"]}</strong>
                    {escape(guide["bin"])}
                </p>

            </div>

            <div class="result-card">

                <h3>🧼 {page_text["prepare"]}</h3>

                <p>{escape(guide["clean"])}</p>

            </div>

            <div class="result-card">

                <h3>🔄 {page_text["steps"]}</h3>

                <ol>{steps_html}</ol>

            </div>

            <div class="result-card">

                <h3>💡 {page_text["reuse"]}</h3>

                <p>{escape(guide["reuse"])}</p>

            </div>

            <div class="result-card">

                <h3>🌍 {page_text["benefits"]}</h3>

                <p>{escape(guide["benefit"])}</p>

            </div>

            <a href="/" class="result-button">
                ⬅ {page_text["upload"]}
            </a>

        </div>

    </body>
    </html>
    """


# ==============================
# RUN FLASK APPLICATION
# ==============================

if __name__ == "__main__":
    app.run(debug=True)
